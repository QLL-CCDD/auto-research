#!/usr/bin/env python3
"""Strict-FP32 Normalizing Flow & Compact World Model Architectures for AR108-02 (MarkovFlow-WM).

Shared Conv-Flow Invertible Backbone eliminates Conv vs Transformer confounding:
  - FlatConvNFWM: SharedConvFlowEncoder (3x64x64 -> 192x8x8, D=12,288) + full-dim Conv-ResNet predictor p_phi.
    Supports:
      * NFWM_PureNLL (no t=0 anchor, lambda_inv=0)
      * NFWM_Full_InvDyn (auxiliary inverse dynamics head + lambda_inv)
      * Veto1_NFWM_Anchored_NoSplit (exact t=0 N(0,I_D) anchor, no split, lambda_inv=0)
      * Zero-retrain Veto1d scorers on NFWM_PureNLL: CondNLL (scale-invariant) & VarWeightedL2
  - MarkovFlowWM: IDENTICAL SharedConvFlowEncoder (down to 8x8 global RF BEFORE split!) +
    global invertible mixing block splitting (z^d in R^64, z^n in R^12224) + compact 64D p_phi + p_psi.
    Supports (all lambda_inv=0 pure exact MLE):
      * Ours_MarkovFlow_Strict (autonomous action-free p_psi(z_{t+1}^n | z_t^n) + t=0 N(0,I_D) anchor)
      * Veto1_StaticPrior_SplitFlow (static i.i.d. N(0,I) prior on z^n)
      * Abl_WeakCoupled_p_psi (Action-Conditioned VideoFlow: p_psi(z_{t+1}^n | z_t^n, low-rank sg(z_{t+1}^d)))
  - Compact Non-Invertible Baselines (matched r=64 compact MLP dynamics p_phi):
      * LeWM_SIGReg (64D ConvEncoder + Epps-Pulley isotropic Gaussian SIGReg + JEPA prediction)
      * Veto1e_LeWM_PixRecon (LeWM_SIGReg + lightweight pixel reconstruction decoder, zero InvDyn)
      * Veto1_AE_Flow (64D ConvEncoder + ConvDecoder pixel MSE + 64D conditional Gaussian flow dynamics, zero InvDyn)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_D = 3 * 64 * 64  # 12,288


def gaussian_log_prob_sum(x: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Exact diagonal Gaussian log-density summed over all non-batch dims (G20: never .mean)."""
    inv_var = torch.exp(-2.0 * log_std)
    lp = -0.5 * (math.log(2.0 * math.pi) + 2.0 * log_std + (x - mu) ** 2 * inv_var)
    return lp.flatten(1).sum(dim=1)


def std_normal_log_prob_sum(z: torch.Tensor) -> torch.Tensor:
    """Exact standard normal N(0, I) log-density summed over all non-batch dims."""
    lp = -0.5 * (math.log(2.0 * math.pi) + z ** 2)
    return lp.flatten(1).sum(dim=1)


# ---------------------------------------------------------------------------
# Strict-FP32 Invertible Flow Primitives (exact inverse, zero exp overflow)
# ---------------------------------------------------------------------------
class Squeeze2d(nn.Module):
    def __init__(self, factor: int = 2):
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        f = self.factor
        x = x.view(b, c, h // f, f, w // f, f)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        y = x.view(b, c * f * f, h // f, w // f)
        return y, torch.zeros(b, dtype=x.dtype, device=x.device)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        b, c, h, w = y.shape
        f = self.factor
        y = y.view(b, c // (f * f), f, f, h, w)
        y = y.permute(0, 1, 4, 2, 5, 3).contiguous()
        return y.view(b, c // (f * f), h * f, w * f)


class ActNorm2d(nn.Module):
    def __init__(self, channels: int, log_scale_max: float = 4.0):
        super().__init__()
        self.channels = channels
        self.log_scale_max = log_scale_max
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.raw_log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))

    def _log_scale(self) -> torch.Tensor:
        m = self.log_scale_max
        return m * torch.tanh(self.raw_log_scale / m)

    def _init_from_data(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            mean = x.mean(dim=(0, 2, 3), keepdim=True)
            std = x.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
            self.bias.data.copy_(-mean)
            ls = torch.clamp(-torch.log(std), -self.log_scale_max * 0.8, self.log_scale_max * 0.8)
            # Invert tanh scaling
            m = self.log_scale_max
            self.raw_log_scale.data.copy_(m * torch.atanh((ls / m).clamp(-0.99, 0.99)))
            self.initialized.fill_(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.initialized.item() == 0 and self.training:
            self._init_from_data(x)
        ls = self._log_scale()
        y = (x + self.bias) * torch.exp(ls)
        h, w = x.shape[2], x.shape[3]
        logdet = ls.sum() * (h * w)
        return y, logdet.expand(x.shape[0])

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        ls = self._log_scale()
        return y * torch.exp(-ls) - self.bias


class ActNorm1d(nn.Module):
    def __init__(self, dim: int, log_scale_max: float = 4.0):
        super().__init__()
        self.dim = dim
        self.log_scale_max = log_scale_max
        self.bias = nn.Parameter(torch.zeros(1, dim))
        self.raw_log_scale = nn.Parameter(torch.zeros(1, dim))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))

    def _log_scale(self) -> torch.Tensor:
        m = self.log_scale_max
        return m * torch.tanh(self.raw_log_scale / m)

    def _init_from_data(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            mean = x.mean(dim=0, keepdim=True)
            std = x.std(dim=0, keepdim=True).clamp(min=1e-4)
            self.bias.data.copy_(-mean)
            ls = torch.clamp(-torch.log(std), -self.log_scale_max * 0.8, self.log_scale_max * 0.8)
            m = self.log_scale_max
            self.raw_log_scale.data.copy_(m * torch.atanh((ls / m).clamp(-0.99, 0.99)))
            self.initialized.fill_(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.initialized.item() == 0 and self.training:
            self._init_from_data(x)
        ls = self._log_scale()
        y = (x + self.bias) * torch.exp(ls)
        return y, ls.sum().expand(x.shape[0])

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        ls = self._log_scale()
        return y * torch.exp(-ls) - self.bias


class InvConv1x1LU(nn.Module):
    """LU-decomposed invertible 1x1 convolution with soft-bounded log-diag for strict FP32 stability."""

    def __init__(self, channels: int, log_s_max: float = 2.0):
        super().__init__()
        self.channels = channels
        self.log_s_max = log_s_max
        q, _ = torch.linalg.qr(torch.randn(channels, channels))
        lu, pivots = torch.linalg.lu_factor(q)
        p, l_mat, u_mat = torch.lu_unpack(lu, pivots)
        s = torch.diag(u_mat)
        sign_s = torch.sign(s)
        sign_s[sign_s == 0] = 1.0
        log_s = torch.log(torch.abs(s).clamp(min=1e-4))
        u_strict = torch.triu(u_mat, diagonal=1)
        l_strict = torch.tril(l_mat, diagonal=-1)

        self.register_buffer("p", p)
        self.register_buffer("sign_s", sign_s)
        self.register_buffer("eye", torch.eye(channels))
        self.register_buffer("l_mask", torch.tril(torch.ones(channels, channels), diagonal=-1))
        self.register_buffer("u_mask", torch.triu(torch.ones(channels, channels), diagonal=1))

        self.l_param = nn.Parameter(l_strict)
        self.u_param = nn.Parameter(u_strict)
        m = log_s_max
        self.raw_log_s = nn.Parameter(m * torch.atanh((log_s / m).clamp(-0.95, 0.95)))

    def _log_s(self) -> torch.Tensor:
        m = self.log_s_max
        return m * torch.tanh(self.raw_log_s / m)

    def _weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        log_s = self._log_s()
        l_mat = self.l_param * self.l_mask + self.eye
        u_mat = self.u_param * self.u_mask + torch.diag(self.sign_s * torch.exp(log_s))
        w = self.p @ l_mat @ u_mat
        return w, log_s

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w, log_s = self._weight()
        y = F.conv2d(x, w.unsqueeze(-1).unsqueeze(-1))
        h, w_sp = x.shape[2], x.shape[3]
        logdet = log_s.sum() * (h * w_sp)
        return y, logdet.expand(x.shape[0])

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        w, _ = self._weight()
        w_inv = torch.linalg.inv(w.double()).to(dtype=y.dtype)
        return F.conv2d(y, w_inv.unsqueeze(-1).unsqueeze(-1))


class InvLinearLU(nn.Module):
    """LU-decomposed invertible linear mixing layer for global top block (strict FP32)."""

    def __init__(self, dim: int, log_s_max: float = 2.0):
        super().__init__()
        self.dim = dim
        self.log_s_max = log_s_max
        q, _ = torch.linalg.qr(torch.randn(dim, dim))
        lu, pivots = torch.linalg.lu_factor(q)
        p, l_mat, u_mat = torch.lu_unpack(lu, pivots)
        s = torch.diag(u_mat)
        sign_s = torch.sign(s)
        sign_s[sign_s == 0] = 1.0
        log_s = torch.log(torch.abs(s).clamp(min=1e-4))
        u_strict = torch.triu(u_mat, diagonal=1)
        l_strict = torch.tril(l_mat, diagonal=-1)

        self.register_buffer("p", p)
        self.register_buffer("sign_s", sign_s)
        self.register_buffer("eye", torch.eye(dim))
        self.register_buffer("l_mask", torch.tril(torch.ones(dim, dim), diagonal=-1))
        self.register_buffer("u_mask", torch.triu(torch.ones(dim, dim), diagonal=1))

        self.l_param = nn.Parameter(l_strict)
        self.u_param = nn.Parameter(u_strict)
        m = log_s_max
        self.raw_log_s = nn.Parameter(m * torch.atanh((log_s / m).clamp(-0.95, 0.95)))

    def _log_s(self) -> torch.Tensor:
        m = self.log_s_max
        return m * torch.tanh(self.raw_log_s / m)

    def _weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        log_s = self._log_s()
        l_mat = self.l_param * self.l_mask + self.eye
        u_mat = self.u_param * self.u_mask + torch.diag(self.sign_s * torch.exp(log_s))
        w = self.p @ l_mat @ u_mat
        return w, log_s

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w, log_s = self._weight()
        y = F.linear(x, w)
        return y, log_s.sum().expand(x.shape[0])

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        w, _ = self._weight()
        w_inv = torch.linalg.inv(w.double()).to(dtype=y.dtype)
        return F.linear(y, w_inv)


class AffineCoupling2d(nn.Module):
    """Zero-init soft-clamped affine coupling with optional global spatial context (100% triangular Jacobian)."""

    def __init__(self, channels: int, hidden: int, global_ctx: bool = False, s_max: float = 1.5):
        super().__init__()
        assert channels % 2 == 0
        self.c_half = channels // 2
        self.global_ctx = global_ctx
        self.s_max = s_max
        in_ch = self.c_half * 3 if global_ctx else self.c_half
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden, self.c_half * 2, kernel_size=3, padding=1),
        )
        # Zero-init last layer so coupling starts at exact identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, x_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.global_ctx:
            g_mean = x_a.mean(dim=(2, 3), keepdim=True).expand_as(x_a)
            g_max = x_a.amax(dim=(2, 3), keepdim=True).expand_as(x_a)
            inp = torch.cat([x_a, g_mean, g_max], dim=1)
        else:
            inp = x_a
        raw_s, t = self.net(inp).chunk(2, dim=1)
        s = self.s_max * torch.tanh(raw_s / self.s_max)
        return s, t

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_a, x_b = x.chunk(2, dim=1)
        s, t = self._params(x_a)
        y_b = x_b * torch.exp(s) + t
        y = torch.cat([x_a, y_b], dim=1)
        logdet = s.flatten(1).sum(dim=1)
        return y, logdet

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y_a, y_b = y.chunk(2, dim=1)
        s, t = self._params(y_a)
        x_b = (y_b - t) * torch.exp(-s)
        return torch.cat([y_a, x_b], dim=1)


class AffineCoupling1d(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, s_max: float = 1.5):
        super().__init__()
        assert dim % 2 == 0
        self.d_half = dim // 2
        self.s_max = s_max
        self.net = nn.Sequential(
            nn.Linear(self.d_half, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.d_half * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, x_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_s, t = self.net(x_a).chunk(2, dim=1)
        s = self.s_max * torch.tanh(raw_s / self.s_max)
        return s, t

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_a, x_b = x.chunk(2, dim=1)
        s, t = self._params(x_a)
        y_b = x_b * torch.exp(s) + t
        return torch.cat([x_a, y_b], dim=1), s.sum(dim=1)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y_a, y_b = y.chunk(2, dim=1)
        s, t = self._params(y_a)
        x_b = (y_b - t) * torch.exp(-s)
        return torch.cat([y_a, x_b], dim=1)


class FlowStep2d(nn.Module):
    def __init__(self, channels: int, hidden: int, global_ctx: bool = False, s_max: float = 1.5):
        super().__init__()
        self.actnorm = ActNorm2d(channels)
        self.invconv = InvConv1x1LU(channels)
        self.coupling = AffineCoupling2d(channels, hidden, global_ctx=global_ctx, s_max=s_max)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, ld1 = self.actnorm(x)
        x, ld2 = self.invconv(x)
        x, ld3 = self.coupling(x)
        return x, ld1 + ld2 + ld3

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y = self.coupling.inverse(y)
        y = self.invconv.inverse(y)
        y = self.actnorm.inverse(y)
        return y


class FlowStep1d(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, s_max: float = 1.5):
        super().__init__()
        self.actnorm = ActNorm1d(dim)
        self.invlin = InvLinearLU(dim)
        self.coupling = AffineCoupling1d(dim, hidden=hidden, s_max=s_max)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, ld1 = self.actnorm(x)
        x, ld2 = self.invlin(x)
        x, ld3 = self.coupling(x)
        return x, ld1 + ld2 + ld3

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y = self.coupling.inverse(y)
        y = self.invlin.inverse(y)
        y = self.actnorm.inverse(y)
        return y


# ---------------------------------------------------------------------------
# Shared Deep Invertible Conv-Flow Encoder (ZERO shallow Level-1 factor-out!)
# All 12,288 dims pass through 32x32 -> 16x16 -> 8x8 with global RF before split.
# ---------------------------------------------------------------------------
class SharedConvFlowEncoder(nn.Module):
    """Exact bijection (B, 3, 64, 64) <-> (B, 192, 8, 8) used identically by Flat NFWM & MarkovFlow-WM."""

    def __init__(self, s_max: float = 1.5):
        super().__init__()
        self.sq1 = Squeeze2d(2)  # (12, 32, 32)
        self.stage1 = nn.ModuleList([FlowStep2d(12, hidden=64, global_ctx=False, s_max=s_max) for _ in range(2)])
        self.sq2 = Squeeze2d(2)  # (48, 16, 16)
        self.stage2 = nn.ModuleList([FlowStep2d(48, hidden=96, global_ctx=False, s_max=s_max) for _ in range(3)])
        self.sq3 = Squeeze2d(2)  # (192, 8, 8)
        self.stage3 = nn.ModuleList([FlowStep2d(192, hidden=160, global_ctx=True, s_max=s_max) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logdet = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        x, ld = self.sq1(x)
        logdet = logdet + ld
        for blk in self.stage1:
            x, ld = blk(x)
            logdet = logdet + ld
        x, ld = self.sq2(x)
        logdet = logdet + ld
        for blk in self.stage2:
            x, ld = blk(x)
            logdet = logdet + ld
        x, ld = self.sq3(x)
        logdet = logdet + ld
        for blk in self.stage3:
            x, ld = blk(x)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        for blk in reversed(self.stage3):
            x = blk.inverse(x)
        x = self.sq3.inverse(x)
        for blk in reversed(self.stage2):
            x = blk.inverse(x)
        x = self.sq2.inverse(x)
        for blk in reversed(self.stage1):
            x = blk.inverse(x)
        x = self.sq1.inverse(x)
        return x


# ---------------------------------------------------------------------------
# Dynamics Modules
# ---------------------------------------------------------------------------
class FiLMConvResBlock(nn.Module):
    def __init__(self, channels: int, act_dim: int):
        super().__init__()
        self.gn1 = nn.GroupNorm(16, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(16, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.film = nn.Linear(act_dim, channels * 2)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(x))
        h = self.conv1(h)
        gamma, beta = self.film(a).chunk(2, dim=1)
        h = h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.gn2(h))
        h = self.conv2(h)
        return x + h


class FullDimConvDynamics(nn.Module):
    """Full-dim 192x8x8 action-conditioned Conv-ResNet dynamics p_phi(z_{t+1} | z_t, a_t) for Flat NFWM."""

    def __init__(self, channels: int = 192, act_dim: int = 5, n_blocks: int = 4):
        super().__init__()
        self.act_embed = nn.Sequential(
            nn.Linear(act_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([FiLMConvResBlock(channels, 128) for _ in range(n_blocks)])
        self.global_proj = nn.Sequential(
            nn.Linear(channels + 128, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.head = nn.Conv2d(channels, channels * 2, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ae = self.act_embed(a)
        h = z
        for blk in self.blocks:
            h = blk(h, ae)
        g = self.global_proj(torch.cat([h.mean(dim=(2, 3)), ae], dim=1))
        h = h + g.unsqueeze(-1).unsqueeze(-1)
        delta_mu, raw_log_std = self.head(h).chunk(2, dim=1)
        mu = z + delta_mu
        log_std = -1.0 + 3.0 * torch.tanh(raw_log_std / 3.0)  # [-4, +2]
        return mu, log_std


class CompactMLPDynamics(nn.Module):
    """Compact r=64 action-conditioned residual Gaussian dynamics p_phi(z_{t+1}^d | z_t^d, a_t)."""

    def __init__(self, latent_dim: int = 64, act_dim: int = 5, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden, latent_dim * 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([z, a], dim=-1))
        delta_mu, raw_log_std = self.head(h).chunk(2, dim=-1)
        mu = z + delta_mu
        log_std = -1.0 + 3.0 * torch.tanh(raw_log_std / 3.0)  # [-4, +2]
        return mu, log_std


class AutonomousNuisanceDynamics(nn.Module):
    """Autonomous (action-free) p_psi(z_{t+1}^n | z_t^n), with optional low-rank sg(z_{t+1}^d) coupling."""

    def __init__(
        self,
        spat_ch: int = 188,
        glob_dim: int = 192,
        weak_coupled: bool = False,
        zd_dim: int = 64,
        bottleneck_dim: int = 16,
    ):
        super().__init__()
        self.weak_coupled = weak_coupled
        self.spat_in = spat_ch + (bottleneck_dim if weak_coupled else 0)
        self.glob_in = glob_dim + (bottleneck_dim if weak_coupled else 0)
        if weak_coupled:
            self.zd_proj = nn.Sequential(
                nn.Linear(zd_dim, bottleneck_dim),
                nn.SiLU(),
            )
        else:
            self.zd_proj = None

        # Per-location 1x1 conv MLP (strictly local spatial appearance persistence)
        self.spat_net = nn.Sequential(
            nn.Conv2d(self.spat_in, 128, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(128, spat_ch * 2, kernel_size=1),
        )
        nn.init.zeros_(self.spat_net[-1].weight)
        nn.init.zeros_(self.spat_net[-1].bias)

        self.glob_net = nn.Sequential(
            nn.Linear(self.glob_in, 128),
            nn.SiLU(),
            nn.Linear(128, glob_dim * 2),
        )
        nn.init.zeros_(self.glob_net[-1].weight)
        nn.init.zeros_(self.glob_net[-1].bias)

    def forward(
        self,
        zn_spat: torch.Tensor,
        zn_glob: torch.Tensor,
        zd_next: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.weak_coupled:
            assert zd_next is not None
            # Stop-gradient prevents p_psi from pulling static background into z^d
            c = self.zd_proj(zd_next.detach())
            c_map = c.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, zn_spat.shape[2], zn_spat.shape[3])
            s_in = torch.cat([zn_spat, c_map], dim=1)
            g_in = torch.cat([zn_glob, c], dim=1)
        else:
            s_in = zn_spat
            g_in = zn_glob

        s_dmu, s_rls = self.spat_net(s_in).chunk(2, dim=1)
        s_mu = zn_spat + s_dmu
        s_ls = -1.0 + 3.0 * torch.tanh(s_rls / 3.0)

        g_dmu, g_rls = self.glob_net(g_in).chunk(2, dim=1)
        g_mu = zn_glob + g_dmu
        g_ls = -1.0 + 3.0 * torch.tanh(g_rls / 3.0)
        return s_mu, s_ls, g_mu, g_ls


# ---------------------------------------------------------------------------
# Model Family 1: Flat Conv-Flow NFWM (Stage-0a Baselines)
# ---------------------------------------------------------------------------
class FlatConvNFWM(nn.Module):
    """Flat full-dim Conv-Flow NFWM (12,288 dims) sharing SharedConvFlowEncoder."""

    def __init__(
        self,
        act_dim: int = 5,
        use_t0_anchor: bool = False,
        lambda_inv: float = 0.0,
        s_max: float = 1.5,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.use_t0_anchor = use_t0_anchor
        self.lambda_inv = float(lambda_inv)
        self.encoder = SharedConvFlowEncoder(s_max=s_max)
        self.dynamics = FullDimConvDynamics(channels=192, act_dim=act_dim, n_blocks=4)
        if self.lambda_inv > 0.0:
            self.idm = nn.Sequential(
                nn.Conv2d(384, 128, kernel_size=3, stride=2, padding=1),  # 4x4
                nn.SiLU(),
                nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),  # 2x2
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(128 * 4, 256),
                nn.SiLU(),
                nn.Linear(256, act_dim),
            )
        else:
            self.idm = None

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.encoder.inverse(z)

    def encode_plan(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.encoder(x)
        return z

    def rollout_step(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dynamics(z, a)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """x_seq: (B, T+1, 3, 64, 64), a_seq: (B, T, act_dim)."""
        b, tp1, c, h, w = x_seq.shape
        t_steps = tp1 - 1
        x_flat = x_seq.reshape(b * tp1, c, h, w)
        z_flat, ld_flat = self.encoder(x_flat)
        z_seq = z_flat.view(b, tp1, 192, 8, 8)
        ld_seq = ld_flat.view(b, tp1)

        # Conditional transition NLL for t=0..T-1
        z_curr = z_seq[:, :-1].reshape(b * t_steps, 192, 8, 8)
        z_next = z_seq[:, 1:].reshape(b * t_steps, 192, 8, 8)
        a_flat = a_seq.reshape(b * t_steps, self.act_dim)

        mu, log_std = self.dynamics(z_curr, a_flat)
        lp_cond = gaussian_log_prob_sum(z_next, mu, log_std).view(b, t_steps)
        nll_cond = -(lp_cond + ld_seq[:, 1:]).sum(dim=1)  # (B,)

        if self.use_t0_anchor:
            lp_0 = std_normal_log_prob_sum(z_seq[:, 0]) + ld_seq[:, 0]
            nll_total = (-lp_0 + nll_cond) / float(tp1 * IMG_D)
        else:
            nll_total = nll_cond / float(t_steps * IMG_D)

        loss = nll_total.mean()
        metrics = {
            "nll_per_dim": float(nll_total.mean().item()),
            "std_z0": float(z_seq[:, 0].std().item()),
        }
        if self.idm is not None and self.lambda_inv > 0.0:
            a_pred = self.idm(torch.cat([z_curr, z_next], dim=1))
            inv_loss = F.mse_loss(a_pred, a_flat)
            loss = loss + self.lambda_inv * inv_loss
            metrics["inv_mse"] = float(inv_loss.item())
        return loss, metrics


# ---------------------------------------------------------------------------
# Model Family 2: Deep-Split MarkovFlow-WM (Stage-0b: Strict, StaticPrior, WeakCoupled)
# ---------------------------------------------------------------------------
class MarkovFlowWM(nn.Module):
    """Deep-split globally invertible MarkovFlow-WM sharing SharedConvFlowEncoder.

    All 12,288 dims flow through 32x32 -> 16x16 -> 8x8 with global RF BEFORE splitting:
      (192, 8, 8) -> top 4 channels (256 dims) through 3 FlowStep1d -> (z_d in R^64, z_n_glob in R^192)
                     remaining 188 channels -> z_n_spat in R^(188x8x8)
    Total dims: 64 + 192 + 12,032 = 12,288 (EXACT BIJECTION!).
    """

    def __init__(
        self,
        act_dim: int = 5,
        zd_dim: int = 64,
        mode: str = "strict",  # "strict" | "static_prior" | "weak_coupled"
        s_max: float = 1.5,
    ):
        super().__init__()
        assert mode in ("strict", "static_prior", "weak_coupled")
        assert zd_dim == 64
        self.act_dim = act_dim
        self.zd_dim = zd_dim
        self.mode = mode
        self.encoder = SharedConvFlowEncoder(s_max=s_max)
        # Global invertible mixing over top 4 channels (4*8*8 = 256 dims) before splitting 64 vs 192
        self.top_mix = nn.ModuleList([FlowStep1d(256, hidden=256, s_max=s_max) for _ in range(3)])
        self.p_phi = CompactMLPDynamics(latent_dim=zd_dim, act_dim=act_dim, hidden=256)
        if mode in ("strict", "weak_coupled"):
            self.p_psi = AutonomousNuisanceDynamics(
                spat_ch=188,
                glob_dim=192,
                weak_coupled=(mode == "weak_coupled"),
                zd_dim=zd_dim,
                bottleneck_dim=16,
            )
        else:
            self.p_psi = None

    def encode_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z_d [B,64], z_n_glob [B,192], z_n_spat [B,188,8,8], logdet [B])."""
        h, ld = self.encoder(x)
        top4 = h[:, :4].reshape(x.shape[0], 256)
        zn_spat = h[:, 4:]  # (B, 188, 8, 8)
        for blk in self.top_mix:
            top4, ld_i = blk(top4)
            ld = ld + ld_i
        zd = top4[:, : self.zd_dim]
        zn_glob = top4[:, self.zd_dim :]
        return zd, zn_glob, zn_spat, ld

    def decode_split(self, zd: torch.Tensor, zn_glob: torch.Tensor, zn_spat: torch.Tensor) -> torch.Tensor:
        top4 = torch.cat([zd, zn_glob], dim=1)
        for blk in reversed(self.top_mix):
            top4 = blk.inverse(top4)
        h = torch.cat([top4.view(zd.shape[0], 4, 8, 8), zn_spat], dim=1)
        return self.encoder.inverse(h)

    def encode_plan(self, x: torch.Tensor) -> torch.Tensor:
        zd, _, _, _ = self.encode_split(x)
        return zd

    def rollout_step(self, zd: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.p_phi(zd, a)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Exact factorized trajectory MLE (ALL log-likelihood weights strictly 1.0, lambda_inv=0)."""
        b, tp1, c, h, w = x_seq.shape
        t_steps = tp1 - 1
        x_flat = x_seq.reshape(b * tp1, c, h, w)
        zd_flat, zng_flat, zns_flat, ld_flat = self.encode_split(x_flat)

        zd_seq = zd_flat.view(b, tp1, self.zd_dim)
        zng_seq = zng_flat.view(b, tp1, 192)
        zns_seq = zns_flat.view(b, tp1, 188, 8, 8)
        ld_seq = ld_flat.view(b, tp1)

        # Exact t=0 N(0, I_D) gauge anchor (Theorem 2)
        lp_0 = (
            std_normal_log_prob_sum(zd_seq[:, 0])
            + std_normal_log_prob_sum(zng_seq[:, 0])
            + std_normal_log_prob_sum(zns_seq[:, 0])
            + ld_seq[:, 0]
        )

        # Conditional step t=0..T-1
        zd_curr = zd_seq[:, :-1].reshape(b * t_steps, self.zd_dim)
        zd_next = zd_seq[:, 1:].reshape(b * t_steps, self.zd_dim)
        a_flat = a_seq.reshape(b * t_steps, self.act_dim)

        mu_d, ls_d = self.p_phi(zd_curr, a_flat)
        lp_d = gaussian_log_prob_sum(zd_next, mu_d, ls_d).view(b, t_steps)

        zns_curr = zns_seq[:, :-1].reshape(b * t_steps, 188, 8, 8)
        zns_next = zns_seq[:, 1:].reshape(b * t_steps, 188, 8, 8)
        zng_curr = zng_seq[:, :-1].reshape(b * t_steps, 192)
        zng_next = zng_seq[:, 1:].reshape(b * t_steps, 192)

        if self.mode == "static_prior":
            lp_n = (std_normal_log_prob_sum(zns_next) + std_normal_log_prob_sum(zng_next)).view(b, t_steps)
        else:
            s_mu, s_ls, g_mu, g_ls = self.p_psi(zns_curr, zng_curr, zd_next=zd_next)
            lp_n = (
                gaussian_log_prob_sum(zns_next, s_mu, s_ls)
                + gaussian_log_prob_sum(zng_next, g_mu, g_ls)
            ).view(b, t_steps)

        lp_cond_total = (lp_d + lp_n + ld_seq[:, 1:]).sum(dim=1)
        nll_per_dim = -(lp_0 + lp_cond_total) / float(tp1 * IMG_D)
        loss = nll_per_dim.mean()

        metrics = {
            "nll_per_dim": float(loss.item()),
            "nll_zd_per_dim": float((-lp_d.sum(dim=1) / float(t_steps * self.zd_dim)).mean().item()),
            "nll_zn_per_dim": float((-lp_n.sum(dim=1) / float(t_steps * (IMG_D - self.zd_dim))).mean().item()),
            "std_zd0": float(zd_seq[:, 0].std().item()),
            "std_zn0": float(zns_seq[:, 0].std().item()),
        }
        return loss, metrics


# ---------------------------------------------------------------------------
# Model Family 3: Compact Non-Invertible Baselines (LeWM_SIGReg, Veto1e_LeWM_PixRecon, Veto1_AE_Flow)
# ---------------------------------------------------------------------------
class CompactConvEncoder(nn.Module):
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # 32x32
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 8x8
            nn.SiLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),# 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(256 * 16, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CompactConvDecoder(nn.Module):
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256 * 16),
            nn.SiLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),    # 64x64
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], 256, 4, 4)
        return self.deconv(h)


def epps_pulley_sigreg_loss(z: torch.Tensor, n_slices: int = 128) -> torch.Tensor:
    """Isotropic Gaussian SIGReg (sliced Epps-Pulley characteristic-function test) from LeWM."""
    n, d = z.shape
    dirs = torch.randn(d, n_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs  # (N, S)
    t_grid = torch.linspace(-4.0, 4.0, 17, device=z.device, dtype=z.dtype)
    # Empirical CF along each slice
    angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (N, S, K)
    ecf_real = torch.cos(angles).mean(dim=0)
    ecf_imag = torch.sin(angles).mean(dim=0)
    target_cf = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    weights = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    err = ((ecf_real - target_cf) ** 2 + ecf_imag ** 2) * weights
    return err.sum(dim=-1).mean()


class CompactLatentWM(nn.Module):
    """Unified 64D non-invertible baseline family: LeWM_SIGReg, Veto1e_LeWM_PixRecon, Veto1_AE_Flow."""

    def __init__(
        self,
        act_dim: int = 5,
        latent_dim: int = 64,
        variant: str = "lewm_sigreg",  # "lewm_sigreg" | "lewm_pixrecon" | "ae_flow"
    ):
        super().__init__()
        assert variant in ("lewm_sigreg", "lewm_pixrecon", "ae_flow")
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.variant = variant
        self.encoder = CompactConvEncoder(latent_dim=latent_dim)
        self.dynamics = CompactMLPDynamics(latent_dim=latent_dim, act_dim=act_dim, hidden=256)
        if variant in ("lewm_pixrecon", "ae_flow"):
            self.decoder = CompactConvDecoder(latent_dim=latent_dim)
        else:
            self.decoder = None

    def encode_plan(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.decoder is None:
            raise RuntimeError(f"{self.variant} has no pixel decoder")
        return self.decoder(z)

    def rollout_step(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dynamics(z, a)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        b, tp1, c, h, w = x_seq.shape
        t_steps = tp1 - 1
        x_flat = x_seq.reshape(b * tp1, c, h, w)
        z_flat = self.encoder(x_flat)
        z_seq = z_flat.view(b, tp1, self.latent_dim)

        z_curr = z_seq[:, :-1].reshape(b * t_steps, self.latent_dim)
        z_next = z_seq[:, 1:].reshape(b * t_steps, self.latent_dim)
        a_flat = a_seq.reshape(b * t_steps, self.act_dim)

        mu, log_std = self.dynamics(z_curr, a_flat)
        # Multi-step open-loop rollout MSE (matches LeWM / Dreamer steelman protocol!)
        z_roll = z_seq[:, 0]
        roll_losses = []
        for t in range(t_steps):
            z_roll, _ = self.dynamics(z_roll, a_seq[:, t])
            roll_losses.append(F.mse_loss(z_roll, z_seq[:, t + 1].detach()))
        roll_mse = sum(roll_losses) / float(t_steps)
        metrics: dict[str, float] = {"std_z": float(z_flat.std().item()), "roll_mse": float(roll_mse.item())}

        if self.variant == "lewm_sigreg":
            pred_loss = F.mse_loss(mu, z_next) + 0.5 * roll_mse
            reg_loss = epps_pulley_sigreg_loss(z_flat)
            loss = pred_loss + 0.1 * reg_loss
            metrics["pred_mse"] = float(pred_loss.item())
            metrics["sigreg"] = float(reg_loss.item())
        elif self.variant == "lewm_pixrecon":
            pred_loss = F.mse_loss(mu, z_next) + 0.5 * roll_mse
            reg_loss = epps_pulley_sigreg_loss(z_flat)
            x_hat = self.decoder(z_flat)
            recon_loss = F.mse_loss(x_hat, x_flat)
            loss = pred_loss + 0.1 * reg_loss + 1.0 * recon_loss
            metrics["pred_mse"] = float(pred_loss.item())
            metrics["sigreg"] = float(reg_loss.item())
            metrics["recon_mse"] = float(recon_loss.item())
        else:  # ae_flow (Compact 64D AE-WM / Dreamer-style: pixel recon + 64D conditional Gaussian NLL + rollout, zero InvDyn)
            x_hat = self.decoder(z_flat)
            recon_loss = F.mse_loss(x_hat, x_flat)
            lp_d = gaussian_log_prob_sum(z_next.detach(), mu, log_std)
            nll_dyn = (-lp_d / float(self.latent_dim)).mean()
            dyn_joint = F.mse_loss(mu, z_next.detach()) + 0.25 * F.mse_loss(mu.detach(), z_next) + 0.5 * roll_mse
            loss = recon_loss + 0.1 * nll_dyn + 0.25 * dyn_joint
            metrics["recon_mse"] = float(recon_loss.item())
            metrics["nll_dyn"] = float(nll_dyn.item())
        return loss, metrics
