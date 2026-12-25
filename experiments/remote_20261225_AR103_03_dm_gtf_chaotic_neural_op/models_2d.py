#!/usr/bin/env python3
"""
2D Neural Operator Backbones for AR103-03 (DM-GTF)

All backbones:
  - Strict FP32 (no mixed precision / TF32)
  - Periodic 2D domain [0, 2*pi]^2
  - Residual single-step update u_{t+1} = u_t + F_theta(u_t)
  - Zero extra inference parameters when trained with DM-GTF (strictly 1.00x latency)

Backbones:
  1. FNO2D        : 4-layer 2D Fourier Neural Operator (modes=16, width=36)
  2. ModernUNet2D : Circular-padded multi-scale ConvNeXt/PDEArena U-Net
  3. SGNO2D       : Spectral-Generator Neural Operator (learned dissipative Fourier semigroup + nonlinear RK2 operator)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_periodic_grid_features(H: int, W: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Periodic Fourier positional features [sin(x), cos(x), sin(y), cos(y)] of shape (1, 4, H, W)."""
    x = torch.linspace(0.0, 2.0 * math.pi, H + 1, device=device, dtype=dtype)[:-1]
    y = torch.linspace(0.0, 2.0 * math.pi, W + 1, device=device, dtype=dtype)[:-1]
    X, Y = torch.meshgrid(x, y, indexing="ij")
    feats = torch.stack([torch.sin(X), torch.cos(X), torch.sin(Y), torch.cos(Y)], dim=0)
    return feats.unsqueeze(0)


# ---------------------------------------------------------------------------
# 1. FNO-2D
# ---------------------------------------------------------------------------
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        # Store real & imag parts as float32 parameters for strict FP32 compatibility
        self.w1_r = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.w1_i = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.w2_r = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.w2_i = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))

    @staticmethod
    def _cmul(x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        w = torch.complex(wr, wi)
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1, dtype=torch.complex64, device=x.device)
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        out_ft[:, :, :m1, :m2] = self._cmul(x_ft[:, :, :m1, :m2], self.w1_r[:, :, :m1, :m2], self.w1_i[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._cmul(x_ft[:, :, -m1:, :m2], self.w2_r[:, :, :m1, :m2], self.w2_i[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNO2D(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, modes: int = 16, width: int = 36, n_layers: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.n_layers = n_layers
        self.lift = nn.Conv2d(in_channels + 4, width, kernel_size=1)
        self.spec_convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.point_convs = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, out_channels, kernel_size=1),
        )
        # Small output init for smooth residual stepping
        nn.init.normal_(self.proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.proj[-1].bias)
        self._grid_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _get_grid(self, B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, str(device))
        if key not in self._grid_cache:
            self._grid_cache[key] = make_periodic_grid_features(H, W, device=device)
        return self._grid_cache[key].expand(B, -1, -1, -1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, C, H, W = u.shape
        grid = self._get_grid(B, H, W, u.device)
        x = self.lift(torch.cat([u, grid], dim=1))
        for i in range(self.n_layers):
            x = self.spec_convs[i](x) + self.point_convs[i](x)
            if i < self.n_layers - 1:
                x = F.gelu(x)
        return u + self.proj(x)


# ---------------------------------------------------------------------------
# 2. Modern Circular-Padded U-Net (PDEArena / ConvNeXt style)
# ---------------------------------------------------------------------------
class CircularResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="circular")
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode="circular")
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return h + self.skip(x)


class ModernUNet2D(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_ch: int = 32):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.in_conv = nn.Conv2d(in_channels + 4, c1, kernel_size=3, padding=1, padding_mode="circular")
        self.enc1 = CircularResBlock(c1, c1)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, padding_mode="circular")
        self.enc2 = CircularResBlock(c2, c2)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, padding_mode="circular")
        self.mid1 = CircularResBlock(c3, c3)
        self.mid2 = CircularResBlock(c3, c3)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = CircularResBlock(c3 + c2, c2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = CircularResBlock(c2 + c1, c1)
        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1, padding_mode="circular")
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_conv.bias)
        self._grid_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _get_grid(self, B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, str(device))
        if key not in self._grid_cache:
            self._grid_cache[key] = make_periodic_grid_features(H, W, device=device)
        return self._grid_cache[key].expand(B, -1, -1, -1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, C, H, W = u.shape
        x0 = self.in_conv(torch.cat([u, self._get_grid(B, H, W, u.device)], dim=1))
        h1 = self.enc1(x0)
        h2 = self.enc2(self.down1(h1))
        hm = self.mid2(self.mid1(self.down2(h2)))
        d2 = self.dec2(torch.cat([self.up2(hm), h2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), h1], dim=1))
        return u + self.out_conv(F.gelu(self.out_norm(d1)))


# ---------------------------------------------------------------------------
# 3. SGNO-2D (Spectral-Generator Neural Operator: learned dissipative semigroup + RK2 residual)
# ---------------------------------------------------------------------------
class SGNO2D(nn.Module):
    """
    Spectral-Generator Neural Operator:
      u_{t+1} = exp(-L_theta(|k|)) u_t + RK2_nonlinear_operator(u_t)
    Explicitly embeds a learnable dissipative isotropic linear spectral semigroup
    plus a 2-stage spectral-spatial nonlinear generator.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, modes: int = 16, width: int = 32, n_layers: int = 3, grid_size: int = 64):
        super().__init__()
        self.grid_size = grid_size
        k_max = grid_size // 2 + 2
        # Learnable per-channel radial damping coefficients (initialized mildly dissipative at high-k)
        self.radial_damp_raw = nn.Parameter(torch.full((in_channels, k_max), -4.0, dtype=torch.float32))
        self.lift = nn.Conv2d(in_channels + 4, width, kernel_size=1)
        self.spec_convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.local_convs = nn.ModuleList([nn.Conv2d(width, width, kernel_size=3, padding=1, padding_mode="circular") for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, kernel_size=1),
        )
        nn.init.normal_(self.proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.proj[-1].bias)
        self._grid_cache: dict[tuple[int, int, str], torch.Tensor] = {}
        self._kidx_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _get_grid(self, B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, str(device))
        if key not in self._grid_cache:
            self._grid_cache[key] = make_periodic_grid_features(H, W, device=device)
        return self._grid_cache[key].expand(B, -1, -1, -1)

    def _get_kidx(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, str(device))
        if key not in self._kidx_cache:
            kx = torch.fft.fftfreq(H, d=1.0 / H, device=device)
            ky = torch.fft.rfftfreq(W, d=1.0 / W, device=device)
            KX, KY = torch.meshgrid(kx, ky, indexing="ij")
            kr = torch.round(torch.sqrt(KX * KX + KY * KY)).to(torch.long)
            kr = torch.clamp(kr, 0, self.radial_damp_raw.shape[1] - 1)
            self._kidx_cache[key] = kr
        return self._kidx_cache[key]

    def _semigroup(self, u: torch.Tensor, frac: float = 1.0) -> torch.Tensor:
        B, C, H, W = u.shape
        kidx = self._get_kidx(H, W, u.device)
        damp = F.softplus(self.radial_damp_raw)[:, kidx]  # (C, H, W//2+1)
        decay = torch.exp(-frac * damp).unsqueeze(0)
        return torch.fft.irfft2(decay * torch.fft.rfft2(u), s=(H, W))

    def _rhs(self, u: torch.Tensor) -> torch.Tensor:
        B, C, H, W = u.shape
        x = self.lift(torch.cat([u, self._get_grid(B, H, W, u.device)], dim=1))
        for i, (sc, lc) in enumerate(zip(self.spec_convs, self.local_convs)):
            x = sc(x) + lc(x)
            if i < len(self.spec_convs) - 1:
                x = F.gelu(x)
        return self.proj(x)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # Exponential midpoint (ETD-RK2 style) step
        k1 = self._rhs(u)
        u_mid = self._semigroup(u + 0.5 * k1, frac=0.5)
        k2 = self._rhs(u_mid)
        return self._semigroup(u, frac=1.0) + k2


def build_backbone(name: str, in_channels: int = 1, out_channels: int = 1, **kwargs) -> nn.Module:
    key = name.lower()
    if key in ("fno", "fno2d", "fno-2d"):
        return FNO2D(in_channels=in_channels, out_channels=out_channels, **kwargs)
    if key in ("unet", "modern_unet", "modern-unet"):
        return ModernUNet2D(in_channels=in_channels, out_channels=out_channels, **kwargs)
    if key in ("sgno", "sgno2d"):
        return SGNO2D(in_channels=in_channels, out_channels=out_channels, **kwargs)
    raise ValueError(f"Unknown backbone: {name}")
