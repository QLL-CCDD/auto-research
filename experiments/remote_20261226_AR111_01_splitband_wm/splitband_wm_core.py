#!/usr/bin/env python3
"""
AR111-01 SplitBand-WM Core Model, P0-Patched Steelman Arms, Schedules & Dual-Axis Metrics.

Implements all #100 External Red-Team Audit P0 patches:
  - P0-1: Full steelman lineup including 2-line fine-band steelmen:
          B0_CondEDM, Veto1a_NoiseAug, Veto1d_PureUncond_Fine,
          Veto1h_FineBandNoiseAug (fine-only noise aug sigma_ctx in {0.25,0.35,0.50}),
          Veto1i_FineBandLowPass (fine-only spatial low-pass LP(X_t)),
          Veto1j_FineBandStochDrop (fine-only high dropout p in {0.5,0.75,0.9}),
          Veto1k_RawDiff_Tau0 (tau=0.0 raw diff),
          Ours_SplitBand_WM (tau=0.06 softshrink),
          Hybrid_LP_Diff ([LP(x_t), phi_dyn(X_t)] packed in exact LC channels).
  - P0-2: Strict raw-sigma band gating (immune to eloialonso/diamond sigma_offset_noise=0.3
          0%-activation bug!) + explicit fine-band activation counters + sigma_offset_noise
          comparison (0.0 vs 0.3) + honest K=4 primary & K=3 1.00x DIAMOND default audits.
  - P0-3: Strict clamp(-1, 1) + uint8 quantization at every autoregressive rollout step
          (matching DIAMOND pixel feedback, zero unclipped mirage!).
  - CPU inverse-CDF sampling for truncated log-normal (zero CUDA NVRTC dependency).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erfinv as scipy_erfinv


# ---------------------------------------------------------------------------
# 1. Exact EDM Preconditioning & Discrete Denoising Schedule Audit (P0-2)
# ---------------------------------------------------------------------------
SIGMA_DATA = 0.5
SIGMA_MIN_EDM = 0.002
SIGMA_MAX_EDM = 5.0
KARRAS_RHO = 7.0


def karras_schedule(
    num_steps: int,
    sigma_min: float = SIGMA_MIN_EDM,
    sigma_max: float = SIGMA_MAX_EDM,
    rho: float = KARRAS_RHO,
) -> list[float]:
    """Official EDM / DIAMOND Karras discrete denoising noise table (length K+1, ending at 0.0)."""
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    if num_steps == 1:
        return [float(sigma_max), 0.0]
    inv_rho = 1.0 / rho
    ramp = np.linspace(0.0, 1.0, num_steps, dtype=np.float64)
    sigmas = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return [float(s) for s in sigmas] + [0.0]


def calibrated_splitband_schedule(num_steps: int, sigma_cut: float = 0.18, sigma_max: float = SIGMA_MAX_EDM) -> list[float]:
    """Exact matched-NFE SplitBand PF-ODE grid placing a knot directly at sigma_cut."""
    sc = float(sigma_cut)
    if num_steps == 3:
        return [float(sigma_max), 0.85, sc, 0.0]
    if num_steps == 4:
        return [float(sigma_max), 1.38, sc, 0.05, 0.0]
    if num_steps == 5:
        return [float(sigma_max), 1.50, 0.45, sc, 0.05, 0.0]
    raise ValueError(f"Unsupported num_steps={num_steps}")


def edm_coeffs(
    sigma: torch.Tensor,
    sigma_data: float = SIGMA_DATA,
    sigma_offset_noise: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact EDM preconditioning. When sigma_offset_noise > 0 (DIAMOND default 0.3),
    sigma_eff = sqrt(sigma^2 + sigma_offset_noise^2) enters preconditioning, while
    band gating MUST STILL use raw `sigma` (P0-2 bug fix!).
    """
    s_eff = torch.sqrt(sigma * sigma + sigma_offset_noise * sigma_offset_noise) if sigma_offset_noise > 0.0 else sigma
    sd2 = sigma_data * sigma_data
    s2 = s_eff * s_eff
    denom = s2 + sd2
    c_skip = sd2 / denom
    c_out = s_eff * sigma_data / torch.sqrt(denom)
    c_in = 1.0 / torch.sqrt(denom)
    c_noise = 0.25 * torch.log(torch.clamp(s_eff, min=1e-6))
    return c_skip, c_out, c_in, c_noise


def audit_diamond_schedules(sigma_cut: float = 0.18) -> dict[str, Any]:
    """Audit DIAMOND Karras grids (K=3,4,5) vs calibrated SplitBand grids + P0-2 sigma_offset_noise=0.3 trap."""
    out: dict[str, Any] = {
        "sigma_cut": float(sigma_cut),
        "sigma_data": SIGMA_DATA,
        "diamond_offset_noise_trap": {
            "sigma_offset_noise": 0.3,
            "min_sigma_eff": 0.3,
            "activation_if_gated_on_sigma_eff_pct": 0.0,
            "fix": "Gate strictly on raw sampled sigma <= sigma_cut; never on sigma_eff = sqrt(sigma^2 + 0.3^2)",
        },
        "schedules": {},
    }
    for k in (3, 4, 5):
        for tag, grid in ((f"karras_K{k}", karras_schedule(k)), (f"splitband_K{k}", calibrated_splitband_schedule(k, sigma_cut))):
            steps_info = []
            n_fine_raw = 0
            n_fine_eff_trap = 0
            n_effective_window = 0
            for idx, s in enumerate(grid[:-1]):
                sd2 = SIGMA_DATA * SIGMA_DATA
                c_skip = sd2 / (s * s + sd2)
                c_out = (s * SIGMA_DATA) / math.sqrt(s * s + sd2)
                s_eff_03 = math.sqrt(s * s + 0.3 * 0.3)
                in_fine = bool(s <= sigma_cut + 1e-12)
                in_fine_trap = bool(s_eff_03 <= sigma_cut + 1e-12)
                effective_win = bool(0.10 <= s <= sigma_cut + 1e-12)
                n_fine_raw += int(in_fine)
                n_fine_eff_trap += int(in_fine_trap)
                n_effective_window += int(effective_win)
                steps_info.append(
                    {
                        "step": idx,
                        "sigma_raw": round(s, 6),
                        "sigma_eff_offset03": round(s_eff_03, 6),
                        "c_skip_raw": round(c_skip, 6),
                        "c_out_raw": round(c_out, 6),
                        "in_fine_band_raw": in_fine,
                        "in_fine_band_if_sigma_eff_bug": in_fine_trap,
                        "in_effective_contraction_window": effective_win,
                    }
                )
            out["schedules"][tag] = {
                "nfe": k,
                "nfe_ratio_vs_diamond_k3": round(k / 3.0, 4),
                "sigmas": [round(x, 6) for x in grid],
                "n_coarse_steps": k - n_fine_raw,
                "n_fine_steps_raw": n_fine_raw,
                "n_fine_steps_if_sigma_eff_bug": n_fine_eff_trap,
                "n_effective_fine_steps": n_effective_window,
                "steps": steps_info,
            }
    return out


# ---------------------------------------------------------------------------
# 2. Conditioning Operators (Raw, Softshrink Diff, Spatial Low-Pass, Hybrid)
# ---------------------------------------------------------------------------
def raw_history_context(x_hist: torch.Tensor) -> torch.Tensor:
    """Flatten (B, L, C, H, W) -> (B, L*C, H, W)."""
    bsz, n_hist, ch, hh, ww = x_hist.shape
    return x_hist.reshape(bsz, n_hist * ch, hh, ww)


def lowpass_spatial(x: torch.Tensor, factor: int = 4) -> torch.Tensor:
    """Spatial low-pass filter via box downsample (factor x) + bilinear upsample."""
    orig_shape = x.shape
    flat = x.reshape(-1, orig_shape[-3], orig_shape[-2], orig_shape[-1])
    lo = F.avg_pool2d(flat, kernel_size=factor, stride=factor)
    up = F.interpolate(lo, size=(orig_shape[-2], orig_shape[-1]), mode="bilinear", align_corners=False)
    return up.reshape(orig_shape)


def softshrink_diff_context(x_hist: torch.Tensor, tau: float, include_lp_last: bool = False) -> torch.Tensor:
    """
    x_hist: (B, L, C, H, W) ordered oldest -> newest (t-L+1 .. t).
    Returns (B, L*C, H, W):
      - First (L-1)*C channels: softshrink(x_{t-l} - x_{t-l-1}, tau) for l=0..L-2.
      - Final C channels: zeros (pure SplitBand / RawDiff) OR lowpass_spatial(x_t) (Hybrid_LP_Diff),
        maintaining exact L*C channel parity and +0% conv parameter overhead!
    """
    bsz, n_hist, ch, hh, ww = x_hist.shape
    diffs = []
    for lag in range(n_hist - 1):
        d = x_hist[:, n_hist - 1 - lag] - x_hist[:, n_hist - 2 - lag]
        if tau > 0.0:
            d = torch.sign(d) * torch.clamp(torch.abs(d) - tau, min=0.0)
        diffs.append(d)
    if include_lp_last:
        diffs.append(lowpass_spatial(x_hist[:, -1], factor=4))
    else:
        diffs.append(torch.zeros((bsz, ch, hh, ww), dtype=x_hist.dtype, device=x_hist.device))
    return torch.cat(diffs, dim=1)


def quantize_uint8_norm(x: torch.Tensor) -> torch.Tensor:
    """P0-3: Strict clamp(-1, 1) + uint8 quantization matching DIAMOND pixel buffer feedback."""
    xc = torch.clamp(x, -1.0, 1.0)
    q = torch.round((xc + 1.0) * 127.5)
    return (q / 127.5) - 1.0


# ---------------------------------------------------------------------------
# 3. Official-Width DIAMOND Pixel EDM U-Net (~3.5M params, strict FP32)
# ---------------------------------------------------------------------------
class SinusoidalEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=x.device) / max(1, half - 1)
        )
        args = x[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlockAdaGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = (c // self.num_heads) ** -0.5
        attn = torch.softmax(torch.einsum("bhcn,bhcm->bhnm", q, k) * scale, dim=-1)
        out = torch.einsum("bhnm,bhcm->bhcn", attn, v).reshape(b, c, h, w)
        return x + self.proj(out)


class DiamondEDMUNet(nn.Module):
    """
    Official DIAMOND-style 4-stage pixel EDM U-Net with channels (64, 64, 64, 64) and cond_dim=256.
    Adds only a 2-row learned band embedding (512 floats) when use_band_emb=True.
    """

    def __init__(
        self,
        n_hist: int = 4,
        action_type: str = "discrete",
        action_dim: int = 4,
        channels: tuple[int, ...] = (64, 64, 64, 64),
        cond_dim: int = 256,
        use_band_emb: bool = False,
        use_ctx_noise_emb: bool = False,
    ):
        super().__init__()
        self.n_hist = n_hist
        self.action_type = action_type
        self.action_dim = action_dim
        self.cond_dim = cond_dim
        self.use_band_emb = use_band_emb
        self.use_ctx_noise_emb = use_ctx_noise_emb

        in_ch = 3 + n_hist * 3
        self.in_conv = nn.Conv2d(in_ch, channels[0], 3, padding=1)

        self.sigma_mlp = nn.Sequential(
            SinusoidalEmb(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        if action_type == "discrete":
            self.act_emb = nn.Embedding(action_dim, cond_dim // 4)
            self.act_mlp = nn.Sequential(
                nn.Linear(n_hist * (cond_dim // 4), cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
        else:
            self.act_emb = None
            self.act_mlp = nn.Sequential(
                nn.Linear(n_hist * action_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )

        self.band_emb = nn.Embedding(2, cond_dim) if use_band_emb else None
        if use_ctx_noise_emb:
            self.ctx_noise_mlp = nn.Sequential(
                SinusoidalEmb(cond_dim),
                nn.Linear(cond_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
        else:
            self.ctx_noise_mlp = None

        c0, c1, c2, c3 = channels
        self.d0a = ResBlockAdaGN(c0, c0, cond_dim)
        self.d0b = ResBlockAdaGN(c0, c0, cond_dim)
        self.down0 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)

        self.d1a = ResBlockAdaGN(c1, c1, cond_dim)
        self.d1b = ResBlockAdaGN(c1, c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)

        self.d2a = ResBlockAdaGN(c2, c2, cond_dim)
        self.d2b = ResBlockAdaGN(c2, c2, cond_dim)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)

        self.d3a = ResBlockAdaGN(c3, c3, cond_dim)
        self.mid_attn = SelfAttention2d(c3, num_heads=4)
        self.d3b = ResBlockAdaGN(c3, c3, cond_dim)

        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.u2a = ResBlockAdaGN(c2 + c2, c2, cond_dim)
        self.u2b = ResBlockAdaGN(c2, c2, cond_dim)

        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.u1a = ResBlockAdaGN(c1 + c1, c1, cond_dim)
        self.u1b = ResBlockAdaGN(c1, c1, cond_dim)

        self.up0 = nn.Conv2d(c1, c0, 3, padding=1)
        self.u0a = ResBlockAdaGN(c0 + c0, c0, cond_dim)
        self.u0b = ResBlockAdaGN(c0, c0, cond_dim)

        self.out_norm = nn.GroupNorm(8, c0)
        self.out_conv = nn.Conv2d(c0, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _encode_cond(
        self,
        c_noise: torch.Tensor,
        actions: torch.Tensor,
        band_id: torch.Tensor | None = None,
        ctx_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.sigma_mlp(c_noise)
        if self.action_type == "discrete":
            a_e = self.act_emb(actions.long()).reshape(actions.shape[0], -1)
            cond = cond + self.act_mlp(a_e)
        else:
            cond = cond + self.act_mlp(actions.float().reshape(actions.shape[0], -1))
        if self.band_emb is not None and band_id is not None:
            cond = cond + self.band_emb(band_id.long())
        if self.ctx_noise_mlp is not None and ctx_noise is not None:
            cond = cond + self.ctx_noise_mlp(ctx_noise.float())
        return cond

    def forward_raw(
        self,
        x_in: torch.Tensor,
        c_vis: torch.Tensor,
        c_noise: torch.Tensor,
        actions: torch.Tensor,
        band_id: torch.Tensor | None = None,
        ctx_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self._encode_cond(c_noise, actions, band_id=band_id, ctx_noise=ctx_noise)
        h = self.in_conv(torch.cat([x_in, c_vis], dim=1))
        h0 = self.d0b(self.d0a(h, cond), cond)
        h1 = self.d1b(self.d1a(self.down0(h0), cond), cond)
        h2 = self.d2b(self.d2a(self.down1(h1), cond), cond)
        h3 = self.d3b(self.mid_attn(self.d3a(self.down2(h2), cond)), cond)

        u2 = self.up2(F.interpolate(h3, scale_factor=2.0, mode="nearest"))
        u2 = self.u2b(self.u2a(torch.cat([u2, h2], dim=1), cond), cond)

        u1 = self.up1(F.interpolate(u2, scale_factor=2.0, mode="nearest"))
        u1 = self.u1b(self.u1a(torch.cat([u1, h1], dim=1), cond), cond)

        u0 = self.up0(F.interpolate(u1, scale_factor=2.0, mode="nearest"))
        u0 = self.u0b(self.u0a(torch.cat([u0, h0], dim=1), cond), cond)
        return self.out_conv(F.silu(self.out_norm(u0)))

    def denoise(
        self,
        y_noisy: torch.Tensor,
        sigma: torch.Tensor,
        c_vis: torch.Tensor,
        actions: torch.Tensor,
        band_id: torch.Tensor | None = None,
        ctx_noise: torch.Tensor | None = None,
        sigma_offset_noise: float = 0.0,
    ) -> torch.Tensor:
        c_skip, c_out, c_in, c_noise = edm_coeffs(sigma, sigma_offset_noise=sigma_offset_noise)
        c_skip_4 = c_skip[:, None, None, None]
        c_out_4 = c_out[:, None, None, None]
        c_in_4 = c_in[:, None, None, None]
        f_out = self.forward_raw(c_in_4 * y_noisy, c_vis, c_noise, actions, band_id=band_id, ctx_noise=ctx_noise)
        return c_skip_4 * y_noisy + c_out_4 * f_out


# ---------------------------------------------------------------------------
# 4. P0-Patched Arm Specifications & Conditioning Dispatcher
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    name: str
    mode: str
    # Modes:
    #   cond_edm | noise_aug | pure_uncond_fine | fine_noise_aug | fine_lowpass
    #   | fine_stoch_drop | raw_diff_fine | splitband | hybrid_lp_diff
    sigma_cut: float = 0.18
    tau: float = 0.06
    p_fine_train: float = 0.25
    noise_aug_min: float = 0.0
    noise_aug_max: float = 0.30
    noise_aug_eval: float = 0.0
    drop_prob_fine: float = 0.75
    sigma_offset_noise: float = 0.0
    use_band_emb: bool = False
    use_ctx_noise_emb: bool = False
    default_grid_kind: str = "splitband"


PHASE0_ARMS: list[ArmSpec] = [
    ArmSpec(
        name="B0_CondEDM",
        mode="cond_edm",
        use_band_emb=False,
        default_grid_kind="karras",
    ),
    ArmSpec(
        name="Veto1a_NoiseAug",
        mode="noise_aug",
        noise_aug_min=0.0,
        noise_aug_max=0.30,
        noise_aug_eval=0.0,
        use_band_emb=False,
        use_ctx_noise_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Veto1d_PureUncond_Fine",
        mode="pure_uncond_fine",
        sigma_cut=0.18,
        p_fine_train=0.25,
        use_band_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Veto1h_FineBandNoiseAug",
        mode="fine_noise_aug",
        sigma_cut=0.18,
        p_fine_train=0.25,
        noise_aug_min=0.25,
        noise_aug_max=0.50,
        noise_aug_eval=0.35,
        use_band_emb=True,
        use_ctx_noise_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Veto1i_FineBandLowPass",
        mode="fine_lowpass",
        sigma_cut=0.18,
        p_fine_train=0.25,
        use_band_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Veto1j_FineBandStochDrop",
        mode="fine_stoch_drop",
        sigma_cut=0.18,
        p_fine_train=0.25,
        drop_prob_fine=0.75,
        use_band_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Veto1k_RawDiff_Tau0",
        mode="raw_diff_fine",
        sigma_cut=0.18,
        tau=0.0,
        p_fine_train=0.25,
        use_band_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Ours_SplitBand_WM",
        mode="splitband",
        sigma_cut=0.18,
        tau=0.06,
        p_fine_train=0.25,
        use_band_emb=True,
        default_grid_kind="splitband",
    ),
    ArmSpec(
        name="Hybrid_LP_Diff",
        mode="hybrid_lp_diff",
        sigma_cut=0.18,
        tau=0.06,
        p_fine_train=0.25,
        use_band_emb=True,
        default_grid_kind="splitband",
    ),
]


def sample_train_sigmas(bsz: int, arm: ArmSpec, device: torch.device, rng_np: np.random.Generator) -> torch.Tensor:
    """
    Pure CPU numpy/scipy sampling transferred to GPU (zero CUDA NVRTC dependency!).
    Standard log-normal N(-0.4, 1.2^2) for non-split arms;
    75%/25% stratified Coarse/Fine truncated log-normal for band-split arms.
    """
    mu, std = -0.4, 1.2
    if arm.mode in ("cond_edm", "noise_aug"):
        z = rng_np.standard_normal(bsz)
        s = np.clip(np.exp(mu + std * z), SIGMA_MIN_EDM, SIGMA_MAX_EDM).astype(np.float32)
        return torch.from_numpy(s).to(device)

    n_fine = max(1, int(round(bsz * arm.p_fine_train)))
    n_coarse = bsz - n_fine

    log_min = math.log(SIGMA_MIN_EDM)
    log_cut = math.log(arm.sigma_cut)
    log_max = math.log(SIGMA_MAX_EDM)

    def _phi(v: float) -> float:
        return 0.5 * (1.0 + math.erf((v - mu) / (std * math.sqrt(2.0))))

    p_min, p_cut, p_max = _phi(log_min), _phi(log_cut), _phi(log_max)
    u_c = p_cut + rng_np.random(n_coarse) * (p_max - p_cut)
    u_f = p_min + rng_np.random(n_fine) * (p_cut - p_min)
    s_c = np.exp(mu + std * math.sqrt(2.0) * scipy_erfinv(np.clip(2.0 * u_c - 1.0, -0.99999, 0.99999)))
    s_f = np.exp(mu + std * math.sqrt(2.0) * scipy_erfinv(np.clip(2.0 * u_f - 1.0, -0.99999, 0.99999)))
    s = np.concatenate([s_c, s_f], axis=0)
    rng_np.shuffle(s)
    s = np.clip(s, SIGMA_MIN_EDM, SIGMA_MAX_EDM).astype(np.float32)
    return torch.from_numpy(s).to(device)


def build_conditioning(
    x_hist: torch.Tensor,
    sigma_raw: torch.Tensor,
    arm: ArmSpec,
    training: bool,
    gen: torch.Generator | None = None,
    eval_param_override: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float]:
    """
    Build visual conditioning C_vis (B, L*C, H, W), optional band_id, optional ctx_noise,
    and return exact fine_activation_frac (P0-2 assertion: strictly gated on RAW sigma!).
    """
    bsz = x_hist.shape[0]
    device = x_hist.device
    raw_ctx = raw_history_context(x_hist)

    if arm.mode == "cond_edm":
        return raw_ctx, None, None, 0.0

    if arm.mode == "noise_aug":
        if training:
            c_lvl = arm.noise_aug_min + torch.rand((bsz,), device=device, generator=gen, dtype=torch.float32) * (
                arm.noise_aug_max - arm.noise_aug_min
            )
        else:
            val = arm.noise_aug_eval if eval_param_override is None else float(eval_param_override)
            c_lvl = torch.full((bsz,), val, device=device, dtype=torch.float32)
        if bool(torch.any(c_lvl > 0.0).item()):
            eps = torch.randn(raw_ctx.shape, device=device, generator=gen, dtype=torch.float32)
            noisy_ctx = raw_ctx + c_lvl[:, None, None, None] * eps
        else:
            noisy_ctx = raw_ctx
        return noisy_ctx, None, c_lvl, 0.0

    # P0-2: Strictly gate on RAW sigma <= sigma_cut (NEVER sigma_eff!)
    is_fine = sigma_raw <= (arm.sigma_cut + 1e-12)
    fine_frac = float(is_fine.float().mean().item())
    band_id = is_fine.long()
    fine_mask = is_fine[:, None, None, None]

    if arm.mode == "pure_uncond_fine":
        fine_ctx = torch.zeros_like(raw_ctx)
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, None, fine_frac

    if arm.mode == "fine_noise_aug":
        # P0-1 Veto1h: Coarse 100% clean X_t; Fine adds Gaussian noise sigma_ctx in [0.25, 0.50] to X_t
        if training:
            c_fine = arm.noise_aug_min + torch.rand((bsz,), device=device, generator=gen, dtype=torch.float32) * (
                arm.noise_aug_max - arm.noise_aug_min
            )
        else:
            val = arm.noise_aug_eval if eval_param_override is None else float(eval_param_override)
            c_fine = torch.full((bsz,), val, device=device, dtype=torch.float32)
        c_lvl = torch.where(is_fine, c_fine, torch.zeros_like(c_fine))
        eps = torch.randn(raw_ctx.shape, device=device, generator=gen, dtype=torch.float32)
        fine_ctx = raw_ctx + c_fine[:, None, None, None] * eps
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, c_lvl, fine_frac

    if arm.mode == "fine_lowpass":
        # P0-1 Veto1i: Coarse 100% clean X_t; Fine spatial low-pass filtered X_t^LP
        fine_ctx = raw_history_context(lowpass_spatial(x_hist, factor=4))
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, None, fine_frac

    if arm.mode == "fine_stoch_drop":
        # P0-1 Veto1j: Coarse 100% clean X_t; Fine high-rate stochastic per-frame dropout
        p_drop = arm.drop_prob_fine if (training or eval_param_override is None) else float(eval_param_override)
        n_hist = x_hist.shape[1]
        keep = (torch.rand((bsz, n_hist, 1, 1, 1), device=device, generator=gen, dtype=torch.float32) >= p_drop).float()
        fine_ctx = raw_history_context(x_hist * keep)
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, None, fine_frac

    if arm.mode == "raw_diff_fine":
        # P0-1 Veto1k: tau=0.0 raw temporal diff (no softshrink)
        fine_ctx = softshrink_diff_context(x_hist, tau=0.0, include_lp_last=False)
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, None, fine_frac

    if arm.mode == "splitband":
        # Ours: softshrink(tau=0.06) temporal diff
        fine_ctx = softshrink_diff_context(x_hist, tau=arm.tau, include_lp_last=False)
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, None, fine_frac

    if arm.mode == "hybrid_lp_diff":
        # P0-1 Hybrid: [phi_dyn(X_t), LP(x_t)] in exact L*C channels
        fine_ctx = softshrink_diff_context(x_hist, tau=arm.tau, include_lp_last=True)
        return torch.where(fine_mask, fine_ctx, raw_ctx), band_id, None, fine_frac

    raise ValueError(f"Unknown arm mode: {arm.mode}")


def edm_training_loss(
    model: DiamondEDMUNet,
    x_hist: torch.Tensor,
    actions: torch.Tensor,
    x_target: torch.Tensor,
    arm: ArmSpec,
    rng_np: np.random.Generator,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, float]:
    bsz = x_target.shape[0]
    device = x_target.device
    sigma_raw = sample_train_sigmas(bsz, arm, device=device, rng_np=rng_np)
    eps = torch.randn(x_target.shape, device=device, generator=gen, dtype=torch.float32)
    if arm.sigma_offset_noise > 0.0:
        off = torch.randn((bsz, 3, 1, 1), device=device, generator=gen, dtype=torch.float32) * arm.sigma_offset_noise
        y_noisy = x_target + sigma_raw[:, None, None, None] * eps + off
    else:
        y_noisy = x_target + sigma_raw[:, None, None, None] * eps

    c_vis, band_id, ctx_noise, fine_frac = build_conditioning(x_hist, sigma_raw, arm, training=True, gen=gen)
    c_skip, c_out, c_in, c_noise = edm_coeffs(sigma_raw, sigma_offset_noise=arm.sigma_offset_noise)
    f_pred = model.forward_raw(
        c_in[:, None, None, None] * y_noisy,
        c_vis,
        c_noise,
        actions,
        band_id=band_id,
        ctx_noise=ctx_noise,
    )
    f_target = (x_target - c_skip[:, None, None, None] * y_noisy) / c_out[:, None, None, None]
    return F.mse_loss(f_pred, f_target), fine_frac


@torch.no_grad()
def sample_next_frame_pf_ode(
    model: DiamondEDMUNet,
    x_hist: torch.Tensor,
    actions: torch.Tensor,
    arm: ArmSpec,
    sigmas: list[float],
    init_noise: torch.Tensor,
    gen: torch.Generator | None = None,
    eval_param_override: float | None = None,
) -> tuple[torch.Tensor, float]:
    """
    Exact deterministic 1st-order PF-ODE Euler sampler (K NFE = len(sigmas) - 1),
    zero extra SDE churn noise, P0-3 strict clamp(-1, 1) + uint8 quantization at output.
    Returns (quantized_next_frame, mean_fine_activation_frac_across_steps).
    """
    bsz = x_hist.shape[0]
    device = x_hist.device
    y = init_noise * float(sigmas[0])
    fine_hits = 0.0
    n_steps = len(sigmas) - 1
    for i in range(n_steps):
        s_cur = float(sigmas[i])
        s_nxt = float(sigmas[i + 1])
        sigma_t = torch.full((bsz,), s_cur, device=device, dtype=torch.float32)
        c_vis, band_id, ctx_noise, f_frac = build_conditioning(
            x_hist,
            sigma_t,
            arm,
            training=False,
            gen=gen,
            eval_param_override=eval_param_override,
        )
        fine_hits += f_frac
        # At inference, DIAMOND uses sigma_offset_noise=0 in Euler step
        d_pred = model.denoise(y, sigma_t, c_vis, actions, band_id=band_id, ctx_noise=ctx_noise, sigma_offset_noise=0.0)
        if s_nxt <= 0.0:
            y = d_pred
        else:
            slope = (y - d_pred) / s_cur
            y = y + (s_nxt - s_cur) * slope
    return quantize_uint8_norm(y), float(fine_hits / max(1, n_steps))


# ---------------------------------------------------------------------------
# 5. Self-Contained Perceptual, Drift, Identity & Slow-20% Metrics (FP32)
# ---------------------------------------------------------------------------
def _ssim_single_scale(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x01 = (x + 1.0) * 0.5
    y01 = (y + 1.0) * 0.5
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(x01, 5, stride=1, padding=2)
    mu_y = F.avg_pool2d(y01, 5, stride=1, padding=2)
    sig_x = F.avg_pool2d(x01 * x01, 5, stride=1, padding=2) - mu_x * mu_x
    sig_y = F.avg_pool2d(y01 * y01, 5, stride=1, padding=2) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x01 * y01, 5, stride=1, padding=2) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return (num / torch.clamp(den, min=1e-8)).mean(dim=(1, 2, 3))


@torch.no_grad()
def compute_ms_ssim_dist(pred: torch.Tensor, gt: torch.Tensor) -> float:
    weights = (0.5, 0.3, 0.2)
    xp, xg = pred, gt
    acc = torch.zeros((pred.shape[0],), device=pred.device, dtype=torch.float32)
    for w in weights:
        acc = acc + w * _ssim_single_scale(xp, xg)
        xp = F.avg_pool2d(xp, 2)
        xg = F.avg_pool2d(xg, 2)
    return float(1.0 - acc.mean().item())


@torch.no_grad()
def compute_laplacian_perceptual_l1(pred: torch.Tensor, gt: torch.Tensor) -> float:
    xp, xg = pred, gt
    total = 0.0
    for _ in range(3):
        lp_p = xp - F.interpolate(F.avg_pool2d(xp, 2), size=xp.shape[-2:], mode="bilinear", align_corners=False)
        lp_g = xg - F.interpolate(F.avg_pool2d(xg, 2), size=xg.shape[-2:], mode="bilinear", align_corners=False)
        total += float(F.l1_loss(lp_p, lp_g).item())
        xp = F.avg_pool2d(xp, 2)
        xg = F.avg_pool2d(xg, 2)
    total += float(F.l1_loss(xp, xg).item())
    return total / 4.0


def compute_psnr_db(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred, gt).item())
    return float(10.0 * math.log10(4.0 / max(mse, 1e-10)))


def compute_pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = torch.sqrt((am * am).sum() * (bm * bm).sum())
    if float(denom.item()) < 1e-10:
        return 0.0
    return float((am * bm).sum().item() / denom.item())


# ---------------------------------------------------------------------------
# 6. Frozen State Probe (DMC) & Frozen Inverse-Dynamics Model (Atari + DMC)
# ---------------------------------------------------------------------------
class FrozenStateProbe(nn.Module):
    def __init__(self, state_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, state_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrozenIDM(nn.Module):
    def __init__(self, action_type: str, action_dim: int):
        super().__init__()
        self.action_type = action_type
        self.net = nn.Sequential(
            nn.Conv2d(6, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x_t: torch.Tensor, x_tp1: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, x_tp1], dim=1))
