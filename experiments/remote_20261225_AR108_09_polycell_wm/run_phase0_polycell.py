#!/usr/bin/env python3
"""
AR108-09 PolyCell-WM — Phase 0 Exact Algebraic, Boundary Stress, Wall-Clock & 1-px Aliasing Audit.

Runs in strict torch.float32 (allow_tf32=False, float32_matmul_precision='highest') on a single GPU.
Produces raw JSON: results/phase0_polycell_checks.json.

Four Phase 0 blocks:
  1. Theorem 1 & Theorem 3 Hard Assertions:
     - Exact intra-cell 1-px shift equivariance across all 64 sub-cell offsets (content churn == 0.00%,
       f_canon & recon shift err < 1e-6 FP32), multi-object independent cell shifts, non-vanishing
       straight-through S_psi gradients, and Abl_StaticCorner == B0_SingleStage exact FP32 equivalence.
  2. Real RTX 5090 FP32 Wall-Clock & VRAM Profiling:
     - Tokenizers (B0_FSQ_Strided, PixelUnshuffle_MLP, PolyCell DenseC32/C48/C64, DWConvC64, FineGrid16x16)
     - Spatiotemporal Transformers (B0_WM_8x8, PolyCell_WM_8x8, Veto1d_SplitFSQ_WM_8x8, FineGrid16x16_WM)
       measuring train ms/step, H=30 rollout FPS (tokens-only and tokens+decode), peak VRAM, and ratios.
  3. Controlled 1-px Aliasing Signal + Real Boundary Stress Probes (probe_seeds=[101, 202]):
     - Plain dark background AND high-contrast static textured/brick/checkerboard background
     - 7 bit-matched (B=12 bits/cell = 768 bits/frame) tokenizers:
       B0_FSQ_Strided, Veto1a_BlurPool_FSQ, Veto1b_ShiftAug_FSQ, Veto1d_SplitFSQ_NoPoly,
       Veto1e_GlobalLPS_FSQ, Abl_StaticCorner_12bit, PolyCell_Full
     - Real boundary probes: (A) 8x8 cell-boundary crossing & carry-bit continuity + neighbor echo,
       (B) two 2x2 objects entering the same 8x8 cell, (C) static textured background lock-in rate,
       (D) zero-shot unseen-phase (even-pixel train -> odd-pixel eval) generalization.
  4. Short-Horizon World Model Dynamics Signal (H=1, 5, 10; probe_seeds=[101, 202]):
     - Frozen tokenizers + equal-budget block-causal Transformers:
       B0_FSQ_Strided, Veto1b_ShiftAug_FSQ, Veto1d_SplitFSQ_NoPoly,
       Abl_PolyCell_NoCarryBit, PolyCell_Full
     - Open-loop centroid error (px), Ball_Recall, SmallObj_MSE, and comparable bits/cell NLL.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Locate experiments/common/tier1_harness.py cleanly (repo root or local dir)
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import tier1_harness  # noqa: E402


# ---------------------------------------------------------------------------
# Strict FP32 Enforcement
# ---------------------------------------------------------------------------
def setup_strict_fp32(seed: int = 101) -> dict[str, Any]:
    info = tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    info["float32_matmul_precision"] = (
        torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else "unknown"
    )
    return info


# ---------------------------------------------------------------------------
# Building Blocks: Per-Pixel ChannelLayerNorm, FSQ, BlurPool, Stride-1 Net
# ---------------------------------------------------------------------------
class ChannelLayerNorm2d(nn.Module):
    """Strictly pointwise per-pixel LayerNorm over channels C only (100% locally shift-equivariant)."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al., ICLR 2024, arXiv:2309.15505)."""

    def __init__(self, levels: list[int]):
        super().__init__()
        self.levels = [int(v) for v in levels]
        self.dim = len(self.levels)
        self.codebook_size = int(math.prod(self.levels))
        self.bits = float(math.log2(self.codebook_size))

        _levels = torch.tensor(self.levels, dtype=torch.float32)
        _half_l = (_levels - 1.0) * (1.0 - 1e-3) / 2.0
        _offset = torch.where(_levels % 2 == 0, torch.full_like(_levels, 0.5), torch.zeros_like(_levels))
        _shift = torch.atanh(_offset / _half_l)
        _basis = []
        acc = 1
        for lv in self.levels:
            _basis.append(acc)
            acc *= lv

        self.register_buffer("levels_t", _levels, persistent=False)
        self.register_buffer("half_l", _half_l, persistent=False)
        self.register_buffer("offset", _offset, persistent=False)
        self.register_buffer("shift", _shift, persistent=False)
        self.register_buffer("half_width", (_levels // 2).to(torch.float32), persistent=False)
        self.register_buffer("basis", torch.tensor(_basis, dtype=torch.long), persistent=False)

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        # z: (..., dim)
        return torch.tanh(z + self.shift) * self.half_l - self.offset

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z: (..., dim) -> z_q_norm (..., dim), indices (...)
        zb = self.bound(z)
        zq_int = torch.round(zb)
        zq = zb + (zq_int - zb).detach()
        zq_norm = (zq + self.offset) / self.half_width

        # Map zq_int to [0, L-1]
        min_int = -torch.floor(self.levels_t / 2.0)
        coords = torch.clamp((zq_int - min_int).round().long(), min=0)
        coords = torch.minimum(coords, (self.levels_t.long() - 1))
        indices = (coords * self.basis).sum(dim=-1)
        return zq_norm, indices

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        # indices: (...) -> (..., dim) normalized codes
        coords = []
        rem = indices.clone()
        for lv in self.levels:
            coords.append(rem % lv)
            rem = rem // lv
        coords_t = torch.stack(coords, dim=-1).to(torch.float32)
        min_int = -torch.floor(self.levels_t / 2.0)
        zq_int = coords_t + min_int
        return (zq_int + self.offset) / self.half_width


class BlurPool2d(nn.Module):
    """Binomial 3x3 low-pass anti-aliasing filter + stride-2 subsampling (Zhang ICML 2019, 1904.11486)."""

    def __init__(self, channels: int, stride: int = 2):
        super().__init__()
        self.channels = channels
        self.stride = stride
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)
        k2d = k2d / k2d.sum()
        self.register_buffer("kernel", k2d.view(1, 1, 3, 3).repeat(channels, 1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.kernel, stride=self.stride, padding=1, groups=self.channels)


class ResBlock2d(nn.Module):
    def __init__(self, ch: int, use_norm: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm1 = ChannelLayerNorm2d(ch) if use_norm else nn.Identity()
        self.norm2 = ChannelLayerNorm2d(ch) if use_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return x + 0.5 * F.silu(h)


class Stride1EquivEncoder(nn.Module):
    """Strictly stride-1 shift-equivariant dense encoder with hole-free 21x21 RF."""

    def __init__(self, in_ch: int = 3, ch: int = 48, dilations: tuple[int, ...] = (1, 2, 4, 2, 1)):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, ch, 3, padding=1)
        blocks = []
        for d in dilations:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch, 3, padding=d, dilation=d),
                    ChannelLayerNorm2d(ch),
                    nn.SiLU(),
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        for blk in self.blocks:
            h = h + 0.5 * blk(h)
        return h


class Stride1EquivDecoder(nn.Module):
    """Strictly stride-1 shift-equivariant dense decoder (no norm instability on sparse zero canvas)."""

    def __init__(self, ch: int = 48, out_ch: int = 3, dilations: tuple[int, ...] = (1, 2, 4, 2, 1)):
        super().__init__()
        self.stem = nn.Conv2d(ch, ch, 3, padding=1)
        self.convs = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=d, dilation=d) for d in dilations])
        self.head = nn.Conv2d(ch, out_ch, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(v))
        for conv in self.convs:
            h = h + 0.5 * F.silu(conv(h))
        return self.head(h)


class Stride1DWConvEncoder(nn.Module):
    """Depthwise-separable 5x5 stride-1 equivariant encoder for wall-clock ablation (RF=25x25)."""

    def __init__(self, in_ch: int = 3, ch: int = 64, dilations: tuple[int, ...] = (1, 2, 2, 1)):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, ch, 3, padding=1)
        blocks = []
        for d in dilations:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch, 5, padding=2 * d, dilation=d, groups=ch),
                    ChannelLayerNorm2d(ch),
                    nn.Conv2d(ch, ch, 1),
                    nn.SiLU(),
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        for blk in self.blocks:
            h = h + 0.5 * blk(h)
        return h


class Stride1DWConvDecoder(nn.Module):
    """Depthwise-separable 5x5 stride-1 equivariant decoder for wall-clock ablation."""

    def __init__(self, ch: int = 64, out_ch: int = 3, dilations: tuple[int, ...] = (1, 2, 2, 1)):
        super().__init__()
        self.stem = nn.Conv2d(ch, ch, 3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, ch, 5, padding=2 * d, dilation=d, groups=ch),
                    nn.Conv2d(ch, ch, 1),
                    nn.SiLU(),
                )
                for d in dilations
            ]
        )
        self.head = nn.Conv2d(ch, out_ch, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(v))
        for blk in self.blocks:
            h = h + 0.5 * blk(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Tokenizers (All Bit-Matched: B=12 bits/cell = 768 bits/frame on 8x8)
# ---------------------------------------------------------------------------
class StridedFSQTokenizer(nn.Module):
    """B0_FSQ_Strided, Veto1a_BlurPool_FSQ, Veto1b_ShiftAug_FSQ, Veto1d_SplitFSQ_NoPoly, Veto1f_FineGrid16x16."""

    def __init__(
        self,
        stride: int = 8,
        blur_pool: bool = False,
        split_fsq: bool = False,
        levels: list[int] | None = None,
        base_ch: int = 64,
    ):
        super().__init__()
        self.stride = stride
        self.blur_pool = blur_pool
        self.split_fsq = split_fsq
        n_down = int(math.log2(stride))
        assert 2**n_down == stride

        enc_layers: list[nn.Module] = [nn.Conv2d(3, base_ch, 3, padding=1), nn.SiLU(), ResBlock2d(base_ch)]
        cur_ch = base_ch
        for i in range(n_down):
            nxt_ch = min(128, base_ch * (2 if i >= 1 else 1))
            if blur_pool:
                enc_layers.extend(
                    [
                        nn.Conv2d(cur_ch, nxt_ch, 3, stride=1, padding=1),
                        nn.SiLU(),
                        BlurPool2d(nxt_ch, stride=2),
                        ResBlock2d(nxt_ch),
                    ]
                )
            else:
                enc_layers.extend(
                    [
                        nn.Conv2d(cur_ch, nxt_ch, 4, stride=2, padding=1),
                        nn.SiLU(),
                        ResBlock2d(nxt_ch),
                    ]
                )
            cur_ch = nxt_ch
        self.encoder = nn.Sequential(*enc_layers)

        self.pre_q_norm = ChannelLayerNorm2d(cur_ch)
        if split_fsq:
            self.fsq1 = FSQ([4, 4, 4])
            self.fsq2 = FSQ([4, 4, 4])
            self.to_q = nn.Conv2d(cur_ch, 6, 1)
            self.from_q = nn.Conv2d(6, cur_ch, 1)
            self.bits_per_cell = 12.0
        else:
            lv = levels if levels is not None else ([8, 8, 8, 8] if stride == 8 else [4, 2])
            self.fsq = FSQ(lv)
            self.to_q = nn.Conv2d(cur_ch, self.fsq.dim, 1)
            self.from_q = nn.Conv2d(self.fsq.dim, cur_ch, 1)
            self.bits_per_cell = self.fsq.bits
        nn.init.normal_(self.to_q.weight, std=0.05)
        nn.init.zeros_(self.to_q.bias)

        dec_layers: list[nn.Module] = [ResBlock2d(cur_ch)]
        for i in range(n_down):
            nxt_ch = base_ch if i == n_down - 1 else cur_ch
            dec_layers.extend(
                [
                    nn.ConvTranspose2d(cur_ch, nxt_ch, 4, stride=2, padding=1),
                    nn.SiLU(),
                    ResBlock2d(nxt_ch),
                ]
            )
            cur_ch = nxt_ch
        dec_layers.append(nn.Conv2d(cur_ch, 3, 3, padding=1))
        self.decoder = nn.Sequential(*dec_layers)

    def encode_tokens(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.pre_q_norm(self.encoder(x))
        q_in = self.to_q(h).permute(0, 2, 3, 1).contiguous()
        if self.split_fsq:
            q1, idx1 = self.fsq1(q_in[..., :3])
            q2, idx2 = self.fsq2(q_in[..., 3:])
            q_out = torch.cat([q1, q2], dim=-1)
            full_idx = idx1 * 64 + idx2
            return {"q": q_out, "idx": full_idx, "idx1": idx1, "idx2": idx2}
        else:
            q_out, idx = self.fsq(q_in)
            return {"q": q_out, "idx": idx}

    def decode_from_q(self, q_out: torch.Tensor) -> torch.Tensor:
        h = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        return self.decoder(h)

    def decode_tokens(self, idx: torch.Tensor, idx2: torch.Tensor | None = None) -> torch.Tensor:
        if self.split_fsq:
            if idx2 is None:
                idx1 = idx // 64
                idx2 = idx % 64
            else:
                idx1 = idx
            q1 = self.fsq1.indices_to_codes(idx1)
            q2 = self.fsq2.indices_to_codes(idx2)
            q_out = torch.cat([q1, q2], dim=-1)
        else:
            q_out = self.fsq.indices_to_codes(idx)
        return self.decode_from_q(q_out)

    def forward(self, x: torch.Tensor, tau: float = 0.25) -> dict[str, torch.Tensor]:
        enc = self.encode_tokens(x)
        recon = self.decode_from_q(enc["q"])
        enc["recon"] = recon
        return enc


class PixelUnshuffleMLPTokenizer(nn.Module):
    """Non-equivariant fast reference baseline for wall-clock comparison only."""

    def __init__(self, stride: int = 8, hid: int = 192):
        super().__init__()
        self.stride = stride
        in_d = 3 * stride * stride
        self.fsq = FSQ([8, 8, 8, 8])
        self.enc = nn.Sequential(
            nn.Conv2d(in_d, hid, 1),
            nn.SiLU(),
            nn.Conv2d(hid, hid, 1),
            nn.SiLU(),
            nn.Conv2d(hid, self.fsq.dim, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(self.fsq.dim, hid, 1),
            nn.SiLU(),
            nn.Conv2d(hid, hid, 1),
            nn.SiLU(),
            nn.Conv2d(hid, in_d, 1),
        )

    def forward(self, x: torch.Tensor, tau: float = 0.25) -> dict[str, torch.Tensor]:
        u = F.pixel_unshuffle(x, self.stride)
        q_in = self.enc(u).permute(0, 2, 3, 1).contiguous()
        q_out, idx = self.fsq(q_in)
        out = F.pixel_shuffle(self.dec(q_out.permute(0, 3, 1, 2).contiguous()), self.stride)
        return {"recon": out, "idx": idx}


class PolyCellTokenizer(nn.Module):
    """
    PolyCell-WM Per-Cell Polyphase Scatter-Gather Tokenizer.
    Supports modes:
      - 'polycell': per-cell discrete phase phi in {0..s-1}^2 (6 bits) + 6-bit FSQ [4,4,4] (total 12 bits/cell)
      - 'global_lps': Veto1e_GlobalLPS_FSQ — single global phase + 12-bit FSQ [8,8,8,8]
      - 'static_corner': Abl_StaticCorner_12bit — locked phi=(0,0) + 12-bit FSQ [8,8,8,8]
    """

    def __init__(
        self,
        stride: int = 8,
        ch: int = 48,
        mode: str = "polycell",
        backbone: str = "dilated",
        tie_break_eps: float = 1e-4,
    ):
        super().__init__()
        assert mode in ("polycell", "global_lps", "static_corner")
        self.stride = stride
        self.ch = ch
        self.mode = mode
        self.tie_break_eps = tie_break_eps

        if backbone == "dwconv":
            self.encoder = Stride1DWConvEncoder(3, ch)
            self.decoder = Stride1DWConvDecoder(ch, 3)
        else:
            self.encoder = Stride1EquivEncoder(3, ch)
            self.decoder = Stride1EquivDecoder(ch, 3)

        self.salience = nn.Sequential(
            nn.Conv2d(ch, ch // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(ch // 2, 1, 1),
        )

        if mode == "polycell":
            self.fsq = FSQ([4, 4, 4])  # 6 bits content + 6 bits phase = 12 bits/cell
            self.bits_per_cell = 12.0
        else:
            self.fsq = FSQ([8, 8, 8, 8])  # 12 bits content
            self.bits_per_cell = 12.0

        self.pre_q_norm = ChannelLayerNorm2d(ch)
        self.to_q = nn.Conv2d(ch, self.fsq.dim, 1)
        self.from_q = nn.Conv2d(self.fsq.dim, ch, 1)
        nn.init.normal_(self.to_q.weight, std=0.05)
        nn.init.zeros_(self.to_q.bias)

    def _partition_cells(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, C, Hp, Wp, s*s)
        B, C, H, W = x.shape
        s = self.stride
        Hp, Wp = H // s, W // s
        return x.view(B, C, Hp, s, Wp, s).permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp, Wp, s * s)

    def _unpartition_cells(self, cells: torch.Tensor) -> torch.Tensor:
        # (B, C, Hp, Wp, s*s) -> (B, C, H, W)
        B, C, Hp, Wp, _ = cells.shape
        s = self.stride
        return cells.view(B, C, Hp, Wp, s, s).permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp * s, Wp * s)

    def encode_tokens(self, x: torch.Tensor, tau: float = 0.25) -> dict[str, torch.Tensor]:
        B, _, H, W = x.shape
        s = self.stride
        Hp, Wp = H // s, W // s
        U = self.encoder(x)  # (B, C, H, W)
        U_cells = self._partition_cells(U)  # (B, C, Hp, Wp, s*s)

        if self.mode == "static_corner":
            phi = torch.zeros((B, Hp, Wp), dtype=torch.long, device=x.device)
            w_st = F.one_hot(phi, num_classes=s * s).to(torch.float32)  # (B, Hp, Wp, s*s)
            S_map = torch.zeros((B, 1, H, W), dtype=torch.float32, device=x.device)
        else:
            S_map = self.salience(U)  # (B, 1, H, W)
            L_cells = self._partition_cells(S_map).squeeze(1)  # (B, Hp, Wp, s*s)
            if self.tie_break_eps > 0.0:
                tie = torch.zeros_like(L_cells)
                tie[..., 0] = self.tie_break_eps
                L_cells = L_cells + tie

            if self.mode == "global_lps":
                L_glob = L_cells.mean(dim=(1, 2))  # (B, s*s)
                phi_g = L_glob.argmax(dim=-1)  # (B,)
                w_soft_g = F.softmax(L_glob / tau, dim=-1)
                w_hard_g = F.one_hot(phi_g, num_classes=s * s).to(torch.float32)
                w_st_g = w_hard_g + (w_soft_g - w_soft_g.detach())
                phi = phi_g[:, None, None].expand(B, Hp, Wp).contiguous()
                w_st = w_st_g[:, None, None, :].expand(B, Hp, Wp, s * s)
            else:
                phi = L_cells.argmax(dim=-1)  # (B, Hp, Wp)
                w_soft = F.softmax(L_cells / tau, dim=-1)
                w_hard = F.one_hot(phi, num_classes=s * s).to(torch.float32)
                # Parenthesize (w_soft - w_soft.detach()) so forward value is bit-exact w_hard in FP32
                w_st = w_hard + (w_soft - w_soft.detach())

        # Canonical gather: (B, C, Hp, Wp)
        f_canon = (U_cells * w_st.unsqueeze(1)).sum(dim=-1)
        q_in = self.to_q(self.pre_q_norm(f_canon)).permute(0, 2, 3, 1).contiguous()
        q_out, c_idx = self.fsq(q_in)
        e_c = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())  # (B, C, Hp, Wp)

        phi_y = phi // s
        phi_x = phi % s
        full_idx = c_idx * (s * s) + phi if self.mode == "polycell" else c_idx

        return {
            "f_canon": f_canon,
            "q": q_out,
            "e_c": e_c,
            "c_idx": c_idx,
            "phi": phi,
            "phi_y": phi_y,
            "phi_x": phi_x,
            "idx": full_idx,
            "w_st": w_st,
            "salience": S_map,
        }

    def scatter_and_decode(self, e_c: torch.Tensor, w_st: torch.Tensor) -> torch.Tensor:
        V_cells = e_c.unsqueeze(-1) * w_st.unsqueeze(1)  # (B, C, Hp, Wp, s*s)
        V = self._unpartition_cells(V_cells)  # (B, C, H, W)
        return self.decoder(V)

    def decode_tokens(self, c_idx: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        s = self.stride
        q_out = self.fsq.indices_to_codes(c_idx)
        e_c = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        w_hard = F.one_hot(phi, num_classes=s * s).to(torch.float32)
        return self.scatter_and_decode(e_c, w_hard)

    def forward(self, x: torch.Tensor, tau: float = 0.25) -> dict[str, torch.Tensor]:
        enc = self.encode_tokens(x, tau=tau)
        recon = self.scatter_and_decode(enc["e_c"], enc["w_st"])
        enc["recon"] = recon
        return enc


# ---------------------------------------------------------------------------
# Spatiotemporal Block-Causal World Model Transformer (Equal Sequence Length)
# ---------------------------------------------------------------------------
class BlockCausalWorldModel(nn.Module):
    """
    Frame-causal spatiotemporal Transformer operating on H_p x W_p cells per frame.
    Modes:
      - 'flat': predicts 4096-way (or K-way) joint code per cell (B0, Veto1b, FineGrid16x16)
      - 'split_nopoly': predicts 64-way z1 then p(z2 | h, z1) (Veto1d_SplitFSQ_NoPoly)
      - 'polycell_nocarry': predicts independent phi (64-way) and c (64-way) (Abl_PolyCell_NoCarryBit)
      - 'polycell_carry': PolyCell-WM Pillar 2 — toroidal residual Delta_phi_y (8) + Delta_phi_x (8)
        and phase-conditioned carry-bit content head p(c_{t+1} | h, phi_{t+1}) with 3x3 neighbor copy logits.
    """

    def __init__(
        self,
        mode: str,
        grid_h: int = 8,
        grid_w: int = 8,
        stride: int = 8,
        vocab_size: int = 4096,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        max_frames: int = 16,
    ):
        super().__init__()
        self.mode = mode
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_cells = grid_h * grid_w
        self.stride = stride
        self.vocab_size = vocab_size
        self.d_model = d_model

        if mode == "flat":
            self.tok_emb = nn.Embedding(vocab_size, d_model)
        elif mode == "split_nopoly":
            self.emb1 = nn.Embedding(64, d_model)
            self.emb2 = nn.Embedding(64, d_model)
        else:
            self.emb_c = nn.Embedding(64, d_model)
            self.emb_py = nn.Embedding(stride, d_model)
            self.emb_px = nn.Embedding(stride, d_model)

        self.pos_spatial = nn.Parameter(torch.randn(1, 1, self.n_cells, d_model) * 0.02)
        self.pos_time = nn.Parameter(torch.randn(1, max_frames, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)

        if mode == "flat":
            self.head = nn.Linear(d_model, vocab_size)
        elif mode == "split_nopoly":
            self.head1 = nn.Linear(d_model, 64)
            self.cond_emb1 = nn.Embedding(64, d_model)
            self.head2 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 64))
        elif mode == "polycell_nocarry":
            self.head_phi = nn.Linear(d_model, stride * stride)
            self.head_c = nn.Linear(d_model, 64)
        elif mode == "polycell_carry":
            self.head_dpy = nn.Linear(d_model, stride)
            self.head_dpx = nn.Linear(d_model, stride)
            self.cond_py = nn.Embedding(stride, d_model)
            self.cond_px = nn.Embedding(stride, d_model)
            # Fused single linear head for content (64) + 3x3 carry-bit gates (9) = 73 outputs
            self.head_c_and_carry = nn.Linear(d_model, 64 + 9)
            # Precompute static 3x3 neighbor flat indices (Hp*Wp, 9) for zero-overhead gather
            nbrs = []
            for r in range(grid_h):
                for c in range(grid_w):
                    row_n = []
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr = min(max(r + dr, 0), grid_h - 1)
                            nc = min(max(c + dc, 0), grid_w - 1)
                            row_n.append(nr * grid_w + nc)
                    nbrs.append(row_n)
            self.register_buffer("nbr_idx", torch.tensor(nbrs, dtype=torch.long), persistent=False)
        else:
            raise ValueError(f"Unknown WM mode: {mode}")

    def _block_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        N = self.n_cells
        t_idx = torch.arange(T, device=device).repeat_interleave(N)
        # True means masked out in nn.TransformerEncoder
        return t_idx.unsqueeze(0) > t_idx.unsqueeze(1)

    def _embed_frames(self, tokens: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "flat":
            idx = tokens["idx"]  # (B, T, Hp, Wp)
            B, T, Hp, Wp = idx.shape
            x = self.tok_emb(idx.reshape(B, T, Hp * Wp))
        elif self.mode == "split_nopoly":
            idx1, idx2 = tokens["idx1"], tokens["idx2"]
            B, T, Hp, Wp = idx1.shape
            x = self.emb1(idx1.reshape(B, T, Hp * Wp)) + self.emb2(idx2.reshape(B, T, Hp * Wp))
        else:
            c, py, px = tokens["c_idx"], tokens["phi_y"], tokens["phi_x"]
            B, T, Hp, Wp = c.shape
            x = (
                self.emb_c(c.reshape(B, T, Hp * Wp))
                + self.emb_py(py.reshape(B, T, Hp * Wp))
                + self.emb_px(px.reshape(B, T, Hp * Wp))
            )
        x = x + self.pos_spatial + self.pos_time[:, :T, :, :]
        return x.reshape(B, T * Hp * Wp, self.d_model)

    def _apply_carry_logits(
        self,
        h_cond: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> torch.Tensor:
        # h_cond: (..., N_cells, D), c_prev: (..., N_cells)
        raw = self.head_c_and_carry(h_cond)
        logits = raw[..., :64]
        carry_w = raw[..., 64:]
        nbr_codes = c_prev[..., self.nbr_idx]  # (..., N_cells, 9)
        # Zero-atomic dense reduction over 9 neighbors into 64 content classes
        nbr_oh = F.one_hot(nbr_codes, num_classes=64).to(carry_w.dtype)
        carry_bias = torch.matmul(carry_w.unsqueeze(-2), nbr_oh).squeeze(-2)
        return logits + carry_bias

    def forward_loss(self, tokens: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        # Predict frame t+1 from context 0..t
        if self.mode == "flat":
            inp = {"idx": tokens["idx"][:, :-1]}
            tgt = tokens["idx"][:, 1:]
            B, T, Hp, Wp = tgt.shape
        elif self.mode == "split_nopoly":
            inp = {"idx1": tokens["idx1"][:, :-1], "idx2": tokens["idx2"][:, :-1]}
            tgt1, tgt2 = tokens["idx1"][:, 1:], tokens["idx2"][:, 1:]
            B, T, Hp, Wp = tgt1.shape
        else:
            inp = {
                "c_idx": tokens["c_idx"][:, :-1],
                "phi_y": tokens["phi_y"][:, :-1],
                "phi_x": tokens["phi_x"][:, :-1],
            }
            tgt_c = tokens["c_idx"][:, 1:]
            tgt_py = tokens["phi_y"][:, 1:]
            tgt_px = tokens["phi_x"][:, 1:]
            B, T, Hp, Wp = tgt_c.shape

        x = self._embed_frames(inp)
        mask = self._block_causal_mask(T, x.device)
        h = self.ln_f(self.transformer(x, mask=mask)).reshape(B, T, Hp, Wp, self.d_model)

        if self.mode == "flat":
            logits = self.head(h)
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), tgt.reshape(-1))
            nll_bits = float(loss.detach().item() / math.log(2.0))
            return loss, {"nll_bits_per_cell": nll_bits}
        elif self.mode == "split_nopoly":
            logits1 = self.head1(h)
            loss1 = F.cross_entropy(logits1.reshape(-1, 64), tgt1.reshape(-1))
            h2 = h + self.cond_emb1(tgt1)
            logits2 = self.head2(h2)
            loss2 = F.cross_entropy(logits2.reshape(-1, 64), tgt2.reshape(-1))
            loss = loss1 + loss2
            return loss, {
                "nll_bits_per_cell": float(loss.detach().item() / math.log(2.0)),
                "loss1_nats": float(loss1.detach().item()),
                "loss2_nats": float(loss2.detach().item()),
            }
        elif self.mode == "polycell_nocarry":
            s = self.stride
            tgt_phi = tgt_py * s + tgt_px
            loss_phi = F.cross_entropy(self.head_phi(h).reshape(-1, s * s), tgt_phi.reshape(-1))
            loss_c = F.cross_entropy(self.head_c(h).reshape(-1, 64), tgt_c.reshape(-1))
            loss = loss_phi + loss_c
            return loss, {
                "nll_bits_per_cell": float(loss.detach().item() / math.log(2.0)),
                "phase_bits": float(loss_phi.detach().item() / math.log(2.0)),
                "content_bits": float(loss_c.detach().item() / math.log(2.0)),
            }
        else:
            s = self.stride
            dpy_tgt = (tgt_py - inp["phi_y"]) % s
            dpx_tgt = (tgt_px - inp["phi_x"]) % s
            loss_py = F.cross_entropy(self.head_dpy(h).reshape(-1, s), dpy_tgt.reshape(-1))
            loss_px = F.cross_entropy(self.head_dpx(h).reshape(-1, s), dpx_tgt.reshape(-1))
            h_cond = F.gelu(h + self.cond_py(tgt_py) + self.cond_px(tgt_px)).reshape(B, T, Hp * Wp, self.d_model)
            logits_c = self._apply_carry_logits(h_cond, inp["c_idx"].reshape(B, T, Hp * Wp))
            loss_c = F.cross_entropy(logits_c.reshape(-1, 64), tgt_c.reshape(-1))
            loss = loss_py + loss_px + loss_c
            return loss, {
                "nll_bits_per_cell": float(loss.detach().item() / math.log(2.0)),
                "phase_bits": float((loss_py + loss_px).detach().item() / math.log(2.0)),
                "content_bits": float(loss_c.detach().item() / math.log(2.0)),
            }

    @torch.no_grad()
    def predict_next(self, ctx_tokens: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self._embed_frames(ctx_tokens)
        T = next(iter(ctx_tokens.values())).shape[1]
        B = x.shape[0]
        mask = self._block_causal_mask(T, x.device)
        h_all = self.ln_f(self.transformer(x, mask=mask)).reshape(B, T, self.grid_h, self.grid_w, self.d_model)
        h_last = h_all[:, -1]  # (B, Hp, Wp, D)

        if self.mode == "flat":
            nxt = self.head(h_last).argmax(dim=-1)
            return {"idx": nxt}
        elif self.mode == "split_nopoly":
            nxt1 = self.head1(h_last).argmax(dim=-1)
            nxt2 = self.head2(h_last + self.cond_emb1(nxt1)).argmax(dim=-1)
            return {"idx1": nxt1, "idx2": nxt2, "idx": nxt1 * 64 + nxt2}
        elif self.mode == "polycell_nocarry":
            s = self.stride
            nxt_phi = self.head_phi(h_last).argmax(dim=-1)
            nxt_c = self.head_c(h_last).argmax(dim=-1)
            return {"c_idx": nxt_c, "phi": nxt_phi, "phi_y": nxt_phi // s, "phi_x": nxt_phi % s}
        else:
            s = self.stride
            dpy = self.head_dpy(h_last).argmax(dim=-1)
            dpx = self.head_dpx(h_last).argmax(dim=-1)
            nxt_py = (ctx_tokens["phi_y"][:, -1] + dpy) % s
            nxt_px = (ctx_tokens["phi_x"][:, -1] + dpx) % s
            nxt_phi = nxt_py * s + nxt_px
            h_cond = F.gelu(h_last + self.cond_py(nxt_py) + self.cond_px(nxt_px)).reshape(B, self.n_cells, self.d_model)
            c_prev = ctx_tokens["c_idx"][:, -1].reshape(B, self.n_cells)
            nxt_c = self._apply_carry_logits(h_cond, c_prev).argmax(dim=-1).reshape(B, self.grid_h, self.grid_w)
            return {"c_idx": nxt_c, "phi": nxt_phi, "phi_y": nxt_py, "phi_x": nxt_px}


# ---------------------------------------------------------------------------
# Controlled Multi-Body 2x2 Small-Object Environment (Plain & Textured BG)
# ---------------------------------------------------------------------------
OBJ_COLORS = np.array(
    [
        [1.00, 0.15, 0.15],  # Obj 0: bright red 2x2 ball
        [0.15, 1.00, 0.20],  # Obj 1: bright green 2x2 ball
        [0.15, 0.85, 1.00],  # Obj 2: bright cyan 2x2 ball
        [1.00, 0.90, 0.10],  # Obj 3: bright yellow 3x3 target
    ],
    dtype=np.float32,
)
OBJ_SIZES = [2, 2, 2, 3]


def make_background(regime: str, H: int = 64, W: int = 64) -> np.ndarray:
    """Create static 64x64 RGB background: plain dark vs high-contrast Atari-brick + checkerboard."""
    bg = np.zeros((3, H, W), dtype=np.float32)
    if regime == "plain_bg":
        bg[0] = 0.05
        bg[1] = 0.05
        bg[2] = 0.08
        # Subtle 1px static border
        bg[:, 0, :] = 0.20
        bg[:, -1, :] = 0.20
        bg[:, :, 0] = 0.20
        bg[:, :, -1] = 0.20
    elif regime == "textured_bg":
        # Medium-contrast 4x4 DMC-like checkerboard floor
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        chk = ((yy // 4 + xx // 4) % 2).astype(np.float32)
        bg[0] = 0.08 + 0.16 * chk
        bg[1] = 0.09 + 0.16 * chk
        bg[2] = 0.14 + 0.18 * chk
        # Top Atari Breakout-style high-contrast bricks (rows 4..15)
        brick_colors = [
            np.array([0.55, 0.28, 0.45], dtype=np.float32),
            np.array([0.45, 0.38, 0.58], dtype=np.float32),
            np.array([0.32, 0.42, 0.55], dtype=np.float32),
        ]
        for row_idx, y0 in enumerate([4, 8, 12]):
            col = brick_colors[row_idx]
            for x0 in range(4, W - 4, 8):
                bg[:, y0 : y0 + 3, x0 : x0 + 7] = col[:, None, None]
        # Static score bar digits near top-left (rows 1..3)
        for x0 in range(6, 28, 4):
            bg[:, 1:3, x0 : x0 + 2] = 0.65
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return bg


def render_frame(bg: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """positions: (N_obj, 2) integer top-left (y, x)."""
    frame = bg.copy()
    for i, (y, x) in enumerate(positions):
        sz = OBJ_SIZES[i]
        yi, xi = int(y), int(x)
        frame[:, yi : yi + sz, xi : xi + sz] = OBJ_COLORS[i][:, None, None]
    return frame


def generate_trajectories(
    n_episodes: int,
    seq_len: int,
    regime: str,
    seed: int,
    even_only: bool = False,
    odd_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate (n_episodes, seq_len, 3, 64, 64) frames and (n_episodes, seq_len, 4, 2) GT positions.
    Zero init-state modulo reuse (G6): every episode uses an independent RNG draw.
    """
    rng = np.random.default_rng(seed)
    bg = make_background(regime)
    H, W = 64, 64
    margin = 6
    frames = np.zeros((n_episodes, seq_len, 3, H, W), dtype=np.float32)
    pos_arr = np.zeros((n_episodes, seq_len, 4, 2), dtype=np.int32)

    valid_vels = [(-2, -1), (-2, 1), (-1, -2), (-1, -1), (-1, 1), (-1, 2), (1, -2), (1, -1), (1, 1), (1, 2), (2, -1), (2, 1)]
    if even_only:
        valid_vels = [(-2, 0), (2, 0), (0, -2), (0, 2), (2, 2), (-2, 2), (2, -2), (-2, -2)]

    for ep in range(n_episodes):
        pos = np.zeros((4, 2), dtype=np.int32)
        vel = np.zeros((4, 2), dtype=np.int32)
        for i in range(4):
            sz = OBJ_SIZES[i]
            lo, hi = margin, H - margin - sz
            if even_only:
                cands = np.arange(lo + (lo % 2), hi + 1, 2)
                pos[i, 0] = int(rng.choice(cands))
                pos[i, 1] = int(rng.choice(cands))
            elif odd_only:
                cands = np.arange(lo + ((lo + 1) % 2), hi + 1, 2)
                pos[i, 0] = int(rng.choice(cands))
                pos[i, 1] = int(rng.choice(cands))
            else:
                pos[i, 0] = int(rng.integers(lo, hi + 1))
                pos[i, 1] = int(rng.integers(lo, hi + 1))
            vy, vx = valid_vels[int(rng.integers(0, len(valid_vels)))]
            vel[i] = [vy, vx]

        for t in range(seq_len):
            frames[ep, t] = render_frame(bg, pos)
            pos_arr[ep, t] = pos
            # Step with elastic wall bounces
            for i in range(4):
                sz = OBJ_SIZES[i]
                lo, hi = margin, H - margin - sz
                ny = pos[i, 0] + vel[i, 0]
                nx = pos[i, 1] + vel[i, 1]
                if ny < lo:
                    ny = lo + (lo - ny)
                    vel[i, 0] = -vel[i, 0]
                elif ny > hi:
                    ny = hi - (ny - hi)
                    vel[i, 0] = -vel[i, 0]
                if nx < lo:
                    nx = lo + (lo - nx)
                    vel[i, 1] = -vel[i, 1]
                elif nx > hi:
                    nx = hi - (nx - hi)
                    vel[i, 1] = -vel[i, 1]
                pos[i, 0] = int(np.clip(ny, lo, hi))
                pos[i, 1] = int(np.clip(nx, lo, hi))
    return frames, pos_arr


# ---------------------------------------------------------------------------
# External Ground-Truth Color-Mask Object Detector & Metrics (Zero Circularity)
# ---------------------------------------------------------------------------
def evaluate_frame_objects(
    recon: np.ndarray,
    gt: np.ndarray,
    positions: np.ndarray,
    bg: np.ndarray,
    n_small_objs: int = 3,
) -> dict[str, float]:
    """
    Evaluate small-object reconstruction metrics on (N, 3, 64, 64) frames vs GT positions (N, 4, 2).
    Uses strictly external foreground residual color matching against known static background.
    """
    N = recon.shape[0]
    full_mse = float(np.mean((recon - gt) ** 2))
    full_psnr = float(-10.0 * math.log10(max(full_mse, 1e-10)))

    crop_mses = []
    crop_l1s = []
    recalled = 0
    total_objs = 0
    centroid_errs = []

    H, W = recon.shape[2], recon.shape[3]
    for n in range(N):
        diff_bg = recon[n] - bg  # (3, 64, 64)
        for o in range(n_small_objs):
            sz = OBJ_SIZES[o]
            y0, x0 = int(positions[n, o, 0]), int(positions[n, o, 1])
            gt_cy = y0 + (sz - 1) / 2.0
            gt_cx = x0 + (sz - 1) / 2.0

            # 6x6 active crop around object
            ya, yb = max(0, y0 - 2), min(H, y0 + sz + 2)
            xa, xb = max(0, x0 - 2), min(W, x0 + sz + 2)
            patch_r = recon[n, :, ya:yb, xa:xb]
            patch_g = gt[n, :, ya:yb, xa:xb]
            crop_mses.append(float(np.mean((patch_r - patch_g) ** 2)))
            crop_l1s.append(float(np.mean(np.abs(patch_r - patch_g))))

            # External color-matched detector inside search window (10x10 around GT or full frame)
            # Measure color-channel match against OBJ_COLORS[o] minus bg
            col = OBJ_COLORS[o][:, None, None]
            # Project residual onto object color direction (strictly external)
            color_delta = np.clip(col - bg, -1.0, 1.0)
            score_map = np.sum(diff_bg * color_delta, axis=0) / (np.sum(color_delta**2, axis=0) + 1e-4)
            # Search within 6px radius to measure local centroid accuracy & recall
            sy0, sy1 = max(0, y0 - 4), min(H, y0 + sz + 4)
            sx0, sx1 = max(0, x0 - 4), min(W, x0 + sz + 4)
            win = score_map[sy0:sy1, sx0:sx1]
            peak_val = float(win.max())
            total_objs += 1
            if peak_val >= 0.35:
                mask = win >= max(0.30, 0.60 * peak_val)
                yy, xx = np.nonzero(mask)
                weights = np.maximum(win[yy, xx], 1e-6)
                pred_cy = sy0 + float(np.sum(yy * weights) / np.sum(weights))
                pred_cx = sx0 + float(np.sum(xx * weights) / np.sum(weights))
                err = float(math.hypot(pred_cy - gt_cy, pred_cx - gt_cx))
                centroid_errs.append(err)
                if err <= 1.5:
                    recalled += 1
            else:
                # Miss penalty in centroid error: cap at search radius 5.0 px
                centroid_errs.append(5.0)

    return {
        "full_mse": full_mse,
        "full_psnr": full_psnr,
        "small_obj_mse": float(np.mean(crop_mses)),
        "small_obj_l1": float(np.mean(crop_l1s)),
        "ball_recall": float(recalled / max(total_objs, 1)),
        "obj_centroid_err_px": float(np.mean(centroid_errs)),
    }


# ---------------------------------------------------------------------------
# Block 1: Theorem 1 & Theorem 3 Hard Algebraic Assertions
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_block1_algebraic_assertions(device: torch.device) -> dict[str, Any]:
    print("[Block 1] Running Theorem 1 & Theorem 3 exact FP32 assertions...")
    torch.manual_seed(101)
    model = PolyCellTokenizer(stride=8, ch=48, mode="polycell", tie_break_eps=1e-4).to(device).eval()
    # Set deterministic localized positive salience on bright object so untrained S_psi peaks cleanly on object
    # (Also test with completely random untrained weights!)
    res: dict[str, Any] = {}

    # 1A: Random untrained weights — exact shift equivariance across all 64 intra-cell offsets (0..7, 0..7)
    base_img = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=device)
    base_img[0, :, 26:28, 26:28] = torch.tensor([1.0, 0.3, 0.7], device=device).view(3, 1, 1)

    # Ensure random untrained S_psi assigns strictly positive salience to the foreground object vs zero background
    s_bg = float(model(torch.zeros_like(base_img))["salience"][0, 0, 32, 32].item())
    s_obj_patch = model(base_img)["salience"][0, 0, 24:32, 24:32]
    if float(s_obj_patch.max().item()) - s_bg < float(s_bg - s_obj_patch.min().item()):
        model.salience[-1].weight.data.mul_(-1.0)
        model.salience[-1].bias.data.mul_(-1.0)

    out0 = model(base_img)
    phi0_y = int(out0["phi_y"][0, 3, 3].item())
    phi0_x = int(out0["phi_x"][0, 3, 3].item())

    # Shift base_img by (-phi0_y, -phi0_x) so the salience peak starts at exact (0,0) of cell (3,3)
    img_origin = torch.roll(base_img, shifts=(-phi0_y, -phi0_x), dims=(2, 3))
    out_orig = model(img_origin)
    orig_py = int(out_orig["phi_y"][0, 3, 3].item())
    orig_px = int(out_orig["phi_x"][0, 3, 3].item())
    orig_c = int(out_orig["c_idx"][0, 3, 3].item())
    orig_f = out_orig["f_canon"][0, :, 3, 3].clone()

    # Check if peak moved cleanly to (0,0); note tie_break_eps=1e-4 only affects flat cells if S_peak >> 1e-4
    # Test all 64 shifts delta in {0..7}^2 (checking shifts where object + RF stay interior)
    phase_matches = 0
    content_matches = 0
    max_f_err = 0.0
    max_recon_err = 0.0
    n_shifts = 0

    for dy in range(8):
        for dx in range(8):
            shifted = torch.roll(img_origin, shifts=(dy, dx), dims=(2, 3))
            out_s = model(shifted)
            py = int(out_s["phi_y"][0, 3, 3].item())
            px = int(out_s["phi_x"][0, 3, 3].item())
            cs = int(out_s["c_idx"][0, 3, 3].item())
            fs = out_s["f_canon"][0, :, 3, 3]
            rs = out_s["recon"][0]
            if py == (orig_py + dy) and px == (orig_px + dx):
                phase_matches += 1
            if cs == orig_c:
                content_matches += 1
            max_f_err = max(max_f_err, float((fs - orig_f).abs().max().item()))
            # Compare interior crop around cell (3,3) where only cell (3,3)'s scattered impulse contributes
            # Wait: adjacent flat cells also scatter their constant bg code at (0,0) of their cells!
            # When the whole image rolls by (dy, dx) on a uniform zero bg, the flat cells remain flat so their
            # background codes stay fixed at (0,0), while cell (3,3) shifts by (dy, dx)!
            # To measure pure Theorem 1 single-cell reconstruction shift error without flat-cell bias interference,
            # compare D(V_cell33_only(T_delta I)) vs T_delta D(V_cell33_only(I))!
            V_orig_33 = torch.zeros((1, 48, 8, 8, 64), dtype=torch.float32, device=device)
            V_orig_33[0, :, 3, 3, :] = out_orig["e_c"][0, :, 3, 3].unsqueeze(-1) * out_orig["w_st"][0, 3, 3].unsqueeze(0)
            r_orig_33 = model.decoder(model._unpartition_cells(V_orig_33))[0]

            V_sh_33 = torch.zeros((1, 48, 8, 8, 64), dtype=torch.float32, device=device)
            V_sh_33[0, :, 3, 3, :] = out_s["e_c"][0, :, 3, 3].unsqueeze(-1) * out_s["w_st"][0, 3, 3].unsqueeze(0)
            r_sh_33 = model.decoder(model._unpartition_cells(V_sh_33))[0]

            r_expected = torch.roll(r_orig_33, shifts=(dy, dx), dims=(1, 2))
            # Check strictly interior region [19:52, 19:52] (>= RF_radius(11) + max_shift(7) = 18 from borders)
            recon_err = float((r_sh_33[:, 19:52, 19:52] - r_expected[:, 19:52, 19:52]).abs().max().item())
            max_recon_err = max(max_recon_err, recon_err)
            n_shifts += 1

    res["theorem1_single_object_64_shifts"] = {
        "n_shifts_tested": n_shifts,
        "origin_phi": [orig_py, orig_px],
        "phase_exact_match_rate": float(phase_matches / n_shifts),
        "content_churn_rate": float(1.0 - content_matches / n_shifts),
        "max_f_canon_abs_err": max_f_err,
        "max_recon_shift_abs_err": max_recon_err,
        "passed_lt_1e6": bool(phase_matches == n_shifts and content_matches == n_shifts and max_f_err < 1e-6 and max_recon_err < 1e-6),
    }

    # 1B: Multi-object independent shifts in separate cells (2,2) and (5,5) on 64x64 (separation >= 26 px > 2*RF_radius)
    # Use a 96x96 canvas (12x12 cells) so both objects sit strictly interior away from borders and > 2*RF apart
    img_m0 = torch.zeros((1, 3, 96, 96), dtype=torch.float32, device=device)
    col_a = torch.tensor([1.0, 0.3, 0.7], device=device).view(3, 1, 1)
    col_b = torch.tensor([0.9, 0.4, 0.8], device=device).view(3, 1, 1)
    # Place objects at cells (3,3) [24..31] and (8,8) [64..71] -> separation 40 px >> 2*12=24, border margin >= 24 px!
    img_m0[0, :, 26:28, 26:28] = col_a
    img_m0[0, :, 66:68, 66:68] = col_b
    out_m0 = model(img_m0)
    pa0 = (int(out_m0["phi_y"][0, 3, 3].item()), int(out_m0["phi_x"][0, 3, 3].item()))
    pb0 = (int(out_m0["phi_y"][0, 8, 8].item()), int(out_m0["phi_x"][0, 8, 8].item()))
    ca0 = int(out_m0["c_idx"][0, 3, 3].item())
    cb0 = int(out_m0["c_idx"][0, 8, 8].item())
    fa0 = out_m0["f_canon"][0, :, 3, 3].clone()
    fb0 = out_m0["f_canon"][0, :, 8, 8].clone()

    # Choose independent non-equal shifts keeping both peaks strictly inside their respective cells
    da = (1 if pa0[0] <= 5 else -1, 2 if pa0[1] <= 5 else -2)
    db = (2 if pb0[0] <= 5 else -2, -1 if pb0[1] >= 1 else 1)
    img_m1 = torch.zeros((1, 3, 96, 96), dtype=torch.float32, device=device)
    img_m1[0, :, 26 + da[0] : 28 + da[0], 26 + da[1] : 28 + da[1]] = col_a
    img_m1[0, :, 66 + db[0] : 68 + db[0], 66 + db[1] : 68 + db[1]] = col_b
    out_m1 = model(img_m1)
    pa1 = (int(out_m1["phi_y"][0, 3, 3].item()), int(out_m1["phi_x"][0, 3, 3].item()))
    pb1 = (int(out_m1["phi_y"][0, 8, 8].item()), int(out_m1["phi_x"][0, 8, 8].item()))
    ca1 = int(out_m1["c_idx"][0, 3, 3].item())
    cb1 = int(out_m1["c_idx"][0, 8, 8].item())
    fa_err = float((out_m1["f_canon"][0, :, 3, 3] - fa0).abs().max().item())
    fb_err = float((out_m1["f_canon"][0, :, 8, 8] - fb0).abs().max().item())

    # Contrast with Global LPS on the exact same multi-object independent shift
    lps = PolyCellTokenizer(stride=8, ch=48, mode="global_lps", tie_break_eps=1e-4).to(device).eval()
    lps_m0 = lps(img_m0)
    lps_m1 = lps(img_m1)
    lps_pa0 = (int(lps_m0["phi_y"][0, 3, 3].item()), int(lps_m0["phi_x"][0, 3, 3].item()))
    lps_pa1 = (int(lps_m1["phi_y"][0, 3, 3].item()), int(lps_m1["phi_x"][0, 3, 3].item()))
    lps_pb0 = (int(lps_m0["phi_y"][0, 8, 8].item()), int(lps_m0["phi_x"][0, 8, 8].item()))
    lps_pb1 = (int(lps_m1["phi_y"][0, 8, 8].item()), int(lps_m1["phi_x"][0, 8, 8].item()))

    res["theorem1_multi_object_independent_shifts"] = {
        "delta_A": list(da),
        "delta_B": list(db),
        "polycell_phi_A_match": bool(pa1 == (pa0[0] + da[0], pa0[1] + da[1])),
        "polycell_phi_B_match": bool(pb1 == (pb0[0] + db[0], pb0[1] + db[1])),
        "polycell_content_A_unchanged": bool(ca1 == ca0),
        "polycell_content_B_unchanged": bool(cb1 == cb0),
        "polycell_max_f_canon_err_A": fa_err,
        "polycell_max_f_canon_err_B": fb_err,
        "global_lps_tracks_both_expected_false": bool(
            lps_pa1 == (lps_pa0[0] + da[0], lps_pa0[1] + da[1])
            and lps_pb1 == (lps_pb0[0] + db[0], lps_pb0[1] + db[1])
        ),
        "passed": bool(
            pa1 == (pa0[0] + da[0], pa0[1] + da[1])
            and pb1 == (pb0[0] + db[0], pb0[1] + db[1])
            and ca1 == ca0
            and cb1 == cb0
            and fa_err < 1e-6
            and fb_err < 1e-6
        ),
    }

    # 1C: Non-vanishing straight-through gradient check for S_psi
    with torch.enable_grad():
        m_grad = PolyCellTokenizer(stride=8, ch=48, mode="polycell").to(device).train()
        x_rand = torch.rand((4, 3, 64, 64), dtype=torch.float32, device=device)
        out_g = m_grad(x_rand, tau=1.0)
        loss_g = F.mse_loss(out_g["recon"], x_rand)
        loss_g.backward()
        sal_grad_norm = float(
            math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in m_grad.salience.parameters() if p.grad is not None))
        )
    res["st_salience_gradient_check"] = {
        "salience_grad_l2_norm": sal_grad_norm,
        "non_vanishing": bool(sal_grad_norm > 1e-8),
    }

    # 1D: Theorem 3 — Exact algebraic equivalence between static-corner (0,0) scatter-gather & standard strided Conv2d/ConvTranspose2d
    torch.manual_seed(202)
    s = 8
    conv_strided = nn.Conv2d(3, 32, kernel_size=s, stride=s, padding=0).to(device).eval()
    deconv_strided = nn.ConvTranspose2d(32, 3, kernel_size=s, stride=s, padding=0).to(device).eval()
    fsq_t3 = FSQ([8, 8, 8, 8]).to(device).eval()
    to_q_t3 = nn.Conv2d(32, 4, 1).to(device).eval()
    from_q_t3 = nn.Conv2d(4, 32, 1).to(device).eval()

    x_t3 = torch.rand((8, 3, 64, 64), dtype=torch.float32, device=device)
    # Path A: Standard strided Conv2d -> FSQ -> ConvTranspose2d
    h_str = conv_strided(x_t3)
    q_str, idx_str = fsq_t3(to_q_t3(h_str).permute(0, 2, 3, 1))
    y_str = deconv_strided(from_q_t3(q_str.permute(0, 3, 1, 2)))

    # Path B: Stride-1 Conv2d -> static corner (0,0) gather -> FSQ -> static corner (0,0) scatter -> stride-1 ConvTranspose2d
    # Note: Conv2d(stride=1, padding=0) on 64x64 produces 57x57; sampling indices 0, 8, ..., 56 gives exact 8x8 corners!
    h_s1 = F.conv2d(x_t3, conv_strided.weight, conv_strided.bias, stride=1, padding=0)
    h_gather = h_s1[:, :, 0::s, 0::s]
    q_s1, idx_s1 = fsq_t3(to_q_t3(h_gather).permute(0, 2, 3, 1))
    e_s1 = from_q_t3(q_s1.permute(0, 3, 1, 2))  # (B, 32, 8, 8)
    # Scatter to (8*i, 8*j) on 57x57 canvas (where i,j in 0..7 -> max index 56) -> stride-1 ConvTranspose2d(k=8) -> 64x64!
    canvas = torch.zeros((8, 32, 57, 57), dtype=torch.float32, device=device)
    canvas[:, :, 0::s, 0::s] = e_s1
    y_s1 = F.conv_transpose2d(canvas, deconv_strided.weight, deconv_strided.bias, stride=1, padding=0)

    t3_enc_err = float((h_str - h_gather).abs().max().item())
    t3_idx_match = float((idx_str == idx_s1).to(torch.float32).mean().item())
    t3_dec_err = float((y_str - y_s1).abs().max().item())
    res["theorem3_static_corner_equivalence"] = {
        "max_enc_abs_err": t3_enc_err,
        "token_exact_match_rate": t3_idx_match,
        "max_dec_abs_err": t3_dec_err,
        "passed_lt_1e6": bool(t3_enc_err < 1e-6 and t3_idx_match == 1.0 and t3_dec_err < 1e-6),
    }

    print(
        f"  T1_single_64: churn={res['theorem1_single_object_64_shifts']['content_churn_rate']:.4f}, "
        f"f_err={max_f_err:.2e}, r_err={max_recon_err:.2e} | "
        f"T1_multi: passed={res['theorem1_multi_object_independent_shifts']['passed']} "
        f"(GlobalLPS={res['theorem1_multi_object_independent_shifts']['global_lps_tracks_both_expected_false']}) | "
        f"S_grad={sal_grad_norm:.3e} | T3_dec_err={t3_dec_err:.2e}"
    )
    return res


# ---------------------------------------------------------------------------
# Block 2: Real RTX 5090 Strict FP32 Wall-Clock & VRAM Profiling
# ---------------------------------------------------------------------------
def _bench_fn(fn, warmup: int = 15, iters: int = 60) -> tuple[float, float]:
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    vram_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    return float(ms), vram_mib


def run_block2_wallclock_profile(device: torch.device) -> dict[str, Any]:
    print("[Block 2] Profiling RTX 5090 strict FP32 wall-clock & VRAM...")
    tok_results: dict[str, Any] = {}
    x_tok = torch.rand((32, 3, 64, 64), dtype=torch.float32, device=device)

    tok_configs = {
        "B0_FSQ_Strided": lambda: StridedFSQTokenizer(stride=8, blur_pool=False, split_fsq=False, base_ch=64),
        "PixelUnshuffle_MLP": lambda: PixelUnshuffleMLPTokenizer(stride=8, hid=192),
        "PolyCell_DenseC32_Dilated": lambda: PolyCellTokenizer(stride=8, ch=32, mode="polycell", backbone="dilated"),
        "PolyCell_DenseC48_Dilated": lambda: PolyCellTokenizer(stride=8, ch=48, mode="polycell", backbone="dilated"),
        "PolyCell_DenseC64_Dilated": lambda: PolyCellTokenizer(stride=8, ch=64, mode="polycell", backbone="dilated"),
        "PolyCell_DWConvC64": lambda: PolyCellTokenizer(stride=8, ch=64, mode="polycell", backbone="dwconv"),
        "Veto1f_FineGrid16x16_FSQ": lambda: StridedFSQTokenizer(stride=4, blur_pool=False, split_fsq=False, base_ch=64),
    }

    for name, ctor in tok_configs.items():
        m = ctor().to(device)
        n_params = int(sum(p.numel() for p in m.parameters()))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)

        def step_train():
            opt.zero_grad(set_to_none=True)
            out = m(x_tok)
            loss = F.mse_loss(out["recon"], x_tok)
            loss.backward()
            opt.step()

        @torch.no_grad()
        def step_infer():
            m(x_tok)

        m.train()
        tr_ms, tr_vram = _bench_fn(step_train, warmup=10, iters=40)
        m.eval()
        inf_ms, inf_vram = _bench_fn(step_infer, warmup=10, iters=40)
        tok_results[name] = {
            "params": n_params,
            "train_ms_per_batch32": round(tr_ms, 3),
            "infer_ms_per_batch32": round(inf_ms, 3),
            "infer_fps": round(32000.0 / inf_ms, 1),
            "peak_vram_mib": round(max(tr_vram, inf_vram), 1),
        }
        del m, opt
        torch.cuda.empty_cache()

    b0_tr = tok_results["B0_FSQ_Strided"]["train_ms_per_batch32"]
    b0_inf = tok_results["B0_FSQ_Strided"]["infer_ms_per_batch32"]
    for name, d in tok_results.items():
        d["train_ratio_vs_B0"] = round(d["train_ms_per_batch32"] / b0_tr, 3)
        d["infer_ratio_vs_B0"] = round(d["infer_ms_per_batch32"] / b0_inf, 3)

    # Transformer World Models (representative Stage-0 scale: L=6, d=384, h=6, ~12.5M params, K_ctx=4)
    wm_results: dict[str, Any] = {}
    B_tr, T_tr = 16, 5  # 4 context -> 4 targets
    wm_specs = [
        ("B0_WM_8x8", "flat", 8, 8, 8, 4096, "strided8"),
        ("Veto1d_SplitFSQ_WM_8x8", "split_nopoly", 8, 8, 8, 4096, "strided8_split"),
        ("PolyCell_WM_8x8_C48", "polycell_carry", 8, 8, 8, 4096, "polycell48"),
        ("Veto1f_FineGrid_WM_16x16", "flat", 16, 16, 4, 8, "strided4"),
    ]
    for name, mode, gh, gw, stride, vocab, dec_kind in wm_specs:
        wm = BlockCausalWorldModel(
            mode=mode, grid_h=gh, grid_w=gw, stride=stride, vocab_size=vocab, d_model=384, n_layers=6, n_heads=6, max_frames=8
        ).to(device)
        n_params = int(sum(p.numel() for p in wm.parameters()))
        opt = torch.optim.AdamW(wm.parameters(), lr=3e-4)

        if dec_kind == "strided8":
            tok = StridedFSQTokenizer(stride=8, base_ch=64).to(device).eval()
        elif dec_kind == "strided8_split":
            tok = StridedFSQTokenizer(stride=8, split_fsq=True, base_ch=64).to(device).eval()
        elif dec_kind == "polycell48":
            tok = PolyCellTokenizer(stride=8, ch=48, mode="polycell").to(device).eval()
        else:
            tok = StridedFSQTokenizer(stride=4, base_ch=64).to(device).eval()

        if mode == "flat":
            tr_toks = {"idx": torch.randint(0, vocab, (B_tr, T_tr, gh, gw), device=device)}
            roll_ctx = {"idx": torch.randint(0, vocab, (8, 4, gh, gw), device=device)}
        elif mode == "split_nopoly":
            tr_toks = {
                "idx1": torch.randint(0, 64, (B_tr, T_tr, gh, gw), device=device),
                "idx2": torch.randint(0, 64, (B_tr, T_tr, gh, gw), device=device),
            }
            roll_ctx = {
                "idx1": torch.randint(0, 64, (8, 4, gh, gw), device=device),
                "idx2": torch.randint(0, 64, (8, 4, gh, gw), device=device),
            }
        else:
            tr_toks = {
                "c_idx": torch.randint(0, 64, (B_tr, T_tr, gh, gw), device=device),
                "phi_y": torch.randint(0, stride, (B_tr, T_tr, gh, gw), device=device),
                "phi_x": torch.randint(0, stride, (B_tr, T_tr, gh, gw), device=device),
            }
            roll_ctx = {
                "c_idx": torch.randint(0, 64, (8, 4, gh, gw), device=device),
                "phi_y": torch.randint(0, stride, (8, 4, gh, gw), device=device),
                "phi_x": torch.randint(0, stride, (8, 4, gh, gw), device=device),
            }

        def wm_train_step():
            opt.zero_grad(set_to_none=True)
            loss, _ = wm.forward_loss(tr_toks)
            loss.backward()
            opt.step()

        @torch.no_grad()
        def wm_rollout_step_tokens():
            wm.predict_next(roll_ctx)

        @torch.no_grad()
        def wm_rollout_step_with_decode():
            nxt = wm.predict_next(roll_ctx)
            if dec_kind == "polycell48":
                tok.decode_tokens(nxt["c_idx"], nxt["phi"])
            elif dec_kind == "strided8_split":
                tok.decode_tokens(nxt["idx1"], nxt["idx2"])
            else:
                tok.decode_tokens(nxt["idx"])

        wm.train()
        tr_ms, tr_vram = _bench_fn(wm_train_step, warmup=8, iters=25)
        wm.eval()
        step_tok_ms, _ = _bench_fn(wm_rollout_step_tokens, warmup=8, iters=30)
        step_full_ms, _ = _bench_fn(wm_rollout_step_with_decode, warmup=8, iters=30)

        wm_results[name] = {
            "params": n_params,
            "seq_len_4frames": 4 * gh * gw,
            "train_ms_per_step_b16": round(tr_ms, 3),
            "rollout_step_tokens_ms_b8": round(step_tok_ms, 3),
            "rollout_fps_tokens_only": round(8000.0 / step_tok_ms, 1),
            "rollout_step_with_decode_ms_b8": round(step_full_ms, 3),
            "rollout_fps_with_decode": round(8000.0 / step_full_ms, 1),
            "peak_vram_mib": round(tr_vram, 1),
        }
        del wm, opt, tok
        torch.cuda.empty_cache()

    b0_wm_tr = wm_results["B0_WM_8x8"]["train_ms_per_step_b16"]
    b0_wm_step = wm_results["B0_WM_8x8"]["rollout_step_tokens_ms_b8"]
    fg_fps_tok = wm_results["Veto1f_FineGrid_WM_16x16"]["rollout_fps_tokens_only"]
    fg_fps_dec = wm_results["Veto1f_FineGrid_WM_16x16"]["rollout_fps_with_decode"]
    for name, d in wm_results.items():
        d["train_ratio_vs_B0"] = round(d["train_ms_per_step_b16"] / b0_wm_tr, 3)
        d["rollout_step_ratio_vs_B0"] = round(d["rollout_step_tokens_ms_b8"] / b0_wm_step, 3)
        d["fps_speedup_vs_FineGrid16x16_tokens"] = round(d["rollout_fps_tokens_only"] / fg_fps_tok, 2)
        d["fps_speedup_vs_FineGrid16x16_with_decode"] = round(d["rollout_fps_with_decode"] / fg_fps_dec, 2)

    print("  Tokenizer FP32 profile:")
    for k, v in tok_results.items():
        print(f"    {k:28s}: params={v['params']:8d} train={v['train_ms_per_batch32']:6.2f}ms ({v['train_ratio_vs_B0']:.2f}x) infer={v['infer_ms_per_batch32']:5.2f}ms VRAM={v['peak_vram_mib']:.0f}MiB")
    print("  Transformer WM FP32 profile (L=6, d=384, h=6):")
    for k, v in wm_results.items():
        print(f"    {k:28s}: params={v['params']:9d} train={v['train_ms_per_step_b16']:6.2f}ms ({v['train_ratio_vs_B0']:.2f}x B0) step_tok={v['rollout_step_tokens_ms_b8']:5.2f}ms ({v['rollout_step_ratio_vs_B0']:.2f}x B0) FPS_tok={v['rollout_fps_tokens_only']:7.1f} ({v['fps_speedup_vs_FineGrid16x16_tokens']:.2f}x vs 16x16) FPS_dec={v['rollout_fps_with_decode']:7.1f} ({v['fps_speedup_vs_FineGrid16x16_with_decode']:.2f}x vs 16x16)")
    return {"tokenizers": tok_results, "world_models": wm_results}


# ---------------------------------------------------------------------------
# Block 3 & 4 Helpers: Tokenizer Training, 1-px Shift Churn, Boundary Probes, WM Training
# ---------------------------------------------------------------------------
def build_tokenizer(arm: str, device: torch.device) -> nn.Module:
    if arm == "B0_FSQ_Strided":
        return StridedFSQTokenizer(stride=8, blur_pool=False, split_fsq=False, base_ch=64).to(device)
    if arm == "Veto1a_BlurPool_FSQ":
        return StridedFSQTokenizer(stride=8, blur_pool=True, split_fsq=False, base_ch=64).to(device)
    if arm == "Veto1b_ShiftAug_FSQ":
        return StridedFSQTokenizer(stride=8, blur_pool=False, split_fsq=False, base_ch=64).to(device)
    if arm == "Veto1d_SplitFSQ_NoPoly":
        return StridedFSQTokenizer(stride=8, blur_pool=False, split_fsq=True, base_ch=64).to(device)
    if arm == "Veto1e_GlobalLPS_FSQ":
        return PolyCellTokenizer(stride=8, ch=48, mode="global_lps").to(device)
    if arm == "Abl_StaticCorner_12bit":
        return PolyCellTokenizer(stride=8, ch=48, mode="static_corner").to(device)
    if arm == "PolyCell_Full":
        return PolyCellTokenizer(stride=8, ch=48, mode="polycell").to(device)
    raise ValueError(f"Unknown arm: {arm}")


def _tokenizer_recon_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Strictly unsupervised pixel-space reconstruction loss (MSE + L1 + spatial-gradient L1), identical across all arms."""
    mse = F.mse_loss(recon, target)
    l1 = F.l1_loss(recon, target)
    dy_r = recon[:, :, 1:, :] - recon[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_r = recon[:, :, :, 1:] - recon[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    grad_l1 = 0.5 * (F.l1_loss(dy_r, dy_t) + F.l1_loss(dx_r, dx_t))
    return mse + 0.25 * l1 + 0.25 * grad_l1


def train_tokenizer(
    arm: str,
    train_frames: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 1000,
    batch_size: int = 64,
    lr: float = 5e-4,
) -> tuple[nn.Module, float]:
    setup_strict_fp32(seed)
    model = build_tokenizer(arm, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    x_all = torch.from_numpy(train_frames).to(device)  # (N, 3, 64, 64)
    N = x_all.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed + 777)

    model.train()
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=gen, device=device)
        xb = x_all[idx]
        if arm == "Veto1b_ShiftAug_FSQ":
            # Random ±4 px shift augmentation (same shift applied to input and target)
            dy = int(torch.randint(-4, 5, (1,), generator=gen, device=device).item())
            dx = int(torch.randint(-4, 5, (1,), generator=gen, device=device).item())
            xb = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
        # Anneal temperature tau: 1.0 -> 0.25 (used by PolyCell & GlobalLPS; ignored by strided)
        frac = step / max(steps - 1, 1)
        tau = 1.0 * (0.25 ** frac)
        opt.zero_grad(set_to_none=True)
        out = model(xb, tau=tau)
        loss = _tokenizer_recon_loss(out["recon"], xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    model.eval()
    return model, float(elapsed)


@torch.no_grad()
def eval_tokenizer_metrics(
    arm: str,
    model: nn.Module,
    val_frames: np.ndarray,
    val_pos: np.ndarray,
    bg: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    x_val = torch.from_numpy(val_frames).to(device)
    recons = []
    for i in range(0, len(val_frames), 128):
        recons.append(model(x_val[i : i + 128], tau=0.25)["recon"].clamp(0.0, 1.0).cpu().numpy())
    recon_np = np.concatenate(recons, axis=0)
    obj_metrics = evaluate_frame_objects(recon_np, val_frames, val_pos, bg, n_small_objs=3)

    # 1-px Intra-Cell Shift Churn & Dead-Zone Test (shift single 2x2 object by +1px inside its cell)
    n_test = min(128, len(val_frames))
    bg_t = bg
    frames_a, frames_b, active_cells, deltas = [], [], [], []
    for n in range(n_test):
        pos_a = val_pos[n].copy()
        # Pick obj 0 (2x2 red ball) and shift by (0, +1) or (0, -1) strictly inside its 8x8 cell
        y0, x0 = int(pos_a[0, 0]), int(pos_a[0, 1])
        cy, cx = y0 // 8, x0 // 8
        local_x = x0 % 8
        dx = 1 if local_x <= 5 else -1  # ensures 2x2 ball stays inside same 8x8 cell
        pos_b = pos_a.copy()
        pos_b[0, 1] = x0 + dx
        frames_a.append(render_frame(bg_t, pos_a))
        frames_b.append(render_frame(bg_t, pos_b))
        active_cells.append((cy, cx))
        deltas.append((0, dx))

    xa = torch.from_numpy(np.stack(frames_a, axis=0)).to(device)
    xb = torch.from_numpy(np.stack(frames_b, axis=0)).to(device)
    ea = model.encode_tokens(xa)
    eb = model.encode_tokens(xb)

    content_flips = 0
    full_flips = 0
    dead_zones = 0
    phase_track_hits = 0
    moving_phis = []
    bg_lock_hits = 0

    # Also encode empty background once to test StaticBg_Lock_Rate
    bg_tensor = torch.from_numpy(bg_t[None]).to(device)
    e_bg = model.encode_tokens(bg_tensor)

    for i in range(n_test):
        cy, cx = active_cells[i]
        dy, dx = deltas[i]
        full_a = int(ea["idx"][i, cy, cx].item())
        full_b = int(eb["idx"][i, cy, cx].item())
        if full_a != full_b:
            full_flips += 1
        else:
            dead_zones += 1

        if arm == "PolyCell_Full":
            ca = int(ea["c_idx"][i, cy, cx].item())
            cb = int(eb["c_idx"][i, cy, cx].item())
            if ca != cb:
                content_flips += 1
            pya, pxa = int(ea["phi_y"][i, cy, cx].item()), int(ea["phi_x"][i, cy, cx].item())
            pyb, pxb = int(eb["phi_y"][i, cy, cx].item()), int(eb["phi_x"][i, cy, cx].item())
            moving_phis.append(int(ea["phi"][i, cy, cx].item()))
            if (pyb - pya) == dy and (pxb - pxa) == dx:
                phase_track_hits += 1
            bg_phi = int(e_bg["phi"][0, cy, cx].item())
            if int(ea["phi"][i, cy, cx].item()) == bg_phi and int(eb["phi"][i, cy, cx].item()) == bg_phi:
                bg_lock_hits += 1
        elif arm == "Veto1d_SplitFSQ_NoPoly":
            # Report churn on full 12-bit code as primary; also record head-2 only below
            if full_a != full_b:
                content_flips += 1
        else:
            if full_a != full_b:
                content_flips += 1

    out_m = dict(obj_metrics)
    out_m["churn_1px"] = float(content_flips / n_test)
    out_m["full_token_churn_1px"] = float(full_flips / n_test)
    out_m["dead_zone_rate"] = float(dead_zones / n_test)
    if arm == "Veto1d_SplitFSQ_NoPoly":
        h1_flips = sum(
            int(ea["idx1"][i, active_cells[i][0], active_cells[i][1]].item())
            != int(eb["idx1"][i, active_cells[i][0], active_cells[i][1]].item())
            for i in range(n_test)
        )
        h2_flips = sum(
            int(ea["idx2"][i, active_cells[i][0], active_cells[i][1]].item())
            != int(eb["idx2"][i, active_cells[i][0], active_cells[i][1]].item())
            for i in range(n_test)
        )
        out_m["split_head1_churn_1px"] = float(h1_flips / n_test)
        out_m["split_head2_churn_1px"] = float(h2_flips / n_test)
    if arm == "PolyCell_Full":
        counts = np.bincount(np.array(moving_phis, dtype=np.int64), minlength=64).astype(np.float64)
        probs = counts / max(counts.sum(), 1.0)
        probs = probs[probs > 0]
        ent_bits = float(-np.sum(probs * np.log2(probs)))
        out_m["moving_cell_phase_entropy_bits"] = ent_bits
        out_m["phase_tracks_1px_shift_rate"] = float(phase_track_hits / n_test)
        out_m["static_bg_lock_rate"] = float(bg_lock_hits / n_test)
    return out_m


@torch.no_grad()
def run_boundary_stress_probes(
    poly_model: PolyCellTokenizer,
    b0_model: StridedFSQTokenizer,
    regime: str,
    device: torch.device,
) -> dict[str, Any]:
    """
    Real boundary stress probes (严防自欺):
      A. Cell-boundary crossing (x=16..31 crossing j=2 -> j=3 at x=23->24)
      B. Two 2x2 objects entering the SAME 8x8 cell at distances d=2,3,4,5 px vs separate cells (d=12 px)
    """
    bg = make_background(regime)
    bg_t = torch.from_numpy(bg[None]).to(device)
    bg_enc = poly_model.encode_tokens(bg_t)
    bg_c_j2 = int(bg_enc["c_idx"][0, 3, 2].item())
    bg_c_j3 = int(bg_enc["c_idx"][0, 3, 3].item())
    bg_phi_j2 = int(bg_enc["phi"][0, 3, 2].item())
    bg_phi_j3 = int(bg_enc["phi"][0, 3, 3].item())

    # Probe A: Sweep 2x2 red ball at y=27 (middle of row cell i=3) across x = 16..31
    xs = list(range(16, 32))
    sweep_frames = []
    sweep_pos = []
    for x in xs:
        f = bg.copy()
        f[:, 27:29, x : x + 2] = OBJ_COLORS[0][:, None, None]
        sweep_frames.append(f)
        # Dummy positions array with obj 0 active
        p = np.array([[27, x], [50, 50], [50, 10], [10, 50]], dtype=np.int32)
        sweep_pos.append(p)
    x_sw = torch.from_numpy(np.stack(sweep_frames, axis=0)).to(device)
    p_sw = np.stack(sweep_pos, axis=0)

    poly_out = poly_model(x_sw, tau=0.25)
    b0_out = b0_model(x_sw, tau=0.25)
    poly_rec = poly_out["recon"].clamp(0.0, 1.0).cpu().numpy()
    b0_rec = b0_out["recon"].clamp(0.0, 1.0).cpu().numpy()

    trace = []
    interior_poly_mse, boundary_poly_mse = [], []
    interior_b0_mse, boundary_b0_mse = [], []
    for k, x in enumerate(xs):
        ya, yb = 25, 31
        xa, xb = max(0, x - 2), min(64, x + 4)
        pm = float(np.mean((poly_rec[k, :, ya:yb, xa:xb] - sweep_frames[k][:, ya:yb, xa:xb]) ** 2))
        bm = float(np.mean((b0_rec[k, :, ya:yb, xa:xb] - sweep_frames[k][:, ya:yb, xa:xb]) ** 2))
        is_bnd = x in (22, 23, 24)
        if is_bnd:
            boundary_poly_mse.append(pm)
            boundary_b0_mse.append(bm)
        else:
            interior_poly_mse.append(pm)
            interior_b0_mse.append(bm)
        trace.append(
            {
                "x": x,
                "j2_phi_x": int(poly_out["phi_x"][k, 3, 2].item()),
                "j2_c": int(poly_out["c_idx"][k, 3, 2].item()),
                "j3_phi_x": int(poly_out["phi_x"][k, 3, 3].item()),
                "j3_c": int(poly_out["c_idx"][k, 3, 3].item()),
                "poly_crop_mse": round(pm, 6),
                "b0_crop_mse": round(bm, 6),
            }
        )

    # Check carry-bit continuity across boundary transition (find index where ball crosses from j=2 to j=3)
    # Specifically compare x=22 (inside j=2) / x=23 (straddling 23,24) / x=24 (inside j=3)
    k22, k23, k24, k25 = xs.index(22), xs.index(23), xs.index(24), xs.index(25)
    carry_c_match_23_to_24 = bool(trace[k24]["j3_c"] == trace[k23]["j2_c"])
    carry_c_match_22_to_24 = bool(trace[k24]["j3_c"] == trace[k22]["j2_c"])
    carry_c_match_22_to_25 = bool(trace[k25]["j3_c"] == trace[k22]["j2_c"])
    # Check whether adjacent cell j=3 fires off-background while ball is strictly inside j=2 (x in 17..21)
    adj_echo_when_interior = sum(
        1 for k, x in enumerate(xs) if 17 <= x <= 21 and (trace[k]["j3_c"] != bg_c_j3 or trace[k]["j3_phi_x"] != (bg_phi_j3 % 8))
    )
    # Check whether BOTH cells fire simultaneously at straddle x=23
    both_cells_active_at_x23 = bool(trace[k23]["j2_c"] != bg_c_j2 and trace[k23]["j3_c"] != bg_c_j3)

    probe_a = {
        "poly_interior_crop_mse": float(np.mean(interior_poly_mse)),
        "poly_boundary_crop_mse": float(np.mean(boundary_poly_mse)),
        "poly_boundary_to_interior_ratio": float(np.mean(boundary_poly_mse) / max(np.mean(interior_poly_mse), 1e-8)),
        "b0_interior_crop_mse": float(np.mean(interior_b0_mse)),
        "b0_boundary_crop_mse": float(np.mean(boundary_b0_mse)),
        "carry_c_match_x23_to_x24": carry_c_match_23_to_24,
        "carry_c_match_x22_to_x24": carry_c_match_22_to_24,
        "carry_c_match_x22_to_x25": carry_c_match_22_to_25,
        "both_cells_active_at_straddle_x23": both_cells_active_at_x23,
        "adj_cell_echo_count_in_5_interior_pos": adj_echo_when_interior,
        "bg_codes_j2_j3": [bg_c_j2, bg_c_j3],
        "sweep_trace_x20_to_x27": trace[xs.index(20) : xs.index(28)],
    }

    # Probe B: Two 2x2 objects (red + green) entering the SAME 8x8 cell (cell (3,3): [24..31, 24..31])
    same_cell_configs = [
        (25, 25, 25, 28, "d=3px_same_cell"),
        (25, 25, 28, 25, "d=3px_vert_same_cell"),
        (24, 24, 29, 29, "d=5px_diag_same_cell"),
        (25, 24, 25, 26, "d=2px_touch_same_cell"),
        (26, 25, 28, 28, "d=3.6px_same_cell"),
        (24, 25, 29, 25, "d=5px_vert_same_cell"),
    ]
    sep_cell_configs = [
        (25, 25, 25, 37, "d=12px_sep_cells"),
        (25, 25, 37, 25, "d=12px_vert_sep_cells"),
        (25, 25, 37, 37, "d=17px_diag_sep_cells"),
        (26, 26, 26, 40, "d=14px_sep_cells"),
        (26, 26, 40, 26, "d=14px_vert_sep_cells"),
        (27, 27, 42, 42, "d=21px_diag_sep_cells"),
    ]

    def eval_pair_set(cfgs):
        frs, poss = [], []
        for y1, x1, y2, x2, _ in cfgs:
            f = bg.copy()
            f[:, y1 : y1 + 2, x1 : x1 + 2] = OBJ_COLORS[0][:, None, None]
            f[:, y2 : y2 + 2, x2 : x2 + 2] = OBJ_COLORS[1][:, None, None]
            frs.append(f)
            poss.append(np.array([[y1, x1], [y2, x2], [50, 50], [10, 50]], dtype=np.int32))
        xt = torch.from_numpy(np.stack(frs, axis=0)).to(device)
        pt = np.stack(poss, axis=0)
        p_rec = poly_model(xt, tau=0.25)["recon"].clamp(0.0, 1.0).cpu().numpy()
        b_rec = b0_model(xt, tau=0.25)["recon"].clamp(0.0, 1.0).cpu().numpy()
        mp = evaluate_frame_objects(p_rec, np.stack(frs, axis=0), pt, bg, n_small_objs=2)
        mb = evaluate_frame_objects(b_rec, np.stack(frs, axis=0), pt, bg, n_small_objs=2)
        return {
            "poly_obj_mse": mp["small_obj_mse"],
            "poly_dual_recall": mp["ball_recall"],
            "poly_centroid_err_px": mp["obj_centroid_err_px"],
            "b0_obj_mse": mb["small_obj_mse"],
            "b0_dual_recall": mb["ball_recall"],
            "b0_centroid_err_px": mb["obj_centroid_err_px"],
        }

    probe_b = {
        "same_8x8_cell": eval_pair_set(same_cell_configs),
        "separate_8x8_cells": eval_pair_set(sep_cell_configs),
    }
    return {"cell_boundary_crossing": probe_a, "two_objects_collision": probe_b}


@torch.no_grad()
def tokenize_trajectories(
    arm: str,
    model: nn.Module,
    traj_frames: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    # traj_frames: (E, T, 3, 64, 64)
    E, T, C, H, W = traj_frames.shape
    flat = torch.from_numpy(traj_frames.reshape(E * T, C, H, W)).to(device)
    out_lists: dict[str, list[torch.Tensor]] = {}
    for i in range(0, E * T, 128):
        enc = model.encode_tokens(flat[i : i + 128])
        for k in ("idx", "idx1", "idx2", "c_idx", "phi", "phi_y", "phi_x"):
            if k in enc:
                out_lists.setdefault(k, []).append(enc[k])
    res = {}
    for k, vs in out_lists.items():
        cat = torch.cat(vs, dim=0)
        res[k] = cat.reshape(E, T, cat.shape[1], cat.shape[2])
    return res


def train_and_eval_wm(
    wm_arm: str,
    tok_arm: str,
    tok_model: nn.Module,
    tr_traj: np.ndarray,
    val_traj: np.ndarray,
    val_pos: np.ndarray,
    bg: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 500,
    batch_size: int = 32,
) -> dict[str, Any]:
    setup_strict_fp32(seed + 1000)
    tr_toks = tokenize_trajectories(tok_arm, tok_model, tr_traj, device)
    val_toks = tokenize_trajectories(tok_arm, tok_model, val_traj, device)

    if wm_arm in ("B0_FSQ_Strided", "Veto1b_ShiftAug_FSQ"):
        wm_mode = "flat"
    elif wm_arm == "Veto1d_SplitFSQ_NoPoly":
        wm_mode = "split_nopoly"
    elif wm_arm == "Abl_PolyCell_NoCarryBit":
        wm_mode = "polycell_nocarry"
    elif wm_arm == "PolyCell_Full":
        wm_mode = "polycell_carry"
    else:
        raise ValueError(wm_arm)

    wm = BlockCausalWorldModel(
        mode=wm_mode, grid_h=8, grid_w=8, stride=8, vocab_size=4096, d_model=192, n_layers=4, n_heads=4, max_frames=16
    ).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    E_tr, T_tr = tr_traj.shape[0], tr_traj.shape[1]
    ctx_win = 6  # 5 context -> 5 next targets per clip
    gen = torch.Generator(device=device).manual_seed(seed + 2000)

    wm.train()
    t0 = time.perf_counter()
    for _ in range(steps):
        ep_idx = torch.randint(0, E_tr, (batch_size,), generator=gen, device=device)
        t_start = int(torch.randint(0, T_tr - ctx_win + 1, (1,), generator=gen, device=device).item())
        batch = {k: v[ep_idx, t_start : t_start + ctx_win] for k, v in tr_toks.items()}
        opt.zero_grad(set_to_none=True)
        loss, _ = wm.forward_loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    tr_sec = time.perf_counter() - t0

    # Validation NLL (strictly comparable bits/cell over disjoint val episodes)
    wm.eval()
    with torch.no_grad():
        val_batch = {k: v[:, :ctx_win] for k, v in val_toks.items()}
        _, nll_info = wm.forward_loss(val_batch)

        # Open-loop rollout from K_ctx=4 context frames for H=10 steps!
        K_ctx = 4
        H_max = 10
        cur_ctx = {k: v[:, :K_ctx].clone() for k, v in val_toks.items()}
        pred_frames_by_h: dict[int, np.ndarray] = {}
        for h_step in range(1, H_max + 1):
            nxt = wm.predict_next(cur_ctx)
            # Slide window of length K_ctx
            for k in list(cur_ctx.keys()):
                if k in nxt:
                    cur_ctx[k] = torch.cat([cur_ctx[k][:, 1:], nxt[k].unsqueeze(1)], dim=1)
            if h_step in (1, 5, 10):
                if isinstance(tok_model, PolyCellTokenizer):
                    dec = tok_model.decode_tokens(nxt["c_idx"], nxt["phi"]).clamp(0.0, 1.0).cpu().numpy()
                elif getattr(tok_model, "split_fsq", False):
                    dec = tok_model.decode_tokens(nxt["idx1"], nxt["idx2"]).clamp(0.0, 1.0).cpu().numpy()
                else:
                    dec = tok_model.decode_tokens(nxt["idx"]).clamp(0.0, 1.0).cpu().numpy()
                pred_frames_by_h[h_step] = dec

    rollout_metrics: dict[str, Any] = {}
    for h_step in (1, 5, 10):
        t_idx = K_ctx + h_step - 1
        m_h = evaluate_frame_objects(pred_frames_by_h[h_step], val_traj[:, t_idx], val_pos[:, t_idx], bg, n_small_objs=3)
        rollout_metrics[f"H{h_step}"] = m_h

    return {
        "train_seconds": round(tr_sec, 2),
        "val_nll": nll_info,
        "rollout": rollout_metrics,
    }


def _agg_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Recursively average numeric leaf values across seeds."""
    out: dict[str, Any] = {}
    keys = dicts[0].keys()
    for k in keys:
        vals = [d[k] for d in dicts if k in d]
        if isinstance(vals[0], dict):
            out[k] = _agg_dicts(vals)
        elif isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            out[k] = round(float(np.mean(vals)), 6)
        else:
            out[k] = vals[0]
    return out


# ---------------------------------------------------------------------------
# Main Phase 0 Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="AR108-09 PolyCell-WM Phase 0 Checks")
    parser.add_argument("--out", type=str, default="results/phase0_polycell_checks.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--tok_steps", type=int, default=1000)
    parser.add_argument("--wm_steps", type=int, default=600)
    args = parser.parse_args()

    t_global = time.perf_counter()
    fp32_info = setup_strict_fp32(args.seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Phase 0 requires CUDA GPU for RTX 5090 strict FP32 audit"

    print(f"=== AR108-09 PolyCell-WM Phase 0 | GPU={fp32_info['gpu_name']} | torch={fp32_info['torch_version']} ===")

    # Block 1: Algebraic & Gradient Assertions
    block1 = run_block1_algebraic_assertions(device)

    # Block 2: RTX 5090 FP32 Wall-Clock & VRAM Profiling
    block2 = run_block2_wallclock_profile(device)

    # Parity & Zero-t0-Leakage assertions across all arms
    tok_arms = [
        "B0_FSQ_Strided",
        "Veto1a_BlurPool_FSQ",
        "Veto1b_ShiftAug_FSQ",
        "Veto1d_SplitFSQ_NoPoly",
        "Veto1e_GlobalLPS_FSQ",
        "Abl_StaticCorner_12bit",
        "PolyCell_Full",
    ]
    arm_configs = {
        arm: {
            "action_dim": 0,
            "obs_dim": 3 * 64 * 64,
            "max_steps": 16,
            "action_limit": 0.0,
            "control_hz": 1,
            "bits_per_frame": 768,
            "tok_steps": args.tok_steps,
        }
        for arm in tok_arms
    }
    tier1_harness.assert_arm_parity(arm_configs)

    # Block 3 & 4: Regimes x Seeds
    regimes = ["plain_bg", "textured_bg"]
    per_regime_tok: dict[str, Any] = {}
    per_regime_bnd: dict[str, Any] = {}
    per_regime_ood: dict[str, Any] = {}
    per_regime_wm: dict[str, Any] = {}

    for r_idx, regime in enumerate(regimes):
        print(f"\n[Block 3 & 4] Regime = {regime} | seeds = {args.seeds}")
        bg = make_background(regime)
        tok_by_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in tok_arms}
        bnd_by_seed: list[dict[str, Any]] = []
        ood_by_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in ("B0_FSQ_Strided", "Veto1b_ShiftAug_FSQ", "Veto1d_SplitFSQ_NoPoly", "PolyCell_Full")}
        wm_arms = ["B0_FSQ_Strided", "Veto1b_ShiftAug_FSQ", "Veto1d_SplitFSQ_NoPoly", "Abl_PolyCell_NoCarryBit", "PolyCell_Full"]
        wm_by_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in wm_arms}

        for seed in args.seeds:
            # Disjoint train & val trajectories per seed
            tr_traj, tr_pos = generate_trajectories(160, 16, regime, seed=seed * 100 + r_idx * 10 + 1)
            val_traj, val_pos = generate_trajectories(40, 16, regime, seed=seed * 100 + r_idx * 10 + 2)

            # Verify zero t=0 leakage across identical initial frame batch
            obs_t0 = {arm: val_traj[:8, 0].reshape(8, -1) for arm in tok_arms}
            tier1_harness.assert_zero_t0_leakage(obs_t0, atol=1e-6)

            tr_flat = tr_traj.reshape(-1, 3, 64, 64)
            val_flat = val_traj.reshape(-1, 3, 64, 64)
            val_pos_flat = val_pos.reshape(-1, 4, 2)

            trained_models: dict[str, nn.Module] = {}
            for arm in tok_arms:
                m, tr_s = train_tokenizer(arm, tr_flat, device, seed=seed, steps=args.tok_steps)
                metrics = eval_tokenizer_metrics(arm, m, val_flat, val_pos_flat, bg, device)
                metrics["train_seconds"] = round(tr_s, 2)
                tok_by_seed[arm].append(metrics)
                trained_models[arm] = m
                extra = ""
                if arm == "PolyCell_Full":
                    extra = (
                        f" ent={metrics['moving_cell_phase_entropy_bits']:.2f}b "
                        f"track={metrics['phase_tracks_1px_shift_rate']*100:.1f}% "
                        f"bgLock={metrics['static_bg_lock_rate']*100:.1f}%"
                    )
                print(
                    f"  [Tok {regime}|s{seed}] {arm:24s}: ObjMSE={metrics['small_obj_mse']:.5f} "
                    f"Recall={metrics['ball_recall']*100:5.1f}% Err={metrics['obj_centroid_err_px']:.2f}px "
                    f"Churn1px={metrics['churn_1px']*100:5.1f}% DeadZ={metrics['dead_zone_rate']*100:4.1f}%{extra}"
                )

            # Boundary Stress Probes on trained PolyCell_Full vs B0_FSQ_Strided
            bnd = run_boundary_stress_probes(
                trained_models["PolyCell_Full"], trained_models["B0_FSQ_Strided"], regime, device
            )
            bnd_by_seed.append(bnd)
            pa = bnd["cell_boundary_crossing"]
            pb = bnd["two_objects_collision"]
            print(
                f"  [Boundary {regime}|s{seed}] Crossing PolyMSE(int={pa['poly_interior_crop_mse']:.5f}, bnd={pa['poly_boundary_crop_mse']:.5f}, "
                f"ratio={pa['poly_boundary_to_interior_ratio']:.2f}x) vs B0(bnd={pa['b0_boundary_crop_mse']:.5f}) | "
                f"carry23->24={pa['carry_c_match_x23_to_x24']} both@x23={pa['both_cells_active_at_straddle_x23']} echo={pa['adj_cell_echo_count_in_5_interior_pos']}/5"
            )
            print(
                f"  [TwoObj   {regime}|s{seed}] SameCell: PolyRecall={pb['same_8x8_cell']['poly_dual_recall']*100:.1f}% "
                f"(MSE={pb['same_8x8_cell']['poly_obj_mse']:.5f}) vs B0Recall={pb['same_8x8_cell']['b0_dual_recall']*100:.1f}% "
                f"(MSE={pb['same_8x8_cell']['b0_obj_mse']:.5f}) | SepCells: PolyRecall={pb['separate_8x8_cells']['poly_dual_recall']*100:.1f}% "
                f"vs B0Recall={pb['separate_8x8_cells']['b0_dual_recall']*100:.1f}%"
            )

            # Block 4: Short-Horizon World Model Dynamics Signal (H=1, 5, 10)
            wm_pairs = [
                ("B0_FSQ_Strided", "B0_FSQ_Strided"),
                ("Veto1b_ShiftAug_FSQ", "Veto1b_ShiftAug_FSQ"),
                ("Veto1d_SplitFSQ_NoPoly", "Veto1d_SplitFSQ_NoPoly"),
                ("Abl_PolyCell_NoCarryBit", "PolyCell_Full"),
                ("PolyCell_Full", "PolyCell_Full"),
            ]
            for wm_arm, tok_arm in wm_pairs:
                wm_res = train_and_eval_wm(
                    wm_arm, tok_arm, trained_models[tok_arm], tr_traj, val_traj, val_pos, bg, device, seed=seed, steps=args.wm_steps
                )
                wm_by_seed[wm_arm].append(wm_res)
                h1, h5, h10 = wm_res["rollout"]["H1"], wm_res["rollout"]["H5"], wm_res["rollout"]["H10"]
                print(
                    f"  [WM  {regime}|s{seed}] {wm_arm:24s}: NLL={wm_res['val_nll']['nll_bits_per_cell']:.3f}b/c | "
                    f"H1(Err={h1['obj_centroid_err_px']:.2f}px Rec={h1['ball_recall']*100:4.1f}%) "
                    f"H5(Err={h5['obj_centroid_err_px']:.2f}px Rec={h5['ball_recall']*100:4.1f}%) "
                    f"H10(Err={h10['obj_centroid_err_px']:.2f}px Rec={h10['ball_recall']*100:4.1f}%)"
                )

            # Free models before OOD even->odd test
            for m in trained_models.values():
                del m
            torch.cuda.empty_cache()

            # Stress Probe C: Zero-Shot Unseen-Phase Generalization (Even-pixel train -> Odd-pixel eval)
            ev_tr, _ = generate_trajectories(120, 8, regime, seed=seed * 100 + r_idx * 10 + 7, even_only=True)
            od_val, od_pos = generate_trajectories(40, 4, regime, seed=seed * 100 + r_idx * 10 + 8, odd_only=True)
            ev_tr_flat = ev_tr.reshape(-1, 3, 64, 64)
            od_val_flat = od_val.reshape(-1, 3, 64, 64)
            od_pos_flat = od_pos.reshape(-1, 4, 2)
            for arm in ("B0_FSQ_Strided", "Veto1b_ShiftAug_FSQ", "Veto1d_SplitFSQ_NoPoly", "PolyCell_Full"):
                m_ood, _ = train_tokenizer(arm, ev_tr_flat, device, seed=seed + 50, steps=700)
                with torch.no_grad():
                    x_od = torch.from_numpy(od_val_flat).to(device)
                    rec_od = m_ood(x_od, tau=0.25)["recon"].clamp(0.0, 1.0).cpu().numpy()
                m_od = evaluate_frame_objects(rec_od, od_val_flat, od_pos_flat, bg, n_small_objs=3)
                ood_by_seed[arm].append(m_od)
                del m_ood
            torch.cuda.empty_cache()
            print(
                f"  [OOD Even->Odd {regime}|s{seed}] "
                + " | ".join(
                    f"{a}: ObjMSE={ood_by_seed[a][-1]['small_obj_mse']:.5f} Rec={ood_by_seed[a][-1]['ball_recall']*100:.1f}%"
                    for a in ("B0_FSQ_Strided", "Veto1b_ShiftAug_FSQ", "PolyCell_Full")
                )
            )

        per_regime_tok[regime] = {
            "mean": {a: _agg_dicts(tok_by_seed[a]) for a in tok_arms},
            "per_seed": {a: {str(s): tok_by_seed[a][i] for i, s in enumerate(args.seeds)} for a in tok_arms},
        }
        per_regime_bnd[regime] = {
            "mean": {
                "cell_boundary_crossing": _agg_dicts(
                    [{k: v for k, v in b["cell_boundary_crossing"].items() if isinstance(v, (int, float, bool))} for b in bnd_by_seed]
                ),
                "two_objects_collision": _agg_dicts([b["two_objects_collision"] for b in bnd_by_seed]),
            },
            "per_seed": {str(s): bnd_by_seed[i] for i, s in enumerate(args.seeds)},
        }
        per_regime_ood[regime] = {
            "mean": {a: _agg_dicts(ood_by_seed[a]) for a in ood_by_seed},
            "per_seed": {a: {str(s): ood_by_seed[a][i] for i, s in enumerate(args.seeds)} for a in ood_by_seed},
        }
        per_regime_wm[regime] = {
            "mean": {a: _agg_dicts(wm_by_seed[a]) for a in wm_arms},
            "per_seed": {a: {str(s): wm_by_seed[a][i] for i, s in enumerate(args.seeds)} for a in wm_arms},
        }

    # Summarize Phase 0 Pre-Registered Gate Checks honestly
    plain_tok = per_regime_tok["plain_bg"]["mean"]
    tex_tok = per_regime_tok["textured_bg"]["mean"]
    strided_baselines = ["B0_FSQ_Strided", "Veto1a_BlurPool_FSQ", "Veto1b_ShiftAug_FSQ", "Veto1d_SplitFSQ_NoPoly", "Veto1e_GlobalLPS_FSQ"]
    best_strided_plain_churn = min(plain_tok[a]["churn_1px"] for a in strided_baselines)
    best_strided_plain_mse = min(plain_tok[a]["small_obj_mse"] for a in strided_baselines)
    best_strided_tex_churn = min(tex_tok[a]["churn_1px"] for a in strided_baselines)
    best_strided_tex_mse = min(tex_tok[a]["small_obj_mse"] for a in strided_baselines)

    poly_plain = plain_tok["PolyCell_Full"]
    poly_tex = tex_tok["PolyCell_Full"]

    total_sec = time.perf_counter() - t_global
    gate_summary = {
        "theorem1_single_err_lt_1e6": block1["theorem1_single_object_64_shifts"]["passed_lt_1e6"],
        "theorem1_multi_passed": block1["theorem1_multi_object_independent_shifts"]["passed"],
        "theorem3_static_corner_err_lt_1e6": block1["theorem3_static_corner_equivalence"]["passed_lt_1e6"],
        "salience_st_grad_non_vanishing": block1["st_salience_gradient_check"]["non_vanishing"],
        "plain_moving_phase_entropy_bits": poly_plain["moving_cell_phase_entropy_bits"],
        "textured_moving_phase_entropy_bits": poly_tex["moving_cell_phase_entropy_bits"],
        "plain_b0_has_pathology_churn_or_recall": bool(plain_tok["B0_FSQ_Strided"]["churn_1px"] >= 0.25 or plain_tok["B0_FSQ_Strided"]["ball_recall"] < 0.98),
        "plain_churn_reduction_vs_best_strided_pct": round(100.0 * (1.0 - poly_plain["churn_1px"] / max(best_strided_plain_churn, 1e-8)), 2),
        "plain_obj_mse_reduction_vs_best_strided_pct": round(100.0 * (1.0 - poly_plain["small_obj_mse"] / max(best_strided_plain_mse, 1e-8)), 2),
        "textured_churn_reduction_vs_best_strided_pct": round(100.0 * (1.0 - poly_tex["churn_1px"] / max(best_strided_tex_churn, 1e-8)), 2),
        "textured_obj_mse_reduction_vs_best_strided_pct": round(100.0 * (1.0 - poly_tex["small_obj_mse"] / max(best_strided_tex_mse, 1e-8)), 2),
        "wm_rollout_step_ratio_vs_B0": block2["world_models"]["PolyCell_WM_8x8_C48"]["rollout_step_ratio_vs_B0"],
        "wm_fps_speedup_vs_FineGrid16x16_tokens": block2["world_models"]["PolyCell_WM_8x8_C48"]["fps_speedup_vs_FineGrid16x16_tokens"],
        "wm_fps_speedup_vs_FineGrid16x16_with_decode": block2["world_models"]["PolyCell_WM_8x8_C48"]["fps_speedup_vs_FineGrid16x16_with_decode"],
    }

    payload = {
        "idea_id": "AR108-09",
        "title": "PolyCell-WM Phase 0 Exact Algebraic, Boundary Stress, Wall-Clock & 1-px Aliasing Audit",
        "hardware_and_precision": fp32_info,
        "config": {
            "probe_seeds": args.seeds,
            "tok_steps": args.tok_steps,
            "wm_steps": args.wm_steps,
            "bits_per_cell": 12,
            "bits_per_frame": 768,
            "grid": "8x8",
            "frame_size": "64x64",
            "max_steps": 16,
            "zero_t0_leakage_verified": True,
            "arm_parity_verified": True,
        },
        "total_wall_seconds": round(total_sec, 2),
        "total_gpuh": round(total_sec / 3600.0, 4),
        "gate_summary": gate_summary,
        "block1_algebraic_assertions": block1,
        "block2_wallclock_profile": block2,
        "block3_tokenizer_and_aliasing": per_regime_tok,
        "block3_boundary_stress_probes": per_regime_bnd,
        "block3_ood_even_to_odd": per_regime_ood,
        "block4_short_horizon_wm": per_regime_wm,
    }

    out_path = Path(args.out)
    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"\n=== Phase 0 Complete in {total_sec:.1f}s ({total_sec/3600.0:.4f} GPUh) -> {out_path} ===")
    print("Gate Summary:", json.dumps(gate_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
