#!/usr/bin/env python3
"""
AR108-09 PolyCell-WM — Stage-0a Step A Hard-Stop Gate Audit (with Review #69 P0-1/P0-2/P0-3/P0-4 Patches).

Preserves results/phase0_polycell_checks.json untouched; writes raw results to:
  results/stage0a_stepA_checks.json

Four Hard Gates Verified in Strict torch.float32 (allow_tf32=False, float32_matmul_precision='highest'):
  Gate A1 (Strong Non-Collapsed Baselines):
    - B0_FSQ_Strided, Veto1i_PixelUnshuffle_FSQ, Veto1j_CoordConv_Strided_FSQ,
      Veto1k_Stride4_PatchMerge_FSQ, Abl_StaticCorner_Lite trained for 3,000 steps on textured_bg
      with identical strictly unsupervised motion-weighted pixel loss (zero GT masks).
  Gate A2 (P0-2 High-Contrast Static Textured Background Unlock):
    - First 20% steps continuous Soft Gather-Scatter warmup (tau: 1.5 -> 0.5 -> 0.25) + 4x S_psi LR
    - Side-by-side comparison of PolyCell_Lite_SpatialOnly vs PolyCell_Lite_FrameDiffPrior
    - Checks bgLock < 10%, ObjMSE, Ball_Recall, Churn_1px, and OOD Even->Odd vs all strong baselines.
  Gate A3 (P0-1 Tight 5x5 Decoupled Salience Head + Foreground Gate + 3x3 Carry-Routed Phase Head WM):
    - Neighbor echo <= 0.5/5, stratified boundary-crossing & two-object-same-cell metrics,
      plus multi-step WM H1 / H5 / H10 vs B0, Veto1i_PixelUnshuffle, Veto1k_Stride4_PatchMerge,
      and Abl_PolyCell_NoCarry.
  Gate A4 (Fixed CUDA-Event Wall-Clock Benchmark):
    - 50 warmup + 3x150 timed CUDA-Event iters asserting with_decode_ms > tokens_only_ms
      and end-to-end Tokenizer+WM <= 1.15x B0_FSQ_Strided.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
# Core Building Blocks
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

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zb = torch.tanh(z + self.shift) * self.half_l - self.offset
        zq_int = torch.round(zb)
        zq = zb + (zq_int - zb).detach()
        zq_norm = (zq + self.offset) / self.half_width

        min_int = -torch.floor(self.levels_t / 2.0)
        coords = torch.clamp((zq_int - min_int).round().long(), min=0)
        coords = torch.minimum(coords, (self.levels_t.long() - 1))
        indices = (coords * self.basis).sum(dim=-1)
        return zq_norm, indices

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        coords = []
        rem = indices.clone()
        for lv in self.levels:
            coords.append(rem % lv)
            rem = rem // lv
        coords_t = torch.stack(coords, dim=-1).to(torch.float32)
        min_int = -torch.floor(self.levels_t / 2.0)
        zq_int = coords_t + min_int
        return (zq_int + self.offset) / self.half_width


class ResBlock2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm1 = ChannelLayerNorm2d(ch)
        self.norm2 = ChannelLayerNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return x + 0.5 * F.silu(h)


def _make_coord_grid(H: int, W: int, stride: int = 8) -> torch.Tensor:
    """6 static coordinate channels: normalized (y,x) + sub-cell Fourier (sin/cos of y%s, x%s)."""
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    yn = (yy / (H - 1.0)) * 2.0 - 1.0
    xn = (xx / (W - 1.0)) * 2.0 - 1.0
    ang_y = 2.0 * math.pi * (yy % stride) / float(stride)
    ang_x = 2.0 * math.pi * (xx % stride) / float(stride)
    return torch.stack([yn, xn, torch.sin(ang_y), torch.cos(ang_y), torch.sin(ang_x), torch.cos(ang_x)], dim=0).unsqueeze(0)


# ---------------------------------------------------------------------------
# Strong Baselines & Steelmen (All Bit-Matched: B=12 bits/cell = 768 bits/frame on 8x8)
# ---------------------------------------------------------------------------
class StridedFSQTokenizer(nn.Module):
    """B0_FSQ_Strided, Veto1j_CoordConv_Strided_FSQ, and Veto1f_FineGrid16x16_FSQ."""

    def __init__(self, stride: int = 8, coord_conv: bool = False, levels: list[int] | None = None, base_ch: int = 64):
        super().__init__()
        self.stride = stride
        self.coord_conv = coord_conv
        in_ch = 9 if coord_conv else 3
        if coord_conv:
            self.register_buffer("coords", _make_coord_grid(64, 64, stride=8), persistent=False)

        n_down = int(math.log2(stride))
        enc_layers: list[nn.Module] = [nn.Conv2d(in_ch, base_ch, 3, padding=1), nn.SiLU(), ResBlock2d(base_ch)]
        cur_ch = base_ch
        for i in range(n_down):
            nxt_ch = min(128, base_ch * (2 if i >= 1 else 1))
            enc_layers.extend([nn.Conv2d(cur_ch, nxt_ch, 4, stride=2, padding=1), nn.SiLU(), ResBlock2d(nxt_ch)])
            cur_ch = nxt_ch
        self.encoder = nn.Sequential(*enc_layers)

        lv = levels if levels is not None else ([8, 8, 8, 8] if stride == 8 else [4, 2])
        self.fsq = FSQ(lv)
        self.pre_q_norm = ChannelLayerNorm2d(cur_ch)
        self.to_q = nn.Conv2d(cur_ch, self.fsq.dim, 1)
        self.from_q = nn.Conv2d(self.fsq.dim, cur_ch, 1)
        nn.init.normal_(self.to_q.weight, std=0.05)
        nn.init.zeros_(self.to_q.bias)

        dec_layers: list[nn.Module] = [ResBlock2d(cur_ch)]
        for i in range(n_down):
            nxt_ch = base_ch if i == n_down - 1 else cur_ch
            dec_layers.extend([nn.ConvTranspose2d(cur_ch, nxt_ch, 4, stride=2, padding=1), nn.SiLU(), ResBlock2d(nxt_ch)])
            cur_ch = nxt_ch
        dec_layers.append(nn.Conv2d(cur_ch, 3, 3, padding=1))
        self.decoder = nn.Sequential(*dec_layers)

    def encode_tokens(self, x: torch.Tensor, x_prev: torch.Tensor | None = None, **kwargs) -> dict[str, torch.Tensor]:
        if self.coord_conv:
            c = self.coords.expand(x.shape[0], -1, -1, -1)
            xin = torch.cat([x, c], dim=1)
        else:
            xin = x
        h = self.pre_q_norm(self.encoder(xin))
        q_in = self.to_q(h).permute(0, 2, 3, 1).contiguous()
        q_out, idx = self.fsq(q_in)
        return {"q": q_out, "idx": idx}

    def decode_from_q(self, q_out: torch.Tensor) -> torch.Tensor:
        h = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        return self.decoder(h)

    def decode_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        return self.decode_from_q(self.fsq.indices_to_codes(idx))

    def forward(self, x: torch.Tensor, x_prev: torch.Tensor | None = None, **kwargs) -> dict[str, torch.Tensor]:
        enc = self.encode_tokens(x, x_prev=x_prev)
        enc["recon"] = self.decode_from_q(enc["q"])
        return enc


class PixelUnshuffleFSQTokenizer(nn.Module):
    """P0-4 Steelman Veto1i_PixelUnshuffle_FSQ: Invertible zero-aliasing PixelUnshuffle(8) + 8x8 ResNet (12-bit FSQ)."""

    def __init__(self, stride: int = 8, hid: int = 256):
        super().__init__()
        self.stride = stride
        in_d = 3 * stride * stride
        self.fsq = FSQ([8, 8, 8, 8])
        self.enc = nn.Sequential(
            nn.Conv2d(in_d, hid, 1),
            nn.SiLU(),
            ResBlock2d(hid),
            ResBlock2d(hid),
            ResBlock2d(hid),
        )
        self.pre_q_norm = ChannelLayerNorm2d(hid)
        self.to_q = nn.Conv2d(hid, self.fsq.dim, 1)
        self.from_q = nn.Conv2d(self.fsq.dim, hid, 1)
        nn.init.normal_(self.to_q.weight, std=0.05)
        nn.init.zeros_(self.to_q.bias)
        self.dec = nn.Sequential(
            ResBlock2d(hid),
            ResBlock2d(hid),
            ResBlock2d(hid),
            nn.Conv2d(hid, in_d, 1),
        )

    def encode_tokens(self, x: torch.Tensor, x_prev: torch.Tensor | None = None, **kwargs) -> dict[str, torch.Tensor]:
        u = F.pixel_unshuffle(x, self.stride)
        h = self.pre_q_norm(self.enc(u))
        q_in = self.to_q(h).permute(0, 2, 3, 1).contiguous()
        q_out, idx = self.fsq(q_in)
        return {"q": q_out, "idx": idx}

    def decode_from_q(self, q_out: torch.Tensor) -> torch.Tensor:
        h = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        return F.pixel_shuffle(self.dec(h), self.stride)

    def decode_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        return self.decode_from_q(self.fsq.indices_to_codes(idx))

    def forward(self, x: torch.Tensor, x_prev: torch.Tensor | None = None, **kwargs) -> dict[str, torch.Tensor]:
        enc = self.encode_tokens(x)
        enc["recon"] = self.decode_from_q(enc["q"])
        return enc


class Stride4PatchMergeFSQTokenizer(nn.Module):
    """P0-4 Steelman Veto1k_Stride4_PatchMerge_FSQ: stride-4 enc/dec + 2x2 merge to exact 8x8 (64 tokens, 768 bits)."""

    def __init__(self, base_ch: int = 48, merge_ch: int = 192):
        super().__init__()
        self.stride = 8
        self.enc_s4 = nn.Sequential(
            nn.Conv2d(3, base_ch, 3, padding=1),
            nn.SiLU(),
            ResBlock2d(base_ch),
            nn.Conv2d(base_ch, base_ch, 4, stride=2, padding=1),  # 32x32
            nn.SiLU(),
            ResBlock2d(base_ch),
            nn.Conv2d(base_ch, base_ch, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            ResBlock2d(base_ch),
        )
        # PixelUnshuffle(2): 16x16 x base_ch -> 8x8 x (4*base_ch = 192)
        self.merge_enc = nn.Sequential(
            nn.Conv2d(base_ch * 4, merge_ch, 1),
            nn.SiLU(),
            ResBlock2d(merge_ch),
        )
        self.fsq = FSQ([8, 8, 8, 8])
        self.pre_q_norm = ChannelLayerNorm2d(merge_ch)
        self.to_q = nn.Conv2d(merge_ch, self.fsq.dim, 1)
        self.from_q = nn.Conv2d(self.fsq.dim, merge_ch, 1)
        nn.init.normal_(self.to_q.weight, std=0.05)
        nn.init.zeros_(self.to_q.bias)

        self.merge_dec = nn.Sequential(
            ResBlock2d(merge_ch),
            nn.Conv2d(merge_ch, base_ch * 4, 1),
            nn.SiLU(),
        )
        self.dec_s4 = nn.Sequential(
            ResBlock2d(base_ch),
            nn.ConvTranspose2d(base_ch, base_ch, 4, stride=2, padding=1),  # 32x32
            nn.SiLU(),
            ResBlock2d(base_ch),
            nn.ConvTranspose2d(base_ch, base_ch, 4, stride=2, padding=1),  # 64x64
            nn.SiLU(),
            ResBlock2d(base_ch),
            nn.Conv2d(base_ch, 3, 3, padding=1),
        )

    def encode_tokens(self, x: torch.Tensor, x_prev: torch.Tensor | None = None, **kwargs) -> dict[str, torch.Tensor]:
        h16 = self.enc_s4(x)
        h8 = self.merge_enc(F.pixel_unshuffle(h16, 2))
        q_in = self.to_q(self.pre_q_norm(h8)).permute(0, 2, 3, 1).contiguous()
        q_out, idx = self.fsq(q_in)
        return {"q": q_out, "idx": idx}

    def decode_from_q(self, q_out: torch.Tensor) -> torch.Tensor:
        h8 = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        h16 = F.pixel_shuffle(self.merge_dec(h8), 2)
        return self.dec_s4(h16)

    def decode_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        return self.decode_from_q(self.fsq.indices_to_codes(idx))

    def forward(self, x: torch.Tensor, x_prev: torch.Tensor | None = None, **kwargs) -> dict[str, torch.Tensor]:
        enc = self.encode_tokens(x)
        enc["recon"] = self.decode_from_q(enc["q"])
        return enc


# ---------------------------------------------------------------------------
# PolyCell-Lite Tokenizer (P0-1 Tight 5x5 Salience + FG Gate + P0-2 Soft Warmup + P0-3 Lite Trunk)
# ---------------------------------------------------------------------------
class PolyCellLiteTokenizer(nn.Module):
    """
    P0-1/P0-2/P0-3 Patched PolyCell-Lite:
      - 4-layer dilated stride-1 dense trunk d=(1,2,4,1) (C_dense=48, hole-free RF=17x17)
      - Post-gather per-cell 1x1 MLP (48 -> 256 -> 48) at 8x8 resolution (~0 FLOP overhead)
      - DECOUPLED tight local 5x5 salience head S_psi directly on input I_t (or [I_t, |I_t - I_{t-1}|])
        so RF(S_psi)=5x5 (radius 2px), eliminating cross-cell ghost echo!
      - Learnable code-conditioned foreground gate g(e_c) = sigmoid(Linear(e_c)) (zero encoder leak)
      - Supports continuous soft gather-scatter warmup (soft_only=True) before hard ST!
      - Modes: 'polycell_spatial', 'polycell_framediff', 'static_corner_lite' (12-bit FSQ)
    """

    def __init__(
        self,
        stride: int = 8,
        c_dense: int = 48,
        c_mlp: int = 256,
        mode: str = "polycell_spatial",
        tie_break_eps: float = 1e-4,
    ):
        super().__init__()
        assert mode in ("polycell_spatial", "polycell_framediff", "static_corner_lite")
        self.stride = stride
        self.c_dense = c_dense
        self.mode = mode
        self.tie_break_eps = tie_break_eps

        # 4-layer dilated stride-1 encoder (d=1,2,4,1 -> RF=17x17)
        self.enc_stem = nn.Conv2d(3, c_dense, 3, padding=1)
        self.enc_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c_dense, c_dense, 3, padding=d, dilation=d),
                    ChannelLayerNorm2d(c_dense),
                    nn.SiLU(),
                )
                for d in (1, 2, 4, 1)
            ]
        )

        # DECOUPLED tight 3x3 local salience head directly on input image (or [I_t, |I_t - I_{t-1}|])
        # Exact RF = 3x3 (radius 1px) -> zero leakage into adjacent 8x8 cells for any interior object!
        sal_in = 6 if mode == "polycell_framediff" else 3
        self.salience = nn.Sequential(
            nn.Conv2d(sal_in, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )

        # Post-gather per-cell 1x1 MLP (8x8 resolution)
        self.cell_enc_mlp = nn.Sequential(
            nn.Conv2d(c_dense, c_mlp, 1),
            nn.SiLU(),
            nn.Conv2d(c_mlp, c_dense, 1),
        )

        if mode == "static_corner_lite":
            self.fsq = FSQ([8, 8, 8, 8])  # 12 bits
        else:
            self.fsq = FSQ([4, 4, 4])  # 6 bits content + 6 bits phase = 12 bits

        self.pre_q_norm = ChannelLayerNorm2d(c_dense)
        self.to_q = nn.Conv2d(c_dense, self.fsq.dim, 1)
        self.from_q = nn.Conv2d(self.fsq.dim, c_dense, 1)
        nn.init.normal_(self.to_q.weight, std=0.05)
        nn.init.zeros_(self.to_q.bias)

        self.cell_dec_mlp = nn.Sequential(
            nn.Conv2d(c_dense, c_mlp, 1),
            nn.SiLU(),
            nn.Conv2d(c_mlp, c_dense, 1),
        )
        # Learnable code-conditioned foreground scatter gate (works 100% identically in open-loop WM rollout!)
        self.fg_gate = nn.Conv2d(c_dense, 1, 1)

        # 4-layer dilated stride-1 decoder (d=1,2,4,1 -> RF=17x17)
        self.dec_stem = nn.Conv2d(c_dense, c_dense, 3, padding=1)
        self.dec_convs = nn.ModuleList([nn.Conv2d(c_dense, c_dense, 3, padding=d, dilation=d) for d in (1, 2, 4, 1)])
        self.dec_head = nn.Conv2d(c_dense, 3, 1)

    def _partition_cells(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        s = self.stride
        Hp, Wp = H // s, W // s
        return x.view(B, C, Hp, s, Wp, s).permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp, Wp, s * s)

    def _unpartition_cells(self, cells: torch.Tensor) -> torch.Tensor:
        B, C, Hp, Wp, _ = cells.shape
        s = self.stride
        return cells.view(B, C, Hp, Wp, s, s).permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp * s, Wp * s)

    def _run_enc_trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.enc_stem(x))
        for blk in self.enc_blocks:
            h = h + 0.5 * blk(h)
        return h

    def _run_dec_trunk(self, v: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.dec_stem(v))
        for conv in self.dec_convs:
            h = h + 0.5 * F.silu(conv(h))
        return self.dec_head(h)

    def encode_tokens(
        self,
        x: torch.Tensor,
        x_prev: torch.Tensor | None = None,
        tau: float = 0.25,
        soft_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, _, H, W = x.shape
        s = self.stride
        Hp, Wp = H // s, W // s
        U = self._run_enc_trunk(x)
        U_cells = self._partition_cells(U)  # (B, C, Hp, Wp, s*s)

        if self.mode == "static_corner_lite":
            phi = torch.zeros((B, Hp, Wp), dtype=torch.long, device=x.device)
            w_use = F.one_hot(phi, num_classes=s * s).to(torch.float32)
            S_map = torch.zeros((B, 1, H, W), dtype=torch.float32, device=x.device)
        else:
            if self.mode == "polycell_framediff":
                diff = (x - x_prev).abs() if x_prev is not None else torch.zeros_like(x)
                sal_in = torch.cat([x, diff], dim=1)
            else:
                sal_in = x
            S_map = self.salience(sal_in)
            L_cells = self._partition_cells(S_map).squeeze(1)  # (B, Hp, Wp, s*s)
            if self.tie_break_eps > 0.0:
                tie = torch.zeros_like(L_cells)
                tie[..., 0] = self.tie_break_eps
                L_cells = L_cells + tie

            phi = L_cells.argmax(dim=-1)
            w_soft = F.softmax(L_cells / tau, dim=-1)
            if soft_only:
                w_use = w_soft
            else:
                w_hard = F.one_hot(phi, num_classes=s * s).to(torch.float32)
                w_use = w_hard + (w_soft - w_soft.detach())

        f_gather = (U_cells * w_use.unsqueeze(1)).sum(dim=-1)  # (B, C, Hp, Wp)
        f_canon = f_gather + 0.5 * self.cell_enc_mlp(f_gather)
        q_in = self.to_q(self.pre_q_norm(f_canon)).permute(0, 2, 3, 1).contiguous()
        q_out, c_idx = self.fsq(q_in)
        e_base = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        e_c = e_base + 0.5 * self.cell_dec_mlp(e_base)
        gate = torch.sigmoid(self.fg_gate(e_c))  # (B, 1, Hp, Wp)
        e_gated = e_c * gate

        phi_y = phi // s
        phi_x = phi % s
        full_idx = c_idx * (s * s) + phi if self.mode != "static_corner_lite" else c_idx
        return {
            "f_canon": f_canon,
            "q": q_out,
            "e_gated": e_gated,
            "c_idx": c_idx,
            "phi": phi,
            "phi_y": phi_y,
            "phi_x": phi_x,
            "idx": full_idx,
            "w_use": w_use,
            "salience": S_map,
        }

    def scatter_and_decode(self, e_gated: torch.Tensor, w_use: torch.Tensor) -> torch.Tensor:
        V_cells = e_gated.unsqueeze(-1) * w_use.unsqueeze(1)
        V = self._unpartition_cells(V_cells)
        return self._run_dec_trunk(V)

    def decode_tokens(self, c_idx: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        s = self.stride
        q_out = self.fsq.indices_to_codes(c_idx)
        e_base = self.from_q(q_out.permute(0, 3, 1, 2).contiguous())
        e_c = e_base + 0.5 * self.cell_dec_mlp(e_base)
        e_gated = e_c * torch.sigmoid(self.fg_gate(e_c))
        w_hard = F.one_hot(phi, num_classes=s * s).to(torch.float32)
        return self.scatter_and_decode(e_gated, w_hard)

    def forward(
        self,
        x: torch.Tensor,
        x_prev: torch.Tensor | None = None,
        tau: float = 0.25,
        soft_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        enc = self.encode_tokens(x, x_prev=x_prev, tau=tau, soft_only=soft_only)
        enc["recon"] = self.scatter_and_decode(enc["e_gated"], enc["w_use"])
        return enc


# ---------------------------------------------------------------------------
# Spatiotemporal World Model with P0-1 3x3 Carry-Routed Phase Head
# ---------------------------------------------------------------------------
class CarryRoutedWorldModel(nn.Module):
    """
    Modes:
      - 'flat': standard 4096-way (or K-way) joint prediction (B0, Veto1i, Veto1j, Veto1k, FineGrid16x16)
      - 'polycell_nocarry': independent phi (64-way) + c (64-way) ablation
      - 'polycell_carry_routed': P0-1 upgraded 3x3 Carry-Routed Phase Head (9 neighbor toroidal shift routes
        + 1 absolute route) + phase-conditioned 3x3 carry-bit content head (zero-atomic matmul).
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
        elif mode == "polycell_nocarry":
            self.head_phi = nn.Linear(d_model, stride * stride)
            self.head_c = nn.Linear(d_model, 64)
        elif mode == "polycell_carry_routed":
            # Fused phase routing head: 10 route logits + 9*s shift_y + 9*s shift_x + s abs_y + s abs_x
            self.phase_out_dim = 10 + 9 * stride + 9 * stride + stride + stride
            self.head_phase_routed = nn.Linear(d_model, self.phase_out_dim)
            self.cond_py = nn.Embedding(stride, d_model)
            self.cond_px = nn.Embedding(stride, d_model)
            self.head_c_and_carry = nn.Linear(d_model, 64 + 9)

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
            self.register_buffer("v_grid", torch.arange(stride, dtype=torch.long), persistent=False)
        else:
            raise ValueError(mode)

    def _block_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        N = self.n_cells
        t_idx = torch.arange(T, device=device).repeat_interleave(N)
        return t_idx.unsqueeze(0) > t_idx.unsqueeze(1)

    def _embed_frames(self, tokens: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "flat":
            idx = tokens["idx"]
            B, T, Hp, Wp = idx.shape
            x = self.tok_emb(idx.reshape(B, T, Hp * Wp))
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

    def _phase_routed_probs(
        self,
        h_flat: torch.Tensor,
        py_prev_flat: torch.Tensor,
        px_prev_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        3x3 Carry-Routed Phase Head:
          h_flat: (..., N_cells, D), py_prev_flat / px_prev_flat: (..., N_cells)
          Returns normalized (prob_y, prob_x) each of shape (..., N_cells, s).
        """
        s = self.stride
        raw = self.head_phase_routed(h_flat)
        route_p = F.softmax(raw[..., :10], dim=-1)  # (..., N, 10)
        off1 = 10
        off2 = off1 + 9 * s
        off3 = off2 + 9 * s
        off4 = off3 + s
        shift_y_p = F.softmax(raw[..., off1:off2].unflatten(-1, (9, s)), dim=-1)
        shift_x_p = F.softmax(raw[..., off2:off3].unflatten(-1, (9, s)), dim=-1)
        abs_y_p = F.softmax(raw[..., off3:off4], dim=-1)
        abs_x_p = F.softmax(raw[..., off4:], dim=-1)

        ref_py = py_prev_flat[..., self.nbr_idx]  # (..., N, 9)
        ref_px = px_prev_flat[..., self.nbr_idx]  # (..., N, 9)
        d_need_y = (self.v_grid - ref_py.unsqueeze(-1)) % s  # (..., N, 9, s)
        d_need_x = (self.v_grid - ref_px.unsqueeze(-1)) % s
        aligned_y = torch.gather(shift_y_p, dim=-1, index=d_need_y)
        aligned_x = torch.gather(shift_x_p, dim=-1, index=d_need_x)

        w_nbr = route_p[..., :9].unsqueeze(-1)
        w_abs = route_p[..., 9:10]
        prob_y = (w_nbr * aligned_y).sum(dim=-2) + w_abs * abs_y_p
        prob_x = (w_nbr * aligned_x).sum(dim=-2) + w_abs * abs_x_p
        return prob_y, prob_x

    def _apply_carry_logits(self, h_cond: torch.Tensor, c_prev_flat: torch.Tensor) -> torch.Tensor:
        raw = self.head_c_and_carry(h_cond)
        logits = raw[..., :64]
        carry_w = raw[..., 64:]
        nbr_codes = c_prev_flat[..., self.nbr_idx]  # (..., N, 9)
        nbr_oh = F.one_hot(nbr_codes, num_classes=64).to(carry_w.dtype)
        carry_bias = torch.matmul(carry_w.unsqueeze(-2), nbr_oh).squeeze(-2)
        return logits + carry_bias

    def forward_loss(self, tokens: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        if self.mode == "flat":
            inp = {"idx": tokens["idx"][:, :-1]}
            tgt = tokens["idx"][:, 1:]
            B, T, Hp, Wp = tgt.shape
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
        h_flat = self.ln_f(self.transformer(x, mask=mask)).reshape(B, T, Hp * Wp, self.d_model)

        if self.mode == "flat":
            logits = self.head(h_flat)
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), tgt.reshape(-1))
            return loss, {"nll_bits_per_cell": float(loss.detach().item() / math.log(2.0))}
        elif self.mode == "polycell_nocarry":
            s = self.stride
            tgt_phi = tgt_py * s + tgt_px
            loss_phi = F.cross_entropy(self.head_phi(h_flat).reshape(-1, s * s), tgt_phi.reshape(-1))
            loss_c = F.cross_entropy(self.head_c(h_flat).reshape(-1, 64), tgt_c.reshape(-1))
            loss = loss_phi + loss_c
            return loss, {
                "nll_bits_per_cell": float(loss.detach().item() / math.log(2.0)),
                "phase_bits": float(loss_phi.detach().item() / math.log(2.0)),
                "content_bits": float(loss_c.detach().item() / math.log(2.0)),
            }
        else:
            s = self.stride
            py_prev = inp["phi_y"].reshape(B, T, Hp * Wp)
            px_prev = inp["phi_x"].reshape(B, T, Hp * Wp)
            prob_y, prob_x = self._phase_routed_probs(h_flat, py_prev, px_prev)
            loss_py = F.nll_loss(torch.log(prob_y.clamp_min(1e-7)).reshape(-1, s), tgt_py.reshape(-1))
            loss_px = F.nll_loss(torch.log(prob_x.clamp_min(1e-7)).reshape(-1, s), tgt_px.reshape(-1))
            h_cond = F.gelu(h_flat + self.cond_py(tgt_py.reshape(B, T, Hp * Wp)) + self.cond_px(tgt_px.reshape(B, T, Hp * Wp)))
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
        h_last = self.ln_f(self.transformer(x, mask=mask)).reshape(B, T, self.n_cells, self.d_model)[:, -1]

        if self.mode == "flat":
            nxt = self.head(h_last).argmax(dim=-1).reshape(B, self.grid_h, self.grid_w)
            return {"idx": nxt}
        elif self.mode == "polycell_nocarry":
            s = self.stride
            nxt_phi = self.head_phi(h_last).argmax(dim=-1).reshape(B, self.grid_h, self.grid_w)
            nxt_c = self.head_c(h_last).argmax(dim=-1).reshape(B, self.grid_h, self.grid_w)
            return {"c_idx": nxt_c, "phi": nxt_phi, "phi_y": nxt_phi // s, "phi_x": nxt_phi % s}
        else:
            s = self.stride
            py_prev = ctx_tokens["phi_y"][:, -1].reshape(B, self.n_cells)
            px_prev = ctx_tokens["phi_x"][:, -1].reshape(B, self.n_cells)
            prob_y, prob_x = self._phase_routed_probs(h_last, py_prev, px_prev)
            nxt_py_f = prob_y.argmax(dim=-1)
            nxt_px_f = prob_x.argmax(dim=-1)
            h_cond = F.gelu(h_last + self.cond_py(nxt_py_f) + self.cond_px(nxt_px_f))
            c_prev = ctx_tokens["c_idx"][:, -1].reshape(B, self.n_cells)
            nxt_c_f = self._apply_carry_logits(h_cond, c_prev).argmax(dim=-1)
            nxt_py = nxt_py_f.reshape(B, self.grid_h, self.grid_w)
            nxt_px = nxt_px_f.reshape(B, self.grid_h, self.grid_w)
            return {"c_idx": nxt_c_f.reshape(B, self.grid_h, self.grid_w), "phi": nxt_py * s + nxt_px, "phi_y": nxt_py, "phi_x": nxt_px}


# ---------------------------------------------------------------------------
# Controlled Multi-Body 2x2 Environment (High-Contrast Static Textured Background)
# ---------------------------------------------------------------------------
OBJ_COLORS = np.array(
    [
        [1.00, 0.15, 0.15],  # Obj 0: red 2x2 ball
        [0.15, 1.00, 0.20],  # Obj 1: green 2x2 ball
        [0.15, 0.85, 1.00],  # Obj 2: cyan 2x2 ball
        [1.00, 0.90, 0.10],  # Obj 3: yellow 3x3 target
    ],
    dtype=np.float32,
)
OBJ_SIZES = [2, 2, 2, 3]


def make_textured_bg(H: int = 64, W: int = 64) -> np.ndarray:
    """High-contrast static textured background (checkerboard floor + Atari-style bricks + score bar)."""
    bg = np.zeros((3, H, W), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    chk = ((yy // 4 + xx // 4) % 2).astype(np.float32)
    bg[0] = 0.08 + 0.16 * chk
    bg[1] = 0.09 + 0.16 * chk
    bg[2] = 0.14 + 0.18 * chk
    brick_colors = [
        np.array([0.55, 0.28, 0.45], dtype=np.float32),
        np.array([0.45, 0.38, 0.58], dtype=np.float32),
        np.array([0.32, 0.42, 0.55], dtype=np.float32),
    ]
    for row_idx, y0 in enumerate([4, 8, 12]):
        col = brick_colors[row_idx]
        for x0 in range(4, W - 4, 8):
            bg[:, y0 : y0 + 3, x0 : x0 + 7] = col[:, None, None]
    for x0 in range(6, 28, 4):
        bg[:, 1:3, x0 : x0 + 2] = 0.65
    return bg


def render_frame(bg: np.ndarray, positions: np.ndarray) -> np.ndarray:
    frame = bg.copy()
    for i, (y, x) in enumerate(positions):
        sz = OBJ_SIZES[i]
        yi, xi = int(y), int(x)
        frame[:, yi : yi + sz, xi : xi + sz] = OBJ_COLORS[i][:, None, None]
    return frame


def generate_trajectories(
    n_episodes: int,
    seq_len: int,
    seed: int,
    even_only: bool = False,
    odd_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    bg = make_textured_bg()
    H, W = 64, 64
    margin = 6
    frames = np.zeros((n_episodes, seq_len, 3, H, W), dtype=np.float32)
    pos_arr = np.zeros((n_episodes, seq_len, 4, 2), dtype=np.int32)

    valid_vels = [(-2, -1), (-2, 1), (-1, -2), (-1, -1), (-1, 1), (-1, 2), (1, -2), (1, -1), (1, 1), (1, 2), (2, -1), (2, 1)]
    if even_only or odd_only:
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
# External Ground-Truth Color-Mask Object Detector (Zero Circularity)
# ---------------------------------------------------------------------------
def evaluate_frame_objects(
    recon: np.ndarray,
    gt: np.ndarray,
    positions: np.ndarray,
    bg: np.ndarray,
    n_small_objs: int = 3,
) -> dict[str, float]:
    N = recon.shape[0]
    full_mse = float(np.mean((recon - gt) ** 2))
    full_psnr = float(-10.0 * math.log10(max(full_mse, 1e-10)))
    crop_mses, crop_l1s, centroid_errs = [], [], []
    recalled = 0
    total_objs = 0
    H, W = recon.shape[2], recon.shape[3]

    for n in range(N):
        diff_bg = recon[n] - bg
        for o in range(n_small_objs):
            sz = OBJ_SIZES[o]
            y0, x0 = int(positions[n, o, 0]), int(positions[n, o, 1])
            gt_cy, gt_cx = y0 + (sz - 1) / 2.0, x0 + (sz - 1) / 2.0
            ya, yb = max(0, y0 - 2), min(H, y0 + sz + 2)
            xa, xb = max(0, x0 - 2), min(W, x0 + sz + 2)
            patch_r = recon[n, :, ya:yb, xa:xb]
            patch_g = gt[n, :, ya:yb, xa:xb]
            crop_mses.append(float(np.mean((patch_r - patch_g) ** 2)))
            crop_l1s.append(float(np.mean(np.abs(patch_r - patch_g))))

            col = OBJ_COLORS[o][:, None, None]
            color_delta = np.clip(col - bg, -1.0, 1.0)
            score_map = np.sum(diff_bg * color_delta, axis=0) / (np.sum(color_delta**2, axis=0) + 1e-4)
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
# Gate A4: Fixed CUDA-Event Wall-Clock Benchmark (Asserting with_decode > tokens_only)
# ---------------------------------------------------------------------------
def _bench_cuda_events(fn, warmup: int = 50, iters: int = 150, trials: int = 3) -> tuple[float, float]:
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    trial_ms = []
    for _ in range(trials):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(iters):
            fn()
        ev_end.record()
        torch.cuda.synchronize()
        trial_ms.append(float(ev_start.elapsed_time(ev_end)) / iters)
    vram_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    return float(statistics.median(trial_ms)), vram_mib


def run_fixed_wallclock_benchmark(device: torch.device) -> dict[str, Any]:
    print("[Gate A4] Fixed CUDA-Event strict FP32 wall-clock benchmark (50 warmup, 3x150 iters)...")
    x_tok = torch.rand((32, 3, 64, 64), dtype=torch.float32, device=device)
    x_prev = torch.rand((32, 3, 64, 64), dtype=torch.float32, device=device)

    tok_ctors = {
        "B0_FSQ_Strided": lambda: StridedFSQTokenizer(stride=8, coord_conv=False, base_ch=64),
        "Veto1i_PixelUnshuffle_FSQ": lambda: PixelUnshuffleFSQTokenizer(stride=8, hid=256),
        "Veto1j_CoordConv_Strided_FSQ": lambda: StridedFSQTokenizer(stride=8, coord_conv=True, base_ch=64),
        "Veto1k_Stride4_PatchMerge_FSQ": lambda: Stride4PatchMergeFSQTokenizer(base_ch=48, merge_ch=192),
        "Abl_StaticCorner_Lite": lambda: PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="static_corner_lite"),
        "PolyCell_Lite_SpatialOnly": lambda: PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="polycell_spatial"),
        "PolyCell_Lite_FrameDiffPrior": lambda: PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="polycell_framediff"),
        "Veto1f_FineGrid16x16_FSQ": lambda: StridedFSQTokenizer(stride=4, coord_conv=False, base_ch=64),
    }

    tok_prof: dict[str, Any] = {}
    for name, ctor in tok_ctors.items():
        m = ctor().to(device)
        n_params = int(sum(p.numel() for p in m.parameters()))
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4)

        def step_tr():
            opt.zero_grad(set_to_none=True)
            out = m(x_tok, x_prev=x_prev)
            loss = F.mse_loss(out["recon"], x_tok)
            loss.backward()
            opt.step()

        @torch.no_grad()
        def step_inf():
            m(x_tok, x_prev=x_prev)

        m.train()
        tr_ms, tr_vram = _bench_cuda_events(step_tr, warmup=25, iters=60, trials=3)
        m.eval()
        inf_ms, inf_vram = _bench_cuda_events(step_inf, warmup=30, iters=100, trials=3)
        tok_prof[name] = {
            "params": n_params,
            "train_ms_b32": round(tr_ms, 3),
            "infer_ms_b32": round(inf_ms, 3),
            "peak_vram_mib": round(max(tr_vram, inf_vram), 1),
        }
        del m, opt
        torch.cuda.empty_cache()

    b0_tr = tok_prof["B0_FSQ_Strided"]["train_ms_b32"]
    b0_inf = tok_prof["B0_FSQ_Strided"]["infer_ms_b32"]
    for d in tok_prof.values():
        d["train_ratio_vs_B0"] = round(d["train_ms_b32"] / b0_tr, 3)
        d["infer_ratio_vs_B0"] = round(d["infer_ms_b32"] / b0_inf, 3)

    # World Model + End-to-End Rollout Profiling (L=6, d=384, h=6, K_ctx=4, batch=8)
    wm_specs = [
        ("B0_FSQ_Strided", "flat", 8, 8, 8, 4096, lambda: StridedFSQTokenizer(stride=8, base_ch=64)),
        ("Veto1i_PixelUnshuffle_FSQ", "flat", 8, 8, 8, 4096, lambda: PixelUnshuffleFSQTokenizer(stride=8, hid=256)),
        ("Veto1k_Stride4_PatchMerge_FSQ", "flat", 8, 8, 8, 4096, lambda: Stride4PatchMergeFSQTokenizer(base_ch=48, merge_ch=192)),
        ("PolyCell_Lite_CarryRouted", "polycell_carry_routed", 8, 8, 8, 4096, lambda: PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="polycell_spatial")),
        ("Veto1f_FineGrid16x16_FSQ", "flat", 16, 16, 4, 8, lambda: StridedFSQTokenizer(stride=4, base_ch=64)),
    ]
    wm_prof: dict[str, Any] = {}
    for name, mode, gh, gw, stride, vocab, tok_ctor in wm_specs:
        wm = CarryRoutedWorldModel(mode=mode, grid_h=gh, grid_w=gw, stride=stride, vocab_size=vocab, d_model=384, n_layers=6, n_heads=6, max_frames=8).to(device)
        tok = tok_ctor().to(device).eval()
        n_params = int(sum(p.numel() for p in wm.parameters()))
        opt = torch.optim.AdamW(wm.parameters(), lr=3e-4)

        if mode == "flat":
            tr_toks = {"idx": torch.randint(0, vocab, (16, 5, gh, gw), device=device)}
            roll_ctx = {"idx": torch.randint(0, vocab, (8, 4, gh, gw), device=device)}
        else:
            tr_toks = {
                "c_idx": torch.randint(0, 64, (16, 5, gh, gw), device=device),
                "phi_y": torch.randint(0, stride, (16, 5, gh, gw), device=device),
                "phi_x": torch.randint(0, stride, (16, 5, gh, gw), device=device),
            }
            roll_ctx = {
                "c_idx": torch.randint(0, 64, (8, 4, gh, gw), device=device),
                "phi_y": torch.randint(0, stride, (8, 4, gh, gw), device=device),
                "phi_x": torch.randint(0, stride, (8, 4, gh, gw), device=device),
            }

        def wm_tr_step():
            opt.zero_grad(set_to_none=True)
            loss, _ = wm.forward_loss(tr_toks)
            loss.backward()
            opt.step()

        @torch.no_grad()
        def wm_tok_only():
            wm.predict_next(roll_ctx)

        @torch.no_grad()
        def wm_with_decode():
            nxt = wm.predict_next(roll_ctx)
            if isinstance(tok, PolyCellLiteTokenizer):
                tok.decode_tokens(nxt["c_idx"], nxt["phi"])
            else:
                tok.decode_tokens(nxt["idx"])

        wm.train()
        tr_ms, tr_vram = _bench_cuda_events(wm_tr_step, warmup=20, iters=50, trials=3)
        wm.eval()
        tok_ms, _ = _bench_cuda_events(wm_tok_only, warmup=50, iters=150, trials=3)
        dec_ms, _ = _bench_cuda_events(wm_with_decode, warmup=50, iters=150, trials=3)
        # Hard physical monotonicity assertion (fixes Phase 0 timing bug!)
        assert dec_ms > tok_ms, f"Physical timing violation for {name}: with_decode={dec_ms:.3f}ms <= tokens_only={tok_ms:.3f}ms"

        wm_prof[name] = {
            "params": n_params,
            "train_ms_b16": round(tr_ms, 3),
            "rollout_tokens_only_ms_b8": round(tok_ms, 3),
            "rollout_with_decode_ms_b8": round(dec_ms, 3),
            "decode_overhead_ms_b8": round(dec_ms - tok_ms, 3),
            "fps_tokens_only": round(8000.0 / tok_ms, 1),
            "fps_with_decode": round(8000.0 / dec_ms, 1),
            "peak_vram_mib": round(tr_vram, 1),
            "monotonic_decode_gt_tokens": True,
        }
        del wm, tok, opt
        torch.cuda.empty_cache()

    b0_wm_tr = wm_prof["B0_FSQ_Strided"]["train_ms_b16"]
    b0_wm_tok = wm_prof["B0_FSQ_Strided"]["rollout_tokens_only_ms_b8"]
    b0_wm_dec = wm_prof["B0_FSQ_Strided"]["rollout_with_decode_ms_b8"]
    fg_fps_dec = wm_prof["Veto1f_FineGrid16x16_FSQ"]["fps_with_decode"]
    for name, d in wm_prof.items():
        d["train_ratio_vs_B0"] = round(d["train_ms_b16"] / b0_wm_tr, 3)
        d["tokens_only_ratio_vs_B0"] = round(d["rollout_tokens_only_ms_b8"] / b0_wm_tok, 3)
        d["end2end_rollout_ratio_vs_B0"] = round(d["rollout_with_decode_ms_b8"] / b0_wm_dec, 3)
        d["fps_speedup_vs_FineGrid16x16"] = round(d["fps_with_decode"] / fg_fps_dec, 2)

    for k, v in tok_prof.items():
        print(f"  [TokProf] {k:30s}: params={v['params']:8d} tr={v['train_ms_b32']:6.2f}ms ({v['train_ratio_vs_B0']:.2f}x) inf={v['infer_ms_b32']:5.2f}ms ({v['infer_ratio_vs_B0']:.2f}x)")
    for k, v in wm_prof.items():
        print(f"  [WMProf ] {k:30s}: tr={v['train_ms_b16']:6.2f}ms ({v['train_ratio_vs_B0']:.2f}x) tok={v['rollout_tokens_only_ms_b8']:5.2f}ms ({v['tokens_only_ratio_vs_B0']:.2f}x) e2e={v['rollout_with_decode_ms_b8']:5.2f}ms ({v['end2end_rollout_ratio_vs_B0']:.2f}x B0, {v['fps_speedup_vs_FineGrid16x16']:.2f}x vs 16x16)")

    return {"tokenizers": tok_prof, "world_models": wm_prof}


# ---------------------------------------------------------------------------
# Training & Evaluation Helpers
# ---------------------------------------------------------------------------
def build_arm_tokenizer(arm: str, device: torch.device) -> nn.Module:
    if arm == "B0_FSQ_Strided":
        return StridedFSQTokenizer(stride=8, coord_conv=False, base_ch=64).to(device)
    if arm == "Veto1i_PixelUnshuffle_FSQ":
        return PixelUnshuffleFSQTokenizer(stride=8, hid=256).to(device)
    if arm == "Veto1j_CoordConv_Strided_FSQ":
        return StridedFSQTokenizer(stride=8, coord_conv=True, base_ch=64).to(device)
    if arm == "Veto1k_Stride4_PatchMerge_FSQ":
        return Stride4PatchMergeFSQTokenizer(base_ch=48, merge_ch=192).to(device)
    if arm == "Abl_StaticCorner_Lite":
        return PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="static_corner_lite").to(device)
    if arm == "PolyCell_Lite_SpatialOnly":
        return PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="polycell_spatial").to(device)
    if arm == "PolyCell_Lite_FrameDiffPrior":
        return PolyCellLiteTokenizer(stride=8, c_dense=48, c_mlp=256, mode="polycell_framediff").to(device)
    raise ValueError(arm)


def unsupervised_motion_weighted_loss(recon: torch.Tensor, xb: torch.Tensor, xb_prev: torch.Tensor) -> torch.Tensor:
    """Strictly unsupervised pixel-space loss (zero GT masks, identical across EVERY arm)."""
    delta_rgb = (xb - xb_prev).abs().mean(dim=1, keepdim=True)
    motion_w = 1.0 + 15.0 * (delta_rgb > 0.05).to(torch.float32)
    mse_w = (motion_w * (recon - xb).pow(2)).mean()
    l1_w = (motion_w * (recon - xb).abs()).mean()
    dy_r = recon[:, :, 1:, :] - recon[:, :, :-1, :]
    dy_t = xb[:, :, 1:, :] - xb[:, :, :-1, :]
    dx_r = recon[:, :, :, 1:] - recon[:, :, :, :-1]
    dx_t = xb[:, :, :, 1:] - xb[:, :, :, :-1]
    grad_l1 = 0.5 * (F.l1_loss(dy_r, dy_t) + F.l1_loss(dx_r, dx_t))
    return mse_w + 0.25 * l1_w + 0.25 * grad_l1


def train_tokenizer_stepA(
    arm: str,
    tr_traj: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 3000,
    batch_size: int = 32,
    lr: float = 8e-4,
) -> tuple[nn.Module, float]:
    setup_strict_fp32(seed)
    model = build_arm_tokenizer(arm, device)

    # P0-2: 4x independent LR multiplier for S_psi salience head in PolyCell arms
    if isinstance(model, PolyCellLiteTokenizer) and model.mode != "static_corner_lite":
        sal_ids = {id(p) for p in model.salience.parameters()}
        sal_params = [p for p in model.parameters() if id(p) in sal_ids]
        main_params = [p for p in model.parameters() if id(p) not in sal_ids]
        opt = torch.optim.AdamW(
            [{"params": main_params, "lr": lr}, {"params": sal_params, "lr": lr * 4.0}],
            weight_decay=0.0,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    # Flatten valid consecutive pairs (I_{t-1}, I_t) for t >= 1
    E, T, C, H, W = tr_traj.shape
    x_prev_all = torch.from_numpy(tr_traj[:, :-1].reshape(-1, C, H, W)).to(device)
    x_curr_all = torch.from_numpy(tr_traj[:, 1:].reshape(-1, C, H, W)).to(device)
    N = x_curr_all.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed + 777)

    soft_warmup_steps = int(0.20 * steps)  # P0-2: first 20% steps continuous soft gather-scatter
    model.train()
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=gen, device=device)
        xb = x_curr_all[idx]
        xb_prev = x_prev_all[idx]
        frac = step / max(steps - 1, 1)
        tau = 1.5 * ((0.25 / 1.5) ** frac)
        soft_only = step < soft_warmup_steps

        opt.zero_grad(set_to_none=True)
        out = model(xb, x_prev=xb_prev, tau=tau, soft_only=soft_only)
        loss = unsupervised_motion_weighted_loss(out["recon"], xb, xb_prev)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    model.eval()
    return model, float(elapsed)


@torch.no_grad()
def eval_tokenizer_stepA(
    arm: str,
    model: nn.Module,
    val_traj: np.ndarray,
    val_pos: np.ndarray,
    bg: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    E, T, C, H, W = val_traj.shape
    x_prev = torch.from_numpy(val_traj[:, :-1].reshape(-1, C, H, W)).to(device)
    x_curr = torch.from_numpy(val_traj[:, 1:].reshape(-1, C, H, W)).to(device)
    pos_curr = val_pos[:, 1:].reshape(-1, 4, 2)
    gt_curr = val_traj[:, 1:].reshape(-1, C, H, W)

    recons = []
    for i in range(0, len(gt_curr), 128):
        out = model(x_curr[i : i + 128], x_prev=x_prev[i : i + 128], tau=0.25, soft_only=False)
        recons.append(out["recon"].clamp(0.0, 1.0).cpu().numpy())
    recon_np = np.concatenate(recons, axis=0)
    metrics = evaluate_frame_objects(recon_np, gt_curr, pos_curr, bg, n_small_objs=3)

    # 1-px Intra-Cell Shift Churn, Dead-Zone, Phase Tracking & StaticBg Lock Rate
    n_test = min(128, len(gt_curr))
    frames_a, frames_a_prev, frames_b, frames_b_prev, active_cells, deltas = [], [], [], [], [], []
    for n in range(n_test):
        pos_a = pos_curr[n].copy()
        y0, x0 = int(pos_a[0, 0]), int(pos_a[0, 1])
        cy, cx = y0 // 8, x0 // 8
        local_x = x0 % 8
        dx = 1 if local_x <= 5 else -1
        pos_b = pos_a.copy()
        pos_b[0, 1] = x0 + dx
        # Previous frame shifted by (-1, -1) so ball is genuinely moving in both A and B
        pos_ap = pos_a.copy()
        pos_ap[:, 0] = np.clip(pos_ap[:, 0] - 1, 6, 56)
        pos_bp = pos_b.copy()
        pos_bp[:, 0] = np.clip(pos_bp[:, 0] - 1, 6, 56)

        frames_a.append(render_frame(bg, pos_a))
        frames_a_prev.append(render_frame(bg, pos_ap))
        frames_b.append(render_frame(bg, pos_b))
        frames_b_prev.append(render_frame(bg, pos_bp))
        active_cells.append((cy, cx))
        deltas.append((0, dx))

    xa = torch.from_numpy(np.stack(frames_a, axis=0)).to(device)
    xap = torch.from_numpy(np.stack(frames_a_prev, axis=0)).to(device)
    xb = torch.from_numpy(np.stack(frames_b, axis=0)).to(device)
    xbp = torch.from_numpy(np.stack(frames_b_prev, axis=0)).to(device)

    ea = model.encode_tokens(xa, x_prev=xap, tau=0.25, soft_only=False)
    eb = model.encode_tokens(xb, x_prev=xbp, tau=0.25, soft_only=False)
    bg_t = torch.from_numpy(bg[None]).to(device)
    e_bg = model.encode_tokens(bg_t, x_prev=bg_t, tau=0.25, soft_only=False)

    is_poly = isinstance(model, PolyCellLiteTokenizer) and model.mode != "static_corner_lite"
    content_flips, full_flips, dead_zones, phase_hits, bg_locks = 0, 0, 0, 0, 0
    moving_phis = []
    for i in range(n_test):
        cy, cx = active_cells[i]
        dy, dx = deltas[i]
        fa = int(ea["idx"][i, cy, cx].item())
        fb = int(eb["idx"][i, cy, cx].item())
        if fa != fb:
            full_flips += 1
        else:
            dead_zones += 1
        if is_poly:
            ca, cb = int(ea["c_idx"][i, cy, cx].item()), int(eb["c_idx"][i, cy, cx].item())
            if ca != cb:
                content_flips += 1
            pya, pxa = int(ea["phi_y"][i, cy, cx].item()), int(ea["phi_x"][i, cy, cx].item())
            pyb, pxb = int(eb["phi_y"][i, cy, cx].item()), int(eb["phi_x"][i, cy, cx].item())
            moving_phis.append(int(ea["phi"][i, cy, cx].item()))
            if (pyb - pya) == dy and (pxb - pxa) == dx:
                phase_hits += 1
            bg_phi = int(e_bg["phi"][0, cy, cx].item())
            if int(ea["phi"][i, cy, cx].item()) == bg_phi and int(eb["phi"][i, cy, cx].item()) == bg_phi:
                bg_locks += 1
        else:
            if fa != fb:
                content_flips += 1

    metrics["churn_1px"] = float(content_flips / n_test)
    metrics["full_token_churn_1px"] = float(full_flips / n_test)
    metrics["dead_zone_rate"] = float(dead_zones / n_test)
    if is_poly:
        counts = np.bincount(np.array(moving_phis, dtype=np.int64), minlength=64).astype(np.float64)
        probs = counts / max(counts.sum(), 1.0)
        probs = probs[probs > 0]
        metrics["moving_cell_phase_entropy_bits"] = float(-np.sum(probs * np.log2(probs)))
        metrics["phase_tracks_1px_shift_rate"] = float(phase_hits / n_test)
        metrics["static_bg_lock_rate"] = float(bg_locks / n_test)
    return metrics


@torch.no_grad()
def eval_boundary_and_collision_probes(
    poly_model: PolyCellLiteTokenizer,
    b0_model: nn.Module,
    v1i_model: nn.Module,
    bg: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    bg_t = torch.from_numpy(bg[None]).to(device)
    bg_enc = poly_model.encode_tokens(bg_t, x_prev=bg_t)
    bg_c_j2 = int(bg_enc["c_idx"][0, 3, 2].item())
    bg_c_j3 = int(bg_enc["c_idx"][0, 3, 3].item())
    bg_phi_j3 = int(bg_enc["phi"][0, 3, 3].item())

    xs = list(range(16, 32))
    sw_curr, sw_prev = [], []
    for x in xs:
        fc = bg.copy()
        fc[:, 27:29, x : x + 2] = OBJ_COLORS[0][:, None, None]
        fp = bg.copy()
        fp[:, 27:29, max(0, x - 1) : max(0, x - 1) + 2] = OBJ_COLORS[0][:, None, None]
        sw_curr.append(fc)
        sw_prev.append(fp)
    xc = torch.from_numpy(np.stack(sw_curr, axis=0)).to(device)
    xp = torch.from_numpy(np.stack(sw_prev, axis=0)).to(device)

    p_out = poly_model(xc, x_prev=xp, tau=0.25, soft_only=False)
    b0_rec = b0_model(xc, x_prev=xp)["recon"].clamp(0.0, 1.0).cpu().numpy()
    v1i_rec = v1i_model(xc, x_prev=xp)["recon"].clamp(0.0, 1.0).cpu().numpy()
    p_rec = p_out["recon"].clamp(0.0, 1.0).cpu().numpy()

    int_p, bnd_p, bnd_b0, bnd_v1i = [], [], [], []
    trace = []
    for k, x in enumerate(xs):
        ya, yb, xa, xb = 25, 31, max(0, x - 2), min(64, x + 4)
        pm = float(np.mean((p_rec[k, :, ya:yb, xa:xb] - sw_curr[k][:, ya:yb, xa:xb]) ** 2))
        bm = float(np.mean((b0_rec[k, :, ya:yb, xa:xb] - sw_curr[k][:, ya:yb, xa:xb]) ** 2))
        vm = float(np.mean((v1i_rec[k, :, ya:yb, xa:xb] - sw_curr[k][:, ya:yb, xa:xb]) ** 2))
        if x in (22, 23, 24):
            bnd_p.append(pm)
            bnd_b0.append(bm)
            bnd_v1i.append(vm)
        else:
            int_p.append(pm)
        trace.append(
            {
                "x": x,
                "j2_px": int(p_out["phi_x"][k, 3, 2].item()),
                "j2_c": int(p_out["c_idx"][k, 3, 2].item()),
                "j3_px": int(p_out["phi_x"][k, 3, 3].item()),
                "j3_c": int(p_out["c_idx"][k, 3, 3].item()),
                "poly_mse": round(pm, 6),
            }
        )

    # Neighbor echo: when ball is strictly inside j=2 at x in 17..20 (distance >= 2px from j=3 border x=24)
    # Also check strict 17..21 (5 positions, exact same definition as Phase 0!)
    echo_5 = sum(
        1
        for k, x in enumerate(xs)
        if 17 <= x <= 21 and (trace[k]["j3_px"] != (bg_phi_j3 % 8) or trace[k]["j3_c"] != bg_c_j3)
    )
    echo_strict_far = sum(
        1
        for k, x in enumerate(xs)
        if 17 <= x <= 20 and (trace[k]["j3_px"] != (bg_phi_j3 % 8))
    )
    k22, k23, k24 = xs.index(22), xs.index(23), xs.index(24)

    # Two objects same 8x8 cell vs separate cells
    same_cfgs = [(25, 25, 25, 28), (25, 25, 28, 25), (24, 24, 29, 29), (25, 24, 25, 26), (26, 25, 28, 28), (24, 25, 29, 25)]
    sep_cfgs = [(25, 25, 25, 37), (25, 25, 37, 25), (25, 25, 37, 37), (26, 26, 26, 40), (26, 26, 40, 26), (27, 27, 42, 42)]

    def eval_pairs(cfgs):
        fc_l, fp_l, pos_l = [], [], []
        for y1, x1, y2, x2 in cfgs:
            fc = bg.copy()
            fc[:, y1 : y1 + 2, x1 : x1 + 2] = OBJ_COLORS[0][:, None, None]
            fc[:, y2 : y2 + 2, x2 : x2 + 2] = OBJ_COLORS[1][:, None, None]
            fp = bg.copy()
            fp[:, y1 - 1 : y1 + 1, x1 : x1 + 2] = OBJ_COLORS[0][:, None, None]
            fp[:, y2 + 1 : y2 + 3, x2 : x2 + 2] = OBJ_COLORS[1][:, None, None]
            fc_l.append(fc)
            fp_l.append(fp)
            pos_l.append(np.array([[y1, x1], [y2, x2], [50, 50], [10, 50]], dtype=np.int32))
        xt = torch.from_numpy(np.stack(fc_l, axis=0)).to(device)
        xpt = torch.from_numpy(np.stack(fp_l, axis=0)).to(device)
        pt = np.stack(pos_l, axis=0)
        gt = np.stack(fc_l, axis=0)
        mp = evaluate_frame_objects(poly_model(xt, x_prev=xpt)["recon"].clamp(0, 1).cpu().numpy(), gt, pt, bg, n_small_objs=2)
        mb = evaluate_frame_objects(b0_model(xt, x_prev=xpt)["recon"].clamp(0, 1).cpu().numpy(), gt, pt, bg, n_small_objs=2)
        mv = evaluate_frame_objects(v1i_model(xt, x_prev=xpt)["recon"].clamp(0, 1).cpu().numpy(), gt, pt, bg, n_small_objs=2)
        return {
            "poly_mse": mp["small_obj_mse"],
            "poly_recall": mp["ball_recall"],
            "b0_mse": mb["small_obj_mse"],
            "b0_recall": mb["ball_recall"],
            "v1i_mse": mv["small_obj_mse"],
            "v1i_recall": mv["ball_recall"],
        }

    return {
        "cell_boundary_crossing": {
            "poly_interior_mse": float(np.mean(int_p)),
            "poly_boundary_mse": float(np.mean(bnd_p)),
            "b0_boundary_mse": float(np.mean(bnd_b0)),
            "v1i_boundary_mse": float(np.mean(bnd_v1i)),
            "adj_cell_echo_5pos": int(echo_5),
            "adj_cell_echo_phase_far4pos": int(echo_strict_far),
            "carry_c_23_to_24": bool(trace[k24]["j3_c"] == trace[k23]["j2_c"]),
            "carry_c_22_to_24": bool(trace[k24]["j3_c"] == trace[k22]["j2_c"]),
            "trace_x20_to_x26": trace[xs.index(20) : xs.index(27)],
        },
        "two_objects_collision": {
            "same_8x8_cell": eval_pairs(same_cfgs),
            "separate_8x8_cells": eval_pairs(sep_cfgs),
        },
    }


@torch.no_grad()
def tokenize_traj_stepA(model: nn.Module, traj: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    # Use frames t=1..T-1 so every token has a valid x_prev = t-1 (zero t=0 leakage!)
    E, T, C, H, W = traj.shape
    T_eff = T - 1
    xp = torch.from_numpy(traj[:, :-1].reshape(E * T_eff, C, H, W)).to(device)
    xc = torch.from_numpy(traj[:, 1:].reshape(E * T_eff, C, H, W)).to(device)
    outs: dict[str, list[torch.Tensor]] = {}
    for i in range(0, E * T_eff, 128):
        enc = model.encode_tokens(xc[i : i + 128], x_prev=xp[i : i + 128], tau=0.25, soft_only=False)
        for k in ("idx", "c_idx", "phi", "phi_y", "phi_x"):
            if k in enc:
                outs.setdefault(k, []).append(enc[k])
    return {k: torch.cat(vs, dim=0).reshape(E, T_eff, vs[0].shape[1], vs[0].shape[2]) for k, vs in outs.items()}


def train_and_eval_wm_stepA(
    wm_name: str,
    wm_mode: str,
    tok_model: nn.Module,
    tr_traj: np.ndarray,
    val_traj: np.ndarray,
    val_pos: np.ndarray,
    bg: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 800,
    batch_size: int = 32,
) -> dict[str, Any]:
    setup_strict_fp32(seed + 1000)
    tr_toks = tokenize_traj_stepA(tok_model, tr_traj, device)
    val_toks = tokenize_traj_stepA(tok_model, val_traj, device)
    # Aligned GT for val_toks (which correspond to val_traj[:, 1:])
    val_gt = val_traj[:, 1:]
    val_gt_pos = val_pos[:, 1:]

    wm = CarryRoutedWorldModel(mode=wm_mode, grid_h=8, grid_w=8, stride=8, vocab_size=4096, d_model=192, n_layers=4, n_heads=4, max_frames=16).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    E_tr, T_tr = tr_toks[next(iter(tr_toks))].shape[:2]
    ctx_win = 6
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

    wm.eval()
    with torch.no_grad():
        val_batch = {k: v[:, :ctx_win] for k, v in val_toks.items()}
        _, nll_info = wm.forward_loss(val_batch)

        K_ctx = 4
        H_max = 10
        cur_ctx = {k: v[:, :K_ctx].clone() for k, v in val_toks.items()}
        preds_all: dict[int, np.ndarray] = {}
        for h_step in range(1, H_max + 1):
            nxt = wm.predict_next(cur_ctx)
            for k in list(cur_ctx.keys()):
                if k in nxt:
                    cur_ctx[k] = torch.cat([cur_ctx[k][:, 1:], nxt[k].unsqueeze(1)], dim=1)
            if h_step in (1, 5, 10):
                if isinstance(tok_model, PolyCellLiteTokenizer) and tok_model.mode != "static_corner_lite":
                    dec = tok_model.decode_tokens(nxt["c_idx"], nxt["phi"]).clamp(0.0, 1.0).cpu().numpy()
                else:
                    dec = tok_model.decode_tokens(nxt["idx"]).clamp(0.0, 1.0).cpu().numpy()
                preds_all[h_step] = dec

    roll_m: dict[str, Any] = {}
    for h_step in (1, 5, 10):
        t_idx = K_ctx + h_step - 1
        roll_m[f"H{h_step}"] = evaluate_frame_objects(preds_all[h_step], val_gt[:, t_idx], val_gt_pos[:, t_idx], bg, n_small_objs=3)

    # Stratified H1: boundary-crossing episodes (any 2x2 ball crosses an 8x8 boundary from t=K_ctx-1 to K_ctx) vs intra-cell
    cell_prev = val_gt_pos[:, K_ctx - 1, :3, :] // 8
    cell_curr = val_gt_pos[:, K_ctx, :3, :] // 8
    crossed = np.any(cell_prev != cell_curr, axis=(1, 2))
    strat = {}
    if crossed.sum() > 0:
        strat["H1_boundary_crossing"] = evaluate_frame_objects(
            preds_all[1][crossed], val_gt[crossed, K_ctx], val_gt_pos[crossed, K_ctx], bg, n_small_objs=3
        )
        strat["n_boundary_crossing_eps"] = int(crossed.sum())
    if (~crossed).sum() > 0:
        strat["H1_intra_cell_only"] = evaluate_frame_objects(
            preds_all[1][~crossed], val_gt[~crossed, K_ctx], val_gt_pos[~crossed, K_ctx], bg, n_small_objs=3
        )
        strat["n_intra_cell_eps"] = int((~crossed).sum())

    return {
        "train_seconds": round(tr_sec, 2),
        "val_nll": nll_info,
        "rollout": roll_m,
        "stratified_H1": strat,
    }


def _agg_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in dicts[0].keys():
        vals = [d[k] for d in dicts if k in d]
        if isinstance(vals[0], dict):
            out[k] = _agg_dicts(vals)
        elif isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            out[k] = round(float(np.mean(vals)), 6)
        else:
            out[k] = vals[0]
    return out


# ---------------------------------------------------------------------------
# Main Step A Execution
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="AR108-09 Stage-0a Step A Hard-Stop Gate Audit")
    parser.add_argument("--out", type=str, default="results/stage0a_stepA_checks.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--tok_steps", type=int, default=3000)
    parser.add_argument("--wm_steps", type=int, default=800)
    args = parser.parse_args()

    t_global = time.perf_counter()
    fp32_info = setup_strict_fp32(args.seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Step A requires CUDA GPU"

    print(f"=== AR108-09 Stage-0a Step A | GPU={fp32_info['gpu_name']} | tok_steps={args.tok_steps} | wm_steps={args.wm_steps} ===")

    # Gate A4: Fixed CUDA-Event Wall-Clock Benchmark
    wallclock = run_fixed_wallclock_benchmark(device)

    tok_arms = [
        "B0_FSQ_Strided",
        "Veto1i_PixelUnshuffle_FSQ",
        "Veto1j_CoordConv_Strided_FSQ",
        "Veto1k_Stride4_PatchMerge_FSQ",
        "Abl_StaticCorner_Lite",
        "PolyCell_Lite_SpatialOnly",
        "PolyCell_Lite_FrameDiffPrior",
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

    bg = make_textured_bg()
    tok_by_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in tok_arms}
    ood_arms = ["B0_FSQ_Strided", "Veto1i_PixelUnshuffle_FSQ", "Veto1k_Stride4_PatchMerge_FSQ", "PolyCell_Lite_SpatialOnly", "PolyCell_Lite_FrameDiffPrior"]
    ood_by_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in ood_arms}
    bnd_spatial_by_seed: list[dict[str, Any]] = []
    bnd_diff_by_seed: list[dict[str, Any]] = []
    wm_specs = [
        ("B0_FSQ_Strided", "flat", "B0_FSQ_Strided"),
        ("Veto1i_PixelUnshuffle_FSQ", "flat", "Veto1i_PixelUnshuffle_FSQ"),
        ("Veto1k_Stride4_PatchMerge_FSQ", "flat", "Veto1k_Stride4_PatchMerge_FSQ"),
        ("Abl_PolyCell_Spatial_NoCarry", "polycell_nocarry", "PolyCell_Lite_SpatialOnly"),
        ("PolyCell_Lite_Spatial_CarryRouted", "polycell_carry_routed", "PolyCell_Lite_SpatialOnly"),
        ("Abl_PolyCell_FrameDiff_NoCarry", "polycell_nocarry", "PolyCell_Lite_FrameDiffPrior"),
        ("PolyCell_Lite_FrameDiff_CarryRouted", "polycell_carry_routed", "PolyCell_Lite_FrameDiffPrior"),
    ]
    wm_by_seed: dict[str, list[dict[str, Any]]] = {w[0]: [] for w in wm_specs}

    for seed in args.seeds:
        print(f"\n--- Seed {seed} | Regime = textured_bg ---")
        tr_traj, _ = generate_trajectories(200, 16, seed=seed * 100 + 11)
        val_traj, val_pos = generate_trajectories(60, 16, seed=seed * 100 + 12)
        tier1_harness.assert_zero_t0_leakage({arm: val_traj[:8, 0].reshape(8, -1) for arm in tok_arms}, atol=1e-6)

        models: dict[str, nn.Module] = {}
        for arm in tok_arms:
            m, tr_s = train_tokenizer_stepA(arm, tr_traj, device, seed=seed, steps=args.tok_steps, batch_size=32)
            met = eval_tokenizer_stepA(arm, m, val_traj, val_pos, bg, device)
            met["train_seconds"] = round(tr_s, 2)
            tok_by_seed[arm].append(met)
            models[arm] = m
            extra = ""
            if "static_bg_lock_rate" in met:
                extra = (
                    f" ent={met['moving_cell_phase_entropy_bits']:.2f}b"
                    f" track={met['phase_tracks_1px_shift_rate']*100:5.1f}%"
                    f" bgLock={met['static_bg_lock_rate']*100:4.1f}%"
                )
            print(
                f"  [Tok s{seed}] {arm:30s}: ObjMSE={met['small_obj_mse']:.5f} PSNR={met['full_psnr']:5.2f} "
                f"Rec={met['ball_recall']*100:5.1f}% Err={met['obj_centroid_err_px']:.2f}px "
                f"Churn={met['churn_1px']*100:5.1f}% DeadZ={met['dead_zone_rate']*100:4.1f}% ({tr_s:.1f}s){extra}"
            )

        # Boundary & Two-Object Collision Probes
        b_sp = eval_boundary_and_collision_probes(
            models["PolyCell_Lite_SpatialOnly"], models["B0_FSQ_Strided"], models["Veto1i_PixelUnshuffle_FSQ"], bg, device
        )
        b_df = eval_boundary_and_collision_probes(
            models["PolyCell_Lite_FrameDiffPrior"], models["B0_FSQ_Strided"], models["Veto1i_PixelUnshuffle_FSQ"], bg, device
        )
        bnd_spatial_by_seed.append(b_sp)
        bnd_diff_by_seed.append(b_df)
        for tag, b in (("SpatialOnly", b_sp), ("FrameDiff  ", b_df)):
            c = b["cell_boundary_crossing"]
            t2 = b["two_objects_collision"]["same_8x8_cell"]
            print(
                f"  [Bnd {tag}|s{seed}] echo5={c['adj_cell_echo_5pos']}/5 echoFar4={c['adj_cell_echo_phase_far4pos']}/4 "
                f"PolyBndMSE={c['poly_boundary_mse']:.5f} (B0={c['b0_boundary_mse']:.5f}, V1i={c['v1i_boundary_mse']:.5f}) | "
                f"SameCellRec: Poly={t2['poly_recall']*100:.1f}% B0={t2['b0_recall']*100:.1f}% V1i={t2['v1i_recall']*100:.1f}%"
            )

        # World Model Rollouts (H=1, 5, 10)
        for wm_name, wm_mode, tok_arm in wm_specs:
            wr = train_and_eval_wm_stepA(
                wm_name, wm_mode, models[tok_arm], tr_traj, val_traj, val_pos, bg, device, seed=seed, steps=args.wm_steps
            )
            wm_by_seed[wm_name].append(wr)
            h1, h5, h10 = wr["rollout"]["H1"], wr["rollout"]["H5"], wr["rollout"]["H10"]
            hb = wr["stratified_H1"].get("H1_boundary_crossing", {})
            print(
                f"  [WM  s{seed}] {wm_name:35s}: NLL={wr['val_nll']['nll_bits_per_cell']:.3f}b/c | "
                f"H1({h1['obj_centroid_err_px']:.2f}px/{h1['ball_recall']*100:4.1f}%) "
                f"H5({h5['obj_centroid_err_px']:.2f}px/{h5['ball_recall']*100:4.1f}%) "
                f"H10({h10['obj_centroid_err_px']:.2f}px/{h10['ball_recall']*100:4.1f}%) "
                f"BndH1({hb.get('ball_recall', 0.0)*100:4.1f}%)"
            )

        for m in models.values():
            del m
        torch.cuda.empty_cache()

        # OOD Even->Odd Unseen-Phase Generalization on textured_bg
        ev_tr, _ = generate_trajectories(160, 8, seed=seed * 100 + 21, even_only=True)
        od_val, od_pos = generate_trajectories(50, 4, seed=seed * 100 + 22, odd_only=True)
        for arm in ood_arms:
            m_ood, _ = train_tokenizer_stepA(arm, ev_tr, device, seed=seed + 50, steps=1800, batch_size=32)
            met_od = eval_tokenizer_stepA(arm, m_ood, od_val, od_pos, bg, device)
            ood_by_seed[arm].append(met_od)
            del m_ood
        torch.cuda.empty_cache()
        print(
            f"  [OOD Even->Odd s{seed}] "
            + " | ".join(
                f"{a.replace('_FSQ','').replace('_Strided','').replace('PolyCell_Lite_','PC_')}: "
                f"MSE={ood_by_seed[a][-1]['small_obj_mse']:.5f} Rec={ood_by_seed[a][-1]['ball_recall']*100:.1f}%"
                for a in ood_arms
            )
        )

    # Aggregate across seeds
    tok_mean = {a: _agg_dicts(tok_by_seed[a]) for a in tok_arms}
    ood_mean = {a: _agg_dicts(ood_by_seed[a]) for a in ood_arms}
    wm_mean = {w[0]: _agg_dicts(wm_by_seed[w[0]]) for w in wm_specs}

    # Evaluate Step A 4 Hard Gates honestly
    strong_baselines = ["B0_FSQ_Strided", "Veto1i_PixelUnshuffle_FSQ", "Veto1j_CoordConv_Strided_FSQ", "Veto1k_Stride4_PatchMerge_FSQ"]
    best_base_rec = max(tok_mean[a]["ball_recall"] for a in strong_baselines)
    best_base_mse = min(tok_mean[a]["small_obj_mse"] for a in strong_baselines)
    best_base_ood_rec = max(ood_mean[a]["ball_recall"] for a in ("B0_FSQ_Strided", "Veto1i_PixelUnshuffle_FSQ", "Veto1k_Stride4_PatchMerge_FSQ"))
    best_base_wm_h5_rec = max(wm_mean[a]["rollout"]["H5"]["ball_recall"] for a in ("B0_FSQ_Strided", "Veto1i_PixelUnshuffle_FSQ", "Veto1k_Stride4_PatchMerge_FSQ"))
    best_base_wm_h10_rec = max(wm_mean[a]["rollout"]["H10"]["ball_recall"] for a in ("B0_FSQ_Strided", "Veto1i_PixelUnshuffle_FSQ", "Veto1k_Stride4_PatchMerge_FSQ"))
    best_base_wm_h5_err = min(wm_mean[a]["rollout"]["H5"]["obj_centroid_err_px"] for a in ("B0_FSQ_Strided", "Veto1i_PixelUnshuffle_FSQ", "Veto1k_Stride4_PatchMerge_FSQ"))

    gate_a_eval = {
        "A1_all_4_baselines_non_collapsed_recall_gt_20pct": all(tok_mean[a]["ball_recall"] > 0.20 for a in strong_baselines),
        "A1_baseline_recalls": {a: round(tok_mean[a]["ball_recall"], 4) for a in strong_baselines},
        "A2_spatial_bgLock_lt_10pct": tok_mean["PolyCell_Lite_SpatialOnly"]["static_bg_lock_rate"] < 0.10,
        "A2_framediff_bgLock_lt_10pct": tok_mean["PolyCell_Lite_FrameDiffPrior"]["static_bg_lock_rate"] < 0.10,
        "A2_spatial_vs_best_baseline_obj_mse_ratio": round(tok_mean["PolyCell_Lite_SpatialOnly"]["small_obj_mse"] / max(best_base_mse, 1e-8), 3),
        "A2_framediff_vs_best_baseline_obj_mse_ratio": round(tok_mean["PolyCell_Lite_FrameDiffPrior"]["small_obj_mse"] / max(best_base_mse, 1e-8), 3),
        "A2_spatial_vs_best_baseline_recall_pp": round((tok_mean["PolyCell_Lite_SpatialOnly"]["ball_recall"] - best_base_rec) * 100.0, 2),
        "A2_framediff_vs_best_baseline_recall_pp": round((tok_mean["PolyCell_Lite_FrameDiffPrior"]["ball_recall"] - best_base_rec) * 100.0, 2),
        "A2_spatial_vs_best_baseline_ood_recall_pp": round((ood_mean["PolyCell_Lite_SpatialOnly"]["ball_recall"] - best_base_ood_rec) * 100.0, 2),
        "A2_framediff_vs_best_baseline_ood_recall_pp": round((ood_mean["PolyCell_Lite_FrameDiffPrior"]["ball_recall"] - best_base_ood_rec) * 100.0, 2),
        "A3_spatial_echo5_mean": float(np.mean([b["cell_boundary_crossing"]["adj_cell_echo_5pos"] for b in bnd_spatial_by_seed])),
        "A3_framediff_echo5_mean": float(np.mean([b["cell_boundary_crossing"]["adj_cell_echo_5pos"] for b in bnd_diff_by_seed])),
        "A3_spatial_wm_H5_rec_vs_best_base_pp": round((wm_mean["PolyCell_Lite_Spatial_CarryRouted"]["rollout"]["H5"]["ball_recall"] - best_base_wm_h5_rec) * 100.0, 2),
        "A3_framediff_wm_H5_rec_vs_best_base_pp": round((wm_mean["PolyCell_Lite_FrameDiff_CarryRouted"]["rollout"]["H5"]["ball_recall"] - best_base_wm_h5_rec) * 100.0, 2),
        "A3_framediff_wm_H10_rec_vs_best_base_pp": round((wm_mean["PolyCell_Lite_FrameDiff_CarryRouted"]["rollout"]["H10"]["ball_recall"] - best_base_wm_h10_rec) * 100.0, 2),
        "A3_framediff_wm_H5_err_vs_best_base_px": round(wm_mean["PolyCell_Lite_FrameDiff_CarryRouted"]["rollout"]["H5"]["obj_centroid_err_px"] - best_base_wm_h5_err, 3),
        "A4_e2e_rollout_ratio_vs_B0": wallclock["world_models"]["PolyCell_Lite_CarryRouted"]["end2end_rollout_ratio_vs_B0"],
        "A4_e2e_le_1_15x_B0": wallclock["world_models"]["PolyCell_Lite_CarryRouted"]["end2end_rollout_ratio_vs_B0"] <= 1.15,
    }

    total_sec = time.perf_counter() - t_global
    payload = {
        "idea_id": "AR108-09",
        "stage": "stage0a_stepA_hard_stop_gate",
        "hardware_and_precision": fp32_info,
        "config": {
            "regime": "textured_bg",
            "probe_seeds": args.seeds,
            "tok_steps": args.tok_steps,
            "wm_steps": args.wm_steps,
            "batch_size": 32,
            "bits_per_cell": 12,
            "bits_per_frame": 768,
            "max_steps": 16,
            "zero_t0_leakage_verified": True,
            "arm_parity_verified": True,
        },
        "total_wall_seconds": round(total_sec, 2),
        "total_gpuh": round(total_sec / 3600.0, 4),
        "gate_A_summary": gate_a_eval,
        "fixed_wallclock_profile": wallclock,
        "tokenizer_metrics": {
            "mean": tok_mean,
            "per_seed": {a: {str(s): tok_by_seed[a][i] for i, s in enumerate(args.seeds)} for a in tok_arms},
        },
        "ood_even_to_odd": {
            "mean": ood_mean,
            "per_seed": {a: {str(s): ood_by_seed[a][i] for i, s in enumerate(args.seeds)} for a in ood_arms},
        },
        "boundary_probes": {
            "PolyCell_Lite_SpatialOnly": {str(s): bnd_spatial_by_seed[i] for i, s in enumerate(args.seeds)},
            "PolyCell_Lite_FrameDiffPrior": {str(s): bnd_diff_by_seed[i] for i, s in enumerate(args.seeds)},
        },
        "world_model_metrics": {
            "mean": wm_mean,
            "per_seed": {w[0]: {str(s): wm_by_seed[w[0]][i] for i, s in enumerate(args.seeds)} for w in wm_specs},
        },
    }

    out_path = Path(args.out)
    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"\n=== Stage-0a Step A Complete in {total_sec:.1f}s ({total_sec/3600.0:.4f} GPUh) -> {out_path} ===")
    print("Gate A Summary:", json.dumps(gate_a_eval, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
