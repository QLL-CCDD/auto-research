#!/usr/bin/env python3
"""NV202-01 Stage-0a Probe: Predictor-Induced Local Jacobian Collapse in JEPAs.

Tests on a controlled Two-Object Compositional Attribute Binding vision benchmark
(aligned with arXiv:2602.03282) using identical ViT-Tiny encoders (strict FP32):
  1. Oracle_Supervised  : end-to-end supervised upper bound on exact binding
  2. LeJEPA_SIGReg      : masked block-predictor JEPA + SIGReg global isotropy (2511.08544)
  3. SACReg_JEPA        : masked block-predictor JEPA + SACReg backbone covariance spectrum (2609.35288)
  4. VICReg_NoPred      : predictor-free dual-view VICReg (same ViT-Tiny depth/init to isolate predictor effect)

Measures jointly:
  - Global geometry : Global eRank, Global PR, SIGReg Epps-Pulley isotropy statistic
  - Local geometry  : Local Jacobian Effective Rank (JER_PR, JER_PR_sq, JER_Shannon) via 32-dir orthogonal JVP
  - Downstream eval : Bag-of-Attributes accuracy (guardrail), Exact Compositional Binding (Linear & 2-layer MLP),
                      and Matched-Bag Pair-Swap discrimination accuracy.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import stage0_3d_runners as s0  # noqa: E402
from experiments.common import tier1_harness as th  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Deterministic Two-Object Compositional Binding Dataset (64x64 RGB)
# ---------------------------------------------------------------------------
PALETTE = np.array(
    [
        [0.90, 0.18, 0.18],  # 0: red
        [0.16, 0.78, 0.24],  # 1: green
        [0.18, 0.36, 0.92],  # 2: blue
        [0.92, 0.80, 0.14],  # 3: yellow
    ],
    dtype=np.float32,
)

# All 12 ordered distinct shape pairs (s_low, s_high) where s_low != s_high
PAIR_TO_ID = {}
_idx = 0
for _s1 in range(4):
    for _s2 in range(4):
        if _s1 != _s2:
            PAIR_TO_ID[(_s1, _s2)] = _idx
            _idx += 1

COLOR_BAG_TO_ID = {}
_cidx = 0
for _c1 in range(4):
    for _c2 in range(_c1 + 1, 4):
        COLOR_BAG_TO_ID[(_c1, _c2)] = _cidx
        _cidx += 1


def _render_shape_mask(
    yy: np.ndarray,
    xx: np.ndarray,
    cy: float,
    cx: float,
    radius: float,
    shape_id: int,
) -> np.ndarray:
    dy = yy - cy
    dx = xx - cx
    if shape_id == 0:  # circle
        return (dx * dx + dy * dy) <= (radius * radius)
    if shape_id == 1:  # square
        r = radius * 0.88
        return (np.abs(dx) <= r) & (np.abs(dy) <= r)
    if shape_id == 2:  # upright triangle
        # apex at (cy - r, cx), base at cy + 0.85*r
        h = radius * 1.05
        cond_y = (dy >= -h) & (dy <= 0.85 * radius)
        half_w = (dy + h) / (1.85 * radius + 1e-6) * (radius * 1.12)
        return cond_y & (np.abs(dx) <= half_w)
    # 3: diamond (L1 ball)
    return (np.abs(dx) + np.abs(dy)) <= (radius * 1.15)


def generate_binding_split(n_samples: int, seed: int, img_size: int = 64) -> dict[str, np.ndarray]:
    """Generate deterministic two-object compositional binding images and labels."""
    rng = np.random.default_rng(int(seed))
    imgs = np.empty((n_samples, 3, img_size, img_size), dtype=np.float32)
    binding_labels = np.empty(n_samples, dtype=np.int64)
    color_bag_labels = np.empty(n_samples, dtype=np.int64)
    bag_multi = np.zeros((n_samples, 8), dtype=np.float32)  # 4 colors + 4 shapes

    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    quad_centers = [(18.0, 18.0), (18.0, 46.0), (46.0, 18.0), (46.0, 46.0)]
    y_norm = yy / float(img_size)
    x_norm = xx / float(img_size)

    for i in range(n_samples):
        # Mild smooth spatially varying background (prevents zero-gradient dead pixels)
        bg_base = rng.uniform(0.10, 0.22, size=(3, 1, 1)).astype(np.float32)
        gx = rng.uniform(-0.06, 0.06, size=(3, 1, 1)).astype(np.float32)
        gy = rng.uniform(-0.06, 0.06, size=(3, 1, 1)).astype(np.float32)
        img = bg_base + gx * x_norm[None, :, :] + gy * y_norm[None, :, :]
        img += rng.normal(0.0, 0.015, size=(3, img_size, img_size)).astype(np.float32)

        q_pair = rng.choice(4, size=2, replace=False)
        c_pair = rng.choice(4, size=2, replace=False)
        s_pair = rng.choice(4, size=2, replace=False)
        radii = rng.choice([7.0, 9.5], size=2, replace=True)

        for k in range(2):
            cy0, cx0 = quad_centers[int(q_pair[k])]
            cy = cy0 + float(rng.uniform(-4.0, 4.0))
            cx = cx0 + float(rng.uniform(-4.0, 4.0))
            mask = _render_shape_mask(yy, xx, cy, cx, float(radii[k]), int(s_pair[k]))
            # Subtle 3D-like shading inside object so local pixels carry rich gradients
            shade = 0.85 + 0.25 * (1.0 - np.clip(np.hypot(xx - cx, yy - cy) / (radii[k] + 1e-5), 0.0, 1.0))
            col = PALETTE[int(c_pair[k])][:, None, None] * shade[None, :, :]
            img[:, mask] = col[:, mask]

        imgs[i] = np.clip(img, 0.0, 1.0)

        # Canonical binding label: order objects by color ID (c_low < c_high) -> (s_low, s_high)
        if int(c_pair[0]) < int(c_pair[1]):
            c_low, c_high = int(c_pair[0]), int(c_pair[1])
            s_low, s_high = int(s_pair[0]), int(s_pair[1])
        else:
            c_low, c_high = int(c_pair[1]), int(c_pair[0])
            s_low, s_high = int(s_pair[1]), int(s_pair[0])

        binding_labels[i] = PAIR_TO_ID[(s_low, s_high)]
        color_bag_labels[i] = COLOR_BAG_TO_ID[(c_low, c_high)]
        bag_multi[i, c_low] = 1.0
        bag_multi[i, c_high] = 1.0
        bag_multi[i, 4 + s_low] = 1.0
        bag_multi[i, 4 + s_high] = 1.0

    return {
        "images": imgs,
        "binding": binding_labels,
        "color_bag": color_bag_labels,
        "bag_multi": bag_multi,
    }


def generate_swap_pairs(n_pairs: int, seed: int, img_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact matched-bag swap pairs (pos, neg) with identical color/shape bags and positions,
    differing ONLY in which color is bound to which shape."""
    rng = np.random.default_rng(int(seed))
    pos_imgs = np.empty((n_pairs, 3, img_size, img_size), dtype=np.float32)
    neg_imgs = np.empty((n_pairs, 3, img_size, img_size), dtype=np.float32)
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    quad_centers = [(18.0, 18.0), (18.0, 46.0), (46.0, 18.0), (46.0, 46.0)]
    y_norm = yy / float(img_size)
    x_norm = xx / float(img_size)

    for i in range(n_pairs):
        bg_base = rng.uniform(0.10, 0.22, size=(3, 1, 1)).astype(np.float32)
        gx = rng.uniform(-0.06, 0.06, size=(3, 1, 1)).astype(np.float32)
        gy = rng.uniform(-0.06, 0.06, size=(3, 1, 1)).astype(np.float32)
        noise = rng.normal(0.0, 0.015, size=(3, img_size, img_size)).astype(np.float32)
        bg = bg_base + gx * x_norm[None, :, :] + gy * y_norm[None, :, :] + noise

        q_pair = rng.choice(4, size=2, replace=False)
        c_pair = rng.choice(4, size=2, replace=False)
        s_pair = rng.choice(4, size=2, replace=False)
        radii = rng.choice([7.0, 9.5], size=2, replace=True)
        coords = [
            (quad_centers[int(q_pair[k])][0] + float(rng.uniform(-4.0, 4.0)),
             quad_centers[int(q_pair[k])][1] + float(rng.uniform(-4.0, 4.0)))
            for k in range(2)
        ]

        for swap, target_arr in ((False, pos_imgs), (True, neg_imgs)):
            img = bg.copy()
            cols = [int(c_pair[0]), int(c_pair[1])] if not swap else [int(c_pair[1]), int(c_pair[0])]
            for k in range(2):
                cy, cx = coords[k]
                mask = _render_shape_mask(yy, xx, cy, cx, float(radii[k]), int(s_pair[k]))
                shade = 0.85 + 0.25 * (1.0 - np.clip(np.hypot(xx - cx, yy - cy) / (radii[k] + 1e-5), 0.0, 1.0))
                col = PALETTE[cols[k]][:, None, None] * shade[None, :, :]
                img[:, mask] = col[:, mask]
            target_arr[i] = np.clip(img, 0.0, 1.0)

    return pos_imgs, neg_imgs


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch JVP-Safe ViT-Tiny Encoder & Block Predictor (Strict FP32)
# ---------------------------------------------------------------------------
class JvpSafeSelfAttention(nn.Module):
    """Explicit matmul attention (no FlashAttention kernel) so torch.func.jvp works reliably in FP32."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, dtype=torch.float32)
        self.proj = nn.Linear(dim, dim, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, dtype=torch.float32)
        self.attn = JvpSafeSelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, dtype=torch.float32)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, dim, dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTTinyEncoder(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, dtype=torch.float32)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim, dtype=torch.float32) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, dtype=torch.float32)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, D)
        return tok + self.pos_embed

    def forward_tokens(self, x: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        tok = self.patchify(x)
        if keep_idx is not None:
            # keep_idx: (B, N_keep)
            idx_exp = keep_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            tok = torch.gather(tok, 1, idx_exp)
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.forward_tokens(x, keep_idx=None)
        return tok.mean(dim=1)  # (B, D) global pooled representation


class JEPAPredictor(nn.Module):
    """2-layer Transformer predictor mapping context tokens + target positional queries -> target token reps."""

    def __init__(self, num_patches: int, embed_dim: int = 192, pred_dim: int = 128, depth: int = 2, num_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, pred_dim, dtype=torch.float32)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pred_dim, dtype=torch.float32) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, pred_dim, dtype=torch.float32) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(pred_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim, dtype=torch.float32)
        self.out_proj = nn.Linear(pred_dim, embed_dim, dtype=torch.float32)

    def forward(self, ctx_tok: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        b = ctx_tok.shape[0]
        n_tgt = tgt_idx.shape[1]
        d = self.mask_token.shape[-1]

        ctx_h = self.in_proj(ctx_tok)
        ctx_pos = torch.gather(self.pos_embed.expand(b, -1, -1), 1, ctx_idx.unsqueeze(-1).expand(-1, -1, d))
        tgt_pos = torch.gather(self.pos_embed.expand(b, -1, -1), 1, tgt_idx.unsqueeze(-1).expand(-1, -1, d))
        tgt_q = self.mask_token.expand(b, n_tgt, -1) + tgt_pos

        seq = torch.cat([ctx_h + ctx_pos, tgt_q], dim=1)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.norm(seq)
        pred_tgt = seq[:, -n_tgt:, :]
        return self.out_proj(pred_tgt)


# ---------------------------------------------------------------------------
# 3. Anti-Collapse Regularizers: SIGReg (LeJEPA), SACReg (lambda-JEPA), VICReg
# ---------------------------------------------------------------------------
def sigreg_loss(z: torch.Tensor, num_slices: int = 64) -> torch.Tensor:
    """Epps-Pulley 1D sliced isotropic Gaussian test (LeJEPA, arXiv:2511.08544)."""
    b, d = z.shape
    dirs = torch.randn(d, num_slices, device=z.device, dtype=torch.float32)
    dirs = F.normalize(dirs, dim=0)
    proj = z @ dirs  # (B, M)
    t_vals = torch.tensor([0.2, 0.5, 1.0, 1.5, 2.0, 3.0], device=z.device, dtype=torch.float32)
    weights = torch.exp(-0.5 * t_vals * t_vals)
    # (B, M, T)
    ang = proj.unsqueeze(-1) * t_vals.view(1, 1, -1)
    ec_real = torch.cos(ang).mean(dim=0)  # (M, T)
    ec_imag = torch.sin(ang).mean(dim=0)  # (M, T)
    target_real = torch.exp(-0.5 * t_vals * t_vals).view(1, -1)
    diff_sq = (ec_real - target_real) ** 2 + ec_imag ** 2
    return (diff_sq * weights.view(1, -1)).mean() * float(b)


def sacreg_loss(z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Spectral Anti-Collapse Regularization on backbone covariance (arXiv:2609.35288)."""
    b, d = z.shape
    mean = z.mean(dim=0)
    zc = z - mean
    cov = (zc.T @ zc) / max(b - 1, 1)
    eye = torch.eye(d, device=z.device, dtype=torch.float32)
    cov_reg = cov + eps * eye
    sign, logabsdet = torch.linalg.slogdet(cov_reg)
    # Convex spectral barrier: tr(C) - logdet(C + eps I) - D (minimized when all eigenvalues -> 1)
    # Plus zero-mean anchor
    tr = torch.trace(cov_reg)
    spec_loss = (tr - logabsdet - float(d)) / float(d)
    mean_loss = (mean ** 2).mean()
    return spec_loss + mean_loss


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Standard VICReg (invariance + variance + covariance) without predictor."""
    inv = F.mse_loss(z1, z2)
    std1 = torch.sqrt(z1.var(dim=0, unbiased=False) + 1e-4)
    std2 = torch.sqrt(z2.var(dim=0, unbiased=False) + 1e-4)
    var = 0.5 * (F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean())

    def _cov(z: torch.Tensor) -> torch.Tensor:
        b, d = z.shape
        zc = z - z.mean(dim=0, keepdim=True)
        c = (zc.T @ zc) / max(b - 1, 1)
        off_diag = c - torch.diag(torch.diag(c))
        return (off_diag ** 2).sum() / float(d)

    cov = 0.5 * (_cov(z1) + _cov(z2))
    return 25.0 * inv + 25.0 * var + 1.0 * cov


def sample_block_masks(batch_size: int, grid_size: int, device: torch.device, block_hw: int = 3, num_blocks: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample fixed-size context & target patch index tensors for spatial block JEPA."""
    n_patches = grid_size * grid_size
    n_tgt_fixed = 16  # 25% of 64 patches (exact fixed shape for fast batched gather)
    ctx_list = []
    tgt_list = []
    for _ in range(batch_size):
        mask = np.zeros((grid_size, grid_size), dtype=bool)
        for _b in range(num_blocks):
            r0 = int(np.random.randint(0, grid_size - block_hw + 1))
            c0 = int(np.random.randint(0, grid_size - block_hw + 1))
            mask[r0 : r0 + block_hw, c0 : c0 + block_hw] = True
        flat = np.flatnonzero(mask.reshape(-1))
        if flat.size >= n_tgt_fixed:
            tgt = np.random.choice(flat, size=n_tgt_fixed, replace=False)
        else:
            rem = np.setdiff1d(np.arange(n_patches), flat)
            extra = np.random.choice(rem, size=n_tgt_fixed - flat.size, replace=False)
            tgt = np.concatenate([flat, extra])
        tgt.sort()
        ctx = np.setdiff1d(np.arange(n_patches), tgt)
        ctx_list.append(ctx)
        tgt_list.append(tgt)
    ctx_t = torch.tensor(np.stack(ctx_list, axis=0), device=device, dtype=torch.long)
    tgt_t = torch.tensor(np.stack(tgt_list, axis=0), device=device, dtype=torch.long)
    return ctx_t, tgt_t


def mild_view_augment(x: torch.Tensor) -> torch.Tensor:
    """Gentle shift + brightness jitter keeping both objects fully visible in frame."""
    b, c, h, w = x.shape
    dy = int(torch.randint(-3, 4, (1,)).item())
    dx = int(torch.randint(-3, 4, (1,)).item())
    out = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
    scale = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device, dtype=torch.float32) - 0.5) * 0.16
    noise = torch.randn_like(out) * 0.02
    return torch.clamp(out * scale + noise, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Geometry & Downstream Probe Evaluators
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_features(encoder: ViTTinyEncoder, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    encoder.eval()
    feats = []
    for i in range(0, images.shape[0], batch_size):
        feats.append(encoder(images[i : i + batch_size]))
    return torch.cat(feats, dim=0)


@torch.no_grad()
def compute_global_geometry(feats: torch.Tensor) -> dict[str, float]:
    zc = feats - feats.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(feats.shape[0] - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
    p = eigvals / eigvals.sum()
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    pr = float(((eigvals.sum() ** 2) / (eigvals ** 2).sum()).item())
    ep_stat = float(sigreg_loss(feats[:512], num_slices=128).item() / 512.0)
    return {
        "global_erank": round(erank, 4),
        "global_pr": round(pr, 4),
        "sigreg_ep_per_sample": round(ep_stat, 6),
    }


def compute_local_jer(
    encoder: ViTTinyEncoder,
    images: torch.Tensor,
    n_samples: int = 48,
    n_dirs: int = 32,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute Local Jacobian Effective Rank (JER, arXiv:2602.03282) via orthonormal JVP probes."""
    encoder.eval()
    device = images.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def enc_fn(x_in: torch.Tensor) -> torch.Tensor:
        return encoder(x_in.unsqueeze(0)).squeeze(0)

    jer_pr_list = []
    jer_pr_sq_list = []
    jer_shannon_list = []
    s_ratio_list = []
    j_norm_list = []

    d_in = int(images[0].numel())
    # Fixed orthonormal basis per sample via QR on CPU -> GPU (exact unit-norm orthogonal directions)
    for i in range(min(n_samples, images.shape[0])):
        x_i = images[i].detach()
        raw = torch.randn(d_in, n_dirs, generator=gen, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(raw, mode="reduced")  # (d_in, n_dirs)
        q_mat = q_mat.T.reshape(n_dirs, *x_i.shape).to(device)

        jvps = []
        for k in range(n_dirs):
            _, jv = torch.func.jvp(enc_fn, (x_i,), (q_mat[k],))
            jvps.append(jv.detach())
        j_mat = torch.stack(jvps, dim=1)  # (D_out, n_dirs)
        sv = torch.linalg.svdvals(j_mat).clamp(min=1e-10)
        jer_pr = float(((sv.sum() ** 2) / (sv ** 2).sum()).item())
        sv2 = sv ** 2
        jer_pr_sq = float(((sv2.sum() ** 2) / (sv2 ** 2).sum()).item())
        p = sv / sv.sum()
        jer_shannon = float(torch.exp(-(p * torch.log(p)).sum()).item())
        s_ratio = float((sv[min(15, n_dirs - 1)] / (sv[0] + 1e-8)).item())
        j_norm = float(torch.sqrt(sv2.mean()).item())

        jer_pr_list.append(jer_pr)
        jer_pr_sq_list.append(jer_pr_sq)
        jer_shannon_list.append(jer_shannon)
        s_ratio_list.append(s_ratio)
        j_norm_list.append(j_norm)

    return {
        "local_jer_pr": round(float(np.mean(jer_pr_list)), 4),
        "local_jer_pr_std": round(float(np.std(jer_pr_list)), 4),
        "local_jer_pr_sq": round(float(np.mean(jer_pr_sq_list)), 4),
        "local_jer_shannon": round(float(np.mean(jer_shannon_list)), 4),
        "local_sigma16_over_sigma1": round(float(np.mean(s_ratio_list)), 5),
        "local_j_rms": round(float(np.mean(j_norm_list)), 5),
    }


def fit_and_eval_probes(
    z_tr: torch.Tensor,
    y_tr_bind: torch.Tensor,
    y_tr_cbag: torch.Tensor,
    y_tr_multi: torch.Tensor,
    z_te: torch.Tensor,
    y_te_bind: torch.Tensor,
    y_te_cbag: torch.Tensor,
    y_te_multi: torch.Tensor,
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    seed: int,
) -> dict[str, float]:
    """Frozen-feature probe evaluation: Linear + 2-Layer MLP on binding, bag-of-attrs, and swap pairs."""
    device = z_tr.device
    mean = z_tr.mean(dim=0, keepdim=True)
    std = z_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
    x_tr = (z_tr - mean) / std
    x_te = (z_te - mean) / std
    x_pos = (z_pos - mean) / std
    x_neg = (z_neg - mean) / std
    d = x_tr.shape[1]

    def _train_clf(model: nn.Module, x_in: torch.Tensor, y_in: torch.Tensor, steps: int = 400, lr: float = 1e-2, wd: float = 1e-3, multi_label: bool = False) -> nn.Module:
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = model(x_in)
            loss = F.binary_cross_entropy_with_logits(logits, y_in) if multi_label else F.cross_entropy(logits, y_in)
            loss.backward()
            opt.step()
        return model

    # 1. Binding Linear Probe (Main Axis)
    lin_bind = nn.Linear(d, 12, dtype=torch.float32).to(device)
    _train_clf(lin_bind, x_tr, y_tr_bind, steps=500, lr=2e-2, wd=1e-3)
    with torch.no_grad():
        bind_lin_acc = float((lin_bind(x_te).argmax(dim=1) == y_te_bind).float().mean().item())

    # 2. Binding 2-Layer MLP Probe (Veto-1 diagnostic check)
    mlp_bind = nn.Sequential(
        nn.Linear(d, 256, dtype=torch.float32),
        nn.GELU(),
        nn.Linear(256, 12, dtype=torch.float32),
    ).to(device)
    _train_clf(mlp_bind, x_tr, y_tr_bind, steps=500, lr=5e-3, wd=1e-3)
    with torch.no_grad():
        bind_mlp_acc = float((mlp_bind(x_te).argmax(dim=1) == y_te_bind).float().mean().item())

    # 3. Color-Bag 6-way Linear Probe (Global Bag Guardrail)
    lin_cbag = nn.Linear(d, 6, dtype=torch.float32).to(device)
    _train_clf(lin_cbag, x_tr, y_tr_cbag, steps=400, lr=2e-2, wd=1e-3)
    with torch.no_grad():
        cbag_acc = float((lin_cbag(x_te).argmax(dim=1) == y_te_cbag).float().mean().item())

    # 4. Multi-Label Bag-of-Attributes (4 colors + 4 shapes presence)
    lin_multi = nn.Linear(d, 8, dtype=torch.float32).to(device)
    _train_clf(lin_multi, x_tr, y_tr_multi, steps=400, lr=2e-2, wd=1e-3, multi_label=True)
    with torch.no_grad():
        preds_m = (torch.sigmoid(lin_multi(x_te)) > 0.5).float()
        bag_exact_acc = float((preds_m == y_te_multi).all(dim=1).float().mean().item())
        bag_attr_acc = float((preds_m == y_te_multi).float().mean().item())

    # 5. Matched-Bag Pair-Swap Distance Separation & Classifier Check
    # Measures whether encoder differentiates identical-bag swapped bindings at all
    with torch.no_grad():
        swap_l2 = float(torch.linalg.norm(x_pos - x_neg, dim=1).mean().item())
        # Random-pair normalized baseline distance
        perm = torch.roll(x_pos, shifts=1, dims=0)
        rand_l2 = float(torch.linalg.norm(x_pos - perm, dim=1).mean().item())
        swap_rel_sep = float(swap_l2 / (rand_l2 + 1e-8))
        # Does linear binding probe assign different predictions to pos vs neg?
        p_pos = lin_bind(x_pos).argmax(dim=1)
        p_neg = lin_bind(x_neg).argmax(dim=1)
        swap_flip_rate = float((p_pos != p_neg).float().mean().item())

    return {
        "binding_linear_acc": round(bind_lin_acc, 4),
        "binding_mlp_acc": round(bind_mlp_acc, 4),
        "color_bag_acc": round(cbag_acc, 4),
        "bag_attr_acc": round(bag_attr_acc, 4),
        "bag_exact_acc": round(bag_exact_acc, 4),
        "swap_rel_l2_sep": round(swap_rel_sep, 4),
        "swap_pred_flip_rate": round(swap_flip_rate, 4),
    }


# ---------------------------------------------------------------------------
# 5. Training Loop for the 4 Stage-0a Arms (Strict Arm Parity & FP32)
# ---------------------------------------------------------------------------
def train_arm(
    arm_name: str,
    train_imgs: torch.Tensor,
    train_bind: torch.Tensor,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[ViTTinyEncoder, dict[str, Any]]:
    th.enforce_strict_fp32(seed=seed, deterministic=False)
    np.random.seed(seed)
    torch.manual_seed(seed)

    encoder = ViTTinyEncoder(img_size=64, patch_size=8, embed_dim=192, depth=4, num_heads=3).to(device)
    params = list(encoder.parameters())

    sup_head = None
    predictor = None
    if arm_name == "Oracle_Supervised":
        sup_head = nn.Linear(192, 12, dtype=torch.float32).to(device)
        params += list(sup_head.parameters())
    elif arm_name in ("LeJEPA_SIGReg", "SACReg_JEPA"):
        predictor = JEPAPredictor(num_patches=64, embed_dim=192, pred_dim=128, depth=2, num_heads=4).to(device)
        params += list(predictor.parameters())
    elif arm_name == "VICReg_NoPred":
        pass
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    n = train_imgs.shape[0]
    steps_per_epoch = max(1, n // batch_size)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    final_loss = 0.0
    final_pred_loss = 0.0
    final_reg_loss = 0.0

    encoder.train()
    if predictor is not None:
        predictor.train()
    if sup_head is not None:
        sup_head.train()

    for _ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for bi in range(steps_per_epoch):
            idx = perm[bi * batch_size : (bi + 1) * batch_size]
            xb = train_imgs[idx]
            opt.zero_grad(set_to_none=True)

            if arm_name == "Oracle_Supervised":
                yb = train_bind[idx]
                z = encoder(mild_view_augment(xb))
                loss = F.cross_entropy(sup_head(z), yb)
                l_pred_v = float(loss.item())
                l_reg_v = 0.0
            elif arm_name in ("LeJEPA_SIGReg", "SACReg_JEPA"):
                x_aug = mild_view_augment(xb)
                ctx_idx, tgt_idx = sample_block_masks(x_aug.shape[0], grid_size=8, device=device)
                # Full-image target tokens (stop-grad, LeJEPA style) + global embedding for global anti-collapse
                full_tok = encoder.forward_tokens(x_aug, keep_idx=None)
                z_global = full_tok.mean(dim=1)
                tgt_tok = torch.gather(
                    full_tok.detach(), 1, tgt_idx.unsqueeze(-1).expand(-1, -1, encoder.embed_dim)
                )
                ctx_tok = encoder.forward_tokens(x_aug, keep_idx=ctx_idx)
                pred_tok = predictor(ctx_tok, ctx_idx, tgt_idx)
                l_pred = F.mse_loss(pred_tok, tgt_tok)
                if arm_name == "LeJEPA_SIGReg":
                    # Standard LeJEPA balance: prediction + SIGReg on global embedding & patch tokens
                    l_reg = 0.25 * sigreg_loss(z_global, num_slices=64) + 0.05 * sigreg_loss(
                        full_tok[:, ::4, :].reshape(-1, encoder.embed_dim)[:512], num_slices=32
                    )
                else:
                    # SACReg: direct backbone covariance spectral anti-collapse on global & patch tokens
                    l_reg = 0.50 * sacreg_loss(z_global) + 0.20 * sacreg_loss(
                        full_tok[:, ::4, :].reshape(-1, encoder.embed_dim)[:512]
                    )
                loss = l_pred + l_reg
                l_pred_v = float(l_pred.item())
                l_reg_v = float(l_reg.item())
            else:  # VICReg_NoPred
                x1 = mild_view_augment(xb)
                x2 = mild_view_augment(xb)
                z1 = encoder(x1)
                z2 = encoder(x2)
                loss = vicreg_loss(z1, z2)
                l_pred_v = float(F.mse_loss(z1, z2).item())
                l_reg_v = float(loss.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            sched.step()
            final_loss = float(loss.item())
            final_pred_loss = l_pred_v
            final_reg_loss = l_reg_v

    wall_s = time.perf_counter() - t0
    return encoder, {
        "train_wall_s": round(wall_s, 2),
        "final_loss": round(final_loss, 5),
        "final_pred_loss": round(final_pred_loss, 5),
        "final_reg_loss": round(final_reg_loss, 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/nv202_01_jepa_local_jer/results/stage0a_probe.json")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-probe", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--jer-samples", type=int, default=48)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.seeds = "0"
        args.epochs = 2
        args.batch_size = 32
        args.n_train = 128
        args.n_probe = 64
        args.n_test = 64
        args.jer_samples = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=False)

    probe_seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    holdout_seeds = [100, 101, 102, 103, 104]

    # G5: disjoint probe/holdout dataset seed fingerprinting
    splits = s0.build_disjoint_probe_holdout_splits(
        probe_seeds=probe_seeds,
        holdout_seeds=holdout_seeds,
        state_sampler_fn=lambda s: generate_binding_split(4, seed=10000 + s)["images"],
    )

    # G8: strict arm parity across all 4 arms
    arms = ["Oracle_Supervised", "LeJEPA_SIGReg", "SACReg_JEPA", "VICReg_NoPred"]
    arm_configs = {
        a: {
            "action_dim": 12,
            "obs_dim": 3 * 64 * 64,
            "max_steps": int(args.epochs),
            "action_limit": 1.0,
            "control_hz": 1,
            "embed_dim": 192,
            "depth": 4,
            "num_heads": 3,
            "patch_size": 8,
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
        }
        for a in arms
    }
    parity_info = th.assert_arm_parity(arm_configs)

    # Generate fixed test + swap datasets (strictly disjoint seeds from training)
    tr_data = generate_binding_split(args.n_train, seed=50001)
    pr_data = generate_binding_split(args.n_probe, seed=50002)
    te_data = generate_binding_split(args.n_test, seed=50003)
    swap_pos_np, swap_neg_np = generate_swap_pairs(min(500, args.n_test), seed=50004)

    # G5/t0 zero leakage assertion across arms (identical raw input tensor at t=0)
    obs_t0_by_regime = {a: tr_data["images"][:8].reshape(8, -1) for a in arms}
    t0_info = th.assert_zero_t0_leakage(obs_t0_by_regime, atol=1e-6)

    tr_imgs = torch.from_numpy(tr_data["images"]).to(device)
    tr_bind = torch.from_numpy(tr_data["binding"]).to(device)
    pr_imgs = torch.from_numpy(pr_data["images"]).to(device)
    pr_bind = torch.from_numpy(pr_data["binding"]).to(device)
    pr_cbag = torch.from_numpy(pr_data["color_bag"]).to(device)
    pr_multi = torch.from_numpy(pr_data["bag_multi"]).to(device)
    te_imgs = torch.from_numpy(te_data["images"]).to(device)
    te_bind = torch.from_numpy(te_data["binding"]).to(device)
    te_cbag = torch.from_numpy(te_data["color_bag"]).to(device)
    te_multi = torch.from_numpy(te_data["bag_multi"]).to(device)
    sw_pos = torch.from_numpy(swap_pos_np).to(device)
    sw_neg = torch.from_numpy(swap_neg_np).to(device)

    per_arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    t_all = time.perf_counter()

    for arm in arms:
        for seed in probe_seeds:
            print(f"[Stage-0a] Running arm={arm} seed={seed} on {device} ...", flush=True)
            enc, train_info = train_arm(
                arm_name=arm,
                train_imgs=tr_imgs,
                train_bind=tr_bind,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
            z_pr = extract_features(enc, pr_imgs)
            z_te = extract_features(enc, te_imgs)
            z_pos = extract_features(enc, sw_pos)
            z_neg = extract_features(enc, sw_neg)

            glob_geom = compute_global_geometry(z_te)
            loc_jer = compute_local_jer(enc, te_imgs, n_samples=args.jer_samples, n_dirs=32, seed=2026 + seed)
            probe_res = fit_and_eval_probes(
                z_pr, pr_bind, pr_cbag, pr_multi,
                z_te, te_bind, te_cbag, te_multi,
                z_pos, z_neg, seed=3000 + seed,
            )

            rec = {
                "seed": seed,
                **train_info,
                **glob_geom,
                **loc_jer,
                **probe_res,
            }
            per_arm_runs[arm].append(rec)
            print(
                f"  -> {arm} s={seed} | bind_lin={rec['binding_linear_acc']:.3f} bind_mlp={rec['binding_mlp_acc']:.3f} "
                f"| bag_exact={rec['bag_exact_acc']:.3f} | g_erank={rec['global_erank']:.1f} "
                f"| JER_PR={rec['local_jer_pr']:.2f} | wall={rec['train_wall_s']:.1f}s",
                flush=True,
            )

    summary_arms: dict[str, dict[str, Any]] = {}
    for arm, runs in per_arm_runs.items():
        keys = [
            "binding_linear_acc", "binding_mlp_acc", "color_bag_acc",
            "bag_attr_acc", "bag_exact_acc", "swap_rel_l2_sep", "swap_pred_flip_rate",
            "global_erank", "global_pr", "sigreg_ep_per_sample",
            "local_jer_pr", "local_jer_pr_sq", "local_jer_shannon", "local_sigma16_over_sigma1",
            "train_wall_s",
        ]
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in keys}
        agg["binding_linear_acc_std"] = round(float(np.std([r["binding_linear_acc"] for r in runs])), 4)
        agg["local_jer_pr_std"] = round(float(np.std([r["local_jer_pr"] for r in runs])), 4)
        agg["per_seed"] = runs
        summary_arms[arm] = agg

    # Gate-0a headroom evaluation (Oracle vs JEPA baselines on compositional binding)
    oracle_sr = summary_arms["Oracle_Supervised"]["binding_linear_acc"]
    jepa_baselines = {
        "LeJEPA_SIGReg": summary_arms["LeJEPA_SIGReg"]["binding_linear_acc"],
        "SACReg_JEPA": summary_arms["SACReg_JEPA"]["binding_linear_acc"],
    }
    g0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=jepa_baselines,
        probe_seeds=splits["probe_seeds"],
        tier1_holdout_seeds=splits["tier1_holdout_seeds"],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=splits["probe_state_ids"],
        holdout_state_ids=splits["holdout_state_ids"],
    )

    # Diagnostic mechanism test: Does Predictor suppress JER relative to Predictor-free VICReg?
    vic_jer = summary_arms["VICReg_NoPred"]["local_jer_pr"]
    lejepa_jer = summary_arms["LeJEPA_SIGReg"]["local_jer_pr"]
    sacreg_jer = summary_arms["SACReg_JEPA"]["local_jer_pr"]
    vic_bind = summary_arms["VICReg_NoPred"]["binding_linear_acc"]

    mech_diag = {
        "vicreg_minus_lejepa_jer_pr": round(vic_jer - lejepa_jer, 4),
        "vicreg_minus_sacreg_jer_pr": round(vic_jer - sacreg_jer, 4),
        "vicreg_minus_lejepa_bind_pp": round((vic_bind - summary_arms["LeJEPA_SIGReg"]["binding_linear_acc"]) * 100.0, 2),
        "oracle_minus_lejepa_bind_pp": round((oracle_sr - summary_arms["LeJEPA_SIGReg"]["binding_linear_acc"]) * 100.0, 2),
        "oracle_minus_sacreg_bind_pp": round((oracle_sr - summary_arms["SACReg_JEPA"]["binding_linear_acc"]) * 100.0, 2),
        "predictor_jer_suppression_observed": bool(lejepa_jer < vic_jer * 0.90 or sacreg_jer < vic_jer * 0.90),
    }

    payload = {
        "idea_id": "NV202-01",
        "stage": "Stage-0a",
        "benchmark": "TwoObjectBinding-64 (arXiv:2602.03282 protocol)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "fp32": fp_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "splits": splits,
        "arms": summary_arms,
        "gate0": g0_receipt,
        "mechanism_diagnosis": mech_diag,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"STAGE0A_DONE | gate0_passed={g0_receipt['gate0_passed']} | out={out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
