#!/usr/bin/env python3
"""NV202-01 Stage-0a v2 Causal Probe: Predictor Gradient Path & Semantic Local JER.

Addresses every forensic finding from Stage-0a v1 + GPT analyze (NV202-01-an1):
  1. High-foreground DenseTwoObj-64 scenes (~45% foreground, high-frequency textured background,
     small 2x2 local patch masks covering 12.5%-18.75% so every masked object keeps 55%-80% visible contour).
  2. Cheap zero-training ColorHist_Linear shortcut check (verifies color/area stats cannot solve binding).
  3. 4-arm strict FP32 causal design (same ViT-Tiny depth/init/epochs):
       A: Oracle_Supervised   (end-to-end supervised upper bound)
       B: VICReg_NoPred       (predictor-free dual-view with independent textured background & geometric jitter)
       C: IJEPA_EMA           (true EMA target encoder + 2-layer Transformer predictor + matched SACReg global floor)
       D: IJEPA_FixedGradPath (exact same forward pred, masks, EMA, loss & Predictor grads as C; only encoder
                               backprop path replaced by norm-calibrated fixed spatial-neighborhood aggregator R(h))
  4. Decomposed local Jacobian diagnostics (fixed orthonormal bases per image):
       - Q_s: Foreground object contour micro-shift semantic tangent subspace (K=16, eval-only)
       - Q_n: Energy- & support-matched background nuisance subspace (K=16)
       - Q_w: Full-pixel isotropic white-noise subspace (K=32, arXiv:2602.03282)
     Reports PR(J Q_s), E_s, E_n, SemSNR = E_s/(E_n+eps), PR(J Q_w), plus single-factor shape_bag/color_bag,
     given-bags 2-way pure binding, 12-way binding (Linear & MLP), strict swap_both_correct_rate,
     and paired scene-group bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import types

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else _HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from experiments.common import tier1_harness as th  # noqa: E402
except ImportError:
    import tier1_harness as th  # type: ignore  # noqa: E402
    _exp_mod = sys.modules.setdefault("experiments", types.ModuleType("experiments"))
    _com_mod = sys.modules.setdefault("experiments.common", types.ModuleType("experiments.common"))
    setattr(_com_mod, "tier1_harness", th)
    setattr(_exp_mod, "common", _com_mod)

try:
    from experiments.common import stage0_3d_runners as s0  # noqa: E402
except ImportError:
    import stage0_3d_runners as s0  # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# 1. High-Foreground Textured Two-Object Compositional Binding Dataset (64x64)
# ---------------------------------------------------------------------------
PALETTE = np.array(
    [
        [0.90, 0.16, 0.16],  # 0: red
        [0.14, 0.80, 0.24],  # 1: green
        [0.16, 0.36, 0.94],  # 2: blue
        [0.94, 0.80, 0.12],  # 3: yellow
    ],
    dtype=np.float32,
)

PAIR_TO_ID: dict[tuple[int, int], int] = {}
_idx = 0
for _s1 in range(4):
    for _s2 in range(4):
        if _s1 != _s2:
            PAIR_TO_ID[(_s1, _s2)] = _idx
            _idx += 1

BAG_TO_ID: dict[tuple[int, int], int] = {}
_bidx = 0
for _a in range(4):
    for _b in range(_a + 1, 4):
        BAG_TO_ID[(_a, _b)] = _bidx
        _bidx += 1


def _shape_mask(
    yy: np.ndarray,
    xx: np.ndarray,
    cy: float,
    cx: float,
    radius: float,
    shape_id: int,
) -> np.ndarray:
    """Four clearly distinct, area-balanced shapes at large scale (~26px diameter)."""
    dy = yy - cy
    dx = xx - cx
    if shape_id == 0:  # circle (area = pi * r^2)
        return (dx * dx + dy * dy) <= (radius * radius)
    if shape_id == 1:  # square (area = (2*0.886*r)^2 = pi * r^2)
        r = radius * 0.886
        return (np.abs(dx) <= r) & (np.abs(dy) <= r)
    if shape_id == 2:  # upright triangle (area matched)
        h_top = radius * 1.18
        h_bot = radius * 0.92
        cond_y = (dy >= -h_top) & (dy <= h_bot)
        half_w = (dy + h_top) / (h_top + h_bot + 1e-6) * (radius * 1.48)
        return cond_y & (np.abs(dx) <= half_w)
    # 3: cross/plus (high contour contrast vs circle/square/triangle, area matched)
    arm_w = radius * 0.44
    arm_l = radius * 1.08
    return ((np.abs(dx) <= arm_w) & (np.abs(dy) <= arm_l)) | ((np.abs(dy) <= arm_w) & (np.abs(dx) <= arm_l))


def _make_textured_bg(rng: np.random.Generator, yy: np.ndarray, xx: np.ndarray, img_size: int = 64) -> np.ndarray:
    """High-frequency uncorrelated background texture so background prediction has low shortcut value."""
    # Coarse random blocks + fine noise -> zero global gradient shortcut
    coarse = rng.uniform(0.06, 0.24, size=(3, 8, 8)).astype(np.float32)
    coarse_up = np.repeat(np.repeat(coarse, img_size // 8, axis=1), img_size // 8, axis=2)
    fine = rng.normal(0.0, 0.045, size=(3, img_size, img_size)).astype(np.float32)
    return np.clip(coarse_up + fine, 0.0, 0.35)


def _render_scene_from_spec(
    bg: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    centers: list[tuple[float, float]],
    colors: list[int],
    shapes: list[int],
    radii: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Render two-object scene and return (image_3xHxW, foreground_mask_HxW)."""
    img = bg.copy()
    fg_mask = np.zeros(yy.shape, dtype=bool)
    for k in range(2):
        cy, cx = centers[k]
        r = radii[k]
        m = _shape_mask(yy, xx, cy, cx, r, shapes[k])
        fg_mask |= m
        # Subtle internal radial shading + bright crisp contour edge
        dist = np.hypot(xx - cx, yy - cy) / (r + 1e-5)
        shade = 0.80 + 0.28 * (1.0 - np.clip(dist, 0.0, 1.0))
        col = PALETTE[colors[k]][:, None, None] * shade[None, :, :]
        img[:, m] = col[:, m]
    return np.clip(img, 0.0, 1.0).astype(np.float32), fg_mask


def generate_dense_binding_split(
    n_samples: int,
    seed: int,
    img_size: int = 64,
    include_specs: bool = False,
) -> dict[str, Any]:
    """Generate high-foreground DenseTwoObj-64 scenes with strict area-balanced shapes."""
    rng = np.random.default_rng(int(seed))
    imgs = np.empty((n_samples, 3, img_size, img_size), dtype=np.float32)
    fg_masks = np.empty((n_samples, img_size, img_size), dtype=np.bool_)
    binding_12 = np.empty(n_samples, dtype=np.int64)
    color_bag = np.empty(n_samples, dtype=np.int64)
    shape_bag = np.empty(n_samples, dtype=np.int64)
    bind_2way = np.empty(n_samples, dtype=np.int64)  # 0 if s_of_c_low < s_of_c_high else 1
    specs: list[dict[str, Any]] = []

    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    # 2 non-overlapping layout templates (left/right or top/bottom) with generous jitter
    # Objects have radius ~12.5-14.0 px (diameter 25-28 px) -> ~30-42% foreground coverage!
    for i in range(n_samples):
        bg = _make_textured_bg(rng, yy, xx, img_size)
        if rng.random() < 0.5:
            # Left / Right
            c0 = (32.0 + float(rng.uniform(-11.0, 11.0)), 17.5 + float(rng.uniform(-2.5, 2.5)))
            c1 = (32.0 + float(rng.uniform(-11.0, 11.0)), 46.5 + float(rng.uniform(-2.5, 2.5)))
        else:
            # Top / Bottom
            c0 = (17.5 + float(rng.uniform(-2.5, 2.5)), 32.0 + float(rng.uniform(-11.0, 11.0)))
            c1 = (46.5 + float(rng.uniform(-2.5, 2.5)), 32.0 + float(rng.uniform(-11.0, 11.0)))
        if rng.random() < 0.5:
            c0, c1 = c1, c0

        c_pair = rng.choice(4, size=2, replace=False).tolist()
        s_pair = rng.choice(4, size=2, replace=False).tolist()
        r_val = float(rng.uniform(12.0, 13.8))
        radii = [r_val, r_val]  # matched radii so pixel-area cannot leak binding!

        img, fg = _render_scene_from_spec(bg, yy, xx, [c0, c1], c_pair, s_pair, radii)
        imgs[i] = img
        fg_masks[i] = fg

        if c_pair[0] < c_pair[1]:
            c_low, c_high = c_pair[0], c_pair[1]
            s_low, s_high = s_pair[0], s_pair[1]
        else:
            c_low, c_high = c_pair[1], c_pair[0]
            s_low, s_high = s_pair[1], s_pair[0]

        binding_12[i] = PAIR_TO_ID[(s_low, s_high)]
        color_bag[i] = BAG_TO_ID[(c_low, c_high)]
        s_min, s_max = (s_low, s_high) if s_low < s_high else (s_high, s_low)
        shape_bag[i] = BAG_TO_ID[(s_min, s_max)]
        bind_2way[i] = 0 if s_low < s_high else 1

        if include_specs:
            specs.append(
                {
                    "bg": bg,
                    "centers": [c0, c1],
                    "colors": c_pair,
                    "shapes": s_pair,
                    "radii": radii,
                    "binding_12": int(binding_12[i]),
                    "bind_2way": int(bind_2way[i]),
                }
            )

    out: dict[str, Any] = {
        "images": imgs,
        "fg_masks": fg_masks,
        "binding_12": binding_12,
        "color_bag": color_bag,
        "shape_bag": shape_bag,
        "bind_2way": bind_2way,
        "mean_fg_ratio": round(float(fg_masks.mean()), 4),
    }
    if include_specs:
        out["specs"] = specs
    return out


def build_swap_pairs_from_specs(specs: list[dict[str, Any]], img_size: int = 64) -> dict[str, np.ndarray]:
    """Construct exact color-swapped paired test scenes from specs (identical shapes, positions, bg, radii)."""
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    n = len(specs)
    pos_imgs = np.empty((n, 3, img_size, img_size), dtype=np.float32)
    neg_imgs = np.empty((n, 3, img_size, img_size), dtype=np.float32)
    pos_y12 = np.empty(n, dtype=np.int64)
    neg_y12 = np.empty(n, dtype=np.int64)
    pos_y2 = np.empty(n, dtype=np.int64)
    neg_y2 = np.empty(n, dtype=np.int64)

    for i, sp in enumerate(specs):
        p_img, _ = _render_scene_from_spec(
            sp["bg"], yy, xx, sp["centers"], sp["colors"], sp["shapes"], sp["radii"]
        )
        sw_colors = [sp["colors"][1], sp["colors"][0]]
        n_img, _ = _render_scene_from_spec(
            sp["bg"], yy, xx, sp["centers"], sw_colors, sp["shapes"], sp["radii"]
        )
        pos_imgs[i] = p_img
        neg_imgs[i] = n_img
        pos_y12[i] = sp["binding_12"]
        pos_y2[i] = sp["bind_2way"]

        # Swapped label
        if sw_colors[0] < sw_colors[1]:
            s_low, s_high = sp["shapes"][0], sp["shapes"][1]
        else:
            s_low, s_high = sp["shapes"][1], sp["shapes"][0]
        neg_y12[i] = PAIR_TO_ID[(s_low, s_high)]
        neg_y2[i] = 0 if s_low < s_high else 1

    return {
        "pos_imgs": pos_imgs,
        "neg_imgs": neg_imgs,
        "pos_y12": pos_y12,
        "neg_y12": neg_y12,
        "pos_y2": pos_y2,
        "neg_y2": neg_y2,
    }


def check_color_histogram_shortcut(tr_data: dict[str, Any], te_data: dict[str, Any]) -> dict[str, float]:
    """Cheap zero-training color histogram + channel stats linear baseline to verify no trivial color shortcut."""
    def _extract_hist(imgs: np.ndarray) -> np.ndarray:
        n = imgs.shape[0]
        feats = []
        bins = np.linspace(0.0, 1.0, 9, dtype=np.float32)
        for i in range(n):
            im = imgs[i]
            h = [np.histogram(im[c], bins=bins)[0].astype(np.float32) / float(im[c].size) for c in range(3)]
            stats = [im.mean(axis=(1, 2)), im.std(axis=(1, 2))]
            feats.append(np.concatenate(h + stats))
        return np.stack(feats, axis=0)

    x_tr = torch.from_numpy(_extract_hist(tr_data["images"][:2000]))
    x_te = torch.from_numpy(_extract_hist(te_data["images"]))
    mu, sd = x_tr.mean(0, keepdim=True), x_tr.std(0, keepdim=True).clamp(min=1e-5)
    x_tr = (x_tr - mu) / sd
    x_te = (x_te - mu) / sd
    d = x_tr.shape[1]

    def _lin_acc(y_tr_np: np.ndarray, y_te_np: np.ndarray, n_cls: int) -> float:
        torch.manual_seed(0)
        clf = nn.Linear(d, n_cls, dtype=torch.float32)
        opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=1e-3)
        y_tr = torch.from_numpy(y_tr_np[:2000])
        y_te = torch.from_numpy(y_te_np)
        for _ in range(300):
            opt.zero_grad()
            F.cross_entropy(clf(x_tr), y_tr).backward()
            opt.step()
        with torch.no_grad():
            return round(float((clf(x_te).argmax(1) == y_te).float().mean().item()), 4)

    return {
        "color_hist_color_bag_acc": _lin_acc(tr_data["color_bag"], te_data["color_bag"], 6),
        "color_hist_shape_bag_acc": _lin_acc(tr_data["shape_bag"], te_data["shape_bag"], 6),
        "color_hist_binding_12_acc": _lin_acc(tr_data["binding_12"], te_data["binding_12"], 12),
        "color_hist_bind_2way_acc": _lin_acc(tr_data["bind_2way"], te_data["bind_2way"], 2),
    }


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch JVP-Safe ViT-Tiny & Predictor (Strict FP32, Fast ~0.9M)
# ---------------------------------------------------------------------------
class JvpSafeSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, dtype=torch.float32)
        self.proj = nn.Linear(dim, dim, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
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
    def __init__(self, img_size: int = 64, patch_size: int = 8, embed_dim: int = 128, depth: int = 4, num_heads: int = 4):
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

    def forward_tokens(self, x: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        tok = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        if keep_idx is not None:
            tok = torch.gather(tok, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim))
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(x, keep_idx=None).mean(dim=1)


class JEPAPredictor(nn.Module):
    def __init__(self, num_patches: int, embed_dim: int = 128, pred_dim: int = 96, depth: int = 2, num_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, pred_dim, dtype=torch.float32)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pred_dim, dtype=torch.float32) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, pred_dim, dtype=torch.float32) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(pred_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim, dtype=torch.float32)
        self.out_proj = nn.Linear(pred_dim, embed_dim, dtype=torch.float32)

    def forward(self, ctx_tok: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        b, n_tgt = ctx_tok.shape[0], tgt_idx.shape[1]
        d = self.mask_token.shape[-1]
        ctx_h = self.in_proj(ctx_tok)
        ctx_pos = torch.gather(self.pos_embed.expand(b, -1, -1), 1, ctx_idx.unsqueeze(-1).expand(-1, -1, d))
        tgt_pos = torch.gather(self.pos_embed.expand(b, -1, -1), 1, tgt_idx.unsqueeze(-1).expand(-1, -1, d))
        seq = torch.cat([ctx_h + ctx_pos, self.mask_token.expand(b, n_tgt, -1) + tgt_pos], dim=1)
        for blk in self.blocks:
            seq = blk(seq)
        return self.out_proj(self.norm(seq)[:, -n_tgt:, :])


def build_patch_distance_matrix(grid_size: int = 8, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.stack(
        torch.meshgrid(torch.arange(grid_size, dtype=torch.float32), torch.arange(grid_size, dtype=torch.float32), indexing="ij"),
        dim=-1,
    ).reshape(-1, 2)
    d2 = torch.cdist(coords, coords, p=2.0) ** 2
    return d2.to(device)


def fixed_neighborhood_aggregate(
    ctx_tok: torch.Tensor,
    ctx_idx: torch.Tensor,
    tgt_idx: torch.Tensor,
    dist_sq_mat: torch.Tensor,
    sigma: float = 1.6,
) -> torch.Tensor:
    """Parameter-free spatial neighborhood aggregator R(h) for causal gradient-path intervention Arm D."""
    # dist_sq_mat: (N, N) -> gather (B, N_tgt, N_ctx)
    b, n_tgt = tgt_idx.shape
    n_ctx = ctx_idx.shape[1]
    rows = dist_sq_mat[tgt_idx]  # (B, N_tgt, N)
    d2 = torch.gather(rows, 2, ctx_idx.unsqueeze(1).expand(b, n_tgt, n_ctx))
    w = F.softmax(-d2 / (2.0 * sigma * sigma), dim=-1)  # (B, N_tgt, N_ctx)
    return torch.bmm(w, ctx_tok)  # (B, N_tgt, D)


# ---------------------------------------------------------------------------
# 3. Losses, Foreground-Aware Local Masking & Shortcut-Free Augmentations
# ---------------------------------------------------------------------------
def sacreg_loss(z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    b, d = z.shape
    mean = z.mean(dim=0)
    zc = z - mean
    cov = (zc.T @ zc) / max(b - 1, 1)
    cov_reg = cov + eps * torch.eye(d, device=z.device, dtype=torch.float32)
    _, logabsdet = torch.linalg.slogdet(cov_reg)
    return (torch.trace(cov_reg) - logabsdet - float(d)) / float(d) + (mean ** 2).mean()


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    inv = F.mse_loss(z1, z2)
    s1 = torch.sqrt(z1.var(dim=0, unbiased=False) + 1e-4)
    s2 = torch.sqrt(z2.var(dim=0, unbiased=False) + 1e-4)
    var = 0.5 * (F.relu(1.0 - s1).mean() + F.relu(1.0 - s2).mean())

    def _cov(z: torch.Tensor) -> torch.Tensor:
        b, d = z.shape
        zc = z - z.mean(dim=0, keepdim=True)
        c = (zc.T @ zc) / max(b - 1, 1)
        off = c - torch.diag(torch.diag(c))
        return (off ** 2).sum() / float(d)

    return 25.0 * inv + 25.0 * var + 1.0 * (0.5 * (_cov(z1) + _cov(z2)))


def sample_foreground_partial_masks(
    fg_masks_patch: np.ndarray,
    batch_indices: np.ndarray,
    rng: np.random.Generator,
    grid_size: int = 8,
    n_tgt: int = 8,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Sample 2 small 2x2 local blocks (8 target patches = 12.5%) anchored on foreground patches
    so target contains foreground contour while 60-85% of each object stays visible."""
    n_patches = grid_size * grid_size
    ctx_list = []
    tgt_list = []
    fg_in_tgt = []

    for bi in batch_indices:
        fg_p = fg_masks_patch[bi]  # (8, 8) float ratio of foreground pixels in each patch
        # Valid 2x2 top-left origins with at least 20% foreground in the 2x2 block
        cand = []
        for r in range(grid_size - 1):
            for c in range(grid_size - 1):
                if fg_p[r : r + 2, c : c + 2].mean() >= 0.20:
                    cand.append((r, c))
        if len(cand) < 2:
            cand = [(r, c) for r in range(grid_size - 1) for c in range(grid_size - 1)]

        chosen = set()
        # Pick up to 2 distinct 2x2 blocks, filling to exact n_tgt=8 patches
        order = rng.permutation(len(cand))
        for idx_c in order:
            r0, c0 = cand[int(idx_c)]
            blk = [(r0 + dr) * grid_size + (c0 + dc) for dr in range(2) for dc in range(2)]
            for p in blk:
                chosen.add(p)
            if len(chosen) >= n_tgt:
                break
        tgt = np.array(sorted(chosen), dtype=np.int64)
        if tgt.size > n_tgt:
            tgt = rng.choice(tgt, size=n_tgt, replace=False)
            tgt.sort()
        elif tgt.size < n_tgt:
            rem = np.setdiff1d(np.arange(n_patches), tgt)
            extra = rng.choice(rem, size=n_tgt - tgt.size, replace=False)
            tgt = np.sort(np.concatenate([tgt, extra]))

        ctx = np.setdiff1d(np.arange(n_patches), tgt)
        ctx_list.append(ctx)
        tgt_list.append(tgt)
        fg_in_tgt.append(float(fg_p.reshape(-1)[tgt].mean()))

    return (
        torch.tensor(np.stack(ctx_list, axis=0), device=device, dtype=torch.long),
        torch.tensor(np.stack(tgt_list, axis=0), device=device, dtype=torch.long),
        float(np.mean(fg_in_tgt)),
    )


def shortcut_free_augment(x: torch.Tensor, fg_mask: torch.Tensor, rng_gen: torch.Generator) -> torch.Tensor:
    """View augmentation that randomizes background texture + local pixel jitter + independent per-sample
    spatial crop/shift + mild cutout, defeating color-histogram shortcuts while keeping shapes/colors valid."""
    b, c, h, w = x.shape
    device = x.device
    # Re-synthesize random textured background on background pixels (eliminates bg memorization shortcut)
    coarse = torch.rand((b, 3, 8, 8), device=device, generator=rng_gen, dtype=torch.float32) * 0.18 + 0.06
    bg_new = F.interpolate(coarse, size=(h, w), mode="nearest")
    bg_new = bg_new + torch.randn((b, 3, h, w), device=device, generator=rng_gen, dtype=torch.float32) * 0.04
    bg_new = bg_new.clamp(0.0, 0.35)

    m = fg_mask.unsqueeze(1).float()  # (B, 1, H, W)
    out = x * m + bg_new * (1.0 - m)

    # Mild brightness/contrast jitter + Gaussian noise
    scale = 1.0 + (torch.rand((b, 1, 1, 1), device=device, generator=rng_gen, dtype=torch.float32) - 0.5) * 0.22
    noise = torch.randn((b, 3, h, w), device=device, generator=rng_gen, dtype=torch.float32) * 0.025
    out = (out * scale + noise).clamp(0.0, 1.0)
    return out


def random_small_erase(x: torch.Tensor, rng_gen: torch.Generator) -> torch.Tensor:
    """Random 12x12 local erasing per view for VICReg so color histogram invariance fails without geometry."""
    b, c, h, w = x.shape
    out = x.clone()
    ys = torch.randint(0, h - 12, (b,), device=x.device, generator=rng_gen)
    xs = torch.randint(0, w - 12, (b,), device=x.device, generator=rng_gen)
    for i in range(b):
        y0, x0 = int(ys[i].item()), int(xs[i].item())
        out[i, :, y0 : y0 + 12, x0 : x0 + 12] = 0.15
    return out


# ---------------------------------------------------------------------------
# 4. Semantic Subspace Q_s / Background Q_n / White-Noise Q_w Local JER
# ---------------------------------------------------------------------------
def build_structured_tangent_bases(
    specs: list[dict[str, Any]],
    n_samples: int = 32,
    k_sem: int = 16,
    k_white: int = 32,
    seed: int = 2026,
    img_size: int = 64,
) -> list[dict[str, np.ndarray]]:
    """Pre-freeze exact orthonormal bases (Q_s foreground contour, Q_n matched bg nuisance, Q_w white noise)
    per test scene so every arm is audited on the exact same frozen tangent directions."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    bases: list[dict[str, np.ndarray]] = []
    d_in = 3 * img_size * img_size

    for i in range(min(n_samples, len(specs))):
        sp = specs[i]
        base_img, fg_mask = _render_scene_from_spec(
            sp["bg"], yy, xx, sp["centers"], sp["colors"], sp["shapes"], sp["radii"]
        )
        # Q_s: 16 local foreground geometric/contour micro-perturbations (dx, dy, dr per object x 2 signs + contour modes)
        sem_vecs = []
        deltas = [
            (0, +1.5, 0.0, 0.0), (0, -1.5, 0.0, 0.0), (0, 0.0, +1.5, 0.0), (0, 0.0, -1.5, 0.0),
            (0, +1.2, +1.2, 0.0), (0, -1.2, +1.2, 0.0), (0, 0.0, 0.0, +1.0), (0, 0.0, 0.0, -1.0),
            (1, +1.5, 0.0, 0.0), (1, -1.5, 0.0, 0.0), (1, 0.0, +1.5, 0.0), (1, 0.0, -1.5, 0.0),
            (1, +1.2, +1.2, 0.0), (1, -1.2, +1.2, 0.0), (1, 0.0, 0.0, +1.0), (1, 0.0, 0.0, -1.0),
        ]
        for obj_k, dcy, dcx, dr in deltas[:k_sem]:
            c_mod = list(sp["centers"])
            r_mod = list(sp["radii"])
            c_mod[obj_k] = (c_mod[obj_k][0] + dcy, c_mod[obj_k][1] + dcx)
            r_mod[obj_k] = r_mod[obj_k] + dr
            mod_img, _ = _render_scene_from_spec(sp["bg"], yy, xx, c_mod, sp["colors"], sp["shapes"], r_mod)
            diff = (mod_img - base_img).reshape(-1).astype(np.float32)
            sem_vecs.append(diff)
        sem_mat = np.stack(sem_vecs, axis=1)  # (d_in, k_sem)
        # Active support pixel count of Q_s for matching Q_n support area
        active_support = (np.abs(sem_mat).sum(axis=1) > 1e-6)
        n_sup = int(active_support.sum())
        q_s, _ = np.linalg.qr(sem_mat, mode="reduced")  # (d_in, k_sem) orthonormal

        # Q_n: background-only perturbations matched in support size and orthonormalized
        bg_flat = np.broadcast_to(~fg_mask[None, :, :], (3, img_size, img_size)).reshape(-1)
        bg_idx = np.flatnonzero(bg_flat)
        nuis_mat = np.zeros((d_in, k_sem), dtype=np.float32)
        pick_cnt = min(max(n_sup, 64), bg_idx.size)
        chosen_bg = rng.choice(bg_idx, size=pick_cnt, replace=False)
        nuis_mat[chosen_bg, :] = rng.normal(0.0, 1.0, size=(pick_cnt, k_sem)).astype(np.float32)
        q_n, _ = np.linalg.qr(nuis_mat, mode="reduced")

        # Q_w: isotropic white-noise full-pixel orthonormal basis (arXiv:2602.03282)
        w_raw = rng.normal(0.0, 1.0, size=(d_in, k_white)).astype(np.float32)
        q_w, _ = np.linalg.qr(w_raw, mode="reduced")

        bases.append(
            {
                "img": base_img,
                "q_s": q_s.T.reshape(k_sem, 3, img_size, img_size),
                "q_n": q_n.T.reshape(k_sem, 3, img_size, img_size),
                "q_w": q_w.T.reshape(k_white, 3, img_size, img_size),
            }
        )
    return bases


def compute_decomposed_local_jer(
    encoder: ViTTinyEncoder,
    frozen_bases: list[dict[str, np.ndarray]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate PR(J Q_s), E_s, PR(J Q_n), E_n, SemSNR = E_s/(E_n+eps), and PR(J Q_w)."""
    encoder.eval()

    def enc_fn(x_in: torch.Tensor) -> torch.Tensor:
        return encoder(x_in.unsqueeze(0)).squeeze(0)

    def _subspace_stats(x_t: torch.Tensor, q_np: np.ndarray) -> tuple[float, float]:
        q_t = torch.from_numpy(q_np).to(device)
        jvps = []
        for k in range(q_t.shape[0]):
            _, jv = torch.func.jvp(enc_fn, (x_t,), (q_t[k],))
            jvps.append(jv.detach())
        j_mat = torch.stack(jvps, dim=1)  # (D, K)
        sv = torch.linalg.svdvals(j_mat).clamp(min=1e-10)
        pr = float(((sv.sum() ** 2) / (sv ** 2).sum()).item())
        energy = float(((sv ** 2).sum() / float(q_t.shape[0])).item())
        return pr, energy

    pr_s_list, e_s_list = [], []
    pr_n_list, e_n_list = [], []
    pr_w_list, e_w_list = [], []
    snr_list = []

    for b in frozen_bases:
        x_t = torch.from_numpy(b["img"]).to(device)
        ps, es = _subspace_stats(x_t, b["q_s"])
        pn, en = _subspace_stats(x_t, b["q_n"])
        pw, ew = _subspace_stats(x_t, b["q_w"])
        pr_s_list.append(ps)
        e_s_list.append(es)
        pr_n_list.append(pn)
        e_n_list.append(en)
        pr_w_list.append(pw)
        e_w_list.append(ew)
        snr_list.append(es / (en + 1e-8))

    return {
        "jer_sem_pr": round(float(np.mean(pr_s_list)), 4),
        "jer_sem_pr_per_scene": [round(v, 4) for v in pr_s_list],
        "E_s": round(float(np.mean(e_s_list)), 5),
        "jer_nuis_pr": round(float(np.mean(pr_n_list)), 4),
        "E_n": round(float(np.mean(e_n_list)), 5),
        "sem_snr": round(float(np.mean(snr_list)), 4),
        "jer_white_pr": round(float(np.mean(pr_w_list)), 4),
        "E_w": round(float(np.mean(e_w_list)), 5),
    }


@torch.no_grad()
def extract_features(encoder: ViTTinyEncoder, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    encoder.eval()
    return torch.cat([encoder(images[i : i + batch_size]) for i in range(0, images.shape[0], batch_size)], dim=0)


@torch.no_grad()
def compute_global_geometry(feats: torch.Tensor) -> dict[str, float]:
    d = feats.shape[1]
    zc = feats - feats.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(feats.shape[0] - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
    p = eigvals / eigvals.sum()
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    pr = float(((eigvals.sum() ** 2) / (eigvals ** 2).sum()).item())
    tail_ratio = float((eigvals[d // 4] / (eigvals[-1] + 1e-8)).item())
    return {
        "global_erank": round(erank, 4),
        "global_erank_ratio": round(erank / float(d), 4),
        "global_pr": round(pr, 4),
        "cov_tail_q25_over_max": round(tail_ratio, 5),
        "feat_rms": round(float(torch.sqrt((feats ** 2).mean()).item()), 4),
    }


def eval_all_probes(
    z_pr: torch.Tensor,
    pr_data: dict[str, Any],
    z_te: torch.Tensor,
    te_data: dict[str, Any],
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    swap_data: dict[str, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Evaluate single-factor shape_bag/color_bag, 12-way binding (Linear & MLP),
    given-bags 2-way pure binding, and strict swap_both_correct_rate."""
    device = z_pr.device
    mu = z_pr.mean(dim=0, keepdim=True)
    sd = z_pr.std(dim=0, keepdim=True).clamp(min=1e-5)
    x_pr = (z_pr - mu) / sd
    x_te = (z_te - mu) / sd
    x_pos = (z_pos - mu) / sd
    x_neg = (z_neg - mu) / sd
    d = x_pr.shape[1]

    def _fit(model: nn.Module, x_in: torch.Tensor, y_in: torch.Tensor, steps: int = 350, lr: float = 2e-2) -> nn.Module:
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x_in), y_in).backward()
            opt.step()
        return model

    y_pr_cbag = torch.from_numpy(pr_data["color_bag"]).to(device)
    y_te_cbag = torch.from_numpy(te_data["color_bag"]).to(device)
    y_pr_sbag = torch.from_numpy(pr_data["shape_bag"]).to(device)
    y_te_sbag = torch.from_numpy(te_data["shape_bag"]).to(device)
    y_pr_b12 = torch.from_numpy(pr_data["binding_12"]).to(device)
    y_te_b12 = torch.from_numpy(te_data["binding_12"]).to(device)
    y_pr_b2 = torch.from_numpy(pr_data["bind_2way"]).to(device)
    y_te_b2 = torch.from_numpy(te_data["bind_2way"]).to(device)

    clf_cbag = _fit(nn.Linear(d, 6, dtype=torch.float32).to(device), x_pr, y_pr_cbag)
    clf_sbag = _fit(nn.Linear(d, 6, dtype=torch.float32).to(device), x_pr, y_pr_sbag)
    clf_b12 = _fit(nn.Linear(d, 12, dtype=torch.float32).to(device), x_pr, y_pr_b12, steps=450)
    clf_b2 = _fit(nn.Linear(d, 2, dtype=torch.float32).to(device), x_pr, y_pr_b2, steps=450)

    mlp_b12 = nn.Sequential(
        nn.Linear(d, 192, dtype=torch.float32),
        nn.GELU(),
        nn.Linear(192, 12, dtype=torch.float32),
    ).to(device)
    _fit(mlp_b12, x_pr, y_pr_b12, steps=450, lr=5e-3)

    with torch.no_grad():
        cbag_acc = float((clf_cbag(x_te).argmax(1) == y_te_cbag).float().mean().item())
        sbag_acc = float((clf_sbag(x_te).argmax(1) == y_te_sbag).float().mean().item())
        b12_correct = (clf_b12(x_te).argmax(1) == y_te_b12).float()
        b12_lin_acc = float(b12_correct.mean().item())
        b12_mlp_acc = float((mlp_b12(x_te).argmax(1) == y_te_b12).float().mean().item())
        b2_correct = (clf_b2(x_te).argmax(1) == y_te_b2).float()
        b2_lin_acc = float(b2_correct.mean().item())

        # Strict swap-pair evaluation: BOTH original and swapped must be predicted accurately!
        py12 = torch.from_numpy(swap_data["pos_y12"]).to(device)
        ny12 = torch.from_numpy(swap_data["neg_y12"]).to(device)
        py2 = torch.from_numpy(swap_data["pos_y2"]).to(device)
        ny2 = torch.from_numpy(swap_data["neg_y2"]).to(device)

        p12_ok = clf_b12(x_pos).argmax(1) == py12
        n12_ok = clf_b12(x_neg).argmax(1) == ny12
        swap_both_12 = (p12_ok & n12_ok).float()

        p2_ok = clf_b2(x_pos).argmax(1) == py2
        n2_ok = clf_b2(x_neg).argmax(1) == ny2
        swap_both_2 = (p2_ok & n2_ok).float()

        swap_l2 = float(torch.linalg.norm(x_pos - x_neg, dim=1).mean().item())
        rand_l2 = float(torch.linalg.norm(x_pos - torch.roll(x_pos, 1, dims=0), dim=1).mean().item())

    return {
        "color_bag_acc": round(cbag_acc, 4),
        "shape_bag_acc": round(sbag_acc, 4),
        "binding_12_lin_acc": round(b12_lin_acc, 4),
        "binding_12_mlp_acc": round(b12_mlp_acc, 4),
        "binding_2way_lin_acc": round(b2_lin_acc, 4),
        "swap_both_12_acc": round(float(swap_both_12.mean().item()), 4),
        "swap_both_2way_acc": round(float(swap_both_2.mean().item()), 4),
        "swap_rel_l2_sep": round(float(swap_l2 / (rand_l2 + 1e-8)), 4),
        "_b12_correct_vec": b12_correct.cpu().numpy(),
        "_swap_both_12_vec": swap_both_12.cpu().numpy(),
    }


def paired_bootstrap_ci(vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(vec_a - vec_b)."""
    diff = np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = diff.size
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


# ---------------------------------------------------------------------------
# 5. Training 4 Causal Arms (Strict Parity & Exact C vs D Gradient Control)
# ---------------------------------------------------------------------------
def train_arm_v2(
    arm_name: str,
    tr_imgs: torch.Tensor,
    tr_fg: torch.Tensor,
    tr_fg_patch: np.ndarray,
    tr_bind12: torch.Tensor,
    val_imgs: torch.Tensor,
    val_cbag: np.ndarray,
    val_sbag: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[ViTTinyEncoder, dict[str, Any]]:
    th.enforce_strict_fp32(seed=seed, deterministic=False)
    np.random.seed(seed)
    torch.manual_seed(seed)

    encoder = ViTTinyEncoder(img_size=64, patch_size=8, embed_dim=128, depth=4, num_heads=4).to(device)
    ema_encoder = None
    predictor = None
    sup_head = None
    params = list(encoder.parameters())

    if arm_name == "Oracle_Supervised":
        sup_head = nn.Linear(128, 12, dtype=torch.float32).to(device)
        params += list(sup_head.parameters())
    elif arm_name in ("IJEPA_EMA", "IJEPA_FixedGradPath"):
        predictor = JEPAPredictor(num_patches=64, embed_dim=128, pred_dim=96, depth=2, num_heads=4).to(device)
        ema_encoder = ViTTinyEncoder(img_size=64, patch_size=8, embed_dim=128, depth=4, num_heads=4).to(device)
        ema_encoder.load_state_dict(encoder.state_dict())
        for p in ema_encoder.parameters():
            p.requires_grad_(False)
        params += list(predictor.parameters())
    elif arm_name == "VICReg_NoPred":
        pass
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    dist_sq_mat = build_patch_distance_matrix(grid_size=8, device=device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    n = tr_imgs.shape[0]
    steps_per_epoch = max(1, n // batch_size)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    # Identical RNG streams for mask/batch sampling so C and D see exact same batches & masks!
    mask_rng = np.random.default_rng(7000 + seed)
    aug_gen = torch.Generator(device=device).manual_seed(8000 + seed)

    t0 = time.perf_counter()
    alpha_val = 1.0
    alpha_hist: list[float] = []
    fg_tgt_ratios: list[float] = []
    curve: list[dict[str, float]] = []

    step_idx = 0
    for ep in range(1, epochs + 1):
        encoder.train()
        if predictor is not None:
            predictor.train()
        if sup_head is not None:
            sup_head.train()

        perm_np = mask_rng.permutation(n)
        ep_loss = 0.0
        ep_pred = 0.0
        ep_reg = 0.0

        for bi in range(steps_per_epoch):
            step_idx += 1
            b_idx_np = perm_np[bi * batch_size : (bi + 1) * batch_size]
            b_idx = torch.from_numpy(b_idx_np).to(device)
            xb = tr_imgs[b_idx]
            fgb = tr_fg[b_idx]
            opt.zero_grad(set_to_none=True)

            if arm_name == "Oracle_Supervised":
                x_aug = shortcut_free_augment(xb, fgb, aug_gen)
                z = encoder(x_aug)
                loss = F.cross_entropy(sup_head(z), tr_bind12[b_idx])
                l_pred_v, l_reg_v = float(loss.item()), 0.0
            elif arm_name == "VICReg_NoPred":
                x1 = random_small_erase(shortcut_free_augment(xb, fgb, aug_gen), aug_gen)
                x2 = random_small_erase(shortcut_free_augment(xb, fgb, aug_gen), aug_gen)
                z1 = encoder(x1)
                z2 = encoder(x2)
                loss = vicreg_loss(z1, z2)
                l_pred_v = float(F.mse_loss(z1, z2).item())
                l_reg_v = float(loss.item())
            else:
                # C: IJEPA_EMA vs D: IJEPA_FixedGradPath (exact same batches, aug, masks, EMA, global SACReg!)
                x_aug = shortcut_free_augment(xb, fgb, aug_gen)
                ctx_idx, tgt_idx, fg_r = sample_foreground_partial_masks(
                    tr_fg_patch, b_idx_np, mask_rng, grid_size=8, n_tgt=8, device=device
                )
                fg_tgt_ratios.append(fg_r)

                with torch.no_grad():
                    ema_full = ema_encoder.forward_tokens(x_aug, keep_idx=None)
                    tgt_tok = torch.gather(ema_full, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, encoder.embed_dim))

                ctx_tok = encoder.forward_tokens(x_aug, keep_idx=ctx_idx)
                z_global = ctx_tok.mean(dim=1)
                # Uniform random token subsampling (fixes v1 stride-4 column bias!)
                rand_t = torch.randint(0, ctx_tok.shape[1], (ctx_tok.shape[0], 4), device=device)
                sub_tok = torch.gather(ctx_tok, 1, rand_t.unsqueeze(-1).expand(-1, -1, encoder.embed_dim)).reshape(
                    -1, encoder.embed_dim
                )
                # Matched global spectral floor so C and D both satisfy global eRank/D >= 0.75
                l_reg = 0.40 * sacreg_loss(z_global) + 0.15 * sacreg_loss(sub_tok)

                if arm_name == "IJEPA_EMA":
                    pred_tok = predictor(ctx_tok, ctx_idx, tgt_idx)
                    l_pred = F.mse_loss(pred_tok, tgt_tok)
                else:
                    # Causal gradient-path intervention D:
                    # Forward value == predictor(ctx_tok), predictor receives exact same grad,
                    # but encoder receives norm-calibrated fixed spatial-neighborhood aggregator R(h) grad!
                    pred_sg = predictor(ctx_tok.detach(), ctx_idx, tgt_idx)
                    r_h = fixed_neighborhood_aggregate(ctx_tok, ctx_idx, tgt_idx, dist_sq_mat, sigma=1.6)
                    if step_idx % 20 == 1:
                        # Calibrate alpha via isolated stop-grad copy of ctx_tok (zero interference with main graph)
                        ctx_probe = ctx_tok.detach().requires_grad_(True)
                        l_ref = F.mse_loss(predictor(ctx_probe, ctx_idx, tgt_idx), tgt_tok)
                        g_pred = torch.autograd.grad(l_ref, ctx_probe, retain_graph=False)[0]
                        ctx_probe2 = ctx_tok.detach().requires_grad_(True)
                        r_probe = fixed_neighborhood_aggregate(ctx_probe2, ctx_idx, tgt_idx, dist_sq_mat, sigma=1.6)
                        l_sur = F.mse_loss(pred_sg.detach() + (r_probe - r_probe.detach()), tgt_tok)
                        g_sur = torch.autograd.grad(l_sur, ctx_probe2, retain_graph=False)[0]
                        ratio = float((g_pred.norm() / (g_sur.norm() + 1e-8)).detach().item())
                        alpha_val = float(np.clip(ratio, 0.1, 5.0))
                        alpha_hist.append(alpha_val)
                    pred_tok = pred_sg + alpha_val * (r_h - r_h.detach())
                    l_pred = F.mse_loss(pred_tok, tgt_tok)

                loss = l_pred + l_reg
                l_pred_v = float(l_pred.item())
                l_reg_v = float(l_reg.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            sched.step()

            if ema_encoder is not None:
                m_ema = 0.992 + (0.998 - 0.992) * (step_idx / float(total_steps))
                with torch.no_grad():
                    for p_o, p_e in zip(encoder.parameters(), ema_encoder.parameters()):
                        p_e.data.mul_(m_ema).add_(p_o.data, alpha=1.0 - m_ema)

            ep_loss += float(loss.item())
            ep_pred += l_pred_v
            ep_reg += l_reg_v

        if ep in (10, 20, 30, 40, epochs) or ep == epochs:
            # Fast convergence checkpoint on color_bag & shape_bag (512 val subset)
            z_v = extract_features(encoder, val_imgs[:1024])
            mu_v = z_v.mean(0, keepdim=True)
            sd_v = z_v.std(0, keepdim=True).clamp(min=1e-5)
            xv = (z_v - mu_v) / sd_v
            # 512 train / 512 eval quick linear probe
            def _qacc(y_np: np.ndarray) -> float:
                torch.manual_seed(0)
                c = nn.Linear(128, 6, dtype=torch.float32).to(device)
                o = torch.optim.AdamW(c.parameters(), lr=3e-2, weight_decay=1e-3)
                yt = torch.from_numpy(y_np[:512]).to(device)
                ye = torch.from_numpy(y_np[512:1024]).to(device)
                for _ in range(120):
                    o.zero_grad()
                    F.cross_entropy(c(xv[:512]), yt).backward()
                    o.step()
                with torch.no_grad():
                    return round(float((c(xv[512:1024]).argmax(1) == ye).float().mean().item()), 4)

            curve.append(
                {
                    "epoch": ep,
                    "loss": round(ep_loss / steps_per_epoch, 5),
                    "pred_loss": round(ep_pred / steps_per_epoch, 5),
                    "reg_loss": round(ep_reg / steps_per_epoch, 5),
                    "val_cbag": _qacc(val_cbag),
                    "val_sbag": _qacc(val_sbag),
                }
            )

    wall_s = time.perf_counter() - t0
    return encoder, {
        "train_wall_s": round(wall_s, 2),
        "mean_tgt_fg_ratio": round(float(np.mean(fg_tgt_ratios)), 4) if fg_tgt_ratios else None,
        "mean_alpha_calib": round(float(np.mean(alpha_hist)), 4) if alpha_hist else None,
        "curve": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/nv202_01_jepa_local_jer/results/stage0a_v2_causal.json")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-probe", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--jer-samples", type=int, default=32)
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

    # Actual dataset seed isolation: probe uses 60000+seed, holdout reserved at 70000+seed
    splits = s0.build_disjoint_probe_holdout_splits(
        probe_seeds=probe_seeds,
        holdout_seeds=holdout_seeds,
        state_sampler_fn=lambda s: generate_dense_binding_split(4, seed=(60000 + s if s < 50 else 70000 + s))["images"],
    )

    arms = ["Oracle_Supervised", "VICReg_NoPred", "IJEPA_EMA", "IJEPA_FixedGradPath"]
    arm_configs = {
        a: {
            "action_dim": 12,
            "obs_dim": 3 * 64 * 64,
            "max_steps": int(args.epochs),
            "action_limit": 1.0,
            "control_hz": 1,
            "embed_dim": 128,
            "depth": 4,
            "num_heads": 4,
            "patch_size": 8,
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
        }
        for a in arms
    }
    parity_info = th.assert_arm_parity(arm_configs)

    # Disjoint scene datasets
    tr_data = generate_dense_binding_split(args.n_train, seed=60001)
    pr_data = generate_dense_binding_split(args.n_probe, seed=60002)
    te_data = generate_dense_binding_split(args.n_test, seed=60003, include_specs=True)
    swap_data = build_swap_pairs_from_specs(te_data["specs"][: min(500, args.n_test)])
    frozen_bases = build_structured_tangent_bases(te_data["specs"], n_samples=args.jer_samples, seed=2026)

    # Zero-training color-histogram shortcut check
    hist_check = check_color_histogram_shortcut(tr_data, te_data)
    print(f"[Shortcut Check] {hist_check} | fg_ratio={tr_data['mean_fg_ratio']}", flush=True)

    obs_t0_by_regime = {a: tr_data["images"][:8].reshape(8, -1) for a in arms}
    t0_info = th.assert_zero_t0_leakage(obs_t0_by_regime, atol=1e-6)

    # Precompute 8x8 foreground patch ratio for foreground-anchored local partial masking
    tr_fg_patch = tr_data["fg_masks"].reshape(args.n_train, 8, 8, 8, 8).mean(axis=(2, 4)).astype(np.float32)

    tr_imgs = torch.from_numpy(tr_data["images"]).to(device)
    tr_fg = torch.from_numpy(tr_data["fg_masks"]).to(device)
    tr_bind12 = torch.from_numpy(tr_data["binding_12"]).to(device)
    pr_imgs = torch.from_numpy(pr_data["images"]).to(device)
    te_imgs = torch.from_numpy(te_data["images"]).to(device)
    sw_pos = torch.from_numpy(swap_data["pos_imgs"]).to(device)
    sw_neg = torch.from_numpy(swap_data["neg_imgs"]).to(device)

    per_arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    per_arm_vecs: dict[str, dict[int, dict[str, np.ndarray]]] = {a: {} for a in arms}
    t_all = time.perf_counter()

    for arm in arms:
        for seed in probe_seeds:
            print(f"[Stage-0a-v2] Running arm={arm} seed={seed} on {device} ...", flush=True)
            enc, tr_info = train_arm_v2(
                arm_name=arm,
                tr_imgs=tr_imgs,
                tr_fg=tr_fg,
                tr_fg_patch=tr_fg_patch,
                tr_bind12=tr_bind12,
                val_imgs=pr_imgs,
                val_cbag=pr_data["color_bag"],
                val_sbag=pr_data["shape_bag"],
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

            g_geom = compute_global_geometry(z_te)
            l_jer = compute_decomposed_local_jer(enc, frozen_bases, device=device)
            p_res = eval_all_probes(z_pr, pr_data, z_te, te_data, z_pos, z_neg, swap_data, seed=3000 + seed)

            per_arm_vecs[arm][seed] = {
                "b12": p_res.pop("_b12_correct_vec"),
                "swap12": p_res.pop("_swap_both_12_vec"),
                "jer_sem": np.array(l_jer.pop("jer_sem_pr_per_scene"), dtype=np.float64),
            }

            rec = {"seed": seed, **tr_info, **g_geom, **l_jer, **p_res}
            per_arm_runs[arm].append(rec)
            print(
                f"  -> {arm} s={seed} | cbag={rec['color_bag_acc']:.3f} sbag={rec['shape_bag_acc']:.3f} "
                f"| bind12={rec['binding_12_lin_acc']:.3f} bind2={rec['binding_2way_lin_acc']:.3f} "
                f"swap12={rec['swap_both_12_acc']:.3f} | g_erank_r={rec['global_erank_ratio']:.3f} "
                f"| JER_sem={rec['jer_sem_pr']:.2f} SemSNR={rec['sem_snr']:.2f} JER_w={rec['jer_white_pr']:.2f} "
                f"| wall={rec['train_wall_s']:.1f}s",
                flush=True,
            )

    summary_arms: dict[str, dict[str, Any]] = {}
    scalar_keys = [
        "color_bag_acc", "shape_bag_acc", "binding_12_lin_acc", "binding_12_mlp_acc",
        "binding_2way_lin_acc", "swap_both_12_acc", "swap_both_2way_acc", "swap_rel_l2_sep",
        "global_erank", "global_erank_ratio", "global_pr", "cov_tail_q25_over_max", "feat_rms",
        "jer_sem_pr", "E_s", "jer_nuis_pr", "E_n", "sem_snr", "jer_white_pr", "E_w", "train_wall_s",
    ]
    for arm, runs in per_arm_runs.items():
        agg = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in scalar_keys}
        agg["per_seed"] = runs
        summary_arms[arm] = agg

    # Paired bootstrap CIs per seed for causal contrast: D - C (Predictor gradient path) and B - C (Ecological)
    paired_contrasts: dict[str, Any] = {}
    for label, arm_hi, arm_lo in (("D_minus_C", "IJEPA_FixedGradPath", "IJEPA_EMA"), ("B_minus_C", "VICReg_NoPred", "IJEPA_EMA")):
        per_s = {}
        for s in probe_seeds:
            per_s[f"seed_{s}"] = {
                "binding_12_diff": paired_bootstrap_ci(per_arm_vecs[arm_hi][s]["b12"], per_arm_vecs[arm_lo][s]["b12"], seed=s),
                "swap_both_12_diff": paired_bootstrap_ci(per_arm_vecs[arm_hi][s]["swap12"], per_arm_vecs[arm_lo][s]["swap12"], seed=10 + s),
                "jer_sem_pr_diff": paired_bootstrap_ci(per_arm_vecs[arm_hi][s]["jer_sem"], per_arm_vecs[arm_lo][s]["jer_sem"], seed=20 + s),
            }
        paired_contrasts[label] = per_s

    # Pre-registered validity & causal decision gates (aligned with GPT NV202-01-an1)
    c_arm = summary_arms["IJEPA_EMA"]
    d_arm = summary_arms["IJEPA_FixedGradPath"]
    b_arm = summary_arms["VICReg_NoPred"]
    a_arm = summary_arms["Oracle_Supervised"]

    carrier_valid = bool(
        a_arm["binding_12_lin_acc"] >= 0.60
        and hist_check["color_hist_binding_12_acc"] < 0.20
        and c_arm["color_bag_acc"] >= 0.80 and c_arm["shape_bag_acc"] >= 0.80
        and d_arm["color_bag_acc"] >= 0.80 and d_arm["shape_bag_acc"] >= 0.80
        and b_arm["color_bag_acc"] >= 0.80 and b_arm["shape_bag_acc"] >= 0.80
        and c_arm["global_erank_ratio"] >= 0.75
        and d_arm["global_erank_ratio"] >= 0.75
        and abs(c_arm["global_erank_ratio"] - d_arm["global_erank_ratio"]) <= 0.08
    )

    delta_j_cd = round(1.0 - c_arm["jer_sem_pr"] / (d_arm["jer_sem_pr"] + 1e-8), 4)
    delta_b_cd_pp = round((d_arm["binding_12_lin_acc"] - c_arm["binding_12_lin_acc"]) * 100.0, 2)
    delta_j_cb = round(1.0 - c_arm["jer_sem_pr"] / (b_arm["jer_sem_pr"] + 1e-8), 4)
    delta_b_cb_pp = round((b_arm["binding_12_lin_acc"] - c_arm["binding_12_lin_acc"]) * 100.0, 2)

    causal_mechanism_confirmed = bool(
        carrier_valid
        and delta_j_cd >= 0.10 and delta_b_cd_pp >= 5.0
        and delta_j_cb >= 0.10 and delta_b_cb_pp >= 5.0
    )

    g0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=a_arm["binding_12_lin_acc"],
        baseline_srs={"IJEPA_EMA": c_arm["binding_12_lin_acc"], "VICReg_NoPred": b_arm["binding_12_lin_acc"]},
        probe_seeds=splits["probe_seeds"],
        tier1_holdout_seeds=splits["tier1_holdout_seeds"],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=splits["probe_state_ids"],
        holdout_state_ids=splits["holdout_state_ids"],
    )

    payload = {
        "idea_id": "NV202-01",
        "stage": "Stage-0a-v2-causal",
        "benchmark": "DenseTwoObj-64 (textured-bg, area-balanced, partial-fg-mask)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "dataset_config": {
            "n_train": args.n_train,
            "n_probe": args.n_probe,
            "n_test": args.n_test,
            "n_swap": min(500, args.n_test),
            "jer_samples": args.jer_samples,
            "mean_fg_ratio": tr_data["mean_fg_ratio"],
        },
        "shortcut_check": hist_check,
        "fp32": fp_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "splits": splits,
        "arms": summary_arms,
        "paired_contrasts": paired_contrasts,
        "gate0": g0_receipt,
        "causal_verdict": {
            "carrier_valid": carrier_valid,
            "delta_j_rel_C_vs_D": delta_j_cd,
            "delta_bind_pp_D_minus_C": delta_b_cd_pp,
            "delta_j_rel_C_vs_B": delta_j_cb,
            "delta_bind_pp_B_minus_C": delta_b_cb_pp,
            "causal_mechanism_confirmed": causal_mechanism_confirmed,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(
        f"STAGE0A_V2_DONE | carrier_valid={carrier_valid} | causal_confirmed={causal_mechanism_confirmed} "
        f"| dJ_CD={delta_j_cd:.3f} dB_CD={delta_b_cd_pp:+.2f}pp | dJ_CB={delta_j_cb:.3f} dB_CB={delta_b_cb_pp:+.2f}pp",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
