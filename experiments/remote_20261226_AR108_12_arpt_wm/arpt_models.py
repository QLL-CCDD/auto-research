#!/usr/bin/env python3
"""
ARPT-WM (Affinity-Routed Patch Transport World Model) and all matched-backbone
steelman baselines (B0_DINOWM_ViT, Veto1a..1f, Persistence, and ablations).

Strict FP32 (allow_tf32=False), zero custom scans, zero inner iterative solvers,
zero privileged object/mask/pose labels during training.
"""
from __future__ import annotations

import math
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact Entmax-1.5 (closed-form, differentiable, sparse simplex projection)
# ---------------------------------------------------------------------------
def entmax15(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact differentiable 1.5-entmax along `dim` (Peters et al. 2019).

    Guarantees strict row-stochastic simplex membership (p >= 0, sum(p) == 1)
    with sparse support to prevent multi-step autoregressive diffusion blur.
    """
    # Scale by 0.5 per standard entmax-1.5 definition: argmax_p <z, p> - H_1.5(p)
    z = logits * 0.5
    z = z - z.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    # Cumulative sums S1 = sum_{j<=k} z_j, S2 = sum_{j<=k} z_j^2
    ks = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    ks = ks.view(view_shape)

    s1 = torch.cumsum(z_sorted, dim=dim)
    s2 = torch.cumsum(z_sorted * z_sorted, dim=dim)
    # Mean and variance-like discriminant
    mean = s1 / ks
    ss = s2 - s1 * mean
    delta = (1.0 - ss) / ks
    delta_safe = torch.clamp(delta, min=0.0)
    tau_k = mean - torch.sqrt(delta_safe)

    # Find largest k where tau_k < z_sorted_k
    support = (z_sorted > tau_k).to(torch.int64)
    k_star = support.sum(dim=dim, keepdim=True).clamp(min=1) - 1
    tau = torch.gather(tau_k, dim, k_star)
    p = torch.clamp(z - tau, min=0.0).pow(2)
    # Exact numerical normalization safeguard in FP32
    p = p / p.sum(dim=dim, keepdim=True).clamp(min=1e-12)
    return p


def project_simplex_rows(v: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection of each row of `v` onto the probability simplex."""
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, v.shape[-1] + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    theta = torch.gather(cssv, -1, rho - 1) / rho.to(v.dtype)
    return torch.clamp(v - theta, min=0.0)


# ---------------------------------------------------------------------------
# 2. Frozen DINOv2 loader & Offline Task-Agnostic PE Baseline B_pe
# ---------------------------------------------------------------------------
class FrozenDINOv2Encoder(nn.Module):
    """Unified wrapper for frozen dinov2_vits14_reg and dinov2_vits14 at 224x224 (P=256, D=384)."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, variant: str = "dinov2_vits14_reg", device: torch.device | str = "cuda"):
        super().__init__()
        self.variant = variant
        self.source = ""
        self.model = self._load_backbone(variant)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer(
            "img_mean", torch.tensor(self.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor(self.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.to(device)

    def _load_backbone(self, variant: str) -> nn.Module:
        timm_map = {
            "dinov2_vits14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
            "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
        }
        if variant not in timm_map:
            raise ValueError(f"Unsupported DINOv2 variant: {variant}")
        try:
            import timm

            m = timm.create_model(
                timm_map[variant], pretrained=True, img_size=224, num_classes=0, dynamic_img_size=False
            )
            self.source = f"timm:{timm_map[variant]}"
            self._backend = "timm"
            self._n_prefix = getattr(m, "num_prefix_tokens", 5 if "reg" in variant else 1)
            return m
        except Exception as e_timm:
            # Fallback to official torch.hub facebookresearch/dinov2
            try:
                m = torch.hub.load("facebookresearch/dinov2", variant, pretrained=True)
                self.source = f"torch_hub:facebookresearch/dinov2/{variant}"
                self._backend = "torch_hub"
                self._n_prefix = 5 if "reg" in variant else 1
                return m
            except Exception as e_hub:
                raise RuntimeError(
                    f"Failed to load {variant} via timm ({e_timm}) and torch.hub ({e_hub})"
                ) from e_hub

    @torch.no_grad()
    def encode_rgb_uint8(self, rgb_uint8: np.ndarray | torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """Encode (N, 224, 224, 3) uint8 RGB images into frozen patch tokens (N, 256, 384) float32."""
        if isinstance(rgb_uint8, np.ndarray):
            x = torch.from_numpy(rgb_uint8)
        else:
            x = rgb_uint8
        if x.ndim == 3:
            x = x.unsqueeze(0)
        N = x.shape[0]
        dev = self.img_mean.device
        outs = []
        for i in range(0, N, batch_size):
            xb = x[i : i + batch_size].to(dev, dtype=torch.float32)
            if xb.shape[-1] == 3:
                xb = xb.permute(0, 3, 1, 2)
            if xb.max() > 1.5:
                xb = xb / 255.0
            xb = (xb - self.img_mean) / self.img_std
            if self._backend == "timm":
                feats = self.model.forward_features(xb)
                patches = feats[:, self._n_prefix :, :]
            else:
                out_dict = self.model.forward_features(xb)
                patches = out_dict["x_norm_patchtokens"]
            if patches.shape[1] != 256 or patches.shape[2] != 384:
                raise AssertionError(f"Expected (B, 256, 384), got {tuple(patches.shape)}")
            outs.append(patches.float())
        return torch.cat(outs, dim=0)


@torch.no_grad()
def compute_offline_b_pe(
    encoder: FrozenDINOv2Encoder,
    n_canvases: int = 256,
    seed: int = 20261226,
    batch_size: int = 64,
) -> torch.Tensor:
    """Compute strictly task-agnostic offline PE baseline B_pe in R^{256 x 384}
    averaged over 256 synthetic uniform-color and smooth-gradient canvases (zero task images).
    """
    rng = np.random.default_rng(seed)
    H = W = 224
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xx = xx / float(W - 1)
    yy = yy / float(H - 1)
    canvases = np.zeros((n_canvases, H, W, 3), dtype=np.uint8)
    for i in range(n_canvases):
        if i % 2 == 0:
            # Uniform random color canvas
            col = rng.uniform(0.0, 255.0, size=(1, 1, 3)).astype(np.float32)
            img = np.broadcast_to(col, (H, W, 3))
        else:
            # Smooth linear or radial color gradient canvas
            c0 = rng.uniform(0.0, 255.0, size=(1, 1, 3)).astype(np.float32)
            c1 = rng.uniform(0.0, 255.0, size=(1, 1, 3)).astype(np.float32)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            t = 0.5 + 0.5 * ((xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang))
            t = np.clip(t, 0.0, 1.0)[..., None]
            img = c0 * (1.0 - t) + c1 * t
        canvases[i] = np.clip(img, 0, 255).astype(np.uint8)
    feats = encoder.encode_rgb_uint8(canvases, batch_size=batch_size)  # (256, 256, 384)
    return feats.mean(dim=0)  # (256, 384)


@torch.no_grad()
def compute_natural_b_pe(
    encoder: FrozenDINOv2Encoder,
    coco_zip_path: str = "/root/autodl-pub/COCO2017/val2017.zip",
    n_images: int = 256,
    seed: int = 20261226,
    batch_size: int = 64,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute strictly task-agnostic IN-DISTRIBUTION natural-image PE baseline B_pe^nat
    averaged over 256 random 224x224 crops from COCO2017 val2017 (zero task images).
    """
    zp = Path(coco_zip_path)
    if not zp.exists():
        raise FileNotFoundError(f"Natural image archive not found: {coco_zip_path}")
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n_images, 224, 224, 3), dtype=np.uint8)
    with zipfile.ZipFile(zp, "r") as zf:
        jpgs = sorted([n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))])
        if len(jpgs) < n_images:
            raise RuntimeError(f"Expected >= {n_images} images in {coco_zip_path}, found {len(jpgs)}")
        chosen = rng.choice(len(jpgs), size=n_images, replace=False)
        for idx, ci in enumerate(chosen):
            raw = zf.read(jpgs[int(ci)])
            im = Image.open(BytesIO(raw)).convert("RGB")
            w, h = im.size
            # Scale short side to >= 256 then random 224x224 crop
            scale = max(256.0 / max(min(w, h), 1), 1.0)
            nw, nh = max(224, int(round(w * scale))), max(224, int(round(h * scale)))
            im = im.resize((nw, nh), resample=Image.Resampling.BILINEAR)
            x0 = int(rng.integers(0, nw - 224 + 1))
            y0 = int(rng.integers(0, nh - 224 + 1))
            crop = im.crop((x0, y0, x0 + 224, y0 + 224))
            imgs[idx] = np.asarray(crop, dtype=np.uint8)
    feats = encoder.encode_rgb_uint8(imgs, batch_size=batch_size)  # (256, 256, 384)
    return feats.mean(dim=0), {"source": str(zp), "n_images": n_images, "seed": seed}


# ---------------------------------------------------------------------------
# 3. Scale-Invariant RBF Affinity & Translation-Equivariant Stencil Extractor
# ---------------------------------------------------------------------------
def build_grid_buffers(grid_size: int = 16) -> dict[str, torch.Tensor]:
    """Precompute 2D grid coordinates, pairwise relative offsets, and 5x5 stencil indices."""
    P = grid_size * grid_size
    gy, gx = torch.meshgrid(
        torch.arange(grid_size, dtype=torch.float32),
        torch.arange(grid_size, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1) / float(grid_size - 1)  # (P, 2) in [0, 1]
    rel = coords[:, None, :] - coords[None, :, :]  # (P, P, 2)
    rel_dist = torch.norm(rel, dim=-1, keepdim=True)  # (P, P, 1)
    rel_feat = torch.cat([rel, rel_dist], dim=-1)  # (P, P, 3)

    # 5x5 stencil neighbor index for every patch i (clamped at border, 25 offsets)
    stencil_idx = torch.zeros((P, 25), dtype=torch.long)
    stencil_valid = torch.zeros((P, 25), dtype=torch.float32)
    for r in range(grid_size):
        for c in range(grid_size):
            i = r * grid_size + c
            k = 0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_size and 0 <= nc < grid_size:
                        stencil_idx[i, k] = nr * grid_size + nc
                        stencil_valid[i, k] = 1.0
                    else:
                        stencil_idx[i, k] = i
                        stencil_valid[i, k] = 0.0
                    k += 1

    offdiag_mask = ~torch.eye(P, dtype=torch.bool)
    return {
        "coords": coords,
        "rel_feat": rel_feat,
        "stencil_idx": stencil_idx,
        "stencil_valid": stencil_valid,
        "offdiag_mask": offdiag_mask,
    }


def compute_rbf_and_structural_features(
    z_hist_deb: torch.Tensor,
    grid_bufs: dict[str, torch.Tensor],
    use_global_gram: bool = False,
    winsor_c: float | None = None,
    beta_c: float = 10.0,
    c_max: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract gauge-invariant, 2D-translation-equivariant per-patch tokens and pairwise maps.

    Args:
        z_hist_deb: (B, H, P, D) PE-debiased patch tokens (Z_hist - B_pe)
    Returns:
        node_feat: (B, P, 59) strictly translation-equivariant & Sim(D)xR^D invariant features
        K_t: (B, P, P) within-frame affinity matrix
        C_t: (B, P, P) cross-frame correspondence affinity matrix
        outlier_mask: (B, H, P) bool mask of Winsorized outliers (True = outlier)
    """
    B, H, P, D = z_hist_deb.shape
    z_route = z_hist_deb
    outlier_mask = torch.zeros((B, H, P), dtype=torch.bool, device=z_hist_deb.device)

    if winsor_c is not None and winsor_c > 0:
        norms = torch.norm(z_route, dim=-1, keepdim=True)  # (B, H, P, 1)
        med_norm = norms.median(dim=2, keepdim=True).values.clamp(min=1e-6)
        w = torch.clamp((winsor_c * med_norm) / (norms + 1e-6), max=1.0)
        z_route = z_route * w
        outlier_mask = (norms.squeeze(-1) > (winsor_c * med_norm.squeeze(-1)))

    z_t = z_route[:, -1]  # (B, P, D)
    z_prev = z_route[:, -2] if H >= 2 else z_t

    if use_global_gram:
        # Ablation: global mean-centered Gram matrix (breaks under local object recolor)
        zt_c = z_t - z_t.mean(dim=1, keepdim=True)
        zp_c = z_prev - z_prev.mean(dim=1, keepdim=True)
        scale = zt_c.norm(dim=-1).median(dim=-1, keepdim=True).values.clamp(min=1e-5).unsqueeze(-1)
        zt_n = zt_c / scale
        zp_n = zp_c / scale
        K_t = torch.tanh(torch.bmm(zt_n, zt_n.transpose(1, 2)) / math.sqrt(D))
        C_t = torch.tanh(torch.bmm(zt_n, zp_n.transpose(1, 2)) / math.sqrt(D))
        dist_t = torch.cdist(z_t, z_t, p=2)
        sigma_t = dist_t[:, grid_bufs["offdiag_mask"]].median(dim=-1).values.detach().clamp(min=1e-5)
    else:
        # Canonical median-scaled RBF affinities (Theorem 2)
        dist_t = torch.cdist(z_t, z_t, p=2)  # (B, P, P)
        dist_c = torch.cdist(z_t, z_prev, p=2)  # (B, P, P)
        # Median over off-diagonal pairs
        off = dist_t[:, grid_bufs["offdiag_mask"]]  # (B, P*(P-1))
        sigma_t = off.median(dim=-1).values.detach().clamp(min=1e-5)  # (B,)
        inv_2s2 = 1.0 / (2.0 * sigma_t.view(B, 1, 1).pow(2))
        K_t = torch.exp(-(dist_t * dist_t) * inv_2s2)
        C_t = torch.exp(-(dist_c * dist_c) * inv_2s2)

    # 1. Dense correspondence flow v_hat_t (B, P, 2), peak match m_t (B, P, 1), entropy H_c (B, P, 1)
    p_c = torch.softmax(beta_c * C_t, dim=-1)  # (B, P, P)
    coords = grid_bufs["coords"]  # (P, 2)
    matched_pos = torch.matmul(p_c, coords)  # (B, P, 2)
    flow = coords.unsqueeze(0) - matched_pos  # (B, P, 2): displacement r_i - E[r_j]
    peak_match = C_t.max(dim=-1, keepdim=True).values  # (B, P, 1)
    ent_c = -(p_c * torch.log(p_c.clamp(min=1e-8))).sum(dim=-1, keepdim=True) / math.log(float(P))

    # 2. Local 5x5 spatial affinity stencil for K_t and C_t -> 25 + 25 = 50 dims
    idx = grid_bufs["stencil_idx"].unsqueeze(0).expand(B, P, 25)  # (B, P, 25)
    valid = grid_bufs["stencil_valid"].unsqueeze(0)  # (1, P, 25)
    k_stencil = torch.gather(K_t, dim=-1, index=idx) * valid
    c_stencil = torch.gather(C_t, dim=-1, index=idx) * valid

    # 3. Median-normalized local contrast & summary scalars (5 dims)
    local_contrast = torch.clamp(
        dist_t.median(dim=-1, keepdim=True).values / sigma_t.view(B, 1, 1), 0.0, c_max
    )
    k_mean = K_t.mean(dim=-1, keepdim=True)
    k_std = K_t.std(dim=-1, keepdim=True)
    c_mean = C_t.mean(dim=-1, keepdim=True)
    c_std = C_t.std(dim=-1, keepdim=True)

    node_feat = torch.cat(
        [flow, peak_match, ent_c, k_stencil, c_stencil, local_contrast, k_mean, k_std, c_mean, c_std],
        dim=-1,
    )  # (B, P, 59)
    return node_feat, K_t, C_t, outlier_mask


# ---------------------------------------------------------------------------
# 4. AdaLN-Zero Shared-Bias Relational Transformer Block (ARPT-WM)
# ---------------------------------------------------------------------------
class AdaLNRelationalBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, mlp_ratio: float = 2.5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))
        # AdaLN-Zero modulation from conditioning vector
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_lin[1].weight)
        nn.init.zeros_(self.ada_lin[1].bias)
        # Per-head scalar gate modulating the single shared 4D pairwise bias
        self.bias_gate = nn.Parameter(torch.ones(1, n_heads, 1, 1))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, shared_bias: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_lin(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        qkv = self.qkv(h).view(B, P, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_bias = shared_bias * self.bias_gate
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).contiguous().view(B, P, D)
        x = x + gate_msa.unsqueeze(1) * self.proj(out)

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class ARPTWM(nn.Module):
    """Affinity-Routed Patch Transport World Model (ARPT-WM).

    Strictly Sim(D) x R^D appearance-equivariant, 2D translation-equivariant router,
    single shared 4D pairwise bias, sharp multi-frame convex patch transport.
    """

    def __init__(
        self,
        patch_dim: int = 384,
        grid_size: int = 16,
        history_len: int = 3,
        action_dim: int = 2,
        proprio_dim: int = 0,
        d_rel: int = 256,
        depth: int = 4,
        n_heads: int = 8,
        mlp_ratio: float = 2.5,
        sparse_mode: str = "entmax15",  # "entmax15" | "softmax" | "topk_softmax"
        topk: int = 25,
        min_inv_temp: float = 1.5,
        use_global_gram: bool = False,
        winsor_c: float | None = None,
        use_pe_reanchor: bool = True,
        b_pe: torch.Tensor | None = None,
    ):
        super().__init__()
        self.patch_dim = patch_dim
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.d_rel = d_rel
        self.n_heads = n_heads
        self.sparse_mode = sparse_mode
        self.topk = topk
        self.min_inv_temp = float(min_inv_temp)
        self.use_global_gram = use_global_gram
        self.winsor_c = winsor_c
        self.use_pe_reanchor = use_pe_reanchor

        bufs = build_grid_buffers(grid_size)
        for k, v in bufs.items():
            self.register_buffer(f"grid_{k}", v, persistent=False)

        if b_pe is None:
            b_pe = torch.zeros(self.num_patches, patch_dim, dtype=torch.float32)
        self.register_buffer("b_pe", b_pe.clone().float())

        # Per-patch structural encoder (59 -> d_rel, zero P-dim flattening!)
        self.node_in = nn.Sequential(
            nn.Linear(59, d_rel),
            nn.LayerNorm(d_rel),
            nn.GELU(),
            nn.Linear(d_rel, d_rel),
        )
        # Action (+ optional proprio) conditioning MLP
        cond_in_dim = history_len * (action_dim + proprio_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim, d_rel),
            nn.SiLU(),
            nn.Linear(d_rel, d_rel),
        )
        # Single shared 4D pairwise bias MLP: 5 inputs (K_t, C_t, dr_y, dr_x, ||dr||) -> width 16 -> n_heads
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, n_heads),
        )
        self.blocks = nn.ModuleList(
            [AdaLNRelationalBlock(d_rel, n_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(d_rel)

        # Cross-frame sharp transport head: query from current state, keys for each history frame h
        self.d_trans = 64
        self.q_trans = nn.Linear(d_rel, self.d_trans)
        self.k_trans = nn.Linear(d_rel, history_len * self.d_trans)
        # Learned spatial displacement bias for transport logits (translation-equivariant!)
        self.trans_rel_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, history_len),
        )
        # Learnable identity-stay bias for latest frame (helps stability at init without breaking equivariance)
        self.stay_logit = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

    def _grid_bufs(self) -> dict[str, torch.Tensor]:
        return {
            "coords": self.grid_coords,
            "rel_feat": self.grid_rel_feat,
            "stencil_idx": self.grid_stencil_idx,
            "stencil_valid": self.grid_stencil_valid,
            "offdiag_mask": self.grid_offdiag_mask,
        }

    def forward_step(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        proprio_hist: torch.Tensor | None = None,
        return_kernel: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict Z_{t+1} from z_hist (B, H, P, D) and act_hist (B, H, A)."""
        B, H, P, D = z_hist.shape
        if self.use_pe_reanchor:
            b_pe = self.b_pe.view(1, 1, P, D)
            z_deb = z_hist - b_pe
        else:
            z_deb = z_hist

        bufs = self._grid_bufs()
        node_feat, K_t, C_t, outlier_mask = compute_rbf_and_structural_features(
            z_deb,
            bufs,
            use_global_gram=self.use_global_gram,
            winsor_c=self.winsor_c,
        )
        x = self.node_in(node_feat)  # (B, P, d_rel)

        if self.proprio_dim > 0 and proprio_hist is not None:
            cond_vec = torch.cat([act_hist, proprio_hist], dim=-1).reshape(B, -1)
        else:
            cond_vec = act_hist.reshape(B, -1)
        cond = self.cond_mlp(cond_vec)  # (B, d_rel)

        # Single shared 4D pairwise relational bias (B, h, P, P)
        rel_f = self.grid_rel_feat.unsqueeze(0).expand(B, P, P, 3)
        pair_in = torch.cat([K_t.unsqueeze(-1), C_t.unsqueeze(-1), rel_f], dim=-1)  # (B, P, P, 5)
        shared_bias = self.pair_bias_mlp(pair_in).permute(0, 3, 1, 2).contiguous()  # (B, h, P, P)

        for blk in self.blocks:
            x = blk(x, cond, shared_bias)
        h_out = self.out_norm(x)

        # Multi-frame transport logits: (B, P, H*P)
        q = self.q_trans(h_out)  # (B, P, d_trans)
        k_all = self.k_trans(h_out).view(B, P, H, self.d_trans)  # (B, P, H, d_trans)
        # Dot product per frame h: (B, H, P, P) -> transpose to (B, P, H, P)
        k_frames = k_all.permute(0, 2, 1, 3)  # (B, H, P, d_trans)
        q_exp = q.unsqueeze(1)  # (B, 1, P, d_trans)
        logits_h = torch.matmul(q_exp, k_frames.transpose(-1, -2)) / math.sqrt(self.d_trans)  # (B, H, P, P)
        trans_bias = self.trans_rel_mlp(pair_in).permute(0, 3, 1, 2)  # (B, H, P, P)
        logits_h = logits_h + trans_bias

        # Add identity-stay bias on the latest frame (h = H - 1) diagonal
        eye_mask = torch.eye(P, dtype=torch.bool, device=z_hist.device)
        logits_h[:, -1, eye_mask] = logits_h[:, -1, eye_mask] + self.stay_logit

        # No-register Winsorized outlier guard: prevent outlier tokens from acting as non-self sources
        if self.winsor_c is not None and outlier_mask.any():
            # outlier_mask: (B, H, P) -> mask key j when j != i (or h != H-1)
            src_out = outlier_mask.unsqueeze(2).expand(B, H, P, P).clone()
            src_out[:, -1, eye_mask] = False
            logits_h = logits_h.masked_fill(src_out, -1e9)

        # Flatten over (H, P) -> (B, P, H*P)
        logits = logits_h.permute(0, 2, 1, 3).reshape(B, P, H * P)
        inv_temp = self.min_inv_temp + F.softplus(self.log_inv_temp)
        scaled_logits = logits * inv_temp

        if self.sparse_mode == "entmax15":
            P_mat = entmax15(scaled_logits, dim=-1)
        elif self.sparse_mode == "topk_softmax":
            k_sel = min(self.topk, H * P)
            vals, inds = torch.topk(scaled_logits, k=k_sel, dim=-1)
            w_top = torch.softmax(vals, dim=-1)
            P_mat = torch.zeros_like(scaled_logits).scatter_(-1, inds, w_top)
        else:
            P_mat = torch.softmax(scaled_logits, dim=-1)

        # Pure convex re-anchored patch transport: Z_hat = P (Z_hist - B_pe) + B_pe
        z_bank = z_deb.reshape(B, H * P, D)
        z_pred_deb = torch.bmm(P_mat, z_bank)
        if self.use_pe_reanchor:
            z_pred = z_pred_deb + self.b_pe.unsqueeze(0)
        else:
            z_pred = z_pred_deb

        if return_kernel:
            return z_pred, P_mat
        return z_pred


# ---------------------------------------------------------------------------
# 5. B0_DINOWM_ViT (Official dense additive multi-frame ViT predictor)
# ---------------------------------------------------------------------------
class DenseViTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class B0DINOWMViT(nn.Module):
    """Dense additive multi-frame ViT predictor matching DINO-WM (2411.04983).

    Default dim=512, depth=6, heads=8, mlp_ratio=4.0 => ~19.9M params over H*P=768 tokens.
    Also supports optional DDP-WM-style copy gate (Veto1e_CopyGate_DINOWM).
    """

    def __init__(
        self,
        patch_dim: int = 384,
        grid_size: int = 16,
        history_len: int = 3,
        action_dim: int = 2,
        proprio_dim: int = 0,
        dim: int = 512,
        depth: int = 6,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        copy_gate: bool = False,
    ):
        super().__init__()
        self.patch_dim = patch_dim
        self.num_patches = grid_size * grid_size
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.copy_gate = copy_gate

        in_dim = patch_dim + action_dim + proprio_dim
        self.in_proj = nn.Linear(in_dim, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, history_len * self.num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([DenseViTBlock(dim, n_heads, mlp_ratio) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_head = nn.Linear(dim, patch_dim)
        if copy_gate:
            self.gate_head = nn.Linear(dim, 1)

    def forward_step(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        proprio_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, P, D = z_hist.shape
        act_exp = act_hist.unsqueeze(2).expand(B, H, P, self.action_dim)
        if self.proprio_dim > 0 and proprio_hist is not None:
            pro_exp = proprio_hist.unsqueeze(2).expand(B, H, P, self.proprio_dim)
            inp = torch.cat([z_hist, act_exp, pro_exp], dim=-1)
        else:
            inp = torch.cat([z_hist, act_exp], dim=-1)
        x = self.in_proj(inp.reshape(B, H * P, -1)) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        h_last = self.out_norm(x[:, -P:, :])
        delta = self.out_head(h_last)
        if self.copy_gate:
            g = torch.sigmoid(self.gate_head(h_last))
            return g * z_hist[:, -1] + (1.0 - g) * (z_hist[:, -1] + delta)
        return z_hist[:, -1] + delta


# ---------------------------------------------------------------------------
# 6. Veto-1 Steelman Baselines (Veto1a/b, Veto1c, Veto1d)
# ---------------------------------------------------------------------------
class Veto1IdValAttn(nn.Module):
    """Veto1a (with RGB ColorJitter) / Veto1b (with Haar O(D) aug):
    Pointer-attention patch transport P = softmax(Q(Z) K(Z)^T / sqrt(d)) Z_hist.
    Raw Z_t enters Q and K directly; value stream is already GL(D)-equivariant!
    """

    def __init__(
        self,
        patch_dim: int = 384,
        grid_size: int = 16,
        history_len: int = 3,
        action_dim: int = 2,
        proprio_dim: int = 0,
        dim: int = 256,
        depth: int = 4,
        n_heads: int = 8,
        b_pe: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_patches = grid_size * grid_size
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        if b_pe is None:
            b_pe = torch.zeros(self.num_patches, patch_dim, dtype=torch.float32)
        self.register_buffer("b_pe", b_pe.clone().float())

        in_dim = patch_dim + action_dim + proprio_dim
        self.in_proj = nn.Linear(in_dim, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, history_len * self.num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([DenseViTBlock(dim, n_heads, mlp_ratio=2.5) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.d_trans = 64
        self.q_proj = nn.Linear(dim, self.d_trans)
        self.k_proj = nn.Linear(dim, self.d_trans)
        self.stay_logit = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def forward_step(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        proprio_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, P, D = z_hist.shape
        z_deb = z_hist - self.b_pe.view(1, 1, P, D)
        act_exp = act_hist.unsqueeze(2).expand(B, H, P, self.action_dim)
        if self.proprio_dim > 0 and proprio_hist is not None:
            pro_exp = proprio_hist.unsqueeze(2).expand(B, H, P, self.proprio_dim)
            inp = torch.cat([z_deb, act_exp, pro_exp], dim=-1)
        else:
            inp = torch.cat([z_deb, act_exp], dim=-1)
        x = self.in_proj(inp.reshape(B, H * P, -1)) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        h_all = self.out_norm(x)  # (B, H*P, dim)
        q = self.q_proj(h_all[:, -P:, :])  # (B, P, d_trans)
        k = self.k_proj(h_all)  # (B, H*P, d_trans)
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_trans)  # (B, P, H*P)
        eye = torch.eye(P, dtype=torch.bool, device=z_hist.device)
        logits[:, :, -P:][:, eye] += self.stay_logit
        P_mat = torch.softmax(logits, dim=-1)
        z_pred_deb = torch.bmm(P_mat, z_deb.reshape(B, H * P, D))
        return z_pred_deb + self.b_pe.unsqueeze(0)


class Veto1cTiedChannelConv(nn.Module):
    """Veto1c: Exact GL(D)-equivariant & translation-equivariant local 5x5 spatial kernel
    predicted from RBF affinities (K_t, C_t, a_t) and applied identically to all D channels.
    """

    def __init__(
        self,
        patch_dim: int = 384,
        grid_size: int = 16,
        history_len: int = 3,
        action_dim: int = 2,
        proprio_dim: int = 0,
        d_rel: int = 256,
        depth: int = 4,
        n_heads: int = 8,
        b_pe: torch.Tensor | None = None,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        bufs = build_grid_buffers(grid_size)
        for k, v in bufs.items():
            self.register_buffer(f"grid_{k}", v, persistent=False)
        if b_pe is None:
            b_pe = torch.zeros(self.num_patches, patch_dim, dtype=torch.float32)
        self.register_buffer("b_pe", b_pe.clone().float())

        self.node_in = nn.Sequential(nn.Linear(59, d_rel), nn.LayerNorm(d_rel), nn.GELU(), nn.Linear(d_rel, d_rel))
        self.cond_mlp = nn.Sequential(
            nn.Linear(history_len * (action_dim + proprio_dim), d_rel), nn.SiLU(), nn.Linear(d_rel, d_rel)
        )
        self.pair_bias_mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, n_heads))
        self.blocks = nn.ModuleList([AdaLNRelationalBlock(d_rel, n_heads, mlp_ratio=2.5) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_rel)
        # Predict local 5x5 softmax kernel over latest frame (25 weights per patch)
        self.kernel_head = nn.Linear(d_rel, 25)
        nn.init.zeros_(self.kernel_head.weight)
        nn.init.zeros_(self.kernel_head.bias)
        self.kernel_head.bias.data[12] = 2.0  # center stay init

    def forward_step(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        proprio_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, P, D = z_hist.shape
        z_deb = z_hist - self.b_pe.view(1, 1, P, D)
        bufs = {
            "coords": self.grid_coords,
            "rel_feat": self.grid_rel_feat,
            "stencil_idx": self.grid_stencil_idx,
            "stencil_valid": self.grid_stencil_valid,
            "offdiag_mask": self.grid_offdiag_mask,
        }
        node_feat, K_t, C_t, _ = compute_rbf_and_structural_features(z_deb, bufs)
        x = self.node_in(node_feat)
        cond_vec = (
            torch.cat([act_hist, proprio_hist], dim=-1).reshape(B, -1)
            if (self.proprio_dim > 0 and proprio_hist is not None)
            else act_hist.reshape(B, -1)
        )
        cond = self.cond_mlp(cond_vec)
        rel_f = self.grid_rel_feat.unsqueeze(0).expand(B, P, P, 3)
        shared_bias = self.pair_bias_mlp(torch.cat([K_t.unsqueeze(-1), C_t.unsqueeze(-1), rel_f], dim=-1)).permute(
            0, 3, 1, 2
        ).contiguous()
        for blk in self.blocks:
            x = blk(x, cond, shared_bias)
        logits_local = self.kernel_head(self.out_norm(x))  # (B, P, 25)
        logits_local = logits_local.masked_fill(self.grid_stencil_valid.unsqueeze(0) < 0.5, -1e9)
        w = torch.softmax(logits_local, dim=-1)  # (B, P, 25)
        # Gather 5x5 neighborhood from z_deb[:, -1] -> (B, P, 25, D)
        z_last = z_deb[:, -1]  # (B, P, D)
        idx = self.grid_stencil_idx.reshape(-1)  # (P*25,)
        z_nb = z_last[:, idx, :].view(B, P, 25, D)
        z_pred_deb = (w.unsqueeze(-1) * z_nb).sum(dim=2)
        return z_pred_deb + self.b_pe.unsqueeze(0)


class Veto1dGramGridWarp(nn.Module):
    """Veto1d: Dense 2D flow field predicted from (K_t, C_t, v_hat_t, a_t) applied via
    bilinear F.grid_sample(Z_t - B_pe, grid) + B_pe.
    """

    def __init__(
        self,
        patch_dim: int = 384,
        grid_size: int = 16,
        history_len: int = 3,
        action_dim: int = 2,
        proprio_dim: int = 0,
        d_rel: int = 256,
        depth: int = 4,
        n_heads: int = 8,
        b_pe: torch.Tensor | None = None,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        bufs = build_grid_buffers(grid_size)
        for k, v in bufs.items():
            self.register_buffer(f"grid_{k}", v, persistent=False)
        if b_pe is None:
            b_pe = torch.zeros(self.num_patches, patch_dim, dtype=torch.float32)
        self.register_buffer("b_pe", b_pe.clone().float())

        # Base sampling grid in [-1, 1] for F.grid_sample (x, y order!)
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_size),
            torch.linspace(-1.0, 1.0, grid_size),
            indexing="ij",
        )
        self.register_buffer("base_grid", torch.stack([gx, gy], dim=-1).unsqueeze(0), persistent=False)

        self.node_in = nn.Sequential(nn.Linear(59, d_rel), nn.LayerNorm(d_rel), nn.GELU(), nn.Linear(d_rel, d_rel))
        self.cond_mlp = nn.Sequential(
            nn.Linear(history_len * (action_dim + proprio_dim), d_rel), nn.SiLU(), nn.Linear(d_rel, d_rel)
        )
        self.pair_bias_mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, n_heads))
        self.blocks = nn.ModuleList([AdaLNRelationalBlock(d_rel, n_heads, mlp_ratio=2.5) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_rel)
        self.flow_head = nn.Linear(d_rel, 2)
        nn.init.zeros_(self.flow_head.weight)
        nn.init.zeros_(self.flow_head.bias)

    def forward_step(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        proprio_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, P, D = z_hist.shape
        G = self.grid_size
        z_deb = z_hist - self.b_pe.view(1, 1, P, D)
        bufs = {
            "coords": self.grid_coords,
            "rel_feat": self.grid_rel_feat,
            "stencil_idx": self.grid_stencil_idx,
            "stencil_valid": self.grid_stencil_valid,
            "offdiag_mask": self.grid_offdiag_mask,
        }
        node_feat, K_t, C_t, _ = compute_rbf_and_structural_features(z_deb, bufs)
        x = self.node_in(node_feat)
        cond_vec = (
            torch.cat([act_hist, proprio_hist], dim=-1).reshape(B, -1)
            if (self.proprio_dim > 0 and proprio_hist is not None)
            else act_hist.reshape(B, -1)
        )
        cond = self.cond_mlp(cond_vec)
        rel_f = self.grid_rel_feat.unsqueeze(0).expand(B, P, P, 3)
        shared_bias = self.pair_bias_mlp(torch.cat([K_t.unsqueeze(-1), C_t.unsqueeze(-1), rel_f], dim=-1)).permute(
            0, 3, 1, 2
        ).contiguous()
        for blk in self.blocks:
            x = blk(x, cond, shared_bias)
        delta_flow = torch.tanh(self.flow_head(self.out_norm(x))) * 0.5  # (B, P, 2) in [-0.5, 0.5]
        grid = self.base_grid.expand(B, G, G, 2) + delta_flow.view(B, G, G, 2)
        z_img = z_deb[:, -1].view(B, G, G, D).permute(0, 3, 1, 2).contiguous()  # (B, D, G, G)
        warped = F.grid_sample(z_img, grid, mode="bilinear", padding_mode="border", align_corners=True)
        z_pred_deb = warped.permute(0, 2, 3, 1).reshape(B, P, D)
        return z_pred_deb + self.b_pe.unsqueeze(0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 7. P0-4 Fast Sort-Free, No-4D-Bias ARPT-WM Variant (avoids FP32 MATH fallback)
# ---------------------------------------------------------------------------
class AdaLNNoBiasBlock(nn.Module):
    """Standard AdaLN-Zero Transformer block WITHOUT 4D attn_mask so PyTorch FP32 SDPA
    dispatches fast EFFICIENT_ATTENTION instead of falling back to MATH kernel.
    Spatial locality is injected via zero-sort depthwise 5x5 Conv2d on the 16x16 grid.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 8, mlp_ratio: float = 2.5, grid_size: int = 16):
        super().__init__()
        self.grid_size = grid_size
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_lin[1].weight)
        nn.init.zeros_(self.ada_lin[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        G = self.grid_size
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_lin(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        # Depthwise 5x5 local spatial mixing (strictly 2D translation-equivariant, zero 4D bias!)
        h_2d = h.transpose(1, 2).view(B, D, G, G)
        h = h + self.dw_conv(h_2d).flatten(2).transpose(1, 2)
        qkv = self.qkv(h).view(B, P, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # No attn_mask -> fast memory-efficient SDPA in strict FP32!
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, P, D)
        x = x + gate_msa.unsqueeze(1) * self.proj(out)

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class ARPTWMFastNoSort(nn.Module):
    """P0-4 Sort-Free, No-4D-SDPA-Bias ARPT-WM variant:
      - Zero GPU sorts (replaces global_median + row_median + entmax-1.5 with clipped RMS scale
        + local 7x7 multi-frame window sharpened softmax transport);
      - Zero 4D requires_grad attn_bias (avoids FP32 SDPA MATH kernel fallback).
    """

    def __init__(
        self,
        patch_dim: int = 384,
        grid_size: int = 16,
        history_len: int = 3,
        action_dim: int = 2,
        proprio_dim: int = 0,
        d_rel: int = 256,
        depth: int = 4,
        n_heads: int = 8,
        mlp_ratio: float = 2.5,
        local_radius: int = 3,
        min_inv_temp: float = 2.0,
        b_pe: torch.Tensor | None = None,
    ):
        super().__init__()
        self.patch_dim = patch_dim
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.local_radius = local_radius
        self.win_size = (2 * local_radius + 1) ** 2  # 49 for r=3
        self.min_inv_temp = float(min_inv_temp)

        bufs = build_grid_buffers(grid_size)
        for k, v in bufs.items():
            self.register_buffer(f"grid_{k}", v, persistent=False)

        # Build local (2r+1)x(2r+1) transport window index table
        P = self.num_patches
        win_idx = torch.zeros((P, self.win_size), dtype=torch.long)
        win_valid = torch.zeros((P, self.win_size), dtype=torch.bool)
        center_pos = (2 * local_radius + 1) * local_radius + local_radius
        self.center_pos = center_pos
        for r in range(grid_size):
            for c in range(grid_size):
                i = r * grid_size + c
                k = 0
                for dr in range(-local_radius, local_radius + 1):
                    for dc in range(-local_radius, local_radius + 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < grid_size and 0 <= nc < grid_size:
                            win_idx[i, k] = nr * grid_size + nc
                            win_valid[i, k] = True
                        else:
                            win_idx[i, k] = i
                            win_valid[i, k] = False
                        k += 1
        self.register_buffer("win_idx", win_idx, persistent=False)
        self.register_buffer("win_valid", win_valid, persistent=False)

        if b_pe is None:
            b_pe = torch.zeros(P, patch_dim, dtype=torch.float32)
        self.register_buffer("b_pe", b_pe.clone().float())

        self.node_in = nn.Sequential(nn.Linear(59, d_rel), nn.LayerNorm(d_rel), nn.GELU(), nn.Linear(d_rel, d_rel))
        self.cond_mlp = nn.Sequential(
            nn.Linear(history_len * (action_dim + proprio_dim), d_rel), nn.SiLU(), nn.Linear(d_rel, d_rel)
        )
        self.blocks = nn.ModuleList(
            [AdaLNNoBiasBlock(d_rel, n_heads, mlp_ratio=mlp_ratio, grid_size=grid_size) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(d_rel)
        # Predict local (H * win_size) transport logits directly (zero sort, zero P x HP matmul!)
        self.local_trans_head = nn.Linear(d_rel, history_len * self.win_size)
        nn.init.zeros_(self.local_trans_head.weight)
        nn.init.zeros_(self.local_trans_head.bias)
        self.local_trans_head.bias.data[(history_len - 1) * self.win_size + center_pos] = 2.0
        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

    def forward_step(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        proprio_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, P, D = z_hist.shape
        z_deb = z_hist - self.b_pe.view(1, 1, P, D)
        z_t = z_deb[:, -1]
        z_prev = z_deb[:, -2] if H >= 2 else z_t

        # Sort-free clipped RMS distance scale (zero torch.median / sort!)
        dist_t = torch.cdist(z_t, z_t, p=2)
        dist_c = torch.cdist(z_t, z_prev, p=2)
        rms0 = dist_t.pow(2).mean(dim=(1, 2)).sqrt().detach().clamp(min=1e-5)  # (B,)
        dist_clip = torch.minimum(dist_t, 2.5 * rms0.view(B, 1, 1))
        sigma_t = dist_clip.pow(2).mean(dim=(1, 2)).sqrt().detach().clamp(min=1e-5)
        inv_2s2 = 1.0 / (2.0 * sigma_t.view(B, 1, 1).pow(2))
        K_t = torch.exp(-(dist_t * dist_t) * inv_2s2)
        C_t = torch.exp(-(dist_c * dist_c) * inv_2s2)

        # Dense flow + 5x5 stencil + sort-free row RMS contrast (59 dims)
        p_c = torch.softmax(10.0 * C_t, dim=-1)
        coords = self.grid_coords
        flow = coords.unsqueeze(0) - torch.matmul(p_c, coords)
        peak_match = C_t.max(dim=-1, keepdim=True).values
        ent_c = -(p_c * torch.log(p_c.clamp(min=1e-8))).sum(dim=-1, keepdim=True) / math.log(float(P))
        idx = self.grid_stencil_idx.unsqueeze(0).expand(B, P, 25)
        valid = self.grid_stencil_valid.unsqueeze(0)
        k_stencil = torch.gather(K_t, dim=-1, index=idx) * valid
        c_stencil = torch.gather(C_t, dim=-1, index=idx) * valid
        local_contrast = torch.clamp(dist_clip.mean(dim=-1, keepdim=True) / sigma_t.view(B, 1, 1), 0.0, 5.0)
        node_feat = torch.cat(
            [
                flow, peak_match, ent_c, k_stencil, c_stencil, local_contrast,
                K_t.mean(dim=-1, keepdim=True), K_t.std(dim=-1, keepdim=True),
                C_t.mean(dim=-1, keepdim=True), C_t.std(dim=-1, keepdim=True),
            ],
            dim=-1,
        )

        x = self.node_in(node_feat)
        cond_vec = (
            torch.cat([act_hist, proprio_hist], dim=-1).reshape(B, -1)
            if (self.proprio_dim > 0 and proprio_hist is not None)
            else act_hist.reshape(B, -1)
        )
        cond = self.cond_mlp(cond_vec)
        for blk in self.blocks:
            x = blk(x, cond)
        h_out = self.out_norm(x)

        logits = self.local_trans_head(h_out).view(B, P, H, self.win_size)
        valid_mask = self.win_valid.view(1, P, 1, self.win_size).expand(B, P, H, self.win_size)
        logits = logits.masked_fill(~valid_mask, -1e9).reshape(B, P, H * self.win_size)
        inv_temp = self.min_inv_temp + F.softplus(self.log_inv_temp)
        w = torch.softmax(logits * inv_temp, dim=-1).view(B, P, H, self.win_size)

        # Gather local (2r+1)x(2r+1) patches from all H frames via fast indexing
        flat_idx = self.win_idx.reshape(-1)  # (P*W,)
        # z_deb: (B, H, P, D) -> gather along P -> (B, H, P, W, D)
        z_win = z_deb[:, :, flat_idx, :].view(B, H, P, self.win_size, D).permute(0, 2, 1, 3, 4)
        z_pred_deb = (w.unsqueeze(-1) * z_win).sum(dim=(2, 3))
        return z_pred_deb + self.b_pe.unsqueeze(0)
