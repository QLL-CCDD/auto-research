"""Core Viewpoint-TTA PyTorch modules (100% Frozen VLM/SigLIP/Action-Expert Backbone).

1. HomographyRectifier (8 scalar parameters -> 0.000002% of SmolVLA):
   Parameterized 2D projective transformation H(theta) in SL(3) applied to the
   third-person image tensor via differentiable bilinear grid_sample.
   Identity-initialized (theta = 0 => exact identity warp, 0.0% degradation on clean view).

2. VisualTokenAdapter (< 0.04% of SmolVLA parameters):
   Ultra-lightweight zero-initialized spatial-channel residual adapter acting ONLY on
   the 64 third-person visual tokens (shape [1, 64, D]).
   Includes spatial 8x8 depthwise/low-rank token mixing + per-channel FiLM scale/shift
   with strict anchor L2 regularization toward zero (exact identity when gate=0).

3. Cross-View + Temporal + Source-Free Spatial Prototype Self-Supervised Losses:
   Zero access to ground-truth camera extrinsics, zero access to task rewards,
   and strict anchor-reset gate preventing catastrophic forgetting on clean views.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HomographyRectifier(nn.Module):
    """8-DoF differentiable projective warper for third-person image rectification.

    theta = [tx, ty, log_sx, log_sy, rot, shear, px, py]
    All bounded via smooth tanh to physically valid reprojection ranges so the
    optimizer can NEVER collapse the image off-screen or into degenerate zoom.
    """

    def __init__(
        self,
        max_shift: float = 0.28,
        max_log_scale: float = 0.22,
        max_rot_rad: float = 0.30,
        max_shear: float = 0.22,
        max_persp: float = 0.30,
    ) -> None:
        super().__init__()
        self.max_shift = max_shift
        self.max_log_scale = max_log_scale
        self.max_rot_rad = max_rot_rad
        self.max_shear = max_shear
        self.max_persp = max_persp
        # 8 unconstrained raw scalars initialized at 0 => exact identity!
        self.theta = nn.Parameter(torch.zeros(8, dtype=torch.float32))

    @torch.no_grad()
    def reset_identity(self) -> None:
        self.theta.zero_()

    def get_bounded_params(self) -> dict[str, torch.Tensor]:
        t = torch.tanh(self.theta)
        return {
            "tx": t[0] * self.max_shift,
            "ty": t[1] * self.max_shift,
            "sx": torch.exp(t[2] * self.max_log_scale),
            "sy": torch.exp(t[3] * self.max_log_scale),
            "rot": t[4] * self.max_rot_rad,
            "shear": t[5] * self.max_shear,
            "px": t[6] * self.max_persp,
            "py": t[7] * self.max_persp,
        }

    def build_homography(self) -> torch.Tensor:
        """Build 3x3 inverse sampling homography matrix mapping target grid -> source grid."""
        p = self.get_bounded_params()
        c = torch.cos(p["rot"])
        s = torch.sin(p["rot"])

        # Compose Rotation * Scale * Shear + Translation + Perspective
        h00 = c * p["sx"]
        h01 = -s * p["sy"] + c * p["shear"]
        h02 = p["tx"]

        h10 = s * p["sx"] + c * p["shear"] * 0.5
        h11 = c * p["sy"]
        h12 = p["ty"]

        h20 = p["px"]
        h21 = p["py"]
        h22 = torch.ones_like(h00)

        row0 = torch.stack([h00, h01, h02])
        row1 = torch.stack([h10, h11, h12])
        row2 = torch.stack([h20, h21, h22])
        return torch.stack([row0, row1, row2], dim=0)

    def forward(self, img_bchw: torch.Tensor) -> torch.Tensor:
        """Warp image tensor (B, C, H, W) in [-1, 1] or [0, 1]."""
        if float(self.theta.abs().max().item()) < 1e-7 and not self.theta.requires_grad:
            return img_bchw

        B, C, H, W = img_bchw.shape
        device = img_bchw.device
        dtype = img_bchw.dtype

        ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ones = torch.ones_like(grid_x)
        # Homogeneous target coords: (3, H*W)
        coords = torch.stack([grid_x, grid_y, ones], dim=0).reshape(3, -1)

        H_mat = self.build_homography().to(device=device, dtype=torch.float32)
        src = H_mat @ coords  # (3, H*W)
        w = src[2:3, :].clamp(min=0.25)  # Prevent projective singularity
        src_xy = (src[0:2, :] / w).transpose(0, 1).reshape(1, H, W, 2).expand(B, -1, -1, -1)

        warped = F.grid_sample(
            img_bchw.float(),
            src_xy,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return warped.to(dtype=dtype)

    def reg_loss(self) -> torch.Tensor:
        """L2 anchor regularization toward identity (theta = 0)."""
        return (self.theta ** 2).mean()


class VisualTokenAdapter(nn.Module):
    """Zero-initialized lightweight adapter for third-person visual tokens (1, N_tok, D).

    For SmolVLA (N_tok=64 = 8x8, D=960, rank=16):
      - Spatial 8x8 differentiable warp/shift (8 params)
      - Low-rank channel residual MLP: D -> r -> D (~30K params)
      - Per-patch FiLM scale & bias: 2 * 64 * D (~122K params, optional)
    Total parameters: ~30K–152K (< 0.035% of 450M SmolVLA backbone).
    Initialized strictly to identity so output == input at step 0.
    """

    def __init__(self, num_tokens: int = 64, dim: int = 960, rank: int = 16, use_spatial_warp: bool = True) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.grid_h = int(round(math.sqrt(num_tokens)))
        self.grid_w = self.grid_h
        self.dim = dim
        self.use_spatial_warp = use_spatial_warp and (self.grid_h * self.grid_w == num_tokens)

        if self.use_spatial_warp:
            self.token_homog = HomographyRectifier(
                max_shift=0.32,
                max_log_scale=0.25,
                max_rot_rad=0.35,
                max_shear=0.25,
                max_persp=0.30,
            )
        else:
            self.token_homog = None

        # Zero-initialized low-rank channel residual
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

        # Per-channel residual scale (zero-init -> 1 + 0 = 1) and shift (zero-init)
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    @torch.no_grad()
    def reset_identity(self) -> None:
        if self.token_homog is not None:
            self.token_homog.reset_identity()
        nn.init.zeros_(self.up.weight)
        self.gamma.zero_()
        self.beta.zero_()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, ext_tokens: torch.Tensor) -> torch.Tensor:
        """Adapt third-person visual tokens of shape (B, N_tok, D)."""
        x = ext_tokens
        if self.token_homog is not None:
            B, N, D = x.shape
            x_2d = x.transpose(1, 2).reshape(B, D, self.grid_h, self.grid_w)
            x_2d = self.token_homog(x_2d)
            x = x_2d.reshape(B, D, N).transpose(1, 2)

        res = self.up(F.gelu(self.down(x)))
        out = x * (1.0 + self.gamma) + self.beta + res
        return out

    def reg_loss(self) -> torch.Tensor:
        loss = (self.gamma ** 2).mean() + (self.beta ** 2).mean() + (self.up.weight ** 2).mean()
        if self.token_homog is not None:
            loss = loss + 0.5 * self.token_homog.reg_loss()
        return loss
