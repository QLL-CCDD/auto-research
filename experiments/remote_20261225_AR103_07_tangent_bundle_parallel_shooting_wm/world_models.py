"""Frozen high-dimensional latent world models (AE/FNO-AE and SIGReg-JEPA) for AR103-07.

Design requirements:
- C^infinity smooth activations (SiLU/GELU) inside f_theta for exact C^1 Armijo line search & clean Jacobians.
- Support BOTH Reconstruction-based AE/FNO-AE and Decoder-Free SIGReg-JEPA (LeWM/PDE-JEPA style)
  so Step 0 can rigorously audit r_global_95 / r_local_95 on BOTH families.
- Strict FP32 training (allow_tf32=False) and seamless .double() conversion for FP64 invariance audit.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Smooth Latent Transition Model (Shared across AE and JEPA)
# =============================================================================

class SimNorm(nn.Module):
    """TD-MPC2 Simplicial Normalization (arXiv:2310.16828): C^infty smooth product-of-simplices projection."""

    def __init__(self, group_size: int = 8, temperature: float = 1.0):
        super().__init__()
        self.group_size = group_size
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x = x.reshape(*orig_shape[:-1], -1, self.group_size)
        x = F.softmax(x / self.temperature, dim=-1)
        return x.reshape(*orig_shape)


class LatentDynamics(nn.Module):
    """Residual MLP transition model z_{t+1} = z_t + MLP(z_t, a_t) with smooth SiLU activations."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 512,
        n_layers: int = 3,
        out_simnorm: bool = False,
        simnorm_group: int = 8,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.out_simnorm = out_simnorm
        self.simnorm = SimNorm(group_size=simnorm_group) if out_simnorm else None
        layers = []
        in_dim = latent_dim + action_dim
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.net = nn.Sequential(*layers)
        # Near-identity initialization for stable multi-step rollouts
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, a], dim=-1)
        if self.simnorm is not None:
            # Predict logits residual around log(z + eps) or directly map to SimNorm
            return self.simnorm(torch.log(z.clamp(min=1e-4)) + self.net(x))
        return z + self.net(x)


# =============================================================================
# 1D Spectral/Conv Encoders & Decoders for P1 (Kuramoto-Sivashinsky N=128)
# =============================================================================

class SpectralConv1d(nn.Module):
    """1D Fourier Neural Operator layer (periodic domain)."""

    def __init__(self, in_ch: int, out_ch: int, modes: int = 24):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes = modes
        scale = 1.0 / math.sqrt(in_ch * out_ch)
        self.weight_re = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))
        self.weight_im = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N)
        B, C, N = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        m = min(self.modes, x_ft.shape[-1])
        xr = x_ft[:, :, :m].real
        xi = x_ft[:, :, :m].imag
        wr = self.weight_re[:, :, :m]
        wi = self.weight_im[:, :, :m]
        out_re = torch.einsum("bim,iom->bom", xr, wr) - torch.einsum("bim,iom->bom", xi, wi)
        out_im = torch.einsum("bim,iom->bom", xr, wi) + torch.einsum("bim,iom->bom", xi, wr)
        out_ft = torch.zeros(B, self.out_ch, x_ft.shape[-1], dtype=x_ft.dtype, device=x.device)
        out_ft[:, :, :m] = torch.complex(out_re, out_im)
        return torch.fft.irfft(out_ft, n=N, dim=-1)


class FNO1DEncoder(nn.Module):
    """FNO + Periodic Conv1d encoder mapping 1D PDE field (B, 128) -> latent z (B, D)."""

    def __init__(self, grid_n: int = 128, latent_dim: int = 256, width: int = 48):
        super().__init__()
        self.lift = nn.Conv1d(1, width, kernel_size=1)
        self.spec1 = SpectralConv1d(width, width, modes=24)
        self.w1 = nn.Conv1d(width, width, kernel_size=1)
        self.conv_down = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(width, width * 2, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(width * 2, width * 2, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(),
        )
        flat_dim = (width * 2) * (grid_n // 8)
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.SiLU(),
            nn.Linear(512, latent_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = self.lift(u.unsqueeze(1))
        x = F.silu(self.spec1(x) + self.w1(x))
        x = self.conv_down(x)
        return self.head(x.flatten(1))


class FNO1DDecoder(nn.Module):
    """Decoder mapping latent z (B, D) -> 1D PDE field (B, 128)."""

    def __init__(self, grid_n: int = 128, latent_dim: int = 256, width: int = 48):
        super().__init__()
        self.grid_n = grid_n
        self.init_n = grid_n // 8
        self.width = width
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, (width * 2) * self.init_n),
            nn.SiLU(),
        )
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(width * 2, width * 2, kernel_size=5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(width * 2, width, kernel_size=5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(width, 1, kernel_size=5, padding=2, padding_mode="circular"),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).reshape(z.shape[0], self.width * 2, self.init_n)
        return self.up(h).squeeze(1)


# =============================================================================
# 2D Visual Conv Encoders & Decoders for C1 (Acrobot 2x32x32)
# =============================================================================

class Conv2DEncoder(nn.Module):
    """Conv2D encoder mapping 2-channel 32x32 visual frames -> latent z (B, D)."""

    def __init__(self, in_ch: int = 2, latent_dim: int = 192, base_ch: int = 32, use_simnorm: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=4, stride=2, padding=1),  # 2x2
            nn.SiLU(),
        )
        head_layers = [
            nn.Linear(base_ch * 4 * 4, 384),
            nn.SiLU(),
            nn.Linear(384, latent_dim),
        ]
        if use_simnorm:
            head_layers.append(SimNorm(group_size=8, temperature=1.0))
        self.head = nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        return self.head(h.flatten(1))


class Conv2DDecoder(nn.Module):
    """Conv2D decoder mapping latent z (B, D) -> 2x32x32 image."""

    def __init__(self, out_ch: int = 2, latent_dim: int = 192, base_ch: int = 32):
        super().__init__()
        self.base_ch = base_ch
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.SiLU(),
            nn.Linear(384, base_ch * 4 * 4),
            nn.SiLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 4, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(base_ch, out_ch, kernel_size=4, stride=2, padding=1),  # 32x32
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).reshape(z.shape[0], self.base_ch * 4, 2, 2)
        return self.deconv(h)


# =============================================================================
# SIGReg / Isotropic Gaussian Regularizer (LeWM / JEPA style)
# =============================================================================

def sigreg_loss(z: torch.Tensor, n_slices: int = 64, n_knots: int = 17) -> torch.Tensor:
    """Anti-collapse SIGReg + VICReg variance/covariance regularizer (LeWM / JEPA style).

    Combines:
      1. Repulsive per-dimension std hinge (non-zero gradient at z=0, preventing collapse to 0).
      2. Off-diagonal covariance decorrelation.
      3. Sliced Epps-Pulley isotropic Gaussian CF test along random unit directions.
    """
    B, D = z.shape
    z_centered = z - z.mean(dim=0, keepdim=True)
    # 1. Variance hinge: enforce std >= 1.0 along active coordinates (strictly repulsive near 0)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).pow(2).mean() + 0.1 * F.relu(std - 2.0).pow(2).mean()
    # 2. Covariance decorrelation
    cov = (z_centered.T @ z_centered) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / D
    # 3. Sliced Epps-Pulley characteristic-function test vs N(0, 1)
    dirs = torch.randn(D, n_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z_centered @ dirs  # (B, n_slices)
    t = torch.linspace(-3.0, 3.0, n_knots, device=z.device, dtype=z.dtype)
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    cf_re = torch.cos(angles).mean(dim=0)
    cf_im = torch.sin(angles).mean(dim=0)
    target_re = torch.exp(-0.5 * t * t).view(1, -1)
    w = torch.exp(-0.5 * t * t).view(1, -1)
    ep_loss = (((cf_re - target_re) ** 2 + cf_im ** 2) * w).mean()
    return 2.0 * var_loss + 0.04 * cov_loss + 1.0 * ep_loss


# =============================================================================
# Unified World Model Container & Training Loop
# =============================================================================

class LatentWorldModel(nn.Module):
    """Unified frozen world model container supporting both AE and SIGReg-JEPA modes."""

    def __init__(
        self,
        encoder: nn.Module,
        dynamics: LatentDynamics,
        decoder: nn.Module | None = None,
        mode: str = "ae",
    ):
        super().__init__()
        self.encoder = encoder
        self.dynamics = dynamics
        self.decoder = decoder
        self.mode = mode
        self.latent_dim = dynamics.latent_dim
        self.action_dim = dynamics.action_dim

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def step(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.dynamics(z, a)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        H = actions.shape[-2]
        zs = [z0]
        z = z0
        for t in range(H):
            z = self.dynamics(z, actions[..., t, :])
            zs.append(z)
        return torch.stack(zs, dim=-2)


def train_world_model(
    wm: LatentWorldModel,
    obs_traj: torch.Tensor,
    act_traj: torch.Tensor,
    n_steps: int = 800,
    batch_size: int = 64,
    rollout_k: int = 6,
    lr: float = 1e-3,
    sigreg_weight: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Train a world model (AE or SIGReg-JEPA) on pre-collected trajectories."""
    torch.manual_seed(seed)
    device = obs_traj.device
    N_traj, T_plus_1 = obs_traj.shape[0], obs_traj.shape[1]
    T = T_plus_1 - 1

    opt = torch.optim.AdamW(wm.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    wm.train()
    last_metrics = {}
    for step_i in range(n_steps):
        traj_idx = torch.randint(0, N_traj, (batch_size,), device=device)
        t0 = torch.randint(0, T - rollout_k, (batch_size,), device=device)

        # Gather sub-sequences of length rollout_k + 1
        t_offsets = torch.arange(rollout_k + 1, device=device)[None, :] + t0[:, None]  # (B, K+1)
        b_idx = traj_idx[:, None].expand_as(t_offsets)
        obs_seq = obs_traj[b_idx, t_offsets]  # (B, K+1, *obs_shape)
        act_seq = act_traj[traj_idx[:, None].expand(batch_size, rollout_k), t_offsets[:, :-1]]  # (B, K, d_a)

        obs_flat = obs_seq.reshape(-1, *obs_seq.shape[2:])
        z_all = wm.encode(obs_flat).reshape(batch_size, rollout_k + 1, -1)

        # Multi-step latent dynamics prediction
        z_pred = z_all[:, 0]
        dyn_loss = torch.zeros((), device=device, dtype=z_all.dtype)
        for k in range(rollout_k):
            z_pred = wm.step(z_pred, act_seq[:, k])
            target = z_all[:, k + 1].detach() if wm.mode == "jepa" else z_all[:, k + 1]
            dyn_loss = dyn_loss + F.mse_loss(z_pred, target)
        dyn_loss = dyn_loss / rollout_k

        if wm.mode == "ae":
            assert wm.decoder is not None
            rec = wm.decoder(z_all.reshape(-1, wm.latent_dim)).reshape_as(obs_seq)
            rec_loss = F.mse_loss(rec, obs_seq)
            reg_loss = 1e-5 * (z_all ** 2).mean()
            loss = rec_loss + 2.0 * dyn_loss + reg_loss
        elif wm.mode == "jepa":
            # Anti-collapse SIGReg + VICReg prevents collapse while keeping encoder decoder-free
            # Use non-detached z_all[:, 0] + multi-step detached targets + mild inverse/action sensitivity
            z_flat = z_all.reshape(-1, wm.latent_dim)
            s_loss = sigreg_loss(z_flat)
            # Also penalize trivial temporal constancy: encourage ||z_{t+1} - z_t|| to track ||obs_{t+1} - obs_t||
            # (pure self-supervised observation-change contrast, zero decoder!)
            obs_diff = (obs_seq[:, 1:] - obs_seq[:, :-1]).reshape(batch_size, rollout_k, -1)
            obs_d = torch.linalg.norm(obs_diff, dim=-1)
            z_d = torch.linalg.norm(z_all[:, 1:] - z_all[:, :-1], dim=-1)
            # Scale-invariant correlation alignment between latent step norm and obs step norm
            obs_dn = obs_d / (obs_d.mean() + 1e-6)
            z_dn = z_d / (z_d.mean() + 1e-6)
            temp_loss = F.mse_loss(z_dn, obs_dn)
            loss = dyn_loss + sigreg_weight * s_loss + 0.1 * temp_loss
            rec_loss = torch.zeros((), device=device)
            reg_loss = s_loss
        else:
            raise ValueError(f"Unknown mode: {wm.mode}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()
        sched.step()

        if step_i == n_steps - 1:
            last_metrics = {
                "loss": float(loss.item()),
                "dyn_loss": float(dyn_loss.item()),
                "rec_loss": float(rec_loss.item()),
                "reg_loss": float(reg_loss.item()),
            }

    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    return last_metrics


@torch.no_grad()
def build_replay_memory(
    wm: LatentWorldModel,
    obs_traj: torch.Tensor,
    max_pairs: int = 15000,
    batch_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode all replay trajectories into (Z_cur, Z_next) transition pairs in R^(M x D)."""
    wm.eval()
    N_traj, T_plus_1 = obs_traj.shape[0], obs_traj.shape[1]
    flat = obs_traj.reshape(-1, *obs_traj.shape[2:])
    zs = []
    for i in range(0, flat.shape[0], batch_size):
        zs.append(wm.encode(flat[i : i + batch_size]))
    z_traj = torch.cat(zs, dim=0).reshape(N_traj, T_plus_1, -1)
    z_cur = z_traj[:, :-1, :].reshape(-1, wm.latent_dim)
    z_next = z_traj[:, 1:, :].reshape(-1, wm.latent_dim)
    if z_cur.shape[0] > max_pairs:
        idx = torch.linspace(0, z_cur.shape[0] - 1, max_pairs, device=z_cur.device).long()
        z_cur = z_cur[idx]
        z_next = z_next[idx]
    return z_cur.contiguous(), z_next.contiguous()
