#!/usr/bin/env python3
"""Models, geometric operators (L_PT, L_Lie, SIGReg), baselines, and pure frozen-WM evaluation for AR108-04 GaugeFlat-LAM.

Strictly enforces:
  - torch.float32 + allow_tf32=False (no fp16/bf16)
  - ZERO ground-truth action labels during LAM pretraining (assert_zero_action_label_leakage)
  - Stop-gradient on z_t, z_{t+1} inside L_PT and L_Lie
  - Pure frozen-WM evaluation ONLY (probing, 100-shot state-free linear calibration u = W a + b,
    LRC_10/30 open-loop rollout, closed-loop visual CEM planning) — ZERO BC/VLA/RL policy training!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp


# ---------------------------------------------------------------------------
# Hard Guard: Zero Action Label Leakage in LAM Pretraining
# ---------------------------------------------------------------------------

FORBIDDEN_ACTION_KEYS = ("action", "actions", "a", "a_t", "gt_action", "gt_actions", "act")


def assert_zero_action_label_leakage(batch: dict[str, Any], arm_name: str) -> None:
    """Hard assertion that NO ground-truth action tensor enters any action-free LAM training batch."""
    if not isinstance(batch, dict):
        raise TypeError(f"Expected dict batch for leakage audit, got {type(batch)}")
    for k in batch.keys():
        kl = str(k).lower()
        if kl in FORBIDDEN_ACTION_KEYS or "action" in kl:
            raise AssertionError(
                f"HARD RED-LINE VIOLATION ({arm_name}): ground-truth action key {k!r} leaked into action-free LAM batch!"
            )


# ---------------------------------------------------------------------------
# Exact SIGReg (Sketched Isotropic Gaussian Regularization — LeWM 2603.19312)
# ---------------------------------------------------------------------------

class SIGRegLoss(nn.Module):
    """Epps-Pulley random-projection characteristic-function Gaussianity loss in strict float32."""

    def __init__(self, n_slices: int = 64, t_max: float = 3.0, n_quad: int = 17) -> None:
        super().__init__()
        self.n_slices = int(n_slices)
        t_grid = torch.linspace(0.0, float(t_max), int(n_quad), dtype=torch.float32)
        dt = float(t_max) / max(int(n_quad) - 1, 1)
        weights = torch.full_like(t_grid, dt)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        # Gaussian weighting w(t) = exp(-t^2 / 2)
        gauss_w = torch.exp(-0.5 * t_grid * t_grid)
        self.register_buffer("t_grid", t_grid)  # (Q,)
        self.register_buffer("quad_w", weights * gauss_w)  # (Q,)
        self.register_buffer("target_cf", torch.exp(-0.5 * t_grid * t_grid))  # (Q,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D)
        b, d = x.shape
        # Anti-collapse variance floor + mean anchor (eliminates x=0 zero-gradient saddle of Epps-Pulley!)
        mean_pen = x.mean(dim=0).pow(2).mean()
        std_x = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
        var_hinge = F.relu(1.0 - std_x).pow(2).mean()

        if d == 1:
            proj = x  # (B, 1)
        else:
            dirs = torch.randn((d, self.n_slices), device=x.device, dtype=torch.float32)
            dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
            proj = x @ dirs  # (B, M)
        # (B, M, Q)
        angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        cf_re = torch.cos(angles).mean(dim=0)  # (M, Q)
        cf_im = torch.sin(angles).mean(dim=0)  # (M, Q)
        diff_sq = (cf_re - self.target_cf.view(1, -1)).pow(2) + cf_im.pow(2)
        # Integrate over t >= 0 (symmetric integrand -> factor 2)
        ep_stat = 2.0 * (diff_sq * self.quad_w.view(1, -1)).sum(dim=-1)
        return ep_stat.mean() + 2.0 * var_hinge + 0.5 * mean_pen


# ---------------------------------------------------------------------------
# Regime B From-Scratch Pixel Encoder (d=192, shared across all Regime B arms)
# ---------------------------------------------------------------------------

class PixelEncoderRegimeB(nn.Module):
    """From-scratch ConvNet pixel encoder (3, H, W) -> R^{latent_dim} (strict float32)."""

    def __init__(self, latent_dim: int = 192) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 192, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 16, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, self.latent_dim),
        )

    def forward(self, img_chw_01: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(img_chw_01))


class PixelDecoderRegimeB(nn.Module):
    """Lightweight pixel reconstruction head for Regime B (shared identically across ALL Regime B arms)."""

    def __init__(self, latent_dim: int = 192) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.SiLU(),
            nn.Linear(384, 192 * 4 * 4),
            nn.SiLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),     # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], 192, 4, 4)
        return self.deconv(h)


# ---------------------------------------------------------------------------
# Gradient Reversal Layer (for B3_CLAW_GRL_LAM, CLAW 2606.04130)
# ---------------------------------------------------------------------------

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, alpha)


class GRLAdversary(nn.Module):
    """Predicts z_{t+1} (or z_t) from u_t alone through a Gradient Reversal Layer (CLAW 2606.04130)."""

    def __init__(self, action_dim: int, latent_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, u: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(u, alpha))


# ---------------------------------------------------------------------------
# IDMs (Standard Continuous IDM, DeltaIDM Veto1b, VQ-LAM B2)
# ---------------------------------------------------------------------------

class ContinuousIDM(nn.Module):
    """u_t = I_psi(s_t, z_{t+1}) in R^{m_latent}, supporting k-frame stacked state s_t."""

    def __init__(self, state_dim: int, latent_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            nn.Linear(state_dim + latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, s_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        z_t_last = s_t[..., -self.latent_dim :]
        inp = torch.cat([s_t, z_tp1, z_tp1 - z_t_last], dim=-1)
        return self.net(inp)


class DeltaOnlyIDM(nn.Module):
    """Veto1b_DeltaIDM_LAM: state-free difference IDM u_t = I_psi(z_{t+1} - z_t)."""

    def __init__(self, state_dim: int, latent_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, s_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        z_t_last = s_t[..., -self.latent_dim :]
        return self.net(z_tp1 - z_t_last)


class VQCodebook(nn.Module):
    """B2_VQ_LAM: Discrete Vector-Quantized latent action codebook (LAPO / Lachapelle 2510.01337)."""

    def __init__(self, num_codes: int, action_dim: int, beta: float = 0.25) -> None:
        super().__init__()
        self.num_codes = int(num_codes)
        self.action_dim = int(action_dim)
        self.beta = float(beta)
        self.codebook = nn.Embedding(self.num_codes, self.action_dim)
        nn.init.uniform_(self.codebook.weight, -1.0, 1.0)

    def forward(self, u_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # u_e: (B, m)
        w = self.codebook.weight  # (K, m)
        dists = (
            u_e.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * (u_e @ w.t())
            + w.pow(2).sum(dim=-1).unsqueeze(0)
        )
        idx = dists.argmin(dim=-1)
        u_q = self.codebook(idx)
        loss_vq = F.mse_loss(u_q, u_e.detach()) + self.beta * F.mse_loss(u_e, u_q.detach())
        # Straight-through estimator
        u_st = u_e + (u_q - u_e).detach()
        return u_st, loss_vq, idx

    @torch.no_grad()
    def snap(self, u: torch.Tensor) -> torch.Tensor:
        """Snap arbitrary calibrated continuous u to nearest codebook vector."""
        orig_shape = u.shape
        u_flat = u.reshape(-1, self.action_dim)
        w = self.codebook.weight
        dists = (
            u_flat.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * (u_flat @ w.t())
            + w.pow(2).sum(dim=-1).unsqueeze(0)
        )
        idx = dists.argmin(dim=-1)
        return self.codebook(idx).reshape(orig_shape)


# ---------------------------------------------------------------------------
# FDMs: Nonlinear (LeWM / B1-B4), Control-Affine (GaugeFlat / Oracle_Affine), Additive (Veto1a)
# ---------------------------------------------------------------------------

class NonlinearFDM(nn.Module):
    """Steelman Nonlinear residual FDM with dedicated action embedding (prevents m:state_dim dilution!)."""

    def __init__(self, state_dim: int, latent_dim: int, action_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.s_proj = nn.Sequential(nn.Linear(state_dim, 384), nn.LayerNorm(384), nn.SiLU())
        self.u_proj = nn.Sequential(nn.Linear(action_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(384 + 128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)

    def forward(self, s_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        z_t_last = s_t[..., -self.latent_dim :]
        hs = self.s_proj(s_t)
        hu = self.u_proj(u_t)
        return z_t_last + self.net(torch.cat([hs, hu], dim=-1))


class ControlFieldNet(nn.Module):
    """Smooth MLP outputting control Jacobian J_phi(s_t) in R^{d x m} (with optional perturbed-affine B_0)."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        perturbed_affine: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.perturbed_affine = bool(perturbed_affine)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, latent_dim * action_dim)
        nn.init.normal_(self.fc3.weight, std=0.01)
        nn.init.zeros_(self.fc3.bias)
        if self.perturbed_affine:
            self.B0 = nn.Parameter(torch.randn(latent_dim, action_dim, dtype=torch.float32) * 0.05)
        else:
            self.B0 = None

    def delta_j(self, s: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(s)))
        h = F.silu(self.ln2(self.fc2(h)))
        out = self.fc3(h)
        return out.view(*s.shape[:-1], self.latent_dim, self.action_dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        dj = self.delta_j(s)
        if self.B0 is not None:
            return self.B0.unsqueeze(0) + dj
        return dj

    def forward_with_pair_jvp(self, s: torch.Tensor, idx_i: int, idx_j: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact O(1) analytical forward-mode JVP for ONE randomly sampled pair (i, j).

        Computes:
          j_val: (B, d, m)
          dvj_vi: (B, d) = (D_{z_t} V_j(s_t)) V_i(s_t)
          dvi_vj: (B, d) = (D_{z_t} V_i(s_t)) V_j(s_t)
        Handles both k=1 (state_dim == d) and k=3 frame stacking (state_dim == k*d) exactly!
        """
        b, sd = s.shape
        d = self.latent_dim
        m = self.action_dim

        def _ln_primal(x: torch.Tensor, ln: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mu = x.mean(dim=-1, keepdim=True)
            xc = x - mu
            var = xc.pow(2).mean(dim=-1, keepdim=True)
            inv_std = torch.rsqrt(var + ln.eps)
            x_hat = xc * inv_std
            return x_hat * ln.weight + ln.bias, x_hat, inv_std

        def _ln_tangent(dx: torch.Tensor, x_hat: torch.Tensor, inv_std: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
            dxc = dx - dx.mean(dim=-1, keepdim=True)
            proj = (x_hat * dxc).mean(dim=-1, keepdim=True)
            return inv_std * (dxc - x_hat * proj) * ln.weight

        a1 = F.linear(s, self.fc1.weight, self.fc1.bias)
        n1, xh1, is1 = _ln_primal(a1, self.ln1)
        s1 = torch.sigmoid(n1)
        h1 = n1 * s1
        ds1 = (s1 * (1.0 + n1 * (1.0 - s1))).unsqueeze(1)  # (B, 1, H)

        a2 = F.linear(h1, self.fc2.weight, self.fc2.bias)
        n2, xh2, is2 = _ln_primal(a2, self.ln2)
        s2 = torch.sigmoid(n2)
        h2 = n2 * s2
        ds2 = (s2 * (1.0 + n2 * (1.0 - s2))).unsqueeze(1)  # (B, 1, H)

        out = F.linear(h2, self.fc3.weight, self.fc3.bias)
        j_val = out.view(b, d, m)
        if self.B0 is not None:
            j_val = j_val + self.B0.unsqueeze(0)

        # Build ONLY 2 tangent vectors [V_i, V_j] placed in the newest frame slot of s_t -> (B, 2, state_dim)
        v_pair = torch.stack([j_val[:, :, idx_i], j_val[:, :, idx_j]], dim=1)  # (B, 2, d)
        if sd > d:
            # Only the latest frame z_t is perturbed; past frames z_{t-2}, z_{t-1} have 0 tangent!
            da1 = F.linear(v_pair, self.fc1.weight[:, -d:], None)
        else:
            da1 = F.linear(v_pair, self.fc1.weight, None)
        dn1 = _ln_tangent(da1, xh1.unsqueeze(1), is1.unsqueeze(1), self.ln1)
        dh1 = dn1 * ds1

        da2 = F.linear(dh1, self.fc2.weight, None)
        dn2 = _ln_tangent(da2, xh2.unsqueeze(1), is2.unsqueeze(1), self.ln2)
        dh2 = dn2 * ds2

        dout = F.linear(dh2, self.fc3.weight, None).view(b, 2, d, m)  # (B, 2_tangent, d, m_col)
        dvj_vi = dout[:, 0, :, idx_j]  # (D_z V_j) V_i
        dvi_vj = dout[:, 1, :, idx_i]  # (D_z V_i) V_j
        return j_val, dvj_vi, dvi_vj


class ControlAffineFDM(nn.Module):
    """Control-affine FDM: z_hat_{t+1} = f_0(s_t) + J_phi(s_t) u_t (+ optional quadratic residual / B_0)."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 384,
        use_nonlinear_residual: bool = False,
        perturbed_affine: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.use_nonlinear_residual = bool(use_nonlinear_residual)
        self.perturbed_affine = bool(perturbed_affine)
        self.drift = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.drift[-1].bias)
        nn.init.normal_(self.drift[-1].weight, std=0.01)
        self.j_net = ControlFieldNet(
            state_dim, latent_dim, action_dim, hidden_dim=256, perturbed_affine=perturbed_affine
        )
        if self.use_nonlinear_residual:
            self.res_net = nn.Sequential(
                nn.Linear(state_dim + action_dim, 256),
                nn.SiLU(),
                nn.Linear(256, latent_dim),
            )
            nn.init.zeros_(self.res_net[-1].weight)
            nn.init.zeros_(self.res_net[-1].bias)
        else:
            self.res_net = None

    def drift_only(self, s_t: torch.Tensor) -> torch.Tensor:
        z_t_last = s_t[..., -self.latent_dim :]
        return z_t_last + self.drift(s_t)

    def jacobian(self, s_t: torch.Tensor) -> torch.Tensor:
        return self.j_net(s_t)

    def forward(self, s_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        f0 = self.drift_only(s_t)
        j = self.j_net(s_t)
        lin = torch.matmul(j, u_t.unsqueeze(-1)).squeeze(-1)
        out = f0 + lin
        if self.res_net is not None:
            quad = self.res_net(torch.cat([s_t, u_t * u_t], dim=-1)) - self.res_net(
                torch.cat([s_t, torch.zeros_like(u_t)], dim=-1)
            )
            out = out + quad
        return out


class AdditiveFDM(nn.Module):
    """Veto1a_Additive_LAM: state-independent constant frame f_0(s_t) + B u_t."""

    def __init__(self, state_dim: int, latent_dim: int, action_dim: int, hidden_dim: int = 384) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.drift = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.drift[-1].bias)
        nn.init.normal_(self.drift[-1].weight, std=0.01)
        self.B = nn.Parameter(torch.randn(latent_dim, action_dim, dtype=torch.float32) * 0.05)

    def forward(self, s_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        z_t_last = s_t[..., -self.latent_dim :]
        return z_t_last + self.drift(s_t) + u_t @ self.B.t()


# ---------------------------------------------------------------------------
# Operator 1 (Patched P0 #1): Column-Normalized Active-Weighted L_PT + Conformal L_conf
# ---------------------------------------------------------------------------

def _fast_small_solve(a: torch.Tensor, b_rhs: torch.Tensor) -> torch.Tensor:
    """Solve A X = B for (N, m, m); closed-form for m=1,2 (zero cuSOLVER overhead), batched solve for m>=3."""
    m = a.shape[-1]
    if m == 1:
        return b_rhs / a.clamp(min=1e-8)
    if m == 2:
        a00 = a[:, 0, 0]
        a01 = a[:, 0, 1]
        a10 = a[:, 1, 0]
        a11 = a[:, 1, 1]
        det = (a00 * a11 - a01 * a10).clamp(min=1e-8)
        inv00 = a11 / det
        inv01 = -a01 / det
        inv10 = -a10 / det
        inv11 = a00 / det
        inv = torch.stack(
            [torch.stack([inv00, inv01], dim=-1), torch.stack([inv10, inv11], dim=-1)],
            dim=-2,
        )
        return torch.bmm(inv, b_rhs)
    return torch.linalg.solve(a, b_rhs)


def _polar_orthogonal_factor(c_mat: torch.Tensor, n_iters: int = 5) -> torch.Tensor:
    """Stable differentiable Newton-Schulz polar orthogonal factor R in O(m) (no 1/(s_i^2-s_j^2) SVD singularity!)."""
    # Scale by Frobenius norm so spectral norm <= sqrt(m) -> Newton-Schulz converges quadratically without NaN
    norm = torch.sqrt(c_mat.pow(2).sum(dim=(1, 2), keepdim=True).detach() + 1e-6)
    x = c_mat / norm
    eye = torch.eye(c_mat.shape[-1], device=c_mat.device, dtype=torch.float32).unsqueeze(0)
    for _ in range(n_iters):
        xtx = torch.bmm(x.transpose(1, 2), x)
        x = 0.5 * torch.bmm(x, 3.0 * eye - xtx)
    return x


def parallel_transport_loss(
    j_net: ControlFieldNet,
    s_t: torch.Tensor,
    s_tp1: torch.Tensor,
    eps_j: float = 0.05,
    eps_c: float = 1e-2,
    delta: float = 0.05,
    tau: float = 0.5,
    detach_z: bool = True,
    rot_only: bool = False,
    use_conformal: bool = True,
    lambda_conf: float = 0.5,
    j_t_cached: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Patched P0 #1: Column-normalized, active-weighted, exact-zero-self-harm L_PT + Conformal L_conf.

    Guarantees:
      1. Exact ZERO loss when J_{t+1} == J_t (even under anisotropic norms & non-orthogonal columns!)
      2. Active column weighting w_k prevents silent columns in 2*m_true from pulling c_bar_w < tau
      3. Conformal ratio term L_conf kills scalar warp alpha(q) while remaining EXACTLY ZERO under pure
         Grassmannian subspace bending (V_{t+1} = V_t cos(theta) + U_perp sin(theta))
      4. rot_only=True uses polar orthogonal factor R = U V^T (immune to variable-inertia M(q)^{-1} gains)
    """
    st_in = s_t.detach() if detach_z else s_t
    stp1_in = s_tp1.detach() if detach_z else s_tp1
    if j_t_cached is not None and (not detach_z or not s_t.requires_grad):
        j_t = j_t_cached
        j_tp1 = j_net(stp1_in)
    else:
        # Single fused forward call for both states -> 1 kernel launch instead of 2!
        j_both = j_net(torch.cat([st_in, stp1_in], dim=0))
        j_t, j_tp1 = j_both.chunk(2, dim=0)

    b, d, m = j_t.shape
    eye_m = torch.eye(m, device=j_t.device, dtype=torch.float32).unsqueeze(0)

    # Column norms and active weights w_k
    norm_t_sq = j_t.pow(2).sum(dim=1)  # (B, m)
    norm_tp1_sq = j_tp1.pow(2).sum(dim=1)  # (B, m)
    col_e = 0.5 * (norm_t_sq + norm_tp1_sq)  # (B, m)
    delta_w = 0.05 * col_e.mean(dim=-1, keepdim=True).detach() + 1e-6
    w_col = (col_e / (col_e + delta_w)).detach()  # (B, m) in (0, 1]
    w_sum = w_col.sum(dim=-1) + 1e-6  # (B,)
    w_sqrt = torch.sqrt(w_col + 1e-8)  # (B, m)

    # Column-normalized frames V_hat_k = V_k / (||V_k||_2 + 1e-6)
    j_t_hat = j_t / (torch.sqrt(norm_t_sq + 1e-12).unsqueeze(1) + 1e-6)
    j_tp1_hat = j_tp1 / (torch.sqrt(norm_tp1_sq + 1e-12).unsqueeze(1) + 1e-6)

    # Single batched solve for BOTH directions: C_hat = (G_hat + gamma I)^{-1} (J_a^T J_b + gamma I)
    # Exact identity when J_a == J_b!
    g_t = torch.bmm(j_t_hat.transpose(1, 2), j_t_hat)
    g_tp1 = torch.bmm(j_tp1_hat.transpose(1, 2), j_tp1_hat)
    cross_fwd = torch.bmm(j_t_hat.transpose(1, 2), j_tp1_hat)
    cross_bwd = cross_fwd.transpose(1, 2)

    lhs_both = torch.cat([g_t, g_tp1], dim=0) + eps_j * eye_m
    rhs_both = torch.cat([cross_fwd, cross_bwd], dim=0) + eps_j * eye_m
    c_both = _fast_small_solve(lhs_both, rhs_both)  # (2B, m, m)

    w_both = torch.cat([w_col, w_col], dim=0)  # (2B, m)
    w_sum_both = torch.cat([w_sum, w_sum], dim=0)  # (2B,)
    w_sqrt_both = torch.cat([w_sqrt, w_sqrt], dim=0)  # (2B, m)
    w_mat = w_sqrt_both.unsqueeze(2) * w_sqrt_both.unsqueeze(1)  # (2B, m, m)

    c_diag = c_both.diagonal(dim1=1, dim2=2)  # (2B, m)
    c_bar_w = (w_both * c_diag).sum(dim=-1) / w_sum_both  # (2B,)

    if rot_only:
        # Polar-decomposition orthogonal rotation factor R = U V^T (strips symmetric inertia gains!)
        r_orth = _polar_orthogonal_factor(c_both)
        diff = w_mat * (r_orth - eye_m)
        off_sq = diff.pow(2).sum(dim=(1, 2)) / (w_sum_both + eps_c)
        l_pt = (torch.sqrt(off_sq + delta * delta) - delta).mean()
        l_conf = torch.zeros((), device=j_t.device, dtype=torch.float32)
    else:
        diff = w_mat * (c_both - c_bar_w.view(2 * b, 1, 1) * eye_m)
        off_sq = diff.pow(2).sum(dim=(1, 2)) / (c_bar_w.pow(2) + eps_c)
        huber = torch.sqrt(off_sq + delta * delta) - delta
        sign_hinge = F.relu(tau - c_bar_w).pow(2)
        l_pt = (huber + sign_hinge).mean()

        if use_conformal:
            # Conformal ratio loss on raw-scale active-weighted directional projections:
            # Zero on J_{t+1}=J_t and zero on pure Grassmannian bending, strictly kills alpha(q) != const!
            dot_k = (j_t * j_tp1).sum(dim=1)  # (B, m)
            gamma_raw = 1e-4 * col_e.mean(dim=-1, keepdim=True).detach() + 1e-6
            r_fwd = dot_k / (norm_t_sq + gamma_raw)
            r_bwd = dot_k / (norm_tp1_sq + gamma_raw)
            cbar_raw_fwd = (w_col * r_fwd).sum(dim=-1) / w_sum
            cbar_raw_bwd = (w_col * r_bwd).sum(dim=-1) / w_sum
            conf_ratio = (cbar_raw_fwd - cbar_raw_bwd).pow(2) / ((cbar_raw_fwd + cbar_raw_bwd).pow(2) + eps_c)
            l_conf = (torch.sqrt(conf_ratio + delta * delta) - delta).mean()
        else:
            l_conf = torch.zeros((), device=j_t.device, dtype=torch.float32)

    total = l_pt + (lambda_conf * l_conf if (use_conformal and not rot_only) else 0.0)
    info = {
        "pt_loss": float(l_pt.detach().item()),
        "conf_loss": float(l_conf.detach().item()),
        "pt_cbar": float(c_bar_w.detach().mean().item()),
    }
    return total, info


# ---------------------------------------------------------------------------
# Operator 2 (Patched P0 #2): O(1) Random 1-Pair (i, j) Huber-Charbonnier L_Lie
# ---------------------------------------------------------------------------

def lie_bracket_loss(
    j_net: ControlFieldNet,
    s_t: torch.Tensor,
    detach_z: bool = True,
    subsample: int | None = 64,
    delta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Patched P0 #2: O(1) random 1-pair (i, j) Huber-Charbonnier Lie-bracket involution.

    - Only 2 tangent passes regardless of action dimension m -> latency < 1.25x B1!
    - Huber-Charbonnier rho_delta prevents non-holonomic contact impulses from dominating!
    - Strictly 0-homogeneous in every column V_i separately.
    """
    m = j_net.action_dim
    if m < 2:
        zero = torch.zeros((), device=s_t.device, dtype=torch.float32)
        return zero, {"lie_loss": 0.0}

    s_in = s_t.detach() if detach_z else s_t
    if subsample is not None and s_in.shape[0] > subsample:
        s_in = s_in[:subsample]

    # Sample 1 random pair (i < j) uniformly
    if m == 2:
        idx_i, idx_j = 0, 1
    else:
        perm = torch.randperm(m)[:2].tolist()
        idx_i, idx_j = (perm[0], perm[1]) if perm[0] < perm[1] else (perm[1], perm[0])

    j_val, dvj_vi, dvi_vj = j_net.forward_with_pair_jvp(s_in, idx_i, idx_j)
    col_norm_sq = j_val.pow(2).sum(dim=1)  # (B, m)
    mean_col_e = col_norm_sq.mean(dim=-1).detach()  # (B,)
    eps0 = 1e-4 * mean_col_e.pow(2) + 1e-12

    bracket = dvj_vi - dvi_vj  # (B, d)
    num = bracket.pow(2).sum(dim=-1)  # (B,)
    den = col_norm_sq[:, idx_i] * col_norm_sq[:, idx_j] + eps0
    raw_sq = num / den
    # Huber-Charbonnier robustification for contact-rich manipulation
    loss = (torch.sqrt(raw_sq + delta * delta) - delta).mean()
    return loss, {"lie_loss": float(loss.detach().item())}


# ---------------------------------------------------------------------------
# Baseline Regularizers: TERRA EAT, Veto1f JacobianSmooth, Veto1g ALAM Cycle
# ---------------------------------------------------------------------------

def terra_eat_loss(
    fdm: nn.Module,
    s_t: torch.Tensor,
    z_tp1: torch.Tensor,
    u_t: torch.Tensor,
    latent_dim: int,
) -> torch.Tensor:
    """Ambient effect-anchored cosine transport across random recipient states (TERRA 2610.09509)."""
    b = s_t.shape[0]
    if b < 2:
        return torch.zeros((), device=s_t.device, dtype=torch.float32)
    shift = torch.randint(1, b, (1,), device=s_t.device).item()
    perm = (torch.arange(b, device=s_t.device) + shift) % b
    s_recip = s_t[perm].detach()
    z_t_last = s_t[:, -latent_dim:]
    z_recip_last = s_recip[:, -latent_dim:]
    delta_src = (z_tp1 - z_t_last).detach()
    z_trans_next = fdm(s_recip, u_t)
    delta_trans = z_trans_next - z_recip_last
    src_norm = delta_src.norm(dim=-1)
    mask = (src_norm > 1e-4).float()
    cos_sim = F.cosine_similarity(delta_trans, delta_src, dim=-1, eps=1e-6)
    return ((1.0 - cos_sim) * mask).sum() / (mask.sum() + 1e-6)


def jacobian_smooth_loss(
    j_net: ControlFieldNet,
    s_t: torch.Tensor,
    s_tp1: torch.Tensor,
    j_t_cached: torch.Tensor | None = None,
) -> torch.Tensor:
    """Veto1f_JacobianSmooth: ambient Jacobian smoothness ||J(sg[s_{t+1}]) - J(sg[s_t])||_F^2 / ||J(sg[s_t])||_F^2."""
    st_in = s_t.detach()
    stp1_in = s_tp1.detach()
    if j_t_cached is not None and not s_t.requires_grad:
        j_t = j_t_cached
        j_tp1 = j_net(stp1_in)
    else:
        j_both = j_net(torch.cat([st_in, stp1_in], dim=0))
        j_t, j_tp1 = j_both.chunk(2, dim=0)
    num = (j_tp1 - j_t).pow(2).sum(dim=(1, 2))
    den = j_t.pow(2).sum(dim=(1, 2)).detach() + 1e-4
    return (num / den).mean()


def alam_cycle_loss(
    model: "WorldModelArm",
    s_t: torch.Tensor,
) -> torch.Tensor:
    """Veto1g_ALAM_Cycle (ALAM 2605.10819): latent action cycle consistency ||I(s_t, F(s_t, u_rand)) - u_rand||^2."""
    s_det = s_t.detach()
    u_rand = torch.randn((s_t.shape[0], model.action_dim_latent), device=s_t.device, dtype=torch.float32)
    z_hat = model.predict_next(s_det, u_rand)
    u_rec, _ = model.infer_latent_action(s_det, z_hat)
    return F.mse_loss(u_rec, u_rand)


# ---------------------------------------------------------------------------
# Unified LAM / Oracle World Model Container
# ---------------------------------------------------------------------------

class WorldModelArm(nn.Module):
    """Unified wrapper supporting all 14+ arms in Regime A (frozen DINOv2) & Regime B (from-scratch pixels)."""

    def __init__(
        self,
        arm_name: str,
        regime: str,
        latent_dim: int,
        action_dim_true: int,
        frame_stack: int = 1,
        action_dim_latent: int | None = None,
        vq_num_codes: int | None = None,
    ) -> None:
        super().__init__()
        self.arm_name = str(arm_name)
        self.regime = str(regime)  # "A_dinov2" or "B_pixels"
        self.latent_dim = int(latent_dim)
        self.frame_stack = int(frame_stack)
        self.state_dim = self.latent_dim * self.frame_stack
        self.action_dim_true = int(action_dim_true)
        self.action_dim_latent = int(action_dim_latent if action_dim_latent is not None else action_dim_true)
        self.is_oracle = arm_name.startswith("Oracle_")
        self.is_vq = arm_name == "B2_VQ_LAM"
        self.is_control_affine = arm_name in (
            "Oracle_ActionSup_AffineWM",
            "GaugeFlat-LAM",
            "Veto1e_PerturbedAffine",
            "Veto1f_JacobianSmooth",
            "NegCtrl_ShuffledPairs",
            "Abl_NoLie",
            "Abl_NoPT",
            "Abl_PT_RotOnly",
            "Abl_OverSpec_2m",
            "Abl_NonlinearResidual",
            "Abl_NoDetachZ",
        )

        # Regime B pixel encoder & shared visual decoder (zero action labels, identical across ALL Regime B arms)
        self.encoder = PixelEncoderRegimeB(latent_dim=self.latent_dim) if self.regime == "B_pixels" else None
        self.decoder = PixelDecoderRegimeB(latent_dim=self.latent_dim) if self.regime == "B_pixels" else None

        # IDM (None for action-supervised Oracles!)
        if self.is_oracle:
            self.idm = None
            self.vq = None
        else:
            if arm_name == "Veto1b_DeltaIDM_LAM":
                self.idm = DeltaOnlyIDM(self.state_dim, self.latent_dim, self.action_dim_latent)
            else:
                self.idm = ContinuousIDM(self.state_dim, self.latent_dim, self.action_dim_latent)
            if self.is_vq:
                k = vq_num_codes if vq_num_codes is not None else (64 if self.action_dim_true <= 2 else 256)
                self.vq = VQCodebook(num_codes=k, action_dim=self.action_dim_latent)
            else:
                self.vq = None

        # FDM
        fdm_act_dim = self.action_dim_true if self.is_oracle else self.action_dim_latent
        if self.is_control_affine:
            self.fdm = ControlAffineFDM(
                self.state_dim,
                self.latent_dim,
                fdm_act_dim,
                use_nonlinear_residual=(arm_name == "Abl_NonlinearResidual"),
                perturbed_affine=(arm_name == "Veto1e_PerturbedAffine"),
            )
        elif arm_name == "Veto1a_Additive_LAM":
            self.fdm = AdditiveFDM(self.state_dim, self.latent_dim, fdm_act_dim)
        else:
            self.fdm = NonlinearFDM(self.state_dim, self.latent_dim, fdm_act_dim)

        # GRL adversary for B3_CLAW_GRL_LAM (predicts z_{t+1} from u_t alone -> I(U_t; Z_{t+1}))
        self.grl_adv = GRLAdversary(self.action_dim_latent, self.latent_dim) if arm_name == "B3_CLAW_GRL_LAM" else None
        self.sigreg = SIGRegLoss(n_slices=64)

    def encode_obs(self, x: torch.Tensor) -> torch.Tensor:
        if self.regime == "A_dinov2":
            return x
        assert self.encoder is not None
        return self.encoder(x)

    def infer_latent_action(self, s_t: torch.Tensor, z_tp1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.idm is not None
        u_raw = self.idm(s_t, z_tp1)
        if self.vq is not None:
            u_q, loss_vq, _ = self.vq(u_raw)
            return u_q, loss_vq
        return u_raw, torch.zeros((), device=s_t.device, dtype=torch.float32)

    def predict_next(self, s_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        return self.fdm(s_t, u_t)


# ---------------------------------------------------------------------------
# Pure Frozen-WM Evaluation: Action Probing, 100-Shot Linear Calibration,
# Open-Loop LRC_10/30, and Closed-Loop Visual CEM Planning (ZERO BC/VLA/RL!)
# ---------------------------------------------------------------------------

def _r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def fit_ridge_affine(x_train: np.ndarray, y_train: np.ndarray, alpha: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Fit global linear map y_hat = x @ W.T + b via closed-form Ridge in float64."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = y.mean(axis=0, keepdims=True)
    xc = x - x_mean
    yc = y - y_mean
    d = xc.shape[1]
    reg = alpha * np.eye(d, dtype=np.float64)
    # Solve (Xc^T Xc + alpha I) W^T = Xc^T Yc
    wt = np.linalg.solve(xc.T @ xc + reg, xc.T @ yc)  # (dx, dy)
    w = wt.T  # (dy, dx)
    b = (y_mean - x_mean @ wt).reshape(-1)  # (dy,)
    return w.astype(np.float32), b.astype(np.float32)


def evaluate_gauge_identifiability_probes(
    z_train: np.ndarray,
    u_train: np.ndarray,
    a_train: np.ndarray,
    z_test: np.ndarray,
    u_test: np.ndarray,
    a_test: np.ndarray,
    device: str = "cuda",
    seed: int = 101,
) -> dict[str, float]:
    """Compute held-out R^2_lin(u -> a), zero-overfit nonlinear R^2_cond([PCA32(s), u] -> a), Delta_R2_gauge, and R^2(u -> z)."""
    # 1. Global linear probe u -> a
    w_lin, b_lin = fit_ridge_affine(u_train, a_train, alpha=1e-2)
    a_pred_lin = u_test @ w_lin.T + b_lin
    r2_lin = _r2_score_np(a_test, a_pred_lin)

    # 2. Marginal independence check: linear predictability of z from u alone
    w_uz, b_uz = fit_ridge_affine(u_train, z_train, alpha=10.0)
    z_pred_u = u_test @ w_uz.T + b_uz
    r2_u_to_z_lin = _r2_score_np(z_test, z_pred_u)

    # 3. Zero-overfit nonlinear state-conditioned probe [PCA_32(s), u] -> a
    # Compress high-dim state s_t via PCA-32 fitted strictly on probe-train split + validation early stopping!
    k_pca = min(32, z_train.shape[1], max(1, z_train.shape[0] - 2))
    z_mu = z_train.mean(axis=0, keepdims=True).astype(np.float64)
    zc_tr = z_train.astype(np.float64) - z_mu
    zc_te = z_test.astype(np.float64) - z_mu
    _, _, vt = np.linalg.svd(zc_tr, full_matrices=False)
    basis = vt[:k_pca].T
    zp_tr = zc_tr @ basis
    zp_std = zp_tr.std(axis=0, keepdims=True) + 1e-4
    zp_tr = (zp_tr / zp_std).astype(np.float32)
    zp_te = ((zc_te @ basis) / zp_std).astype(np.float32)

    # Standardize u as well so [zp, u] have balanced scale
    u_mu = u_train.mean(axis=0, keepdims=True)
    u_sd = u_train.std(axis=0, keepdims=True) + 1e-4
    un_tr = ((u_train - u_mu) / u_sd).astype(np.float32)
    un_te = ((u_test - u_mu) / u_sd).astype(np.float32)

    torch.manual_seed(int(seed))
    x_all = torch.from_numpy(np.concatenate([zp_tr, un_tr], axis=-1)).to(device)
    y_all = torch.from_numpy(a_train.astype(np.float32)).to(device)
    x_te = torch.from_numpy(np.concatenate([zp_te, un_te], axis=-1)).to(device)

    # 85/15 train/val split inside probe-train for clean early stopping (zero test peeking!)
    n_all = x_all.shape[0]
    perm_all = torch.randperm(n_all, device=device)
    n_val = max(64, int(0.15 * n_all))
    val_idx = perm_all[:n_val]
    tr_idx = perm_all[n_val:]
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    in_dim = x_tr.shape[1]
    out_dim = y_tr.shape[1]
    mlp = nn.Sequential(
        nn.Linear(in_dim, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(128, out_dim),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=2e-2)
    n_tr = x_tr.shape[0]
    bs = min(256, n_tr)
    best_val = float("inf")
    best_state = None
    for _ in range(60):
        mlp.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            loss = F.mse_loss(mlp(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            v_loss = float(F.mse_loss(mlp(x_val), y_val).item())
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}

    if best_state is not None:
        mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        a_pred_cond = mlp(x_te).cpu().numpy()
    r2_cond = _r2_score_np(a_test, a_pred_cond)
    # Also compute R^2_cond([PCA_32(s), 0] -> a) to verify u actually carries the action info beyond state!
    with torch.no_grad():
        x_te_zero_u = x_te.clone()
        x_te_zero_u[:, k_pca:] = 0.0
        r2_state_only = _r2_score_np(a_test, mlp(x_te_zero_u).cpu().numpy())
    delta_r2_gauge = float(r2_cond - r2_lin)

    return {
        "r2_lin": float(r2_lin),
        "r2_cond": float(r2_cond),
        "r2_state_only_probe": float(r2_state_only),
        "delta_r2_gauge": float(delta_r2_gauge),
        "r2_u_to_z_lin": float(r2_u_to_z_lin),
    }


class RidgePCABilinearCalibrator(nn.Module):
    """Matched-budget formal baseline (Patch #3): PCA-reduced bilinear Ridge calibrator (s_t, a_t) -> u_t."""

    def __init__(
        self,
        s_mean: np.ndarray,
        pca_basis: np.ndarray,
        w_feat: np.ndarray,
        b_feat: np.ndarray,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.register_buffer("s_mean", torch.from_numpy(s_mean.astype(np.float32)).to(device))
        self.register_buffer("pca_basis", torch.from_numpy(pca_basis.astype(np.float32)).to(device))  # (state_dim, k)
        self.register_buffer("w_feat", torch.from_numpy(w_feat.astype(np.float32)).to(device))  # (m_lat, feat_dim)
        self.register_buffer("b_feat", torch.from_numpy(b_feat.astype(np.float32)).to(device))  # (m_lat,)

    def forward(self, sa: torch.Tensor, a_dim: int | None = None) -> torch.Tensor:
        # sa is concat([s_t, a_t], dim=-1)
        s_dim = self.s_mean.shape[0]
        s = sa[:, :s_dim]
        a = sa[:, s_dim:]
        sp = (s - self.s_mean.unsqueeze(0)) @ self.pca_basis  # (B, k)
        # Bilinear interaction (B, k * m)
        bilin = (sp.unsqueeze(-1) * a.unsqueeze(1)).reshape(sa.shape[0], -1)
        feats = torch.cat([a, bilin, sp], dim=-1)
        return feats @ self.w_feat.t() + self.b_feat.unsqueeze(0)


def fit_state_cond_ridge_bilinear(
    s_cal: np.ndarray,
    a_cal: np.ndarray,
    u_cal: np.ndarray,
    n_pca: int = 12,
    alpha: float = 1.0,
    device: str = "cuda",
) -> RidgePCABilinearCalibrator:
    """Fit matched-budget state-conditioned Ridge PCA-Bilinear calibrator on strictly N_cal shots."""
    n = s_cal.shape[0]
    k = max(1, min(int(n_pca), n - 1, s_cal.shape[1]))
    s_mean = s_cal.mean(axis=0).astype(np.float64)
    sc = s_cal.astype(np.float64) - s_mean[None, :]
    # SVD for top-k PCA basis
    _, _, vt = np.linalg.svd(sc, full_matrices=False)
    pca_basis = vt[:k].T  # (state_dim, k)
    sp = sc @ pca_basis  # (N, k)
    # Normalize PCA coords for well-conditioned Ridge
    sp_std = sp.std(axis=0, keepdims=True) + 1e-4
    pca_basis = pca_basis / sp_std
    sp = sc @ pca_basis
    a64 = a_cal.astype(np.float64)
    bilin = (sp[:, :, None] * a64[:, None, :]).reshape(n, -1)
    feats = np.concatenate([a64, bilin, sp], axis=-1)
    w, b = fit_ridge_affine(feats, u_cal, alpha=alpha)
    return RidgePCABilinearCalibrator(s_mean, pca_basis, w, b, device=device)


def fit_state_conditioned_calibrator(
    s_cal: np.ndarray,
    a_cal: np.ndarray,
    u_cal: np.ndarray,
    device: str = "cuda",
    seed: int = 101,
) -> nn.Module:
    """Matched-budget formal baseline (Patch #3): 2-layer MLP(s_t, a_t) -> u_t fitted strictly on N_cal shots."""
    torch.manual_seed(int(seed))
    x_tr = torch.from_numpy(np.concatenate([s_cal, a_cal], axis=-1).astype(np.float32)).to(device)
    y_tr = torch.from_numpy(u_cal.astype(np.float32)).to(device)
    n_tr = x_tr.shape[0]
    hidden = 128 if n_tr <= 150 else 256
    wd = 5e-2 if n_tr <= 150 else 2e-3
    mlp = nn.Sequential(
        nn.Linear(x_tr.shape[1], hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, y_tr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=wd)
    bs = min(64, n_tr)
    n_ep = 80 if n_tr <= 150 else 45
    mlp.train()
    for _ in range(n_ep):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            loss = F.mse_loss(mlp(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    mlp.eval()
    return mlp


def build_stacked_states_np(z_episodes: np.ndarray, frame_stack: int) -> np.ndarray:
    """Convert (N_ep, T, d) into k-frame stacked states (N_ep, T, k*d) using edge padding at t < k-1."""
    if frame_stack <= 1:
        return z_episodes
    n_ep, t_len, d = z_episodes.shape
    out = np.empty((n_ep, t_len, frame_stack * d), dtype=np.float32)
    for k in range(frame_stack):
        shift = frame_stack - 1 - k
        if shift == 0:
            out[:, :, k * d : (k + 1) * d] = z_episodes
        else:
            out[:, :shift, k * d : (k + 1) * d] = z_episodes[:, :1, :]
            out[:, shift:, k * d : (k + 1) * d] = z_episodes[:, :-shift, :]
    return out


def _advance_stack(s_cur: torch.Tensor, z_next: torch.Tensor, latent_dim: int, frame_stack: int) -> torch.Tensor:
    if frame_stack <= 1:
        return z_next
    return torch.cat([s_cur[:, latent_dim:], z_next], dim=-1)


@torch.no_grad()
def evaluate_open_loop_lrc(
    model: WorldModelArm,
    z_episodes: np.ndarray,  # (N_ep, T, d)
    a_episodes: np.ndarray,  # (N_ep, T-1, m_true)
    cal_w: np.ndarray | None,
    cal_b: np.ndarray | None,
    horizons: tuple[int, ...] = (1, 10, 30),
    device: str = "cuda",
    state_cond_cal: nn.Module | None = None,
    start_t: int = 0,
) -> dict[str, float]:
    """Open-loop multi-step rollout faithfulness supporting k-frame stacking (start_t >= frame_stack - 1)."""
    model.eval()
    n_ep, t_len, d = z_episodes.shape
    fs = model.frame_stack
    t0 = max(int(start_t), fs - 1)
    max_h = min(max(horizons), t_len - 1 - t0)
    z_true = torch.from_numpy(z_episodes.astype(np.float32)).to(device)
    a_true = torch.from_numpy(a_episodes.astype(np.float32)).to(device)

    w_t = torch.from_numpy(cal_w).to(device) if cal_w is not None else None
    b_t = torch.from_numpy(cal_b).to(device) if cal_b is not None else None

    # Initialize stacked state s_{t0} = [z_{t0 - fs + 1}, ..., z_{t0}]
    s_cur = torch.cat([z_true[:, t0 - fs + 1 + k, :] for k in range(fs)], dim=-1)  # (N, fs*d)
    z_0 = z_true[:, t0, :].clone()
    out: dict[str, float] = {}

    for h in range(1, max_h + 1):
        a_step = a_true[:, t0 + h - 1, :]
        if model.is_oracle:
            u_step = a_step
        elif state_cond_cal is not None:
            u_step = state_cond_cal(torch.cat([s_cur, a_step], dim=-1))
        else:
            assert w_t is not None and b_t is not None
            u_step = a_step @ w_t.t() + b_t.unsqueeze(0)
        if model.vq is not None:
            u_step = model.vq.snap(u_step)
        z_next = model.predict_next(s_cur, u_step)
        s_cur = _advance_stack(s_cur, z_next, d, fs)

        if h in horizons:
            z_gt = z_true[:, t0 + h, :]
            pred_disp = z_next - z_0
            true_disp = z_gt - z_0
            disp_cos = F.cosine_similarity(pred_disp, true_disp, dim=-1, eps=1e-6).mean().item()
            raw_cos = F.cosine_similarity(z_next, z_gt, dim=-1, eps=1e-6).mean().item()
            mse = F.mse_loss(z_next, z_gt).item()
            ref_var = true_disp.pow(2).mean().item() + 1e-8
            norm_mse = mse / ref_var
            out[f"lrc_{h}_disp_cos"] = float(disp_cos)
            out[f"lrc_{h}_raw_cos"] = float(raw_cos)
            out[f"lrc_{h}_mse"] = float(mse)
            out[f"lrc_{h}_norm_mse"] = float(norm_mse)
    return out


@torch.no_grad()
def plan_cem_action(
    model: WorldModelArm,
    s_cur: torch.Tensor,  # (state_dim = frame_stack * d,)
    z_goal: torch.Tensor,  # (d,)
    action_dim_true: int,
    action_limit: float,
    cal_w: torch.Tensor | None,
    cal_b: torch.Tensor | None,
    horizon: int = 8,
    n_samples: int = 256,
    n_elite: int = 32,
    n_iters: int = 5,
    state_cond_cal: nn.Module | None = None,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """Closed-loop visual CEM planner operating STRICTLY on frozen LAM + calibrated action map."""
    device = s_cur.device
    d = model.latent_dim
    fs = model.frame_stack
    mean = torch.zeros((horizon, action_dim_true), device=device, dtype=torch.float32)
    std = torch.full((horizon, action_dim_true), 0.7 * action_limit, device=device, dtype=torch.float32)
    s0_batch = s_cur.unsqueeze(0).expand(n_samples, -1)
    zg_batch = z_goal.unsqueeze(0).expand(n_samples, -1)

    for _ in range(n_iters):
        eps = torch.randn((n_samples, horizon, action_dim_true), device=device, dtype=torch.float32, generator=generator)
        acts = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(-action_limit, action_limit)
        s = s0_batch
        cost = torch.zeros((n_samples,), device=device, dtype=torch.float32)
        for t in range(horizon):
            a_t = acts[:, t, :]
            if model.is_oracle:
                u_t = a_t
            elif state_cond_cal is not None:
                u_t = state_cond_cal(torch.cat([s, a_t], dim=-1))
            else:
                assert cal_w is not None and cal_b is not None
                u_t = a_t @ cal_w.t() + cal_b.unsqueeze(0)
            if model.vq is not None:
                u_t = model.vq.snap(u_t)
            z_next = model.predict_next(s, u_t)
            s = _advance_stack(s, z_next, d, fs)
            step_w = 1.0 if t == horizon - 1 else 0.15
            cost = cost + step_w * (z_next - zg_batch).pow(2).sum(dim=-1)
        elite_idx = torch.topk(cost, k=n_elite, largest=False).indices
        elites = acts[elite_idx]
        mean = 0.7 * elites.mean(dim=0) + 0.3 * mean
        std = (0.7 * elites.std(dim=0) + 0.3 * std).clamp(min=0.05 * action_limit)

    return mean[0].clamp(-action_limit, action_limit).cpu().numpy().astype(np.float32)
