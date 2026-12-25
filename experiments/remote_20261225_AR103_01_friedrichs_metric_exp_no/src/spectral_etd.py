"""Strict-FP32 spectral exponential integrators for AR103-01 (FME-NO and baselines).

Incorporates all independent pre-audit technical fixes:
1. Exact rfft2 conjugate symmetry on self-conjugate lines (kx=0, DC reality) +
   explicit ifft2 imaginary-part assertion helper (<1e-6).
2. Closed-form guaranteed condition bound on Cholesky factor:
       P_k = diag(d_k) (I_C + L_strict_k),  d_k in [d_min, d_max],  ||L_strict_k||_F < rho < 1
   guaranteeing kappa_2(P_k) <= (d_max/d_min) * (1+rho)/(1-rho) with zero SVD/NaN risk.
3. Singularity-free (4C)x(4C) real-block matrix_exp computing (exp(dt L), phi1(dt L))
   simultaneously with explicit dt factor.
4. Full baseline propagator suite:
   - DiagonalSGNOPropagator (SGNO, arXiv:2602.18801)
   - BasisRotatedSGNOPropagator (Veto-1C: E_k = V_k^{-1} diag(exp(dt lambda_k)) V_k, zero matrix_exp)
   - UnconstrainedMatrixETDPropagator (Unconstrained Matrix-ETD & coupled SSP-Normality 2605.10154)
   - FriedrichsMetricETDPropagator:
       * metric_mode="identity"        -> Veto-1A (Z-Scored Euclidean-Clamped Matrix-ETD)
       * metric_mode="global_diag"     -> Veto-1B (Global-Diagonal Metric-ETD)
       * metric_mode="global_cholesky" -> Veto-1D (Global Full-Cholesky Metric-ETD)
       * metric_mode="per_k_cholesky"  -> FME-NO (Per-k Cholesky Friedrichs Metric-ETD, Static or SC)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32() -> None:
    """Enforce G12 strict FP32 without TF32 across CUDA matmul and cuDNN."""
    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def block_matrix_exp_phi1(
    z_real: torch.Tensor, z_imag: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (exp(Z), phi1(Z)) for batched complex C x C matrices Z = z_real + i z_imag.

    Singularity-free (4C)x(4C) real upper-triangular block exponential:
        exp([[R(Z), I_{2C}], [0, 0]]) = [[R(exp(Z)), R(phi1(Z))], [0, I_{2C}]].
    """
    lead_shape = z_real.shape[:-2]
    c = z_real.shape[-1]
    two_c = 2 * c
    four_c = 4 * c
    device = z_real.device
    dtype = z_real.dtype

    aug = torch.zeros(*lead_shape, four_c, four_c, device=device, dtype=dtype)
    aug[..., :c, :c] = z_real
    aug[..., :c, c:two_c] = -z_imag
    aug[..., c:two_c, :c] = z_imag
    aug[..., c:two_c, c:two_c] = z_real

    eye_idx = torch.arange(two_c, device=device)
    aug[..., eye_idx, two_c + eye_idx] = 1.0

    exp_aug = torch.linalg.matrix_exp(aug)

    exp_r = exp_aug[..., :c, :c]
    exp_i = exp_aug[..., c:two_c, :c]
    phi1_r = exp_aug[..., :c, two_c : two_c + c]
    phi1_i = exp_aug[..., c:two_c, two_c : two_c + c]
    return exp_r, exp_i, phi1_r, phi1_i


def scalar_exp_phi1(
    z_real: torch.Tensor, z_imag: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact singularity-free scalar (exp(z), phi1(z)) for complex z = z_real + i z_imag."""
    z = torch.complex(z_real, z_imag)
    ez = torch.exp(z)
    abs_z = torch.abs(z)
    small = abs_z < 1e-3
    safe_z = torch.where(small, torch.ones_like(z), z)
    phi1_exact = (ez - 1.0) / safe_z
    phi1_taylor = 1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0))
    phi1 = torch.where(small, phi1_taylor, phi1_exact)
    return ez.real, ez.imag, phi1.real, phi1.imag


class ActiveSpectralGrid(nn.Module):
    """Manages active low-frequency rFFT2 mode indices with exact kx=0 conjugate symmetry."""

    def __init__(self, height: int, width: int, modes_y: int, modes_x: int):
        super().__init__()
        self.height = height
        self.width = width
        self.w_rfft = width // 2 + 1
        # Strict cutoff below Nyquist so kx=W//2 and ky=H//2 stay in real isotropic high-k damping
        self.modes_y = min(modes_y, (height - 1) // 2)
        self.modes_x = min(modes_x, (width - 1) // 2)

        iy_list = [0]
        ix_list = [0]
        kx0_pos_iy = []
        kx0_neg_iy = []

        for ky in range(1, self.modes_y):
            iy_list.append(ky)
            ix_list.append(0)
            kx0_pos_iy.append(ky)
            kx0_neg_iy.append(height - ky)

        ky_full = list(range(0, self.modes_y)) + list(range(height - self.modes_y + 1, height))
        for kx in range(1, self.modes_x):
            for ky in ky_full:
                iy_list.append(ky)
                ix_list.append(kx)

        self.n_indep = len(iy_list)
        self.n_kx0_pos = len(kx0_pos_iy)

        self.register_buffer("indep_iy", torch.tensor(iy_list, dtype=torch.long))
        self.register_buffer("indep_ix", torch.tensor(ix_list, dtype=torch.long))
        self.register_buffer("kx0_pos_iy", torch.tensor(kx0_pos_iy, dtype=torch.long))
        self.register_buffer("kx0_neg_iy", torch.tensor(kx0_neg_iy, dtype=torch.long))

        all_iy = iy_list + kx0_neg_iy
        all_ix = ix_list + [0] * len(kx0_neg_iy)
        self.register_buffer("all_iy", torch.tensor(all_iy, dtype=torch.long))
        self.register_buffer("all_ix", torch.tensor(all_ix, dtype=torch.long))

        inactive_mask = torch.ones(height, self.w_rfft, dtype=torch.float32)
        inactive_mask[self.all_iy, self.all_ix] = 0.0
        self.register_buffer("inactive_mask", inactive_mask.view(1, 1, height, self.w_rfft))

        dc_mask = torch.ones(self.n_indep, 1, 1, dtype=torch.float32)
        dc_mask[0] = 0.0
        self.register_buffer("dc_imag_mask_3d", dc_mask)
        self.register_buffer("dc_imag_mask_2d", dc_mask.squeeze(-1))

        # Precompute dense corner index tables for fast contiguous-slice inference (zero fancy scatter!)
        # Top corner: ky in [0..modes_y-1], kx in [0..modes_x-1] -> shape (modes_y, modes_x)
        # Bot corner: ky in [H-modes_y+1..H-1], kx in [0..modes_x-1] -> shape (modes_y-1, modes_x)
        idx_map = {(int(iy), int(ix)): idx for idx, (iy, ix) in enumerate(zip(iy_list, ix_list))}
        top_idx = torch.zeros(self.modes_y, self.modes_x, dtype=torch.long)
        for ky in range(self.modes_y):
            for kx in range(self.modes_x):
                top_idx[ky, kx] = idx_map[(ky, kx)]
        bot_idx = torch.zeros(max(self.modes_y - 1, 0), self.modes_x, dtype=torch.long)
        bot_conj = torch.zeros(max(self.modes_y - 1, 0), self.modes_x, dtype=torch.bool)
        for r, ky in enumerate(range(height - self.modes_y + 1, height)):
            for kx in range(self.modes_x):
                if kx == 0:
                    bot_idx[r, kx] = idx_map[(height - ky, 0)]
                    bot_conj[r, kx] = True
                else:
                    bot_idx[r, kx] = idx_map[(ky, kx)]
                    bot_conj[r, kx] = False
        self.register_buffer("top_idx", top_idx)
        self.register_buffer("bot_idx", bot_idx)
        self.register_buffer("bot_conj", bot_conj)

        ky_grid = torch.fft.fftfreq(height, d=1.0 / height)
        kx_grid = torch.fft.rfftfreq(width, d=1.0 / width)
        ky_2d, kx_2d = torch.meshgrid(ky_grid, kx_grid, indexing="ij")
        k2_2d = (ky_2d**2 + kx_2d**2).to(torch.float32)
        self.register_buffer("k2_2d", k2_2d)

        k_norm_indep = torch.sqrt(k2_2d[self.indep_iy, self.indep_ix])
        k_max = max(float(k_norm_indep.max().item()), 1.0)
        n_bins = 8
        bins = torch.clamp((k_norm_indep / k_max * (n_bins - 1)).long(), 0, n_bins - 1)
        self.n_bins = n_bins
        self.register_buffer("indep_bins", bins)

    def _scatter_with_conjugate_symmetry(
        self,
        base_hat: torch.Tensor,
        indep_vals: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter independent modes into rfft2 tensor out-of-place (zero autograd inplace ops)."""
        indep_clean = torch.complex(indep_vals.real, indep_vals.imag * self.dc_imag_mask_2d.unsqueeze(0))
        if self.n_kx0_pos > 0:
            mirrors = torch.conj(indep_clean[:, 1 : 1 + self.n_kx0_pos, :])
            all_vals = torch.cat([indep_clean, mirrors], dim=1)
        else:
            all_vals = indep_clean
        active_hat = torch.zeros_like(base_hat)
        active_hat[:, :, self.all_iy, self.all_ix] = all_vals.permute(0, 2, 1)
        return base_hat * self.inactive_mask + active_hat

    def apply_operators_split(
        self,
        u_hat: torch.Tensor,
        n_hat: Optional[torch.Tensor],
        e_indep: torch.Tensor,
        phi1_indep: torch.Tensor,
        high_k_damp: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return (u_lin_hat, u_nl_hat) separately so branch energy ratio can be audited."""
        k2_scaled = self.k2_2d / max(float(self.k2_2d.max().item()), 1.0)
        z_hi = -dt * high_k_damp.view(1, -1, 1, 1) * k2_scaled.view(1, 1, self.height, self.w_rfft)
        e_hi_r, _, p_hi_r, _ = scalar_exp_phi1(z_hi, torch.zeros_like(z_hi))

        lin_base = u_hat * e_hi_r
        u_indep = u_hat[:, :, self.indep_iy, self.indep_ix].permute(0, 2, 1)
        if e_indep.dim() == 3:
            lin_indep = torch.einsum("nij,bnj->bni", e_indep, u_indep)
        else:
            lin_indep = torch.einsum("bnij,bnj->bni", e_indep, u_indep)
        lin_hat = self._scatter_with_conjugate_symmetry(lin_base, lin_indep)

        if n_hat is None:
            return lin_hat, None

        nl_base = n_hat * (dt * p_hi_r)
        n_indep = n_hat[:, :, self.indep_iy, self.indep_ix].permute(0, 2, 1)
        if phi1_indep.dim() == 3:
            nl_indep = dt * torch.einsum("nij,bnj->bni", phi1_indep, n_indep)
        else:
            nl_indep = dt * torch.einsum("bnij,bnj->bni", phi1_indep, n_indep)
        nl_hat = self._scatter_with_conjugate_symmetry(nl_base, nl_indep)
        return lin_hat, nl_hat

    def build_dense_corner_cache(
        self,
        e_indep: torch.Tensor,
        phi1_indep: torch.Tensor,
        high_k_damp: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute dense contiguous corner tensors for ultra-low-overhead cached inference."""
        k2_scaled = self.k2_2d / max(float(self.k2_2d.max().item()), 1.0)
        z_hi = -dt * high_k_damp.view(1, -1, 1, 1) * k2_scaled.view(1, 1, self.height, self.w_rfft)
        e_hi_r, _, p_hi_r, _ = scalar_exp_phi1(z_hi, torch.zeros_like(z_hi))
        e_hi_r = e_hi_r * self.inactive_mask
        p_hi_r = (dt * p_hi_r) * self.inactive_mask

        e_top = e_indep[self.top_idx].contiguous()  # (my, mx, C, C)
        p_top = (dt * phi1_indep[self.top_idx]).contiguous()
        e_bot = e_indep[self.bot_idx]
        p_bot = dt * phi1_indep[self.bot_idx]
        mask_c = self.bot_conj.unsqueeze(-1).unsqueeze(-1)
        e_bot = torch.where(mask_c, torch.conj(e_bot), e_bot).contiguous()
        p_bot = torch.where(mask_c, torch.conj(p_bot), p_bot).contiguous()
        return e_top, p_top, e_bot, p_bot, e_hi_r.contiguous(), p_hi_r.contiguous()

    def apply_cached_corners(
        self,
        u_hat: torch.Tensor,
        n_hat: Optional[torch.Tensor],
        cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Apply precomputed dense corner operators in-place on fresh out_hat (inference only)."""
        e_top, p_top, e_bot, p_bot, e_hi_r, p_hi_r = cache
        my, mx = self.modes_y, self.modes_x
        out_hat = u_hat * e_hi_r
        if n_hat is not None:
            out_hat = out_hat + n_hat * p_hi_r

        top_res = torch.einsum("xyij,bjxy->bixy", e_top, u_hat[:, :, :my, :mx])
        if n_hat is not None:
            top_res = top_res + torch.einsum("xyij,bjxy->bixy", p_top, n_hat[:, :, :my, :mx])
        out_hat[:, :, :my, :mx] = top_res

        if my > 1:
            bot_res = torch.einsum("xyij,bjxy->bixy", e_bot, u_hat[:, :, -my + 1 :, :mx])
            if n_hat is not None:
                bot_res = bot_res + torch.einsum("xyij,bjxy->bixy", p_bot, n_hat[:, :, -my + 1 :, :mx])
            out_hat[:, :, -my + 1 :, :mx] = bot_res
        return out_hat

    def apply_operators(
        self,
        u_hat: torch.Tensor,
        n_hat: Optional[torch.Tensor],
        e_indep: torch.Tensor,
        phi1_indep: torch.Tensor,
        high_k_damp: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        lin_hat, nl_hat = self.apply_operators_split(u_hat, n_hat, e_indep, phi1_indep, high_k_damp, dt)
        return lin_hat if nl_hat is None else (lin_hat + nl_hat)


@torch.no_grad()
def verify_rfft_conjugate_symmetry(
    propagator: nn.Module,
    height: int,
    width: int,
    channels: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Audit Check #1: verify ||Im(ifft2(u_hat_next))||_inf < 1e-6 on full 2D FFT spectrum."""
    u = torch.randn(2, channels, height, width, device=device, dtype=torch.float32)
    u_rfft = torch.fft.rfft2(u, norm="ortho")
    out_rfft = propagator(u_rfft, None, u_norm=u)

    # Reconstruct full (H, W) Hermitian spectrum explicitly from rfft2 output and check ifft2 imag part
    w_r = width // 2 + 1
    full_spec = torch.zeros(2, channels, height, width, dtype=torch.complex64, device=device)
    full_spec[:, :, :, :w_r] = out_rfft
    # Fill negative kx columns by Hermitian mirror of positive kx in 1..W//2-1
    pos_kx = torch.arange(1, (width + 1) // 2, device=device)
    neg_kx = width - pos_kx
    neg_ky = (-torch.arange(height, device=device)) % height
    full_spec[:, :, :, neg_kx] = torch.conj(out_rfft[:, :, neg_ky, :][:, :, :, pos_kx])

    # Explicitly test self-conjugate kx=0 symmetry error directly in out_rfft too
    kx0_err = (
        out_rfft[:, :, 1 : height // 2, 0] - torch.conj(torch.flip(out_rfft[:, :, height // 2 + 1 :, 0], dims=(-1,)))
    ).abs().max().item()
    dc_imag = out_rfft[:, :, 0, 0].imag.abs().max().item()
    full_phys = torch.fft.ifft2(full_spec, norm="ortho")
    max_imag = float(full_phys.imag.abs().max().item())

    return {
        "max_ifft2_imag_abs": max_imag,
        "kx0_conjugate_mismatch": float(kx0_err),
        "dc_imag_abs": float(dc_imag),
        "passed_lt_1e6": bool(max_imag < 1e-6 and kx0_err < 1e-6 and dc_imag < 1e-6),
    }


class DiagonalSGNOPropagator(nn.Module):
    """SGNO (arXiv:2602.18801) channel-diagonal unit-disk spectral generator + diagonal phi1-ETD."""

    def __init__(self, channels: int, grid: ActiveSpectralGrid, dt: float = 1.0):
        super().__init__()
        self.channels = channels
        self.grid = grid
        self.dt = float(dt)
        n = grid.n_indep
        self.raw_decay = nn.Parameter(torch.full((n, channels), -4.0))
        self.omega = nn.Parameter(torch.zeros(n, channels))
        self.raw_hi_damp = nn.Parameter(torch.full((channels,), -4.0))

    def get_operators(self, u_norm: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        decay = -F.softplus(self.raw_decay)
        omega = self.omega * self.grid.dc_imag_mask_2d
        er, ei, pr, pi = scalar_exp_phi1(self.dt * decay, self.dt * omega)
        return torch.diag_embed(torch.complex(er, ei)), torch.diag_embed(torch.complex(pr, pi))

    def forward(
        self, u_hat: torch.Tensor, n_hat: Optional[torch.Tensor], u_norm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        e_mat, p_mat = self.get_operators(u_norm)
        return self.grid.apply_operators(u_hat, n_hat, e_mat, p_mat, F.softplus(self.raw_hi_damp), self.dt)

    def reg_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_decay.device)


class BasisRotatedSGNOPropagator(nn.Module):
    """Veto-1C: Basis-Rotated SGNO, E_k = V_k^{-1} diag(exp(dt lambda_k)) V_k (ZERO matrix_exp!).

    Uses closed-form invertible complex basis V_k = diag(d_k)(I_C + Delta_V_k) with ||Delta_V_k||_F < rho
    and Re(lambda_k) <= 0.
    """

    def __init__(
        self,
        channels: int,
        grid: ActiveSpectralGrid,
        dt: float = 1.0,
        d_max: float = 3.5,
        rho: float = 0.75,
    ):
        super().__init__()
        self.channels = channels
        self.grid = grid
        self.dt = float(dt)
        self.log_d_max = math.log(d_max)
        self.rho = float(rho)
        n = grid.n_indep
        self.raw_decay = nn.Parameter(torch.full((n, channels), -4.0))
        self.omega = nn.Parameter(torch.zeros(n, channels))
        self.log_d_global = nn.Parameter(torch.zeros(channels))
        self.log_d_local = nn.Parameter(torch.zeros(n, channels))
        self.dv_real = nn.Parameter(torch.zeros(n, channels, channels))
        self.dv_imag = nn.Parameter(torch.zeros(n, channels, channels))
        self.raw_hi_damp = nn.Parameter(torch.full((channels,), -4.0))
        self.register_buffer("eye_c", torch.eye(channels, dtype=torch.float32))
        self.register_buffer("off_mask", 1.0 - torch.eye(channels, dtype=torch.float32))

    def get_basis(self) -> torch.Tensor:
        ld = self.log_d_global.unsqueeze(0) + self.log_d_local
        ld = ld - ld.mean(dim=-1, keepdim=True)
        ld = self.log_d_max * torch.tanh(ld / self.log_d_max)
        d = torch.exp(ld).unsqueeze(-1)  # (N, C, 1)

        dvr = self.dv_real * self.off_mask.unsqueeze(0)
        dvi = self.dv_imag * self.off_mask.unsqueeze(0) * self.grid.dc_imag_mask_3d
        frob2 = (dvr**2 + dvi**2).sum(dim=(-1, -2), keepdim=True)
        scale = self.rho / torch.sqrt(frob2 + 1.0)
        vr = d * (self.eye_c.unsqueeze(0) + scale * dvr)
        vi = d * (scale * dvi)
        return torch.complex(vr, vi)

    def get_operators(self, u_norm: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        decay = -F.softplus(self.raw_decay)
        omega = self.omega * self.grid.dc_imag_mask_2d
        er, ei, pr, pi = scalar_exp_phi1(self.dt * decay, self.dt * omega)
        e_diag = torch.complex(er, ei)  # (N, C)
        p_diag = torch.complex(pr, pi)  # (N, C)

        v = self.get_basis()  # (N, C, C)
        # Solve V E = diag(e_diag) V -> E = V^{-1} diag(e_diag) V
        e_mat = torch.linalg.solve(v, e_diag.unsqueeze(-1) * v)
        p_mat = torch.linalg.solve(v, p_diag.unsqueeze(-1) * v)
        return e_mat, p_mat

    def forward(
        self, u_hat: torch.Tensor, n_hat: Optional[torch.Tensor], u_norm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        e_mat, p_mat = self.get_operators(u_norm)
        return self.grid.apply_operators(u_hat, n_hat, e_mat, p_mat, F.softplus(self.raw_hi_damp), self.dt)

    def reg_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_decay.device)


class UnconstrainedMatrixETDPropagator(nn.Module):
    """Unconstrained coupled C x C matrix generator + exact block exp/phi1 ETD.

    When normality_weight > 0, implements coupled SSP-Normality (arXiv:2605.10154) with
    non-diagonal coupled propagator and Euclidean normality penalty ||E E^H - E^H E||_F^2.
    """

    def __init__(
        self,
        channels: int,
        grid: ActiveSpectralGrid,
        dt: float = 1.0,
        normality_weight: float = 0.0,
    ):
        super().__init__()
        self.channels = channels
        self.grid = grid
        self.dt = float(dt)
        self.normality_weight = float(normality_weight)
        n = grid.n_indep
        self.l_real = nn.Parameter(torch.zeros(n, channels, channels))
        self.l_imag = nn.Parameter(torch.zeros(n, channels, channels))
        self.raw_hi_damp = nn.Parameter(torch.full((channels,), -4.0))

    def get_operators(self, u_norm: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        lr = self.dt * self.l_real
        li = self.dt * self.l_imag * self.grid.dc_imag_mask_3d
        er, ei, pr, pi = block_matrix_exp_phi1(lr, li)
        return torch.complex(er, ei), torch.complex(pr, pi)

    def forward(
        self, u_hat: torch.Tensor, n_hat: Optional[torch.Tensor], u_norm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        e_mat, p_mat = self.get_operators(u_norm)
        return self.grid.apply_operators(u_hat, n_hat, e_mat, p_mat, F.softplus(self.raw_hi_damp), self.dt)

    def reg_loss(self) -> torch.Tensor:
        if self.normality_weight <= 0.0:
            return torch.zeros((), device=self.l_real.device)
        e_mat, _ = self.get_operators()
        eh = e_mat.conj().transpose(-1, -2)
        comm = torch.matmul(e_mat, eh) - torch.matmul(eh, e_mat)
        norm_pen = (comm.real**2 + comm.imag**2).sum(dim=(-1, -2)).mean()
        # Smooth Frobenius spectral contraction penalty (no SVD degeneracy at E = I)
        frob2_per_c = (e_mat.real**2 + e_mat.imag**2).sum(dim=(-1, -2)) / float(self.channels)
        spec_pen = F.relu(frob2_per_c - 1.0).pow(2).mean()
        return self.normality_weight * (norm_pen + spec_pen)


class FriedrichsMetricETDPropagator(nn.Module):
    """FME-NO coupled matrix exponential integrator in SPD Friedrichs metric M_k = P_k^T P_k.

    Closed-form guaranteed condition bound:
        P_k = diag(d_k) (I_C + L_strict_k),  d_k in [1/d_max, d_max],  ||L_strict_k||_F < rho < 1
        => kappa_2(P_k) <= d_max^2 * (1 + rho) / (1 - rho).

    metric_mode:
      - "identity":        Veto-1A (P_k = I_C, Euclidean-clamped matrix ETD)
      - "global_diag":     Veto-1B (P_k = diag(d_global) shared across all k)
      - "global_cholesky": Veto-1D (P_k = diag(d_global)(I + L_global) shared across all k)
      - "per_k_cholesky":  FME-NO  (per-k Cholesky factor P_k)
    """

    def __init__(
        self,
        channels: int,
        grid: ActiveSpectralGrid,
        dt: float = 1.0,
        metric_mode: str = "per_k_cholesky",
        state_conditioned: bool = False,
        d_max: float = 3.5,
        rho: float = 0.6,
    ):
        super().__init__()
        assert metric_mode in ("identity", "global_diag", "global_cholesky", "per_k_cholesky")
        self.channels = channels
        self.grid = grid
        self.dt = float(dt)
        self.metric_mode = metric_mode
        self.state_conditioned = state_conditioned
        self.log_d_max = math.log(d_max)
        self.rho = float(rho)
        self.closed_form_kappa_bound = (d_max**2) * (1.0 + rho) / (1.0 - rho)

        n = grid.n_indep
        self.a_real = nn.Parameter(torch.zeros(n, channels, channels))
        self.a_imag = nn.Parameter(torch.zeros(n, channels, channels))
        self.b_real = nn.Parameter(torch.full((n, channels, channels), 0.002) * torch.eye(channels))
        self.b_imag = nn.Parameter(torch.zeros(n, channels, channels))

        if metric_mode in ("global_diag", "global_cholesky", "per_k_cholesky"):
            self.log_diag_global = nn.Parameter(torch.zeros(channels))
        if metric_mode in ("global_cholesky", "per_k_cholesky"):
            self.tril_global = nn.Parameter(torch.zeros(channels, channels))
        if metric_mode == "per_k_cholesky":
            self.log_diag_local = nn.Parameter(torch.zeros(n, channels))
            self.tril_local = nn.Parameter(torch.zeros(n, channels, channels))

        self.raw_hi_damp = nn.Parameter(torch.full((channels,), -4.0))

        if state_conditioned:
            n_bins = grid.n_bins
            self.sc_mlp = nn.Sequential(
                nn.Linear(3 * channels, 32),
                nn.GELU(),
                nn.Linear(32, 2 * n_bins),
            )
            nn.init.zeros_(self.sc_mlp[-1].weight)
            nn.init.zeros_(self.sc_mlp[-1].bias)

        self.register_buffer("tril_mask", torch.tril(torch.ones(channels, channels), diagonal=-1))
        self.register_buffer("eye_c", torch.eye(channels, dtype=torch.float32))

    def get_metric_factors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (P_k, P_k^{-1}) of shape (N_indep, C, C) real float32."""
        n = self.grid.n_indep
        c = self.channels
        eye = self.eye_c.unsqueeze(0).expand(n, c, c)
        if self.metric_mode == "identity":
            return eye, eye

        if self.metric_mode == "global_diag":
            ld = self.log_diag_global - self.log_diag_global.mean()
            ld = self.log_d_max * torch.tanh(ld / self.log_d_max)
            d = torch.exp(ld)
            p_mat = torch.diag_embed(d).unsqueeze(0).expand(n, c, c)
            p_inv = torch.diag_embed(1.0 / d).unsqueeze(0).expand(n, c, c)
            return p_mat, p_inv

        if self.metric_mode == "global_cholesky":
            ld = self.log_diag_global - self.log_diag_global.mean()
            ld = self.log_d_max * torch.tanh(ld / self.log_d_max)
            d = torch.exp(ld).view(1, c, 1)
            raw_off = self.tril_global * self.tril_mask
            frob2 = (raw_off**2).sum()
            l_strict = (self.rho / torch.sqrt(frob2 + 1.0)) * raw_off
            p_single = d * (self.eye_c + l_strict).unsqueeze(0)
            p_mat = p_single.expand(n, c, c)
            p_inv_single = torch.linalg.solve_triangular(p_single, self.eye_c.unsqueeze(0), upper=False)
            p_inv = p_inv_single.expand(n, c, c)
            return p_mat, p_inv

        # per_k_cholesky: P_k = diag(d_k) (I_C + L_strict_k), closed-form bounded condition number
        ld = self.log_diag_global.unsqueeze(0) + self.log_diag_local
        ld = ld - ld.mean(dim=-1, keepdim=True)
        ld = self.log_d_max * torch.tanh(ld / self.log_d_max)
        d = torch.exp(ld).unsqueeze(-1)  # (N, C, 1)

        raw_off = (self.tril_global.unsqueeze(0) + self.tril_local) * self.tril_mask.unsqueeze(0)
        frob2 = (raw_off**2).sum(dim=(-1, -2), keepdim=True)
        l_strict = (self.rho / torch.sqrt(frob2 + 1.0)) * raw_off
        p_mat = d * (eye + l_strict)
        p_inv = torch.linalg.solve_triangular(p_mat, eye, upper=False)
        return p_mat, p_inv

    def _skew_and_diss(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        jr = 0.5 * (self.a_real - self.a_real.transpose(-1, -2))
        ji = 0.5 * (self.a_imag + self.a_imag.transpose(-1, -2)) * self.grid.dc_imag_mask_3d

        br = self.b_real
        bi = self.b_imag * self.grid.dc_imag_mask_3d
        rr = torch.matmul(br, br.transpose(-1, -2)) + torch.matmul(bi, bi.transpose(-1, -2))
        ri = torch.matmul(bi, br.transpose(-1, -2)) - torch.matmul(br, bi.transpose(-1, -2))
        return jr, ji, rr, ri

    def _state_invariants(self, u_norm: torch.Tensor) -> torch.Tensor:
        mean = u_norm.mean(dim=(-2, -1))
        std = u_norm.std(dim=(-2, -1), unbiased=False)
        dx = u_norm - torch.roll(u_norm, shifts=1, dims=-1)
        dy = u_norm - torch.roll(u_norm, shifts=1, dims=-2)
        grad_rms = torch.sqrt((dx**2 + dy**2).mean(dim=(-2, -1)) + 1e-8)
        return torch.cat([mean, std, grad_rms], dim=-1)

    def get_operators(self, u_norm: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        p_mat, p_inv = self.get_metric_factors()
        jr, ji, rr, ri = self._skew_and_diss()

        if self.state_conditioned and u_norm is not None:
            inv = self._state_invariants(u_norm)
            mod = self.sc_mlp(inv)
            n_bins = self.grid.n_bins
            mod_j = 1.0 + 0.5 * torch.tanh(mod[:, :n_bins])
            mod_r = F.softplus(mod[:, n_bins:]) / math.log(2.0)
            sj = mod_j[:, self.grid.indep_bins].unsqueeze(-1).unsqueeze(-1)
            sr = mod_r[:, self.grid.indep_bins].unsqueeze(-1).unsqueeze(-1)
            zr = self.dt * (sj * jr.unsqueeze(0) - sr * rr.unsqueeze(0))
            zi = self.dt * (sj * ji.unsqueeze(0) - sr * ri.unsqueeze(0))
            er, ei, pr, pi = block_matrix_exp_phi1(zr, zi)
            p_c = p_mat.unsqueeze(0).to(torch.complex64)
            pinv_c = p_inv.unsqueeze(0).to(torch.complex64)
            e_mat = torch.matmul(pinv_c, torch.matmul(torch.complex(er, ei), p_c))
            phi1_mat = torch.matmul(pinv_c, torch.matmul(torch.complex(pr, pi), p_c))
            return e_mat, phi1_mat

        zr = self.dt * (jr - rr)
        zi = self.dt * (ji - ri)
        er, ei, pr, pi = block_matrix_exp_phi1(zr, zi)
        p_c = p_mat.to(torch.complex64)
        pinv_c = p_inv.to(torch.complex64)
        e_mat = torch.matmul(pinv_c, torch.matmul(torch.complex(er, ei), p_c))
        phi1_mat = torch.matmul(pinv_c, torch.matmul(torch.complex(pr, pi), p_c))
        return e_mat, phi1_mat

    def forward(
        self, u_hat: torch.Tensor, n_hat: Optional[torch.Tensor], u_norm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        e_mat, p_mat = self.get_operators(u_norm)
        return self.grid.apply_operators(u_hat, n_hat, e_mat, p_mat, F.softplus(self.raw_hi_damp), self.dt)

    def reg_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.a_real.device)

    @torch.no_grad()
    def spectral_diagnostics(
        self,
        channel_std: Optional[torch.Tensor] = None,
        max_power: int = 200,
        active_k_max: Optional[float] = None,
    ) -> Dict[str, Any]:
        p_mat, _ = self.get_metric_factors()
        e_mat, _ = self.get_operators(u_norm=None)
        m_mat = torch.matmul(p_mat.transpose(-1, -2), p_mat)

        sv_p = torch.linalg.svdvals(p_mat)
        sqrt_kappa_m = sv_p[:, 0] / (sv_p[:, -1] + 1e-8)

        e_pow = e_mat.clone()
        max_emp = torch.linalg.svdvals(e_pow)[:, 0]
        for step in range(2, max_power + 1):
            e_pow = torch.matmul(e_pow, e_mat)
            if step <= 40 or step % 5 == 0 or step == max_power:
                max_emp = torch.maximum(max_emp, torch.linalg.svdvals(e_pow)[:, 0])

        ratio_to_bound = max_emp / (sqrt_kappa_m + 1e-8)

        diag_e = torch.diagonal(e_mat, dim1=-2, dim2=-1)
        off_norm2 = (e_mat.real**2 + e_mat.imag**2).sum(dim=(-1, -2)) - (
            diag_e.real**2 + diag_e.imag**2
        ).sum(dim=-1)
        tot_norm2 = (e_mat.real**2 + e_mat.imag**2).sum(dim=(-1, -2)) + 1e-12
        off_frac = (off_norm2 / tot_norm2).mean().item()

        out: Dict[str, Any] = {
            "closed_form_kappa_cap": round(self.closed_form_kappa_bound, 4),
            "sqrt_kappa_m_mean": float(sqrt_kappa_m.mean().item()),
            "sqrt_kappa_m_max": float(sqrt_kappa_m.max().item()),
            "kreiss_emp_sup_mean": float(max_emp.mean().item()),
            "kreiss_emp_sup_max": float(max_emp.max().item()),
            "max_kreiss_over_bound": float(ratio_to_bound.max().item()),
            "bound_satisfied_all_modes": bool(float(ratio_to_bound.max().item()) <= 1.0 + 1e-4),
            "offdiag_coupling_frac": float(off_frac),
        }

        if channel_std is not None:
            s_inv = (1.0 / channel_std.to(m_mat.device).to(m_mat.dtype)).view(1, -1)
            m_phys = m_mat * s_inv.unsqueeze(-1) * s_inv.unsqueeze(-2)
            ky_i = torch.fft.fftfreq(self.grid.height, d=1.0 / self.grid.height, device=m_mat.device)[self.grid.indep_iy]
            kx_i = torch.fft.rfftfreq(self.grid.width, d=1.0 / self.grid.width, device=m_mat.device)[self.grid.indep_ix]
            k_indep = torch.sqrt(ky_i**2 + kx_i**2)
            sel = (k_indep >= 1.0) & (k_indep <= float(active_k_max)) if active_k_max else (k_indep >= 1.0)
            m_sel = m_phys[sel]
            if m_sel.shape[-1] >= 2 and m_sel.shape[0] > 0:
                r01 = m_sel[:, 0, 0] / (m_sel[:, 1, 1] + 1e-12)
                out["m_phys_ratio_0_1_median"] = float(r01.median().item())
                out["m_phys_ratio_0_1_mean"] = float(r01.mean().item())
            if m_sel.shape[-1] >= 3 and m_sel.shape[0] > 0:
                r02 = m_sel[:, 0, 0] / (m_sel[:, 2, 2] + 1e-12)
                out["m_phys_ratio_0_2_median"] = float(r02.median().item())
                # Longitudinal wave-subspace metric ratio e1^T M e1 / (k_par^T M k_par) (nullspace-invariant!)
                kx_s = kx_i[sel]
                ky_s = ky_i[sel]
                km_s = k_indep[sel].clamp(min=1e-6)
                nx_s = kx_s / km_s
                ny_s = ky_s / km_s
                m_par = (
                    (nx_s**2) * m_sel[:, 1, 1]
                    + 2.0 * nx_s * ny_s * m_sel[:, 1, 2]
                    + (ny_s**2) * m_sel[:, 2, 2]
                )
                r_wave = m_sel[:, 0, 0] / (m_par + 1e-12)
                out["m_phys_wave_subspace_ratio_median"] = float(r_wave.median().item())
                out["m_phys_wave_subspace_ratio_mean"] = float(r_wave.mean().item())
        return out
