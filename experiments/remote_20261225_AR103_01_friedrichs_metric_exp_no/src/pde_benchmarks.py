"""PDE benchmark generators and loaders for AR103-01 (FME-NO).

Incorporates independent pre-audit carrier upgrades:
1. Stage-0a Part 1a: Analytic 2D Linear Shallow-Water Wave Microscope (M* = diag(10,1,1), T=200)
2. Stage-0a Part 1b: Analytic 2D k-Dependent Non-Diagonal Friedrichs Metric Microscope (M*(k), T=200)
   to sharply separate Global-P (Veto-1B/1D) vs Per-k Cholesky FME-NO!
3. Main Carrier 1: 2D Periodic Nonlinear Rotating Shallow-Water Equations (2d_nl_rsw, 3 coupled
   hyperbolic fields h,u,v with g/H0=10, Coriolis f=1.0, nonlinear advection + mass flux, T=200,
   n_train=48 + n_test=12 >= 50 per seed, disjoint probe_seeds=[0,1,2] vs holdout_seeds=[100..104]).
4. Main Carrier 2: The Well turbulent_radiative_layer_2D (4 coupled fields, verified 128x384 axis
   orientation + t_cool conditioning extracted uniformly for ALL arms + per-t_cool stratification).
5. Non-Degeneracy Guardrails: APEBench 2D Coupled (2d_phy_burgers & 2d_phy_gs, T=200).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def ic_sha256_fingerprints(ics: torch.Tensor) -> List[str]:
    arr = ics.detach().cpu().to(torch.float32).numpy()
    return [hashlib.sha256(arr[i].tobytes()).hexdigest()[:16] for i in range(arr.shape[0])]


def assert_disjoint_splits(train_ics: torch.Tensor, test_ics: torch.Tensor) -> Dict[str, Any]:
    fp_tr = set(ic_sha256_fingerprints(train_ics))
    fp_te = set(ic_sha256_fingerprints(test_ics))
    overlap = fp_tr & fp_te
    if overlap:
        raise AssertionError(f"G5 data leakage: {len(overlap)} overlapping ICs between train and test!")
    return {"train_unique_ics": len(fp_tr), "test_unique_ics": len(fp_te), "overlap_count": 0}


def compute_train_norm_stats(train_traj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = train_traj.mean(dim=(0, 1, 3, 4))
    std = train_traj.std(dim=(0, 1, 3, 4), unbiased=False).clamp(min=1e-6)
    return mean, std


# ---------------------------------------------------------------------------
# 1a. Analytic 2D Linear Coupled Shallow-Water Microscope (M* = diag(10,1,1))
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_shallow_water_dataset(
    seed: int,
    n_train: int = 96,
    n_test: int = 12,
    height: int = 64,
    width: int = 64,
    g: float = 10.0,
    h0: float = 1.0,
    dt: float = 0.04,
    t_train: int = 2,
    t_test: int = 200,
    max_k: int = 6,
    train_obs_noise: float = 0.002,
    device: str = "cuda",
) -> Dict[str, Any]:
    dev = torch.device(device)
    ky = torch.fft.fftfreq(height, d=1.0 / height, device=dev)
    kx = torch.fft.rfftfreq(width, d=1.0 / width, device=dev)
    ky2, kx2 = torch.meshgrid(ky, kx, indexing="ij")
    k_mag = torch.sqrt(ky2**2 + kx2**2)
    c_wave = math.sqrt(g * h0)

    theta = c_wave * k_mag * dt
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    safe_k = torch.where(k_mag > 0, k_mag, torch.ones_like(k_mag))
    nx = torch.where(k_mag > 0, kx2 / safe_k, torch.zeros_like(kx2))
    ny = torch.where(k_mag > 0, ky2 / safe_k, torch.zeros_like(ky2))

    e_exact = torch.zeros(height, width // 2 + 1, 3, 3, dtype=torch.complex64, device=dev)
    r_sqrt = math.sqrt(g / h0)
    e_exact[..., 0, 0] = cos_t
    e_exact[..., 0, 1] = -1j * (1.0 / r_sqrt) * sin_t * nx
    e_exact[..., 0, 2] = -1j * (1.0 / r_sqrt) * sin_t * ny
    e_exact[..., 1, 0] = -1j * r_sqrt * sin_t * nx
    e_exact[..., 1, 1] = 1.0 + (cos_t - 1.0) * (nx**2)
    e_exact[..., 1, 2] = (cos_t - 1.0) * (nx * ny)
    e_exact[..., 2, 0] = -1j * r_sqrt * sin_t * ny
    e_exact[..., 2, 1] = (cos_t - 1.0) * (nx * ny)
    e_exact[..., 2, 2] = 1.0 + (cos_t - 1.0) * (ny**2)

    def sample_ics(n_s: int, off: int) -> torch.Tensor:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed * 10007 + off)
        mask = (k_mag >= 1.0) & (k_mag <= float(max_k))
        sw = torch.where(mask, (k_mag + 0.5) ** (-1.0), torch.zeros_like(k_mag))
        raw = torch.randn(n_s, 3, height, width, generator=gen, device=dev)
        f = torch.fft.irfft2(torch.fft.rfft2(raw, norm="ortho") * sw, s=(height, width), norm="ortho")
        rms = f.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-6)
        return (f / rms) * torch.tensor([1.0, 0.15, 0.15], device=dev).view(1, 3, 1, 1)

    def roll_exact(ics: torch.Tensor, steps: int) -> torch.Tensor:
        out = [ics]
        uh = torch.fft.rfft2(ics, norm="ortho")
        for _ in range(steps):
            uh = torch.einsum("hwij,bjhw->bihw", e_exact, uh)
            out.append(torch.fft.irfft2(uh, s=(height, width), norm="ortho"))
        return torch.stack(out, dim=1)

    tr_ic = sample_ics(n_train, 11)
    te_ic = sample_ics(n_test, 99991)
    split_check = assert_disjoint_splits(tr_ic, te_ic)
    tr_clean = roll_exact(tr_ic, t_train)
    te_clean = roll_exact(te_ic, t_test)
    g_n = torch.Generator(device=dev)
    g_n.manual_seed(seed * 31337 + 7)
    tr_noisy = tr_clean + train_obs_noise * torch.randn(tr_clean.shape, generator=g_n, device=dev)
    mean, std = compute_train_norm_stats(tr_noisy)

    return {
        "train": tr_noisy,
        "test": te_clean,
        "mean": mean,
        "std": std,
        "g": g,
        "h0": h0,
        "dt": dt,
        "obs_var_ratio_u_h": float((std[1] ** 2 / (std[0] ** 2 + 1e-12)).item()),
        "true_metric_ratio_h_u": g / h0,
        "split_check": split_check,
    }


def shallow_water_energy(u: torch.Tensor, g: float = 10.0, h0: float = 1.0) -> torch.Tensor:
    return 0.5 * (g * u[..., 0, :, :] ** 2 + h0 * (u[..., 1, :, :] ** 2 + u[..., 2, :, :] ** 2)).mean(dim=(-2, -1))


# ---------------------------------------------------------------------------
# 1b. Analytic 2D k-Dependent Non-Diagonal Friedrichs Metric Microscope
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_kdep_nondiag_metric_dataset(
    seed: int,
    n_train: int = 96,
    n_test: int = 12,
    height: int = 64,
    width: int = 64,
    dt: float = 0.04,
    t_train: int = 2,
    t_test: int = 200,
    max_k: int = 6,
    train_obs_noise: float = 0.002,
    device: str = "cuda",
) -> Dict[str, Any]:
    """2D 3-field conservative dispersive wave system with k-dependent non-diagonal SPD metric M*(k).

    P*(k) is an even function of k (so P*(-k) = P*(k), preserving exact real physical fields):
      d_0(k) = sqrt(1 + 8 * kx^2 / (|k|^2 + 1))
      d_1(k) = sqrt(1 + 8 * ky^2 / (|k|^2 + 1))
      d_2(k) = 1.0
      L_10(k) = 0.5 * (kx^2 - ky^2) / (|k|^2 + 1),  L_20(k) = 0.45 * kx * ky / (|k|^2 + 1)
    And skew-Hermitian generator L_tilde(k) = -i * (kx * A1 + ky * A2) with real symmetric coupled A1, A2.
    Separates Global-P (Veto-1B, Veto-1D) from Per-k Cholesky FME-NO!
    """
    dev = torch.device(device)
    ky = torch.fft.fftfreq(height, d=1.0 / height, device=dev)
    kx = torch.fft.rfftfreq(width, d=1.0 / width, device=dev)
    ky2, kx2 = torch.meshgrid(ky, kx, indexing="ij")
    k2 = ky2**2 + kx2**2
    k_mag = torch.sqrt(k2)
    denom = k2 + 1.0

    h, w_r = height, width // 2 + 1
    p_star = torch.zeros(h, w_r, 3, 3, dtype=torch.float32, device=dev)
    d0 = torch.sqrt(1.0 + 8.0 * (kx2**2) / denom)
    d1 = torch.sqrt(1.0 + 8.0 * (ky2**2) / denom)
    d2 = torch.ones_like(d0)
    l10 = 0.5 * (kx2**2 - ky2**2) / denom
    l20 = 0.45 * (kx2 * ky2) / denom
    l21 = 0.35 * (kx2 * ky2) / denom

    p_star[..., 0, 0] = d0
    p_star[..., 1, 0] = d1 * l10
    p_star[..., 1, 1] = d1
    p_star[..., 2, 0] = d2 * l20
    p_star[..., 2, 1] = d2 * l21
    p_star[..., 2, 2] = d2

    eye3 = torch.eye(3, device=dev).view(1, 1, 3, 3).expand(h, w_r, 3, 3)
    p_inv = torch.linalg.solve_triangular(p_star, eye3, upper=False)
    m_star = torch.matmul(p_star.transpose(-1, -2), p_star)

    # Real symmetric coupled A1, A2 -> L_tilde(k) = -i (kx A1 + ky A2) is skew-Hermitian and L(-k) = conj(L(k))
    a1 = torch.tensor([[0.0, 1.5, 0.4], [1.5, 0.0, 0.8], [0.4, 0.8, 0.0]], device=dev)
    a2 = torch.tensor([[0.0, 0.4, 1.5], [0.4, 0.0, -0.7], [1.5, -0.7, 0.0]], device=dev)
    sym_k = kx2.unsqueeze(-1).unsqueeze(-1) * a1 + ky2.unsqueeze(-1).unsqueeze(-1) * a2  # (H, W_r, 3, 3)

    # Exact exp(-i * dt * sym_k) via real symmetric eigendecomposition (exact & unitary!)
    evals, evecs = torch.linalg.eigh(sym_k)  # sym_k = V diag(evals) V^T
    exp_diag = torch.exp(torch.complex(torch.zeros_like(evals), -dt * evals))
    vc = evecs.to(torch.complex64)
    e_tilde = torch.matmul(vc * exp_diag.unsqueeze(-2), vc.transpose(-1, -2))
    e_exact = torch.matmul(p_inv.to(torch.complex64), torch.matmul(e_tilde, p_star.to(torch.complex64)))

    def sample_ics(n_s: int, off: int) -> torch.Tensor:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed * 10007 + off)
        mask = (k_mag >= 1.0) & (k_mag <= float(max_k))
        sw = torch.where(mask, (k_mag + 0.5) ** (-1.0), torch.zeros_like(k_mag))
        raw = torch.randn(n_s, 3, height, width, generator=gen, device=dev)
        f = torch.fft.irfft2(torch.fft.rfft2(raw, norm="ortho") * sw, s=(height, width), norm="ortho")
        rms = f.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-6)
        return f / rms

    def roll_exact(ics: torch.Tensor, steps: int) -> torch.Tensor:
        out = [ics]
        uh = torch.fft.rfft2(ics, norm="ortho")
        for _ in range(steps):
            uh = torch.einsum("hwij,bjhw->bihw", e_exact, uh)
            out.append(torch.fft.irfft2(uh, s=(height, width), norm="ortho"))
        return torch.stack(out, dim=1)

    tr_ic = sample_ics(n_train, 17)
    te_ic = sample_ics(n_test, 99961)
    split_check = assert_disjoint_splits(tr_ic, te_ic)
    tr_clean = roll_exact(tr_ic, t_train)
    te_clean = roll_exact(te_ic, t_test)
    g_n = torch.Generator(device=dev)
    g_n.manual_seed(seed * 31337 + 19)
    tr_noisy = tr_clean + train_obs_noise * torch.randn(tr_clean.shape, generator=g_n, device=dev)
    mean, std = compute_train_norm_stats(tr_noisy)

    return {
        "train": tr_noisy,
        "test": te_clean,
        "mean": mean,
        "std": std,
        "m_star": m_star,
        "dt": dt,
        "split_check": split_check,
    }


def kdep_metric_energy(u: torch.Tensor, m_star: torch.Tensor) -> torch.Tensor:
    """Compute exact k-dependent Friedrichs energy sum_k u_hat(k)^* M*(k) u_hat(k)."""
    # u: (..., 3, H, W)
    uh = torch.fft.rfft2(u, norm="ortho")  # (..., 3, H, W_r)
    mc = m_star.to(uh.device).to(torch.complex64)
    # Weight kx>0 and kx<W//2 by 2 for full Parseval energy
    w_r = uh.shape[-1]
    w_fac = torch.ones(w_r, device=uh.device, dtype=torch.float32)
    w_fac[1:-1] = 2.0
    m_u = torch.einsum("hwij,...jhw->...ihw", mc, uh)
    e_k = (uh.conj() * m_u).real.sum(dim=-3) * w_fac.view(1, w_r)
    return 0.5 * e_k.sum(dim=(-2, -1))


# ---------------------------------------------------------------------------
# 2. Main Carrier 1: 2D Periodic Nonlinear Rotating Shallow-Water (2d_nl_rsw)
# ---------------------------------------------------------------------------
def _etdrk4_coeffs(lin_op: torch.Tensor, dt: float, n_contour: int = 32):
    l64 = lin_op.to(torch.float64)
    e = torch.exp(dt * l64)
    e2 = torch.exp(0.5 * dt * l64)
    r = torch.exp(1j * math.pi * (torch.arange(1, n_contour + 1, device=lin_op.device, dtype=torch.float64) - 0.5) / n_contour)
    lr = dt * l64.unsqueeze(-1) + r.view(*([1] * l64.ndim), n_contour)
    q = dt * torch.mean((torch.exp(lr / 2.0) - 1.0) / lr, dim=-1).real
    f1 = dt * torch.mean((-4.0 - lr + torch.exp(lr) * (4.0 - 3.0 * lr + lr**2)) / (lr**3), dim=-1).real
    f2 = dt * torch.mean((2.0 + lr + torch.exp(lr) * (-2.0 + lr)) / (lr**3), dim=-1).real
    f3 = dt * torch.mean((-4.0 - 3.0 * lr - lr**2 + torch.exp(lr) * (4.0 - lr)) / (lr**3), dim=-1).real
    return tuple(x.to(torch.float32) for x in (e, e2, q, f1, f2, f3))


@torch.no_grad()
def generate_nonlinear_rsw_2d(
    seed: int,
    n_train: int = 48,
    n_test: int = 12,
    height: int = 64,
    width: int = 64,
    g: float = 10.0,
    h0: float = 1.0,
    coriolis_f: float = 1.0,
    eps_nl: float = 0.25,
    nu_hyper: float = 1.5e-5,
    dt_sub: float = 0.005,
    n_sub: int = 8,
    t_train: int = 40,
    t_test: int = 200,
    device: str = "cuda",
) -> Dict[str, Any]:
    """2D Periodic Nonlinear Rotating Shallow-Water Equations (3 coupled hyperbolic fields).

      dh/dt + H0 (du/dx + dv/dy) + eps * [d(h u)/dx + d(h v)/dy] = -nu_hyper lap^2 h
      du/dt + g dh/dx - f v + eps * (u du/dx + v du/dy)          = -nu_hyper lap^2 u
      dv/dt + g dh/dy + f u + eps * (u dv/dx + v dv/dy)          = -nu_hyper lap^2 v

    True strong off-diagonal hyperbolic wave coupling + anisotropic Friedrichs metric M* = diag(10,1,1)
    + nonlinear advection/wave steepening + geostrophic vortex-wave interaction over T=200 steps!
    """
    dev = torch.device(device)
    domain_l = 2.0 * math.pi
    ky = 2.0 * math.pi * torch.fft.fftfreq(height, d=domain_l / height, device=dev)
    kx = 2.0 * math.pi * torch.fft.rfftfreq(width, d=domain_l / width, device=dev)
    ky2, kx2 = torch.meshgrid(ky, kx, indexing="ij")
    k2 = ky2**2 + kx2**2
    k_mag = torch.sqrt(k2)
    dealias = ((ky2.abs() <= (height // 3)) & (kx2 <= (width // 3))).to(torch.float32)
    ikx = (1j * kx2).to(torch.complex64)
    iky = (1j * ky2).to(torch.complex64)

    # Integrating factor for hyperviscosity -nu_hyper * k^4 + RK4 for hyperbolic + nonlinear terms
    damp_half = torch.exp(-0.5 * dt_sub * nu_hyper * (k2**2))
    damp_full = torch.exp(-dt_sub * nu_hyper * (k2**2))

    def rhs_rsw(u_hat: torch.Tensor) -> torch.Tensor:
        uh = u_hat * dealias
        h_hat, ux_hat, uy_hat = uh[:, 0], uh[:, 1], uh[:, 2]
        # Linear hyperbolic + Coriolis coupling (exact in Fourier space)
        lin_h = -h0 * (ikx * ux_hat + iky * uy_hat)
        lin_u = -g * (ikx * h_hat) + coriolis_f * uy_hat
        lin_v = -g * (iky * h_hat) - coriolis_f * ux_hat

        # Nonlinear advection & mass-flux divergence (2/3 dealiased pseudospectral)
        u_phys = torch.fft.irfft2(uh, s=(height, width))
        hp, up, vp = u_phys[:, 0], u_phys[:, 1], u_phys[:, 2]
        du_dx = torch.fft.irfft2(ikx * ux_hat, s=(height, width))
        du_dy = torch.fft.irfft2(iky * ux_hat, s=(height, width))
        dv_dx = torch.fft.irfft2(ikx * uy_hat, s=(height, width))
        dv_dy = torch.fft.irfft2(iky * uy_hat, s=(height, width))

        hu_hat = torch.fft.rfft2(hp * up)
        hv_hat = torch.fft.rfft2(hp * vp)
        nl_h = -eps_nl * (ikx * hu_hat + iky * hv_hat)
        nl_u = -eps_nl * torch.fft.rfft2(up * du_dx + vp * du_dy)
        nl_v = -eps_nl * torch.fft.rfft2(up * dv_dx + vp * dv_dy)
        return torch.stack([lin_h + nl_h, lin_u + nl_u, lin_v + nl_v], dim=1) * dealias

    def sample_rsw_ic(n_s: int, off: int) -> torch.Tensor:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed * 10007 + off)
        mask = (k_mag >= 1.0) & (k_mag <= 6.0)
        sw = torch.where(mask, (k_mag + 0.5) ** (-1.3), torch.zeros_like(k_mag))
        raw = torch.randn(n_s, 3, height, width, generator=gen, device=dev)
        f = torch.fft.irfft2(torch.fft.rfft2(raw, norm="ortho") * sw, s=(height, width), norm="ortho")
        rms = f.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-6)
        # Non-equipartitioned nonlinear IC (h RMS ~ 0.6 so h0 + eps*h stays strictly positive!)
        scales = torch.tensor([0.65, 0.35, 0.35], device=dev).view(1, 3, 1, 1)
        return (f / rms) * scales

    def integrate_rsw(u0: torch.Tensor, steps: int) -> torch.Tensor:
        traj = [u0]
        uh = torch.fft.rfft2(u0)
        for _ in range(steps):
            for _ in range(n_sub):
                # IFRK4 with hyperviscosity integrating factor
                k1 = dt_sub * rhs_rsw(uh)
                k2 = dt_sub * rhs_rsw((uh + 0.5 * k1) * damp_half)
                k3 = dt_sub * rhs_rsw(uh * damp_half + 0.5 * k2)
                k4 = dt_sub * rhs_rsw(uh * damp_full + k3 * damp_half)
                uh = uh * damp_full + (k1 * damp_full + 2.0 * (k2 + k3) * damp_half + k4) / 6.0
            traj.append(torch.fft.irfft2(uh, s=(height, width)))
        return torch.stack(traj, dim=1)

    tr_ic = sample_rsw_ic(n_train, 41)
    te_ic = sample_rsw_ic(n_test, 99923)
    split_check = assert_disjoint_splits(tr_ic, te_ic)
    tr_t = integrate_rsw(tr_ic, t_train)
    te_t = integrate_rsw(te_ic, t_test)
    assert torch.isfinite(tr_t).all() and torch.isfinite(te_t).all(), "2d_nl_rsw integration produced NaN!"
    mean, std = compute_train_norm_stats(tr_t)

    return {
        "task": "2d_nl_rsw",
        "role": "primary_coupled_hyperbolic",
        "data_source": "pseudospectral_ifrk4_rsw_2d",
        "train": tr_t,
        "test": te_t,
        "mean": mean,
        "std": std,
        "dt": 1.0,
        "g": g,
        "h0": h0,
        "coriolis_f": coriolis_f,
        "obs_var_ratio_u_h": float((std[1] ** 2 / (std[0] ** 2 + 1e-12)).item()),
        "split_check": split_check,
    }


# ---------------------------------------------------------------------------
# 3. Non-Degeneracy Guardrails: APEBench 2D Coupled (2d_phy_burgers & 2d_phy_gs)
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_apebench_2d_coupled(
    task: str,
    seed: int,
    n_train: int = 32,
    n_test: int = 8,
    height: int = 64,
    width: int = 64,
    t_train: int = 50,
    t_test: int = 200,
    device: str = "cuda",
) -> Dict[str, Any]:
    assert task in ("2d_phy_burgers", "2d_phy_gs")
    dev = torch.device(device)

    data_source = "etdrk4_2d_aligned"
    if task == "2d_phy_burgers":
        domain_l = 2.0 * math.pi
        nu, dt_sub, n_sub = 0.01, 0.01, 2
        ky = 2.0 * math.pi * torch.fft.fftfreq(height, d=domain_l / height, device=dev)
        kx = 2.0 * math.pi * torch.fft.rfftfreq(width, d=domain_l / width, device=dev)
        ky2, kx2 = torch.meshgrid(ky, kx, indexing="ij")
        k2 = ky2**2 + kx2**2
        dealias = ((ky2.abs() <= (height // 3)) & (kx2 <= (width // 3))).to(torch.float32)
        lin_op = -nu * k2.unsqueeze(0).expand(2, height, width // 2 + 1)
        e, e2, q, f1, f2, f3 = _etdrk4_coeffs(lin_op, dt_sub)
        ikx, iky = (1j * kx2).to(torch.complex64), (1j * ky2).to(torch.complex64)

        def nl_b(uh: torch.Tensor) -> torch.Tensor:
            uhd = uh * dealias
            u = torch.fft.irfft2(uhd, s=(height, width))
            ux, uy = u[:, 0], u[:, 1]
            dux_dx = torch.fft.irfft2(uhd[:, 0] * ikx, s=(height, width))
            dux_dy = torch.fft.irfft2(uhd[:, 0] * iky, s=(height, width))
            duy_dx = torch.fft.irfft2(uhd[:, 1] * ikx, s=(height, width))
            duy_dy = torch.fft.irfft2(uhd[:, 1] * iky, s=(height, width))
            rhs = torch.stack([-(ux * dux_dx + uy * dux_dy), -(ux * duy_dx + uy * duy_dy)], dim=1)
            return torch.fft.rfft2(rhs) * dealias

        def sample_ic(n_s: int, off: int) -> torch.Tensor:
            g = torch.Generator(device=dev)
            g.manual_seed(seed * 10007 + off)
            raw = torch.randn(n_s, 2, height, width, generator=g, device=dev)
            km = torch.sqrt(k2)
            filt = torch.where((km >= 1.0) & (km <= 5.0), (km + 0.5) ** (-1.2), torch.zeros_like(km))
            u0 = torch.fft.irfft2(torch.fft.rfft2(raw, norm="ortho") * filt, s=(height, width), norm="ortho")
            rms = u0.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-6)
            return (u0 / rms) * torch.tensor([1.2, 0.9], device=dev).view(1, 2, 1, 1)

        def integrate(u0: torch.Tensor, steps: int) -> torch.Tensor:
            traj = [u0]
            uh = torch.fft.rfft2(u0)
            for _ in range(steps):
                for _ in range(n_sub):
                    nu1 = nl_b(uh)
                    a = e2 * uh + q * nu1
                    na = nl_b(a)
                    b = e2 * uh + q * na
                    nb = nl_b(b)
                    c = e2 * a + q * (2.0 * nb - nu1)
                    nc = nl_b(c)
                    uh = e * uh + f1 * nu1 + 2.0 * f2 * (na + nb) + f3 * nc
                traj.append(torch.fft.irfft2(uh, s=(height, width)))
            return torch.stack(traj, dim=1)

        tr_ic, te_ic = sample_ic(n_train, 13), sample_ic(n_test, 99971)
        split_check = assert_disjoint_splits(tr_ic, te_ic)
        tr_t, te_t = integrate(tr_ic, t_train), integrate(te_ic, t_test)
        mean, std = compute_train_norm_stats(tr_t)
        return {
            "task": task,
            "role": "non_degeneracy_guardrail",
            "data_source": data_source,
            "train": tr_t,
            "test": te_t,
            "mean": mean,
            "std": std,
            "dt": 1.0,
            "split_check": split_check,
        }

    # 2d_phy_gs
    domain_l = 1.0
    da, db, feed, kill = 2.0e-4, 1.0e-4, 0.037, 0.060
    dt_sub, n_sub = 1.0, 10
    ky = 2.0 * math.pi * torch.fft.fftfreq(height, d=domain_l / height, device=dev)
    kx = 2.0 * math.pi * torch.fft.rfftfreq(width, d=domain_l / width, device=dev)
    ky2, kx2 = torch.meshgrid(ky, kx, indexing="ij")
    k2 = ky2**2 + kx2**2
    dealias = ((ky2.abs() <= (height // 3) * (2.0 * math.pi)) & (kx2 <= (width // 3) * (2.0 * math.pi))).to(torch.float32)
    lin_op = torch.stack([-da * k2 - feed, -db * k2 - (feed + kill)], dim=0)
    e, e2, q, f1, f2, f3 = _etdrk4_coeffs(lin_op, dt_sub)

    def nl_gs(uh: torch.Tensor) -> torch.Tensor:
        u = torch.fft.irfft2(uh, s=(height, width))
        ab2 = u[:, 0] * (u[:, 1] ** 2)
        return torch.fft.rfft2(torch.stack([-ab2 + feed, ab2], dim=1)) * dealias

    def sample_gs_ic(n_s: int, off: int) -> torch.Tensor:
        g = torch.Generator(device=dev)
        g.manual_seed(seed * 10007 + off)
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, height, device=dev),
            torch.linspace(0.0, 1.0, width, device=dev),
            indexing="ij",
        )
        a0 = torch.ones(n_s, height, width, device=dev)
        b0 = torch.zeros(n_s, height, width, device=dev)
        for i in range(n_s):
            for _ in range(int(torch.randint(4, 8, (1,), generator=g, device=dev).item())):
                cx = float(torch.rand(1, generator=g, device=dev).item())
                cy = float(torch.rand(1, generator=g, device=dev).item())
                rad = float(0.04 + 0.04 * torch.rand(1, generator=g, device=dev).item())
                dx = torch.minimum((xx - cx).abs(), 1.0 - (xx - cx).abs())
                dy = torch.minimum((yy - cy).abs(), 1.0 - (yy - cy).abs())
                blob = torch.exp(-(dx**2 + dy**2) / (2.0 * rad**2))
                a0[i] = torch.clamp(a0[i] - 0.5 * blob, 0.0, 1.0)
                b0[i] = torch.clamp(b0[i] + 0.28 * blob, 0.0, 1.0)
        uh = torch.fft.rfft2(torch.stack([a0, b0], dim=1))
        for _ in range(150):
            nu1 = nl_gs(uh)
            a_s = e2 * uh + q * nu1
            na = nl_gs(a_s)
            b_s = e2 * uh + q * na
            nb = nl_gs(b_s)
            c_s = e2 * a_s + q * (2.0 * nb - nu1)
            nc = nl_gs(c_s)
            uh = e * uh + f1 * nu1 + 2.0 * f2 * (na + nb) + f3 * nc
        return torch.fft.irfft2(uh, s=(height, width))

    def integrate_gs(u0: torch.Tensor, steps: int) -> torch.Tensor:
        traj = [u0]
        uh = torch.fft.rfft2(u0)
        for _ in range(steps):
            for _ in range(n_sub):
                nu1 = nl_gs(uh)
                a_s = e2 * uh + q * nu1
                na = nl_gs(a_s)
                b_s = e2 * uh + q * na
                nb = nl_gs(b_s)
                c_s = e2 * a_s + q * (2.0 * nb - nu1)
                nc = nl_gs(c_s)
                uh = e * uh + f1 * nu1 + 2.0 * f2 * (na + nb) + f3 * nc
            traj.append(torch.fft.irfft2(uh, s=(height, width)))
        return torch.stack(traj, dim=1)

    tr_ic, te_ic = sample_gs_ic(n_train, 29), sample_gs_ic(n_test, 99989)
    split_check = assert_disjoint_splits(tr_ic, te_ic)
    tr_t, te_t = integrate_gs(tr_ic, t_train), integrate_gs(te_ic, t_test)
    mean, std = compute_train_norm_stats(tr_t)
    return {
        "task": task,
        "role": "non_degeneracy_guardrail",
        "data_source": data_source,
        "train": tr_t,
        "test": te_t,
        "mean": mean,
        "std": std,
        "dt": 1.0,
        "split_check": split_check,
    }


# ---------------------------------------------------------------------------
# 4. Main Carrier 2: The Well turbulent_radiative_layer_2D (+ t_cool conditioning!)
# ---------------------------------------------------------------------------
def _extract_tcool_from_hdf5(hf, filename: str, n_traj: int) -> np.ndarray:
    """Extract per-trajectory t_cool scalar cleanly from The Well HDF5 metadata or filename."""
    # Check scalars group first (The Well standard)
    if "scalars" in hf:
        for k in hf["scalars"].keys():
            if "tcool" in k.lower() or "t_cool" in k.lower():
                val = np.asarray(hf["scalars"][k], dtype=np.float32).reshape(-1)
                if len(val) == n_traj:
                    return val
                if len(val) == 1:
                    return np.full((n_traj,), float(val[0]), dtype=np.float32)
    # Check attributes
    for k, v in hf.attrs.items():
        if "tcool" in k.lower() or "t_cool" in k.lower():
            return np.full((n_traj,), float(v), dtype=np.float32)
    # Fallback: parse from filename e.g. ..._tcool_0.03.hdf5 or tcool0.10
    m = re.search(r"t_?cool[_=-]?([0-9.eE+-]+)", filename, re.IGNORECASE)
    if m:
        return np.full((n_traj,), float(m.group(1)), dtype=np.float32)
    return np.ones((n_traj,), dtype=np.float32)


def load_the_well_trl2d(
    cache_dir: Optional[str] = None,
    downsample: int = 2,
    max_train_files: int = 0,
    max_valid_files: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Download and load The Well turbulent_radiative_layer_2D with verified (y=384, x=128) axes
    and uniform log10(t_cool) conditioning extracted for ALL arms.
    """
    import h5py
    from huggingface_hub import HfApi, hf_hub_download

    if cache_dir is None:
        cache_dir = os.environ.get("THE_WELL_CACHE_DIR", "/root/ar103_cache/the_well")
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    repo_id = "polymathic-ai/turbulent_radiative_layer_2D"
    prefix = "data"

    # Check if local cached HDF5 files already exist under cache_path/data/{train,valid}
    local_tr = sorted((cache_path / "data" / "train").glob("*.hdf5")) if (cache_path / "data" / "train").exists() else []
    local_va = sorted((cache_path / "data" / "valid").glob("*.hdf5")) if (cache_path / "data" / "valid").exists() else []

    def _pick_even(flist: List[Any], k: int) -> List[Any]:
        if k <= 0 or k >= len(flist):
            return flist
        idx = np.linspace(0, len(flist) - 1, k).round().astype(int).tolist()
        return [flist[i] for i in sorted(set(idx))]

    use_local = len(local_tr) >= max(1, max_train_files) and len(local_va) >= max(1, max_valid_files)
    if use_local:
        sel_train = [str(p) for p in _pick_even(local_tr, max_train_files)]
        sel_valid = [str(p) for p in _pick_even(local_va, max_valid_files)]
        total_counts = {"train": len(local_tr), "valid": len(local_va), "test": 0, "local_cache": True}
    else:
        api = HfApi()
        all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        train_files = sorted([f for f in all_files if f.startswith(f"{prefix}/train/") and f.endswith(".hdf5")])
        valid_files = sorted([f for f in all_files if f.startswith(f"{prefix}/valid/") and f.endswith(".hdf5")])
        test_files = sorted([f for f in all_files if f.startswith(f"{prefix}/test/") and f.endswith(".hdf5")])
        sel_train = _pick_even(train_files, max_train_files)
        sel_valid = _pick_even(valid_files, max_valid_files)
        total_counts = {"train": len(train_files), "valid": len(valid_files), "test": len(test_files), "local_cache": False}

    raw_axis_info = {}

    def fetch_and_read(file_list: List[str]):
        chunks, tcools, used = [], [], []
        for rf in file_list:
            if os.path.isfile(rf):
                local_f = rf
            else:
                local_f = hf_hub_download(
                    repo_id=repo_id, filename=rf, repo_type="dataset", local_dir=str(cache_path)
                )
            used.append(os.path.basename(rf))
            with h5py.File(local_f, "r") as hf:
                t0, t1 = hf["t0_fields"], hf["t1_fields"]
                rho = np.asarray(t0["density"], dtype=np.float32)
                pres = np.asarray(t0["pressure"], dtype=np.float32)
                vel = np.asarray(t1["velocity"], dtype=np.float32)
                if not raw_axis_info:
                    raw_axis_info["raw_density_shape"] = list(rho.shape)
                    raw_axis_info["boundary_conditions"] = {
                        k: str(hf["boundary_conditions"][k].attrs.get("bc_type", ""))
                        for k in (hf["boundary_conditions"].keys() if "boundary_conditions" in hf else [])
                    }
                    raw_axis_info["scalars_keys"] = list(hf["scalars"].keys()) if "scalars" in hf else []
                arr = np.stack([rho, pres, vel[..., 0], vel[..., 1]], axis=2)  # (N, T, 4, D0, D1)
                # Ensure dim -2 is y (384, OPEN BC -> mirrored) and dim -1 is x (128, PERIODIC BC)
                if arr.shape[-2] < arr.shape[-1]:
                    arr = np.transpose(arr, (0, 1, 2, 4, 3))
                t_arr = torch.from_numpy(arr.copy())
                if downsample > 1:
                    # Anti-aliased area-preserving average pooling (preserves t=0 shear interface perturbations!)
                    n_b, t_s, ch, h0, w0 = t_arr.shape
                    t_arr = torch.nn.functional.avg_pool2d(
                        t_arr.reshape(n_b * t_s, ch, h0, w0), kernel_size=downsample, stride=downsample
                    ).reshape(n_b, t_s, ch, h0 // downsample, w0 // downsample)
                tc = _extract_tcool_from_hdf5(hf, os.path.basename(rf), arr.shape[0])
                chunks.append(t_arr)
                tcools.append(torch.from_numpy(tc.copy()))
        return torch.cat(chunks, dim=0), torch.cat(tcools, dim=0), used

    tr_cpu, tr_tc, tr_names = fetch_and_read(sel_train)
    va_cpu, va_tc, va_names = fetch_and_read(sel_valid)
    # The Well reuses the same 10 IC seeds across different t_cool regimes; verify strict
    # trajectory disjointness using (t=0, t=5, t=50) multi-snapshot fingerprints + min L_inf diff at t=5.
    tr_snap = torch.cat([tr_cpu[:, 0], tr_cpu[:, 5], tr_cpu[:, 50]], dim=1)
    va_snap = torch.cat([va_cpu[:, 0], va_cpu[:, 5], va_cpu[:, 50]], dim=1)
    split_check = assert_disjoint_splits(tr_snap, va_snap)
    split_check["min_linf_diff_t5"] = round(
        min(float((tr_cpu[i, 5] - va_cpu[j, 5]).abs().max()) for j in range(len(va_cpu)) for i in range(len(tr_cpu))),
        4,
    )

    # Normalize log10(t_cool) strictly using train stats!
    log_tr_tc = torch.log10(tr_tc.clamp(min=1e-6)).unsqueeze(-1)
    log_va_tc = torch.log10(va_tc.clamp(min=1e-6)).unsqueeze(-1)
    tc_mean = log_tr_tc.mean()
    tc_std = log_tr_tc.std(unbiased=False).clamp(min=1e-6)

    dev = torch.device(device)
    tr_t, va_t = tr_cpu.to(dev), va_cpu.to(dev)
    mean, std = compute_train_norm_stats(tr_t)

    return {
        "task": "the_well_trl2d",
        "role": "primary_public_multifield",
        "data_source": f"hf:{repo_id}/{prefix}",
        "raw_axis_info": raw_axis_info,
        "train_files": tr_names,
        "valid_files": va_names,
        "total_repo_files": total_counts,
        "train": tr_t,
        "test": va_t,
        "train_cond": ((log_tr_tc - tc_mean) / tc_std).to(dev),
        "test_cond": ((log_va_tc - tc_mean) / tc_std).to(dev),
        "test_tcool_raw": va_tc.cpu().numpy().tolist(),
        "mean": mean,
        "std": std,
        "dt": 1.0,
        "mirror_y": True,
        "cond_channels": 1,
        "split_check": split_check,
    }
