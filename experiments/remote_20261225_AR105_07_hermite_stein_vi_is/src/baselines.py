"""
Mandatory steelman baselines for AR105-07 Stage-0a (strict FP32, exact gradient budget accounting):
  1. Raw-IS      : Frozen proposal q_Z unchanged (0 extra gradient evals).
  2. IWMM (2021) : Paananen et al. Stat. Comput. 2021 / ArviZ loo_moment_match
                   (importance-weighted shift + scale + full covariance affine warp).
  3. Def-t(df=5) : Owen & Zhou (2000) defensive multivariate Student-t(df=5) latent proposal.
  4. NGVI-1StepG : 1-step damped Gaussian Stein-Hessian / Opper-Archambeau / Lin-Khan-Schmidt
                   steelman (strictly Gaussian, exact same N_diag gradients).
  5. BaM-EqGrad  : Cai et al. ICML 2024 Batch-and-Match iterative proximal Gaussian score VI
                   using the EXACT same total gradient budget as HS-Repair.
  6. Short-MALA / Short-HMC (equal-gradient-budget MCMC steelman initialized from q_Z)
                   for direct posterior moment & W2 comparison against HS-Repair IS.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np
import torch

from src.hs_repair import (
    AffineProposal,
    IdentityProposal,
    LatentProposalMap,
    build_spectral_affine,
    compute_hermite_stein_diagnostics,
    eval_latent_logp_and_grad,
    kish_ess_and_logz,
    log_std_normal,
)


def fit_iwmm(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    n_diag: int = 1500,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> Tuple[LatentProposalMap, int]:
    """
    Exact Paananen et al. (2021) / ArviZ Importance-Weighted Moment Matching (IWMM):
    1. Draw z ~ N(0, I_d), compute normalized importance weights w_i prop exp(log p_Z(z_i) - log q_Z(z_i)).
    2. Compute importance-weighted mean mu_iw and importance-weighted covariance Sigma_iw.
    3. Map u ~ N(0, I_d) -> z = mu_iw + chol(Sigma_iw) u (regularized only for numerical SPD).
    Note: 0 gradient evaluations, N_diag log-density evaluations.
    """
    device = torch.device(device)
    with torch.no_grad():
        z = torch.randn((n_diag, d), device=device, dtype=dtype, generator=generator)
        lw = log_p_z_fn(z) - log_std_normal(z)
        _, _, w = kish_ess_and_logz(lw)  # FP64 normalized weights on device
        z64 = z.to(torch.float64)
        mu_iw = (w.unsqueeze(-1) * z64).sum(dim=0)
        dz = z64 - mu_iw.unsqueeze(0)
        cov_iw = (dz.T * w.unsqueeze(0)) @ dz
        cov_iw = 0.5 * (cov_iw + cov_iw.T)
        # Small floor for numerical Cholesky when ESS collapses to ~1 sample
        evals, evecs = torch.linalg.eigh(cov_iw)
        evals_c = evals.clamp(1e-4, 1e4)
        L = ((evecs * torch.sqrt(evals_c).unsqueeze(0)) @ evecs.T).to(dtype)
        ladj = 0.5 * float(torch.log(evals_c).sum().item())
        return AffineProposal(mu_iw.to(dtype), L, ladj, base_type="gaussian"), 0


def fit_def_t(df: float = 5.0) -> Tuple[LatentProposalMap, int]:
    """Defensive Student-t(df=5) in latent z-space (0 extra gradient evals)."""
    return IdentityProposal(base_type="student_t", df=df, scale=1.0), 0


def fit_ngvi_1step_gaussian(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    n_diag: int = 1500,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> Tuple[LatentProposalMap, int]:
    """
    1-step damped Gaussian Stein-Hessian / Natural Gradient VI steelman
    (Opper-Archambeau 2009 / Lin-Khan-Schmidt ICML 2019):
    Uses the exact same N_diag scores to compute Gaussian precision update P = I - clip(H_w^(0), -4, 0.90)
    and Newton shift, strictly Gaussian (no radial tail upgrade, no funnel map).
    """
    device = torch.device(device)
    z0 = torch.randn((n_diag, d), device=device, dtype=dtype, generator=generator)
    _, grad_lp0 = eval_latent_logp_and_grad(log_p_z_fn, z0)
    g_Z0 = grad_lp0 + z0
    _, art = compute_hermite_stein_diagnostics(z0, g_Z0, low_rank_threshold=max(d, 128), generator=generator)
    shift, L, ladj = build_spectral_affine(art["mu_g"], art["evals0"], art["evecs0"], c_clip=0.90)
    return AffineProposal(shift, L, ladj, base_type="gaussian"), n_diag


def fit_2line_stein_fixt5(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    n_diag: int = 1500,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> Tuple[LatentProposalMap, int]:
    """
    P0-4 Lethal Simplicity Steelman: 2-Line Stein + Fixed Student-t(df=5):
      1. 1-step Stein spectral precision preconditioning (same N_diag grads)
      2. Unconditional Student-t(df=5) base (no G27 guard, no adaptive (s^2,nu), no funnel map).
    """
    device = torch.device(device)
    z0 = torch.randn((n_diag, d), device=device, dtype=dtype, generator=generator)
    _, grad_lp0 = eval_latent_logp_and_grad(log_p_z_fn, z0)
    g_Z0 = grad_lp0 + z0
    _, art = compute_hermite_stein_diagnostics(z0, g_Z0, low_rank_threshold=max(d, 128), generator=generator)
    shift, L, ladj = build_spectral_affine(art["mu_g"], art["evals0"], art["evecs0"], c_clip=0.90)
    return AffineProposal(shift, L, ladj, base_type="student_t", df=5.0, scale=1.0), n_diag


def fit_bam_eq_grad(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    total_grad_budget: int = 1500,
    n_steps: int = 20,
    reg_lambda: float = 1.0,
    base_type: str = "gaussian",
    df: float = 5.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> Tuple[LatentProposalMap, int]:
    """
    Equal-gradient-budget Batch-and-Match (BaM, Cai et al. ICML 2024) Gaussian score-VI steelman.
    Runs n_steps proximal Gaussian score-matching updates with batch size B = total_grad_budget // n_steps,
    using the EXACT same total gradient evaluations as HS-Repair.
    Closed-form proximal BaM update (Cai et al. 2024 Theorem 3.1) for N(mu, Sigma):
      Given samples x_b ~ q_t and scores g_b = grad_x log p(x_b):
        g_bar = mean(g_b), x_bar = mean(x_b)
        G_cov = cov(g_b),  C_cov = cov(x_b)
        Solve quadratic matrix equation for Sigma_{t+1} via exact spectral closed-form:
          U = reg_lambda * G_cov + (reg_lambda / (1 + reg_lambda)) * outer(g_bar, g_bar)
          V = Sigma_t + reg_lambda * C_cov + (reg_lambda / (1 + reg_lambda)) * outer(x_bar - mu_t, x_bar - mu_t)
          Sigma_{t+1} = 2 V (I + (I + 4 U V)^{1/2})^{-1}
          mu_{t+1} = (1 / (1 + reg_lambda)) * mu_t + (reg_lambda / (1 + reg_lambda)) * (Sigma_{t+1} g_bar + x_bar)
    """
    device = torch.device(device)
    B = max(total_grad_budget // n_steps, max(d + 2, 16))
    actual_steps = max(total_grad_budget // B, 1)
    mu = torch.zeros(d, device=device, dtype=torch.float64)
    Sigma = torch.eye(d, device=device, dtype=torch.float64)
    eye = torch.eye(d, device=device, dtype=torch.float64)
    grads_used = 0

    for _ in range(actual_steps):
        evals_s, evecs_s = torch.linalg.eigh(0.5 * (Sigma + Sigma.T))
        evals_s = evals_s.clamp(1e-6, 1e4)
        L_s = (evecs_s * torch.sqrt(evals_s).unsqueeze(0)) @ evecs_s.T

        u = torch.randn((B, d), device=device, dtype=dtype, generator=generator)
        z = (mu.unsqueeze(0) + u.to(torch.float64) @ L_s.T).to(dtype)
        _, grad_lp = eval_latent_logp_and_grad(log_p_z_fn, z)
        grads_used += B
        if not torch.isfinite(grad_lp).all():
            break

        z64 = z.to(torch.float64)
        g64 = grad_lp.to(torch.float64)
        x_bar = z64.mean(dim=0)
        g_bar = g64.mean(dim=0)
        dz = z64 - x_bar.unsqueeze(0)
        dg = g64 - g_bar.unsqueeze(0)
        C_cov = (dz.T @ dz) / B
        G_cov = (dg.T @ dg) / B
        lam = float(reg_lambda)
        c_lam = lam / (1.0 + lam)
        U = lam * G_cov + c_lam * torch.outer(g_bar, g_bar)
        dx_m = x_bar - mu
        V = Sigma + lam * C_cov + c_lam * torch.outer(dx_m, dx_m)
        U = 0.5 * (U + U.T)
        V = 0.5 * (V + V.T)
        # Symmetric solve via V^{1/2} (I + 4 V^{1/2} U V^{1/2})^{1/2} V^{1/2}
        ev_v, vec_v = torch.linalg.eigh(V)
        ev_v = ev_v.clamp(1e-8, 1e6)
        V_half = (vec_v * torch.sqrt(ev_v).unsqueeze(0)) @ vec_v.T
        M = eye + 4.0 * (V_half @ U @ V_half)
        M = 0.5 * (M + M.T)
        ev_m, vec_m = torch.linalg.eigh(M)
        ev_m = ev_m.clamp(1.0, 1e12)
        # Sigma_new = 2 V_half (I + M^{1/2})^{-1} V_half
        inv_term = (vec_m * (2.0 / (1.0 + torch.sqrt(ev_m))).unsqueeze(0)) @ vec_m.T
        Sigma_new = V_half @ inv_term @ V_half
        Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)
        mu_new = (1.0 / (1.0 + lam)) * mu + c_lam * (Sigma_new @ g_bar + x_bar)
        if torch.isfinite(mu_new).all() and torch.isfinite(Sigma_new).all():
            mu, Sigma = mu_new, Sigma_new

    evals_f, evecs_f = torch.linalg.eigh(0.5 * (Sigma + Sigma.T))
    evals_f = evals_f.clamp(1e-6, 1e4)
    L_f = ((evecs_f * torch.sqrt(evals_f).unsqueeze(0)) @ evecs_f.T).to(dtype)
    ladj = 0.5 * float(torch.log(evals_f).sum().item())
    return AffineProposal(mu.to(dtype), L_f, ladj, base_type=base_type, df=df, scale=1.0), grads_used


def run_short_hmc_eq_grad(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    n_chains: int = 300,
    total_grad_budget: int = 1500,
    n_leapfrog: int = 3,
    step_size: float = 0.15,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, float, int]:
    """
    Equal-gradient-budget Short-HMC steelman initialized from frozen proposal z ~ N(0, I_d).
    Runs parallel HMC transitions with exact Metropolis-Hastings accept/reject and simple
    dual-averaging step-size adaptation towards 0.65 acceptance.
    Returns (final_particles [n_chains, d], mean_accept_rate, total_grad_evals).
    Note: Short-HMC produces posterior samples for moment/W2 comparison (not unbiased logZ IS).
    """
    device = torch.device(device)
    # Each HMC step uses n_leapfrog grad evals per chain (+1 initial)
    n_steps = max((total_grad_budget - n_chains) // (n_chains * n_leapfrog), 1)
    z = torch.randn((n_chains, d), device=device, dtype=dtype, generator=generator)
    lp, gr = eval_latent_logp_and_grad(log_p_z_fn, z)
    grads_used = n_chains
    eps = step_size / (d ** 0.25)
    acc_rates = []

    for _ in range(n_steps):
        p0 = torch.randn((n_chains, d), device=device, dtype=dtype, generator=generator)
        z_prop = z.clone()
        p_prop = p0 + 0.5 * eps * gr
        gr_prop = gr
        for lf in range(n_leapfrog):
            z_prop = z_prop + eps * p_prop
            lp_prop, gr_prop = eval_latent_logp_and_grad(log_p_z_fn, z_prop)
            grads_used += n_chains
            if lf < n_leapfrog - 1:
                p_prop = p_prop + eps * gr_prop
        p_prop = p_prop + 0.5 * eps * gr_prop
        # Hamiltonian
        H0 = -lp + 0.5 * (p0 * p0).sum(dim=-1)
        H1 = -lp_prop + 0.5 * (p_prop * p_prop).sum(dim=-1)
        log_alpha = H0 - H1
        valid = torch.isfinite(log_alpha) & torch.isfinite(lp_prop) & torch.isfinite(gr_prop).all(dim=-1)
        u_rand = torch.rand((n_chains,), device=device, dtype=dtype, generator=generator)
        accept = valid & (torch.log(u_rand.clamp_min(1e-12)) < log_alpha)
        z = torch.where(accept.unsqueeze(-1), z_prop, z)
        lp = torch.where(accept, lp_prop, lp)
        gr = torch.where(accept.unsqueeze(-1), gr_prop, gr)
        ar = float(accept.to(torch.float32).mean().item())
        acc_rates.append(ar)
        # Simple Robbins-Monro step-size adaptation towards 0.65
        eps = float(np.clip(eps * math.exp(0.15 * (ar - 0.65)), 1e-4, 2.0))

    return z, float(np.mean(acc_rates)) if acc_rates else 0.0, grads_used


def fit_lrvb_gaussian(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[LatentProposalMap, int]:
    """
    Linear Response Variational Bayes (Giordano, Broderick & Jordan JMLR 2018, arXiv:1709.02536)
    exact covariance correction in frozen MFVI latent space z ~ N(0, I_d):
    Computes exact local Hessian H = nabla_z^2 log p_Z(0) via d reverse-mode HVP passes,
    forms LRVB precision P_lrvb = -H (regularized to SPD with eigenvalue floor 0.05),
    and returns Gaussian N(0, P_lrvb^{-1}) (zero location shift, Gaussian base).
    Cost: d Hessian-vector products (~d gradient evaluations).
    """
    device = torch.device(device)
    z0 = torch.zeros((1, d), device=device, dtype=dtype, requires_grad=True)
    lp = log_p_z_fn(z0)[0]
    g0 = torch.autograd.grad(lp, z0, create_graph=True)[0].squeeze(0)
    H_rows = []
    for i in range(d):
        hi = torch.autograd.grad(g0[i], z0, retain_graph=(i < d - 1))[0].squeeze(0).detach()
        H_rows.append(hi)
    H = torch.stack(H_rows, dim=0).to(torch.float64)
    H = 0.5 * (H + H.T)
    P = -H
    evals, evecs = torch.linalg.eigh(P)
    evals_c = evals.clamp(0.05, 1e4)
    sqrt_inv = 1.0 / torch.sqrt(evals_c)
    L = ((evecs * sqrt_inv.unsqueeze(0)) @ evecs.T).to(dtype)
    ladj = float(torch.log(sqrt_inv).sum().item())
    shift = torch.zeros(d, device=device, dtype=dtype)
    return AffineProposal(shift, L, ladj, base_type="gaussian"), d

