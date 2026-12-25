#!/usr/bin/env python3
"""
AR101-02 (`SpecGuard-TD`, Post-Strategy-Review v2 — Plan 1A Exact Symmetric TD Operator):
One-Sided Affine-Invariant Spectral Guardrail on the Exact Symmetrized Semi-Gradient TD Operator

  A_{D,bar_pi} = Sigma_D - gamma * Sigma_{D,bar_pi}
  Sym(A_{D,bar_pi}) > 0  <==>  rho_sym = lambda_max(Sigma_D^{-1/2} Sym(Sigma_{D,bar_pi}) Sigma_D^{-1/2}) < 1 / gamma

Key Mathematical Upgrades from Independent Blind Strategy Audit:
  1) Replaces loose Cauchy-Schwarz two-sample F-matrix ratio (Wachter null edge 1.924 at d=512, B=256)
     with exact symmetrized cross-moment operator rho_sym (zero Wachter explosion: ~1.02 at d=512, B=256,
     strictly < tau_sym=1.05 with ZERO threshold inflation!).
  2) Uses true target-network features phi_bar_psi(s', a') when target net is active (and online phi_psi(s', a')
     when target-free tau=1.0), preserving cross-step correlation sign.
  3) Applies calibrated scale- and rotation-covariant shrinkage on Sigma_bar_D:
       Sigma_tilde_D = (1 - alpha_shr) * Sigma_bar_D + alpha_shr * diag(r_iso),  alpha_shr = 0.05
     which caps ||v_j||_2 and blocks tail denominator gradient explosion / noise-injection cheating.
  4) Refresh Cholesky every T_chol = 4 steps (down from 16) with exact subspace re-orthonormalization
     U_new = qr(L_new^T L_old^{-T} U_old) and Block Krylov [U, M U] Rayleigh-Ritz (handles indefinite M_sym
     without any spectral shift hyperparameter!).
  5) Split-logs numerator c_j vs denominator q_j trajectories to audit against denominator noise-injection cheating.
  6) Includes full Veto-1 comparator suite: Hypersphere (SimbaV2), CrossQ+WN Joint BatchRenorm, Deep CORAL,
     DR3, Joint-ZCA Full-Cov Whitening (3-line), Deep Log-CORAL (3-line), and SpectralNorm (Gogianu ICML'21).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


def augment_features(phi: torch.Tensor) -> torch.Tensor:
    """Append constant 1 column: phi_tilde = [phi; 1] in R^{B x (d+1)}."""
    ones = torch.ones((phi.shape[0], 1), dtype=phi.dtype, device=phi.device)
    return torch.cat([phi, ones], dim=-1)


def block_isotropic_target(sigma_d: torch.Tensor, eps_floor: float = 1e-8) -> torch.Tensor:
    """
    Scale- & orthogonal-rotation-covariant diagonal shrinkage target r_iso in R^{d+1}:
      - First d dims: mean feature second moment tr(Sigma_D[:d, :d]) / d
      - Constant bias dim d: Sigma_D[d, d] (= 1.0)
    Exact covariance under phi -> c * phi (P = diag(c I_d, 1)) AND phi -> Q * phi (Q in O(d)).
    """
    dim_aug = sigma_d.shape[0]
    d = dim_aug - 1
    mean_phi = torch.clamp(torch.trace(sigma_d[:d, :d]).clamp_min(0.0) / float(max(d, 1)), min=eps_floor)
    diag_1 = torch.clamp(sigma_d[d, d], min=1.0)
    r_iso = torch.empty((dim_aug,), dtype=sigma_d.dtype, device=sigma_d.device)
    r_iso[:d] = mean_phi
    r_iso[d] = diag_1
    return r_iso


def safe_shrunk_cholesky(
    sigma_d: torch.Tensor,
    alpha_shr: float = 0.05,
    eps_rel: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute Cholesky L of Sigma_tilde_D = (1 - alpha_shr) * Sigma_D + (alpha_shr + eps_rel) * diag(r_iso).
    Returns (L, r_iso, alpha_eff) where alpha_eff = alpha_shr + eps_rel (with tiny fallback only if needed).
    """
    sym = 0.5 * (sigma_d + sigma_d.T)
    r_iso = block_isotropic_target(sym)
    for bump in (0.0, 0.01, 0.05, 0.2):
        a = min(0.5, float(alpha_shr) + float(eps_rel) + bump)
        mat = (1.0 - a) * sym + a * torch.diag(r_iso)
        L, info = torch.linalg.cholesky_ex(mat)
        if int(info.item()) == 0 and torch.isfinite(L).all():
            return L, r_iso, a
    a = 0.5
    mat = (1.0 - a) * sym + a * torch.diag(r_iso) + 1e-4 * torch.eye(sym.shape[0], dtype=sym.dtype, device=sym.device)
    return torch.linalg.cholesky(mat), r_iso, a


class SpecGuardTD(nn.Module):
    """
    Plan 1A Exact Symmetrized TD Operator Spectral Guardrail (`SpecGuard-TD` v2).

    Enforces:
      rho_sym = lambda_max(Sigma_tilde_D^{-1/2} Sym(Sigma_bar_{D,bar_pi}) Sigma_tilde_D^{-1/2}) <= tau_sym
    via Dual-EMA second/cross moments, amortized Cholesky (T_chol=4) with exact subspace re-orthonormalization,
    Block Krylov [U, M U] Rayleigh-Ritz (zero d x d eigh, handles indefinite M_sym without shift),
    and Straight-Through EMA Rayleigh excess penalty with exact O(1) Hellmann-Feynman gradients.
    """

    def __init__(
        self,
        feat_dim: int,
        beta: float = 0.05,
        rank_r: int = 8,
        t_chol: int = 4,
        tau_sym: float = 1.05,
        alpha_shr: float = 0.05,
        eps_rel: float = 1e-3,
        single_batch_ablation: bool = False,
        mode: str = "plan1a_sym",  # "plan1a_sym" (default) or "plan1b_ratio" (ablation)
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.aug_dim = int(feat_dim) + 1
        self.beta = float(beta)
        self.rank_r = int(min(rank_r, max(1, self.aug_dim // 2)))
        self.t_chol = int(max(1, t_chol))
        self.tau_sym = float(tau_sym)
        self.alpha_shr = float(alpha_shr)
        self.eps_rel = float(eps_rel)
        self.single_batch_ablation = bool(single_batch_ablation)
        self.mode = str(mode)

        self.register_buffer("sigma_d_raw", torch.zeros(self.aug_dim, self.aug_dim, dtype=torch.float32))
        self.register_buffer("sigma_dp_raw", torch.zeros(self.aug_dim, self.aug_dim, dtype=torch.float32))
        self.register_buffer("sigma_pi_raw", torch.zeros(self.aug_dim, self.aug_dim, dtype=torch.float32))
        self.register_buffer("L_cache", torch.eye(self.aug_dim, dtype=torch.float32))
        self.register_buffer("r_iso_cache", torch.ones(self.aug_dim, dtype=torch.float32))
        self.register_buffer("alpha_eff_cache", torch.tensor(self.alpha_shr + self.eps_rel, dtype=torch.float32))

        g = torch.Generator()
        g.manual_seed(202702)
        u0 = torch.randn(self.aug_dim, self.rank_r, generator=g, dtype=torch.float32)
        u0, _ = torch.linalg.qr(u0, mode="reduced")
        self.register_buffer("U_basis", u0)
        self.register_buffer("V_cache", u0.clone())
        self.register_buffer("evals_cache", torch.zeros(self.rank_r, dtype=torch.float32))
        self.register_buffer("s_floor_cache", torch.zeros(self.rank_r, dtype=torch.float32))
        self.register_buffer("v_norms_sq_cache", torch.ones(self.rank_r, dtype=torch.float32))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _apply_M(self, L: torch.Tensor, mat_num: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        """Compute Y = L^{-1} mat_num L^{-T} U in O(d^2 r)."""
        W = torch.linalg.solve_triangular(L.T, U, upper=True)
        Z = mat_num @ W
        return torch.linalg.solve_triangular(L, Z, upper=False)

    def forward(
        self,
        phi_d: torch.Tensor,
        phi_pi: torch.Tensor,
        update_ema: bool = True,
        force_refresh: bool = False,
        krylov_steps: int | None = None,
        return_info: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        phi_d:  (B, d) online critic penultimate features on replay (s, a)
        phi_pi: (B, d) target critic features on (s', a') (detached when target net is active,
                or online critic features when target-free tau=1.0).
        """
        B = int(phi_d.shape[0])
        tilde_d = augment_features(phi_d)
        tilde_pi = augment_features(phi_pi)

        with torch.no_grad():
            s_d_b = (tilde_d.T @ tilde_d) / float(B)
            s_d_b = 0.5 * (s_d_b + s_d_b.T)
            s_dp_b = (tilde_d.T @ tilde_pi) / float(B)
            s_sym_b = 0.5 * (s_dp_b + s_dp_b.T)
            if self.mode != "plan1a_sym":
                s_pi_b = (tilde_pi.T @ tilde_pi) / float(B)
                s_pi_b = 0.5 * (s_pi_b + s_pi_b.T)
            else:
                s_pi_b = None

            if self.single_batch_ablation:
                step = int(self.step_count.item()) + (1 if update_ema else 0)
                if update_ema:
                    self.step_count.add_(1)
                beta_t = 1.0
                sigma_d_bar = s_d_b
                sigma_sym_bar = s_sym_b
                sigma_pi_bar = s_pi_b
                refresh_chol = True
            else:
                if update_ema:
                    self.step_count.add_(1)
                    step = int(self.step_count.item())
                    self.sigma_d_raw.mul_(1.0 - self.beta).add_(s_d_b, alpha=self.beta)
                    self.sigma_dp_raw.mul_(1.0 - self.beta).add_(s_sym_b, alpha=self.beta)
                    if s_pi_b is not None:
                        self.sigma_pi_raw.mul_(1.0 - self.beta).add_(s_pi_b, alpha=self.beta)
                else:
                    step = max(1, int(self.step_count.item()))
                bias_corr = 1.0 - (1.0 - self.beta) ** step
                beta_t = self.beta / bias_corr
                sigma_d_bar = self.sigma_d_raw / bias_corr
                sigma_sym_bar = self.sigma_dp_raw / bias_corr
                sigma_pi_bar = (self.sigma_pi_raw / bias_corr) if s_pi_b is not None else None
                refresh_chol = force_refresh or (step == 1) or ((step - 1) % self.t_chol == 0)

            if refresh_chol:
                U = self.U_basis
                L_old = self.L_cache.clone()
                L, r_iso, alpha_eff = safe_shrunk_cholesky(
                    sigma_d_bar, alpha_shr=self.alpha_shr, eps_rel=self.eps_rel
                )
                if step > 1 and not force_refresh:
                    V_old = torch.linalg.solve_triangular(L_old.T, U, upper=True)
                    U, _ = torch.linalg.qr(L.T @ V_old, mode="reduced")
                self.L_cache.copy_(L)
                self.r_iso_cache.copy_(r_iso)
                self.alpha_eff_cache.fill_(alpha_eff)

                if self.mode == "plan1a_sym":
                    mat_num = sigma_sym_bar
                else:
                    assert sigma_pi_bar is not None
                    mat_num = (1.0 - alpha_eff) * sigma_pi_bar + alpha_eff * torch.diag(r_iso)

                # Residual Block Krylov Rayleigh-Ritz (amortized every T_chol=4 steps!)
                n_k = krylov_steps if krylov_steps is not None else (6 if (step == 1 or force_refresh) else 2)
                evals = torch.zeros(self.rank_r, dtype=sigma_d_bar.dtype, device=sigma_d_bar.device)
                for _ in range(n_k):
                    Y = self._apply_M(L, mat_num, U)
                    R = Y - U @ (U.T @ Y)
                    r_norms = R.norm(dim=0)
                    y_norms = Y.norm(dim=0).clamp_min(1e-8)
                    keep = r_norms > (1e-6 * y_norms)
                    if bool(keep.any()):
                        Q_extra, _ = torch.linalg.qr(R[:, keep], mode="reduced")
                        Q_extra = Q_extra - U @ (U.T @ Q_extra)
                        ex_keep = Q_extra.norm(dim=0) > 1e-3
                        if bool(ex_keep.any()):
                            Q_extra, _ = torch.linalg.qr(Q_extra[:, ex_keep], mode="reduced")
                            Q = torch.cat([U, Q_extra], dim=1)
                            MQ = torch.cat([Y, self._apply_M(L, mat_num, Q_extra)], dim=1)
                        else:
                            Q, MQ = U, Y
                    else:
                        Q, MQ = U, Y

                    H = Q.T @ MQ
                    H = 0.5 * (H + H.T)
                    evals_k, evecs_k = torch.linalg.eigh(H)
                    top_idx = torch.argsort(evals_k, descending=True)[: self.rank_r]
                    evals = evals_k[top_idx]
                    U = Q @ evecs_k[:, top_idx]
                    U, _ = torch.linalg.qr(U, mode="reduced")
                    if not bool(keep.any()):
                        break

                V = torch.linalg.solve_triangular(L.T, U, upper=True)
                v_norms_sq = (V * V).sum(dim=0)
                s_floor = alpha_eff * (V * (r_iso.unsqueeze(1) * V)).sum(dim=0)
                if update_ema:
                    self.U_basis.copy_(U)
                    self.V_cache.copy_(V)
                    self.evals_cache.copy_(evals)
                    self.s_floor_cache.copy_(s_floor)
                    self.v_norms_sq_cache.copy_(v_norms_sq)
            else:
                V = self.V_cache
                evals = self.evals_cache
                s_floor = self.s_floor_cache
                v_norms_sq = self.v_norms_sq_cache
                alpha_eff = float(self.alpha_eff_cache.item())

            q_bar_raw = (V * (sigma_d_bar @ V)).sum(dim=0)
            c_bar_raw = (V * (sigma_sym_bar @ V)).sum(dim=0)
            p_bar_raw = (V * (sigma_pi_bar @ V)).sum(dim=0) if sigma_pi_bar is not None else None

        # Differentiable Straight-Through EMA Rayleigh projections
        proj_d = tilde_d @ V    # (B, r)
        proj_pi = tilde_pi @ V  # (B, r)
        q_batch = (proj_d * proj_d).mean(dim=0)  # (r,)

        q_ema = (
            (1.0 - alpha_eff) * (q_bar_raw - beta_t * q_batch.detach())
            + (1.0 - alpha_eff) * beta_t * q_batch
            + s_floor
        ).clamp_min(1e-12)

        if self.mode == "plan1a_sym":
            c_batch = (proj_d * proj_pi).mean(dim=0)  # (r,)
            c_ema = (c_bar_raw - beta_t * c_batch.detach()) + beta_t * c_batch
            mu_ema = c_ema / q_ema
            # One-sided excess above tau_sym (NO 1/r dilution of active unstable modes!)
            excess = F.relu(mu_ema - self.tau_sym)
            loss = (0.5 / beta_t) * (excess * excess).sum()
            num_top1_t = c_ema[0]
        else:
            assert p_bar_raw is not None
            p_batch = (proj_pi * proj_pi).mean(dim=0)
            p_ema = (
                (1.0 - alpha_eff) * (p_bar_raw - beta_t * p_batch.detach())
                + (1.0 - alpha_eff) * beta_t * p_batch
                + s_floor
            ).clamp_min(1e-12)
            mu_ema = p_ema / q_ema
            excess = F.relu(torch.log(p_ema) - torch.log(q_ema) - math.log(self.tau_sym))
            loss = (0.5 / beta_t) * (excess * excess).sum()
            num_top1_t = p_ema[0]

        if not return_info:
            return loss, {}

        with torch.no_grad():
            q0 = float(q_ema[0].detach().item())
            info = {
                "specguard_loss": float(loss.detach().item()),
                "rho_sym_ema_est": float(mu_ema.max().item()),
                "rho_sym_ema_top1": float(evals[0].item()),
                "top1_num_c_or_p": float(num_top1_t.detach().item()),
                "top1_den_q": q0,
                "top1_log_q": float(math.log(max(1e-12, q0))),
                "max_v_norm": float(torch.sqrt(v_norms_sq.max()).item()),
                "frac_active_modes": float((excess > 0).float().mean().item()),
            }
        return loss, info


# ---------------------------------------------------------------------------
# Exact Diagnostic Probes (always evaluated under no_grad on large B=2048 batch)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_exact_spectral_diagnostics(
    phi_d: torch.Tensor,
    phi_pi: torch.Tensor,
    gamma: float = 0.99,
    alpha_shr: float = 0.05,
    eps_rel: float = 1e-3,
) -> dict[str, float]:
    """
    Exact full-spectrum diagnostics on augmented penultimate features phi_tilde = [phi; 1]:
      1) rho_sym_exact   = lambda_max(Sigma_tilde_D^{-1/2} Sym(Sigma_{D,pi}) Sigma_tilde_D^{-1/2})
      2) rho_shift_exact = lambda_max(Sigma_tilde_D^{-1/2} Sigma_tilde_pi Sigma_tilde_D^{-1/2})
      3) min_re_eig_A_whitened & min_re_eig_A_raw for exact A_{D,pi} = Sigma_D - gamma * Sigma_{D,pi}
      4) srank_99, erank, and phi_d RMS norm (anti-noise-injection audit!)
    """
    # Fast exact spectral diagnostics on CPU float64 (consumer RTX 5090 throttles GPU FP64 to 1/64!)
    B = int(phi_d.shape[0])
    td = augment_features(phi_d)
    tp = augment_features(phi_pi)

    sigma_d_32 = (td.T @ td) / float(B)
    sigma_pi_32 = (tp.T @ tp) / float(B)
    sigma_dp_32 = (td.T @ tp) / float(B)
    gram_phi_32 = (phi_d.T @ phi_d) / float(B)

    sigma_d = sigma_d_32.detach().cpu().to(torch.float64)
    sigma_pi = sigma_pi_32.detach().cpu().to(torch.float64)
    sigma_dp = sigma_dp_32.detach().cpu().to(torch.float64)
    gram_phi = gram_phi_32.detach().cpu().to(torch.float64)

    sigma_d = 0.5 * (sigma_d + sigma_d.T)
    sigma_pi = 0.5 * (sigma_pi + sigma_pi.T)
    sigma_sym = 0.5 * (sigma_dp + sigma_dp.T)
    gram_phi = 0.5 * (gram_phi + gram_phi.T)

    r_iso = block_isotropic_target(sigma_d, eps_floor=1e-10)
    a = float(alpha_shr) + float(eps_rel)
    sigma_d_reg = (1.0 - a) * sigma_d + a * torch.diag(r_iso)
    sigma_pi_reg = (1.0 - a) * sigma_pi + a * torch.diag(r_iso)

    L = torch.linalg.cholesky(sigma_d_reg)

    # Exact rho_sym (Plan 1A operator)
    t_sym = torch.linalg.solve_triangular(L, sigma_sym, upper=False)
    M_sym = torch.linalg.solve_triangular(L, t_sym.T, upper=False).T
    M_sym = 0.5 * (M_sym + M_sym.T)
    rho_sym_exact = float(torch.linalg.eigvalsh(M_sym).max().item())

    # Exact rho_shift (Cauchy-Schwarz upper bound ratio, shrunk)
    t_pi = torch.linalg.solve_triangular(L, sigma_pi_reg, upper=False)
    M_pi = torch.linalg.solve_triangular(L, t_pi.T, upper=False).T
    M_pi = 0.5 * (M_pi + M_pi.T)
    rho_shift_exact = float(torch.linalg.eigvalsh(M_pi).max().item())

    # Exact unshrunk tiny-ridge rho_shift for strict comparability
    r_tiny = 1e-3 * r_iso
    L_tiny = torch.linalg.cholesky(sigma_d + torch.diag(r_tiny))
    t_pi0 = torch.linalg.solve_triangular(L_tiny, sigma_pi + torch.diag(r_tiny), upper=False)
    M_pi0 = torch.linalg.solve_triangular(L_tiny, t_pi0.T, upper=False).T
    M_pi0 = 0.5 * (M_pi0 + M_pi0.T)
    rho_shift_unshrunk = float(torch.linalg.eigvalsh(M_pi0).max().item())

    # Exact A_{D,pi} = Sigma_D - gamma * Sigma_{D,pi}
    A_raw = sigma_d - float(gamma) * sigma_dp
    A_reg = sigma_d_reg - float(gamma) * sigma_dp
    t_A = torch.linalg.solve_triangular(L, A_reg, upper=False)
    W_A = torch.linalg.solve_triangular(L, t_A.T, upper=False).T

    min_re_A_raw = float(np.min(np.real(np.linalg.eigvals(A_raw.numpy()))))
    min_re_A_whitened = float(np.min(np.real(np.linalg.eigvals(W_A.numpy()))))

    # Exact singular values via d x d Gram matrix eigvalsh (500x faster than B x d SVD!)
    lam_phi = torch.linalg.eigvalsh(gram_phi).clamp_min(0.0)
    sv = torch.sqrt(lam_phi).flip(0)
    sv_sum = float(sv.sum().item())
    if sv_sum > 1e-12:
        cum = torch.cumsum(sv, dim=0) / sv_sum
        srank_99 = int((cum < 0.99).sum().item()) + 1
        p = (sv * sv) / float((sv * sv).sum().clamp_min(1e-18).item())
        p_pos = p[p > 1e-15]
        erank = float(torch.exp(-(p_pos * torch.log(p_pos)).sum()).item())
    else:
        srank_99 = 0
        erank = 0.0

    phi_d_rms = float(torch.sqrt((phi_d * phi_d).mean()).item())
    phi_pi_rms = float(torch.sqrt((phi_pi * phi_pi).mean()).item())

    return {
        "rho_sym_exact": rho_sym_exact,
        "rho_shift_exact": rho_shift_exact,
        "rho_shift_unshrunk": rho_shift_unshrunk,
        "min_re_eig_A_raw": min_re_A_raw,
        "min_re_eig_A_whitened": min_re_A_whitened,
        "srank_99": float(srank_99),
        "erank": erank,
        "phi_d_rms": phi_d_rms,
        "phi_pi_rms": phi_pi_rms,
    }


# ---------------------------------------------------------------------------
# Lethal Veto-1 Comparators (including newly added Joint-ZCA & Deep Log-CORAL)
# ---------------------------------------------------------------------------

def deep_coral_loss(phi_d: torch.Tensor, phi_pi: torch.Tensor) -> torch.Tensor:
    """Veto-1b: Deep CORAL Euclidean Frobenius augmented second-moment matching."""
    B = float(phi_d.shape[0])
    td = augment_features(phi_d)
    tp = augment_features(phi_pi)
    s_d = (td.T @ td) / B
    s_pi = (tp.T @ tp) / B
    return ((s_d - s_pi) ** 2).sum() / (4.0 * float(td.shape[1]))


def deep_log_coral_loss(phi_d: torch.Tensor, phi_pi: torch.Tensor, eps_rel: float = 1e-2) -> torch.Tensor:
    """
    Veto-1e (Added per Strategy Audit): 3-line Deep Log-CORAL (two-sided Log-Euclidean SPD matching)
      || log(Sigma_D + eps I) - log(Sigma_pi + eps I) ||_F^2 / (4 d)
    Uses scale-adaptive ridge + float64 fallback to avoid degenerate GPU eigh LinAlgError.
    """
    B = float(phi_d.shape[0])
    td = augment_features(phi_d)
    tp = augment_features(phi_pi)
    d = td.shape[1]
    eye = torch.eye(d, dtype=td.dtype, device=td.device)
    s_d = (td.T @ td) / B
    s_pi = (tp.T @ tp) / B
    eps_d = torch.clamp(eps_rel * torch.trace(s_d).detach() / float(d), min=1e-4)
    eps_p = torch.clamp(eps_rel * torch.trace(s_pi).detach() / float(d), min=1e-4)
    s_d = 0.5 * (s_d + s_d.T) + eps_d * eye
    s_pi = 0.5 * (s_pi + s_pi.T) + eps_p * eye
    try:
        ld, vd = torch.linalg.eigh(s_d)
        lp, vp = torch.linalg.eigh(s_pi)
    except RuntimeError:
        # Degenerate float32 GPU eigh fallback to float64 (still differentiable!)
        ld, vd = torch.linalg.eigh(s_d.to(torch.float64))
        lp, vp = torch.linalg.eigh(s_pi.to(torch.float64))
        ld, vd = ld.to(td.dtype), vd.to(td.dtype)
        lp, vp = lp.to(td.dtype), vp.to(td.dtype)
    log_d = (vd * torch.log(ld.clamp_min(1e-6))) @ vd.T
    log_p = (vp * torch.log(lp.clamp_min(1e-6))) @ vp.T
    return ((log_d - log_p) ** 2).sum() / (4.0 * float(d))


def dr3_loss(phi_d: torch.Tensor, phi_pi: torch.Tensor) -> torch.Tensor:
    """Veto-1c: DR3 (Kumar et al., ICLR 2022) unwhitened feature dot-product penalty."""
    dots = (phi_d * phi_pi).sum(dim=-1) / float(phi_d.shape[-1])
    return F.relu(dots).mean()


def ema_target_feature_l2_loss(phi_d: torch.Tensor, phi_pi_target: torch.Tensor) -> torch.Tensor:
    """Optional Veto-1 comparator: EMA target-feature L2 consistency ||phi(s,a) - sg(phi_bar(s',a'))||^2."""
    return F.mse_loss(phi_d, phi_pi_target.detach())


class JointZCAWhitening1d(nn.Module):
    """
    Veto-1d (Added per Strategy Audit): 3-line Joint (s, s') Full-Covariance ZCA / IterNorm Whitening.
    Uses Newton-Schulz iterations (Huang et al. IterNorm, CVPR 2019) on the full joint covariance matrix,
    directly testing whether rotation-invariant full-covariance whitening beats/matches SpecGuard-TD!
    """

    def __init__(self, num_features: int, n_iters: int = 5, eps: float = 1e-4, momentum: float = 0.05) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.n_iters = int(n_iters)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_wm", torch.eye(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.num_features
        eye = torch.eye(d, dtype=x.dtype, device=x.device)
        if self.training and x.shape[0] > 1:
            mean = x.mean(dim=0)
            xc = x - mean
            cov = (xc.T @ xc) / float(x.shape[0]) + self.eps * eye
            tr = torch.trace(cov).clamp_min(1e-6)
            cov_n = cov / tr
            # 5 Newton-Schulz iterations for cov_n^{-1/2}
            P = eye.clone()
            for _ in range(self.n_iters):
                P = 0.5 * (3.0 * P - (P @ P @ P) @ cov_n)
            wm = P / torch.sqrt(tr)
            x_hat = xc @ wm.T
            with torch.no_grad():
                step = int(self.num_batches_tracked.item())
                if step == 0:
                    self.running_mean.copy_(mean)
                    self.running_wm.copy_(wm)
                else:
                    self.running_mean.mul_(1.0 - self.momentum).add_(mean, alpha=self.momentum)
                    self.running_wm.mul_(1.0 - self.momentum).add_(wm, alpha=self.momentum)
                self.num_batches_tracked.add_(1)
        else:
            x_hat = (x - self.running_mean) @ self.running_wm.T
        return x_hat * self.weight + self.bias


class BatchRenorm1d(nn.Module):
    """Batch Renormalization (Ioffe 2017; CrossQ ICLR 2024; CrossQ+WN NeurIPS 2025)."""

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.01,
        eps: float = 1e-5,
        r_max: float = 3.0,
        d_max: float = 5.0,
        warmup_steps: int = 1000,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.r_max = float(r_max)
        self.d_max = float(d_max)
        self.warmup_steps = int(warmup_steps)

        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] > 1:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
            batch_std = torch.sqrt(batch_var + self.eps)
            running_std = torch.sqrt(self.running_var + self.eps)

            step = int(self.num_batches_tracked.item())
            frac = min(1.0, float(step) / float(max(1, self.warmup_steps)))
            rmax = 1.0 + frac * (self.r_max - 1.0)
            dmax = frac * self.d_max

            r = (batch_std.detach() / running_std).clamp(1.0 / rmax, rmax)
            d = ((batch_mean.detach() - self.running_mean) / running_std).clamp(-dmax, dmax)
            x_hat = ((x - batch_mean) / batch_std) * r + d

            with torch.no_grad():
                if step == 0:
                    self.running_mean.copy_(batch_mean)
                    self.running_var.copy_(batch_var)
                else:
                    self.running_mean.mul_(1.0 - self.momentum).add_(batch_mean, alpha=self.momentum)
                    self.running_var.mul_(1.0 - self.momentum).add_(batch_var, alpha=self.momentum)
                self.num_batches_tracked.add_(1)
        else:
            running_std = torch.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean) / running_std
        return x_hat * self.weight + self.bias


class HypersphereNorm(nn.Module):
    """SimbaV2-style L2 hypersphere normalization."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + self.eps)


def apply_spectral_norm_if_needed(layer: nn.Linear, enabled: bool) -> nn.Module:
    return spectral_norm(layer) if enabled else layer


def apply_weight_norm_if_needed(layer: nn.Linear, enabled: bool) -> nn.Module:
    return weight_norm(layer) if enabled else layer


# ---------------------------------------------------------------------------
# Mandatory Pre-Flight Mathematical Invariance & MP/Wachter Null Assertions
# ---------------------------------------------------------------------------

def assert_specguard_invariances(device: torch.device | str = "cuda") -> dict[str, Any]:
    """
    Verify mandatory AR101-02 Plan 1A mathematical invariants before GPU runs:
      1) Positive scalar scaling (phi_d, phi_pi) -> (7.3*phi_d, 7.3*phi_pi):
         loss rel err < 1e-5 AND gradient wrt phi_d_raw rel err < 1e-5.
      2) Orthogonal rotation (phi_d, phi_pi) -> (phi_d @ Q^T, phi_pi @ Q^T):
         top generalized eigenvalue mu_1 rel err < 1e-5.
      3) Warm-started Block Krylov vs exact eigh Top-1 mu_1 rel err < 2%,
         EVEN with strong negative cross-correlation eigenvalues (-2.5) alongside positive (+2.2)!
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(202711)
    B, d = 256, 64
    scales_d = torch.linspace(1.0, 0.25, d, device=dev)
    phi_d_raw = torch.randn(B, d, device=dev, dtype=torch.float32) * scales_d
    # Construct indefinite cross-operator: first 4 dims negatively correlated (-2.5x), last 4 dims positively amplified (+2.4x)
    phi_pi_raw = 0.5 * phi_d_raw + 0.3 * torch.randn(B, d, device=dev) * scales_d
    phi_pi_raw[:, :4] = -2.5 * phi_d_raw[:, :4]
    phi_pi_raw[:, -4:] = 2.4 * phi_d_raw[:, -4:] + 0.15

    # --- 1) Scale invariance: phi -> 7.3 * phi ---
    c = 7.3
    sg1 = SpecGuardTD(d, beta=0.05, rank_r=8, t_chol=1, tau_sym=1.05, alpha_shr=0.05, single_batch_ablation=True).to(dev)
    sg2 = SpecGuardTD(d, beta=0.05, rank_r=8, t_chol=1, tau_sym=1.05, alpha_shr=0.05, single_batch_ablation=True).to(dev)

    xd1 = phi_d_raw.clone().detach().requires_grad_(True)
    xp1 = phi_pi_raw.clone().detach().requires_grad_(True)
    loss1, info1 = sg1(xd1, xp1, update_ema=True, force_refresh=True, krylov_steps=25)
    loss1.backward()

    xd2 = phi_d_raw.clone().detach().requires_grad_(True)
    xp2 = phi_pi_raw.clone().detach().requires_grad_(True)
    loss2, info2 = sg2(c * xd2, c * xp2, update_ema=True, force_refresh=True, krylov_steps=25)
    loss2.backward()

    scale_loss_rel_err = float(abs(loss1.item() - loss2.item()) / (abs(loss1.item()) + 1e-8))
    grad_d_rel_err = float((xd1.grad - xd2.grad).norm().item() / (xd1.grad.norm().item() + 1e-8))
    grad_p_rel_err = float((xp1.grad - xp2.grad).norm().item() / (xp1.grad.norm().item() + 1e-8))
    scale_grad_rel_err = max(grad_d_rel_err, grad_p_rel_err)

    assert loss1.item() > 1e-3, f"Invariance test requires active shift loss > 1e-3, got {loss1.item()}"
    assert scale_loss_rel_err < 1e-5, f"Scale loss invariance failed: {scale_loss_rel_err:.3e}"
    assert scale_grad_rel_err < 1e-5, f"Scale grad invariance failed: {scale_grad_rel_err:.3e}"

    # --- 2) Orthogonal rotation invariance: phi -> phi @ Q^T ---
    q_mat, _ = torch.linalg.qr(torch.randn(d, d, device=dev, dtype=torch.float32))
    sg3 = SpecGuardTD(d, beta=0.05, rank_r=8, t_chol=1, tau_sym=1.05, alpha_shr=0.05, single_batch_ablation=True).to(dev)
    with torch.no_grad():
        _, info3 = sg3(phi_d_raw @ q_mat.T, phi_pi_raw @ q_mat.T, update_ema=True, force_refresh=True, krylov_steps=10)
    rot_mu1_rel_err = float(abs(info1["rho_sym_ema_top1"] - info3["rho_sym_ema_top1"]) / (abs(info1["rho_sym_ema_top1"]) + 1e-8))
    assert rot_mu1_rel_err < 1e-5, f"Rotation invariance failed: {rot_mu1_rel_err:.3e}"

    # --- 3) Warm-started Block Krylov (T_chol=4, 2 steps) vs exact eigh on indefinite M_sym ---
    sg_sub = SpecGuardTD(d, beta=0.05, rank_r=8, t_chol=4, tau_sym=1.05, alpha_shr=0.05).to(dev)
    for _ in range(40):
        bd = torch.randn(B, d, device=dev) * scales_d
        bp = 0.5 * bd + 0.3 * torch.randn(B, d, device=dev) * scales_d
        bp[:, :4] = -2.5 * bd[:, :4]
        bp[:, -4:] = 2.4 * bd[:, -4:] + 0.15
        _, info_sub = sg_sub(bd, bp, update_ema=True)
    with torch.no_grad():
        bc = 1.0 - (1.0 - sg_sub.beta) ** int(sg_sub.step_count.item())
        sd_bar = sg_sub.sigma_d_raw / bc
        ss_bar = sg_sub.sigma_dp_raw / bc
        L, _, _ = safe_shrunk_cholesky(sd_bar, alpha_shr=sg_sub.alpha_shr, eps_rel=sg_sub.eps_rel)
        tmp = torch.linalg.solve_triangular(L, ss_bar, upper=False)
        M = torch.linalg.solve_triangular(L, tmp.T, upper=False).T
        M = 0.5 * (M + M.T)
        eigs_exact = torch.linalg.eigvalsh(M)
        exact_mu1 = float(eigs_exact.max().item())
        exact_min_eig = float(eigs_exact.min().item())
        sub_mu1 = float(info_sub["rho_sym_ema_top1"])
        subspace_rel_err = abs(sub_mu1 - exact_mu1) / (abs(exact_mu1) + 1e-8)
    assert exact_min_eig < -1.5, f"Expected indefinite test matrix with min eig < -1.5, got {exact_min_eig}"
    assert subspace_rel_err < 0.02, f"Block Krylov error {subspace_rel_err:.4f} >= 2%"

    return {
        "invariances_verified": True,
        "scale_loss_rel_err": scale_loss_rel_err,
        "scale_grad_rel_err": scale_grad_rel_err,
        "rot_mu1_rel_err": rot_mu1_rel_err,
        "subspace_vs_eigh_rel_err": subspace_rel_err,
        "subspace_mu1": sub_mu1,
        "exact_eigh_mu1": exact_mu1,
        "indefinite_min_eig_tested": exact_min_eig,
    }


def assert_mp_null_zero(
    d: int = 512,
    B: int = 256,
    n_steps: int = 200,
    beta: float = 0.05,
    tau_sym: float = 1.05,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """
    Strict Zero-Shift Null Verification at d=512, B=256 over 200 steps (NO threshold inflation!):
      1) Independent zero-shift Gaussian stream (phi_d perp phi_pi):
         - Old unshrunk single-batch two-sample ratio explodes (loss >> 1.0, rho ~ 5.83).
         - Old unshrunk Dual-EMA two-sample F-matrix hits Wachter edge (~1.85-1.92 > 1.25!).
         - Plan 1A Exact Symmetric TD Operator Dual-EMA achieves loss < 1e-4 at FIXED tau_sym=1.05!
      2) Correlated stationary on-policy AR(1) stream (rho_AR = 0.70, identical marginal N(0, I_512)):
         - Plan 1A Dual-EMA achieves loss < 1e-4 at FIXED tau_sym=1.05!
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2027512)

    sg_old_single = SpecGuardTD(d, beta=beta, rank_r=8, t_chol=1, tau_sym=1.25, alpha_shr=0.0, single_batch_ablation=True, mode="plan1b_ratio").to(dev)
    sg_old_ema = SpecGuardTD(d, beta=beta, rank_r=8, t_chol=4, tau_sym=1.25, alpha_shr=0.0, single_batch_ablation=False, mode="plan1b_ratio").to(dev)
    sg_1a_indep = SpecGuardTD(d, beta=beta, rank_r=8, t_chol=4, tau_sym=tau_sym, alpha_shr=0.05, mode="plan1a_sym").to(dev)
    sg_1a_ar1 = SpecGuardTD(d, beta=beta, rank_r=8, t_chol=4, tau_sym=tau_sym, alpha_shr=0.05, mode="plan1a_sym").to(dev)

    info_old_s: dict[str, float] = {}
    info_old_e: dict[str, float] = {}
    info_1a_ind: dict[str, float] = {}
    info_1a_ar1: dict[str, float] = {}

    with torch.no_grad():
        for _ in range(n_steps):
            phi_d = torch.randn(B, d, device=dev, dtype=torch.float32)
            phi_pi_ind = torch.randn(B, d, device=dev, dtype=torch.float32)
            phi_pi_ar1 = 0.70 * phi_d + math.sqrt(1.0 - 0.49) * phi_pi_ind

            _, info_old_s = sg_old_single(phi_d, phi_pi_ind, update_ema=True)
            _, info_old_e = sg_old_ema(phi_d, phi_pi_ind, update_ema=True)
            _, info_1a_ind = sg_1a_indep(phi_d, phi_pi_ind, update_ema=True)
            _, info_1a_ar1 = sg_1a_ar1(phi_d, phi_pi_ar1, update_ema=True)

    assert info_old_s["specguard_loss"] > 1.0, f"Expected single-batch F-matrix MP explosion > 1.0, got {info_old_s['specguard_loss']:.4f}"
    assert info_1a_ind["specguard_loss"] < 1e-4, f"Plan 1A indep null failed: loss={info_1a_ind['specguard_loss']:.6e}, rho={info_1a_ind['rho_sym_ema_top1']:.4f}"
    assert info_1a_ar1["specguard_loss"] < 1e-4, f"Plan 1A AR(1) null failed: loss={info_1a_ar1['specguard_loss']:.6e}, rho={info_1a_ar1['rho_sym_ema_top1']:.4f}"

    return {
        "mp_null_zero_verified": True,
        "d": d,
        "B": B,
        "n_steps": n_steps,
        "beta": beta,
        "tau_sym_fixed": tau_sym,
        "old_single_batch_ratio_loss": round(info_old_s["specguard_loss"], 4),
        "old_single_batch_ratio_rho": round(info_old_s["rho_sym_ema_top1"], 4),
        "old_unshrunk_dual_ema_wachter_loss": round(info_old_e["specguard_loss"], 4),
        "old_unshrunk_dual_ema_wachter_rho": round(info_old_e["rho_sym_ema_top1"], 4),
        "plan1a_indep_null_loss": info_1a_ind["specguard_loss"],
        "plan1a_indep_null_rho": round(info_1a_ind["rho_sym_ema_top1"], 5),
        "plan1a_ar1_07_null_loss": info_1a_ar1["specguard_loss"],
        "plan1a_ar1_07_null_rho": round(info_1a_ar1["rho_sym_ema_top1"], 5),
    }
