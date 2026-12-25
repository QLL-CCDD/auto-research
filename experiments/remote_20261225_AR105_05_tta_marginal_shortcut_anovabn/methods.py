"""Euclid-ANOVA-BN and All Stage-0a TTA Baselines & Steelmen for AR105-05.

Implements all P0 surgical patches from independent strategy review:
  1. Source-centered standardization z_tilde = (z - mu_s) / sigma_s - bar_z_s (exact zero source mean,
     eliminating legacy s_perp * y_s translation bias; legacy formula retained only as ablation).
  2. Exact Three-Way Law of Total Covariance for Conv2d (B, C, H, W):
       Sigma_pixel = Sigma_spatial + Sigma_within_img + Sigma_between
     with image-level GAP eta_j = lam_b_j / (q_j^T Sigma_img q_j) (zero spatial dilution) and
     strictly matched pixel-level unbiased (ddof=1) test variance vs source pixel denominator
     tau_ref = tau_spatial + tau_within + 0.5 * tau_between, plus fixed prior shrinkage B0=4.
  3. Per-mode anisotropic variance ablation (`euclid_anova_aniso`) alongside locked isotropic
     `euclid_anova_bn` (fixed-exponent, gradient-free, memory-free; G30 compliant).
  4. Mandatory P0 steelmen: standalone memory-free IABN (`iabn_standalone`), 3-line
     `source_mean_batch_var`, `spatial_in_source_bn`, `medbn`, `unmix_tns`, `t3a`,
     `csn`, `tema`, `rotta`, `note`, `roid`, `roid_frozen_bn`, `tent`, `tent_frozen_bn`,
     `sar`, `sar_frozen_bn`, `logit_center`, `sinkhorn`, `neo`, `bn_adapt`, `ema_bn`,
     plus `hard_orthobn`, `whitened_anova_bn`, `euclid_anova_legacy_uncentered`,
     and compositions `euclid_anova_sar`, `euclid_anova_tent`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LayerAnovaStats:
    name: str
    dim: int
    mean_z_tilde: torch.Tensor       # (d,) empirical source mean of (z - mu_s)/sigma_s
    q_mat: torch.Tensor              # (d, d) strictly orthonormal eigenvectors of S_bet
    lam_b: torch.Tensor              # (d,) eigenvalues of S_bet >= 0
    eta_img: torch.Tensor            # (d,) GAP-level ANOVA R^2 in [0, 1]
    tau_spatial: torch.Tensor        # (d,) spatial variance along q_j
    tau_within: torch.Tensor         # (d,) within-class image GAP variance along q_j
    tau_pixel: torch.Tensor          # (d,) total pixel variance along q_j
    tau_ref: torch.Tensor            # (d,) matched denominator tau_spatial + tau_within + 0.5*lam_b
    w_m: torch.Tensor                # (d,) (1 - eta_img)^2
    w_s: torch.Tensor                # (d,) (1 - eta_img)^4
    axis_eta_img: torch.Tensor       # (d,) canonical axis-aligned GAP ANOVA R^2 (for CSN)
    iabn_s_mu: torch.Tensor          # (d,) std of per-image spatial mean (for NOTE/IABN)
    iabn_s_var: torch.Tensor         # (d,) std of per-image spatial var (for NOTE/IABN)
    legacy_y_s: torch.Tensor         # (d,) uncentered source mean in Q basis (for legacy ablation)
    legacy_tau_tot: torch.Tensor     # (d,) total pixel var (for legacy ablation)
    q_whitened: torch.Tensor         # (d, d) whitened transform (for negative ablation)
    eta_whitened: torch.Tensor       # (d,) whitened eigenvalues
    orthonorm_err: float
    decomp_err: float
    homoscedasticity_cv: float
    n_zero_eta: int
    bottleneck_layer: bool


def iter_bn2d(model: nn.Module) -> list[tuple[str, nn.BatchNorm2d]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]


def set_module_by_name(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


@torch.no_grad()
def compute_source_anova_stats(
    model: nn.Module,
    source_images: torch.Tensor,
    source_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[dict[str, LayerAnovaStats], dict[str, Any]]:
    """Offline one-time computation strictly on source training split (G29 zero target leakage)."""
    model.eval()
    bn_list = iter_bn2d(model)
    acc: dict[str, dict[str, Any]] = {}
    for name, m in bn_list:
        d = m.num_features
        acc[name] = {
            "d": d,
            "n": 0,
            "sum_g": torch.zeros(d, dtype=torch.float64, device=device),
            "sum_ggT": torch.zeros(d, d, dtype=torch.float64, device=device),
            "sum_spatial_RRt": torch.zeros(d, d, dtype=torch.float64, device=device),
            "sum_pixel_ZZt": torch.zeros(d, d, dtype=torch.float64, device=device),
            "n_c": torch.zeros(num_classes, dtype=torch.float64, device=device),
            "sum_gc": torch.zeros(num_classes, d, dtype=torch.float64, device=device),
            # Raw (non-standardized) per-image spatial stats for faithful IABN
            "sum_inst_mu": torch.zeros(d, dtype=torch.float64, device=device),
            "sum_inst_mu2": torch.zeros(d, dtype=torch.float64, device=device),
            "sum_inst_var": torch.zeros(d, dtype=torch.float64, device=device),
            "sum_inst_var2": torch.zeros(d, dtype=torch.float64, device=device),
            # Uncentered z / sigma_s for legacy ablation
            "sum_raw_g": torch.zeros(d, dtype=torch.float64, device=device),
        }

    current_y: list[torch.Tensor] = [torch.empty(0)]

    def make_hook(layer_name: str, bn: nn.BatchNorm2d):
        mu_s = bn.running_mean.detach().to(device=device, dtype=torch.float32)
        sig_s = torch.sqrt(bn.running_var.detach().to(device=device, dtype=torch.float32) + bn.eps)

        def pre_hook(_mod, inputs):
            x = inputs[0]  # (B, d, H, W)
            B, d, H, W = x.shape
            y = current_y[0]
            st = acc[layer_name]
            # Exact standardized centered feature z_tilde = (x - mu_s) / sig_s
            zt = (x - mu_s.view(1, d, 1, 1)) / sig_s.view(1, d, 1, 1)
            g = zt.mean(dim=(2, 3)).to(torch.float64)  # (B, d)
            st["n"] += B
            st["sum_g"] += g.sum(dim=0)
            st["sum_ggT"] += g.T @ g
            # Spatial residual R = zt - g (strict FP32 GEMM accumulated into FP64 for 30x speedup on 4090D)
            r = (zt - g.to(torch.float32).view(B, d, 1, 1)).permute(0, 2, 3, 1).reshape(-1, d)
            st["sum_spatial_RRt"] += (r.T @ r).to(torch.float64) / float(H * W)
            zf = zt.permute(0, 2, 3, 1).reshape(-1, d)
            st["sum_pixel_ZZt"] += (zf.T @ zf).to(torch.float64) / float(H * W)
            # Class means of image-level GAP
            st["sum_gc"].index_add_(0, y, g)
            ones = torch.ones(B, dtype=torch.float64, device=device)
            st["n_c"].index_add_(0, y, ones)
            # Raw instance spatial stats for faithful NOTE/IABN
            im = x.mean(dim=(2, 3)).to(torch.float64)
            iv = x.var(dim=(2, 3), unbiased=False).to(torch.float64)
            st["sum_inst_mu"] += im.sum(dim=0)
            st["sum_inst_mu2"] += (im * im).sum(dim=0)
            st["sum_inst_var"] += iv.sum(dim=0)
            st["sum_inst_var2"] += (iv * iv).sum(dim=0)
            # Uncentered x / sig_s mean for legacy ablation
            z_raw_g = (x / sig_s.view(1, d, 1, 1)).mean(dim=(2, 3)).to(torch.float64)
            st["sum_raw_g"] += z_raw_g.sum(dim=0)

        return pre_hook

    hooks = [m.register_forward_pre_hook(make_hook(n, m)) for n, m in bn_list]
    n_src = len(source_images)
    for start in range(0, n_src, batch_size):
        xb = source_images[start : start + batch_size].to(device, non_blocking=True)
        yb = source_labels[start : start + batch_size].to(device, non_blocking=True)
        current_y[0] = yb
        _ = model(xb)
    for h in hooks:
        h.remove()

    # Build LayerAnovaStats per layer
    stats: dict[str, LayerAnovaStats] = {}
    for name, _m in bn_list:
        st = acc[name]
        d = st["d"]
        N = float(st["n"])
        bar_g = st["sum_g"] / N
        S_img = st["sum_ggT"] / N - torch.outer(bar_g, bar_g)
        S_img = 0.5 * (S_img + S_img.T)
        S_spatial = st["sum_spatial_RRt"] / N
        S_spatial = 0.5 * (S_spatial + S_spatial.T)
        S_pixel_direct = st["sum_pixel_ZZt"] / N - torch.outer(bar_g, bar_g)
        S_pixel_direct = 0.5 * (S_pixel_direct + S_pixel_direct.T)

        # Exact between-class covariance on image-level GAP vectors
        pi_c = st["n_c"] / N
        valid_c = st["n_c"] > 0
        mu_c = torch.zeros_like(st["sum_gc"])
        mu_c[valid_c] = st["sum_gc"][valid_c] / st["n_c"][valid_c].unsqueeze(1)
        diff_c = mu_c - bar_g.unsqueeze(0)
        S_bet = (diff_c * pi_c.unsqueeze(1)).T @ diff_c
        S_bet = 0.5 * (S_bet + S_bet.T)
        S_within = S_img - S_bet
        S_within = 0.5 * (S_within + S_within.T)
        S_pixel = S_spatial + S_img

        decomp_err = float(torch.linalg.norm(S_pixel_direct - (S_spatial + S_within + S_bet)).item() / max(1.0, float(torch.linalg.norm(S_pixel_direct).item())))

        # Strictly orthonormal Euclidean eigendecomposition (NO S_tot^{-1/2} inversion!)
        eigvals, Q = torch.linalg.eigh(S_bet)
        eigvals = eigvals.clamp(min=0.0)
        orthonorm_err = float(torch.linalg.norm(Q.T @ Q - torch.eye(d, dtype=torch.float64, device=device)).item())

        tau_img = torch.einsum("ij,jk,ik->i", Q.T, S_img, Q.T).clamp(min=1e-8)
        tau_spatial = torch.einsum("ij,jk,ik->i", Q.T, S_spatial, Q.T).clamp(min=0.0)
        tau_within = (tau_img - eigvals).clamp(min=0.0)
        tau_pixel = (tau_spatial + tau_img).clamp(min=1e-8)
        eta_img = (eigvals / (tau_img + 1e-8)).clamp(0.0, 1.0)
        tau_ref = (tau_spatial + tau_within + 0.5 * eigvals).clamp(min=1e-6)
        w_m = (1.0 - eta_img) ** 2
        w_s = (1.0 - eta_img) ** 4

        # Canonical axis-aligned ANOVA R^2 for CSN
        axis_eta = (torch.diag(S_bet).clamp(min=0.0) / (torch.diag(S_img).clamp(min=1e-8) + 1e-8)).clamp(0.0, 1.0)

        # IABN source variance of instance mean & instance var
        em = st["sum_inst_mu"] / N
        s_mu = torch.sqrt((st["sum_inst_mu2"] / N - em * em).clamp(min=1e-8))
        ev = st["sum_inst_var"] / N
        s_var = torch.sqrt((st["sum_inst_var2"] / N - ev * ev).clamp(min=1e-8))

        # Legacy uncentered y_s = Q^T (bar_raw_g)
        bar_raw_g = st["sum_raw_g"] / N
        legacy_y_s = Q.T @ bar_raw_g

        # Whitened generalized eigen negative ablation (demonstrates tiny-eig noise amplification)
        ev_tot, U_tot = torch.linalg.eigh(S_pixel + 1e-5 * torch.eye(d, dtype=torch.float64, device=device))
        inv_sqrt = U_tot @ torch.diag(ev_tot.clamp(min=1e-5).rsqrt()) @ U_tot.T
        M_w = inv_sqrt @ S_bet @ inv_sqrt
        M_w = 0.5 * (M_w + M_w.T)
        ew_val, W_eig = torch.linalg.eigh(M_w)
        q_wh = inv_sqrt @ W_eig  # columns are whitened directions
        eta_wh = ew_val.clamp(0.0, 1.0)

        n_zero = int((eta_img < 1e-4).sum().item())
        stats[name] = LayerAnovaStats(
            name=name,
            dim=d,
            mean_z_tilde=bar_g.to(torch.float32).cpu(),
            q_mat=Q.to(torch.float32).cpu(),
            lam_b=eigvals.to(torch.float32).cpu(),
            eta_img=eta_img.to(torch.float32).cpu(),
            tau_spatial=tau_spatial.to(torch.float32).cpu(),
            tau_within=tau_within.to(torch.float32).cpu(),
            tau_pixel=tau_pixel.to(torch.float32).cpu(),
            tau_ref=tau_ref.to(torch.float32).cpu(),
            w_m=w_m.to(torch.float32).cpu(),
            w_s=w_s.to(torch.float32).cpu(),
            axis_eta_img=axis_eta.to(torch.float32).cpu(),
            iabn_s_mu=s_mu.to(torch.float32).cpu(),
            iabn_s_var=s_var.to(torch.float32).cpu(),
            legacy_y_s=legacy_y_s.to(torch.float32).cpu(),
            legacy_tau_tot=tau_pixel.to(torch.float32).cpu(),
            q_whitened=q_wh.to(torch.float32).cpu(),
            eta_whitened=eta_wh.to(torch.float32).cpu(),
            orthonorm_err=orthonorm_err,
            decomp_err=decomp_err,
            homoscedasticity_cv=0.0,
            n_zero_eta=n_zero,
            bottleneck_layer=(d <= num_classes - 1),
        )

    # Pass 2 (fast): compute per-class orthogonal pixel variance homoscedasticity CV diagnostic
    cv_acc: dict[str, dict[str, torch.Tensor]] = {}
    for name, m in bn_list:
        cv_acc[name] = {
            "n_c": torch.zeros(num_classes, dtype=torch.float64, device=device),
            "sum_var_c": torch.zeros(num_classes, dtype=torch.float64, device=device),
        }

    def make_cv_hook(layer_name: str, bn: nn.BatchNorm2d):
        ls = stats[layer_name]
        mu_s = bn.running_mean.detach().to(device=device, dtype=torch.float32)
        sig_s = torch.sqrt(bn.running_var.detach().to(device=device, dtype=torch.float32) + bn.eps)
        mz = ls.mean_z_tilde.to(device)
        q_in_w = ls.q_mat.T.contiguous().view(ls.dim, ls.dim, 1, 1).to(device)
        ws = ls.w_s.to(device)
        ws_sum = ws.sum().clamp(min=1e-8)

        def pre_hook(_mod, inputs):
            x = inputs[0]
            B, d, H, W = x.shape
            y = current_y[0]
            zt = (x - mu_s.view(1, d, 1, 1)) / sig_s.view(1, d, 1, 1) - mz.view(1, d, 1, 1)
            yr = F.conv2d(zt, q_in_w)
            # Per-image weighted pixel second moment (centered around class/zero)
            per_img_e = (yr.pow(2).mean(dim=(2, 3)) * ws.view(1, d)).sum(dim=1) / ws_sum
            cv_acc[layer_name]["sum_var_c"].index_add_(0, y, per_img_e.to(torch.float64))
            cv_acc[layer_name]["n_c"].index_add_(0, y, torch.ones(B, dtype=torch.float64, device=device))

        return pre_hook

    # Subsample up to 10,000 source training images (seeded) for CV diagnostic speed
    n_cv = min(10_000, n_src)
    hooks2 = [m.register_forward_pre_hook(make_cv_hook(n, m)) for n, m in bn_list]
    for start in range(0, n_cv, batch_size):
        xb = source_images[start : start + batch_size].to(device, non_blocking=True)
        yb = source_labels[start : start + batch_size].to(device, non_blocking=True)
        current_y[0] = yb
        _ = model(xb)
    for h in hooks2:
        h.remove()

    summary_layers: list[dict[str, Any]] = []
    for name, _m in bn_list:
        ls = stats[name]
        nc = cv_acc[name]["n_c"]
        vc = cv_acc[name]["sum_var_c"] / nc.clamp(min=1.0)
        vc_valid = vc[nc > 0]
        cv_val = float((vc_valid.std(unbiased=False) / vc_valid.mean().clamp(min=1e-8)).item())
        ls.homoscedasticity_cv = cv_val
        summary_layers.append(
            {
                "name": name,
                "dim": ls.dim,
                "bottleneck_d_le_C_minus_1": ls.bottleneck_layer,
                "n_zero_eta": ls.n_zero_eta,
                "eta_img_mean": round(float(ls.eta_img.mean().item()), 4),
                "eta_img_max": round(float(ls.eta_img.max().item()), 4),
                "w_m_mean": round(float(ls.w_m.mean().item()), 4),
                "w_s_mean": round(float(ls.w_s.mean().item()), 4),
                "spatial_var_frac": round(float((ls.tau_spatial.sum() / ls.tau_pixel.sum().clamp(min=1e-8)).item()), 4),
                "orthonorm_err": ls.orthonorm_err,
                "decomp_err": ls.decomp_err,
                "homoscedasticity_cv": round(cv_val, 4),
            }
        )

    diagnostics = {
        "num_bn_layers": len(bn_list),
        "num_bottleneck_layers": sum(1 for x in summary_layers if x["bottleneck_d_le_C_minus_1"]),
        "max_orthonorm_err": max(x["orthonorm_err"] for x in summary_layers),
        "max_decomp_err": max(x["decomp_err"] for x in summary_layers),
        "mean_homoscedasticity_cv": round(float(np.mean([x["homoscedasticity_cv"] for x in summary_layers])), 4),
        "mean_spatial_var_frac": round(float(np.mean([x["spatial_var_frac"] for x in summary_layers])), 4),
        "layers": summary_layers,
    }
    return stats, diagnostics


# ---------------------------------------------------------------------------
# Custom BN Replacement Modules
# ---------------------------------------------------------------------------

class EuclidAnovaBN2d(nn.Module):
    """Fixed-exponent, gradient-free, memory-free Euclid-ANOVA-BN (and ablations)."""

    def __init__(
        self,
        bn: nn.BatchNorm2d,
        ls: LayerAnovaStats,
        mode: str = "iso",
        p_m: float = 2.0,
        p_s: float = 4.0,
        prior_b0: float = 4.0,
    ):
        super().__init__()
        self.mode = mode  # 'iso', 'aniso', 'hard_ortho', 'legacy_uncentered', 'whitened'
        self.eps = bn.eps
        self.prior_b0 = float(prior_b0)
        self.register_buffer("mu_s", bn.running_mean.detach().clone().to(torch.float32))
        self.register_buffer("sig_s", torch.sqrt(bn.running_var.detach().clone().to(torch.float32) + bn.eps))
        if bn.affine:
            self.weight = nn.Parameter(bn.weight.detach().clone().to(torch.float32))
            self.bias = nn.Parameter(bn.bias.detach().clone().to(torch.float32))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.register_buffer("mean_z_tilde", ls.mean_z_tilde.clone())
        self.register_buffer("q_mat", ls.q_mat.clone())
        # Pre-packed 1x1 conv kernels for fast fused FP32 channel rotation (identical to einsum)
        self.register_buffer("q_in_w", ls.q_mat.T.contiguous().view(ls.dim, ls.dim, 1, 1))
        self.register_buffer("q_out_w", ls.q_mat.contiguous().view(ls.dim, ls.dim, 1, 1))
        self.register_buffer("eta_img", ls.eta_img.clone())
        self.register_buffer("tau_ref", ls.tau_ref.clone())
        self.register_buffer("legacy_y_s", ls.legacy_y_s.clone())
        self.register_buffer("legacy_tau_tot", ls.legacy_tau_tot.clone())

        if mode == "hard_ortho":
            mask = (ls.eta_img < 1e-4).to(torch.float32)
            self.register_buffer("w_m", mask)
            self.register_buffer("w_s", mask)
        elif mode == "whitened":
            q_wh_inv = torch.linalg.pinv(ls.q_whitened.clone())
            self.register_buffer("q_wh_in_w", ls.q_whitened.T.contiguous().view(ls.dim, ls.dim, 1, 1))
            self.register_buffer("q_wh_out_w", q_wh_inv.T.contiguous().view(ls.dim, ls.dim, 1, 1))
            self.register_buffer("w_m", (1.0 - ls.eta_whitened).clamp(0.0, 1.0) ** p_m)
            self.register_buffer("w_s", (1.0 - ls.eta_whitened).clamp(0.0, 1.0) ** p_s)
        else:
            self.register_buffer("w_m", (1.0 - ls.eta_img).clamp(0.0, 1.0) ** p_m)
            self.register_buffer("w_s", (1.0 - ls.eta_img).clamp(0.0, 1.0) ** p_s)

        self.last_s_perp: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, d, H, W = x.shape
        alpha_b = float(B) / (float(B) + self.prior_b0) if self.prior_b0 > 0 else 1.0

        if self.mode == "legacy_uncentered":
            # Ablation: legacy uncentered formula with s_perp * y_s term (proves review bug #1)
            zt = x / self.sig_s.view(1, d, 1, 1)
            y = F.conv2d(zt, self.q_in_w)
            with torch.no_grad():
                var_b = y.var(dim=(0, 2, 3), unbiased=True)
                mean_b = y.mean(dim=(0, 2, 3))
                denom = (self.w_s * (1.0 - 0.5 * self.eta_img) * self.legacy_tau_tot).sum()
                if denom > 1e-8:
                    s2 = ((self.w_s * var_b).sum() / denom).clamp(min=0.05, max=25.0)
                else:
                    s2 = torch.tensor(1.0, device=x.device, dtype=x.dtype)
                s_perp = torch.sqrt(s2)
                self.last_s_perp = float(s_perp.item())
                mu_hat = self.w_m * mean_b + (1.0 - self.w_m) * (s_perp * self.legacy_y_s)
            y_norm = (y - mu_hat.view(1, d, 1, 1)) / s_perp
            z_hat = F.conv2d(y_norm, self.q_out_w)
        elif self.mode == "whitened":
            zt = (x - self.mu_s.view(1, d, 1, 1)) / self.sig_s.view(1, d, 1, 1) - self.mean_z_tilde.view(1, d, 1, 1)
            y = F.conv2d(zt, self.q_wh_in_w)
            with torch.no_grad():
                var_b = y.var(dim=(0, 2, 3), unbiased=True)
                mean_b = y.mean(dim=(0, 2, 3))
                denom = self.w_s.sum()
                if denom > 1e-6:
                    s2 = alpha_b * ((self.w_s * var_b).sum() / denom).clamp(min=0.05, max=25.0) + (1.0 - alpha_b)
                else:
                    s2 = torch.tensor(1.0, device=x.device, dtype=x.dtype)
                s_perp = torch.sqrt(s2)
                self.last_s_perp = float(s_perp.item())
                mu_hat = alpha_b * self.w_m * mean_b
            y_norm = (y - mu_hat.view(1, d, 1, 1)) / s_perp
            z_hat = F.conv2d(y_norm, self.q_wh_out_w) + self.mean_z_tilde.view(1, d, 1, 1)
        else:
            # Source-centered exact standardization (zero source mean!)
            zt = (x - self.mu_s.view(1, d, 1, 1)) / self.sig_s.view(1, d, 1, 1) - self.mean_z_tilde.view(1, d, 1, 1)
            y = F.conv2d(zt, self.q_in_w)
            with torch.no_grad():
                var_b = y.var(dim=(0, 2, 3), unbiased=True)
                mean_b = y.mean(dim=(0, 2, 3))

                ws_tau = self.w_s * self.tau_ref
                denom = ws_tau.sum()
                if denom > 1e-6:
                    raw_s2 = ((self.w_s * var_b).sum() / denom).clamp(min=0.05, max=25.0)
                    s2_iso = alpha_b * raw_s2 + (1.0 - alpha_b) * 1.0
                else:
                    # Hard OrthoBN degeneracy when d <= C - 1 (all w_s == 0 -> exact fallback to Source)
                    s2_iso = torch.tensor(1.0, device=x.device, dtype=x.dtype)

                self.last_s_perp = float(torch.sqrt(s2_iso).item())
                mu_hat = alpha_b * self.w_m * mean_b
                if self.mode == "aniso" and denom > 1e-6:
                    r2_j = alpha_b * (var_b / self.tau_ref).clamp(min=0.05, max=25.0) + (1.0 - alpha_b)
                    inv_s = torch.rsqrt((self.w_s * r2_j + (1.0 - self.w_s) * s2_iso).view(1, d, 1, 1) + 1e-8)
                else:
                    inv_s = torch.rsqrt(s2_iso + 1e-8)

            y_norm = (y - mu_hat.view(1, d, 1, 1)) * inv_s
            z_hat = F.conv2d(y_norm, self.q_out_w) + self.mean_z_tilde.view(1, d, 1, 1)

        if self.weight is not None and self.bias is not None:
            return z_hat * self.weight.view(1, d, 1, 1) + self.bias.view(1, d, 1, 1)
        return z_hat


class FlexibleBN2d(nn.Module):
    """Unified stateless/stateful BN steelman baselines (EMA, SourceMean+BatchVar, Spatial-IN, IABN, MedBN, CSN, TEMA, UnMix-TNS)."""

    def __init__(
        self,
        bn: nn.BatchNorm2d,
        kind: str,
        ls: LayerAnovaStats | None = None,
        alpha: float = 0.2,
        csn_keep_frac: float = 0.5,
        iabn_alpha: float = 4.0,
        unmix_k: int = 16,
    ):
        super().__init__()
        self.kind = kind
        self.eps = bn.eps
        self.alpha = float(alpha)
        self.iabn_alpha = float(iabn_alpha)
        d = bn.num_features
        self.register_buffer("mu_s", bn.running_mean.detach().clone().to(torch.float32))
        self.register_buffer("var_s", bn.running_var.detach().clone().to(torch.float32))
        if bn.affine:
            self.weight = nn.Parameter(bn.weight.detach().clone().to(torch.float32))
            self.bias = nn.Parameter(bn.bias.detach().clone().to(torch.float32))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        if kind == "csn":
            assert ls is not None
            # Adapt bottom csn_keep_frac canonical channels with lowest axis-aligned eta_img
            k_adapt = max(1, int(round(d * csn_keep_frac)))
            order = torch.argsort(ls.axis_eta_img)
            mask = torch.zeros(d, dtype=torch.float32)
            mask[order[:k_adapt]] = 1.0
            self.register_buffer("csn_mask", mask)
        elif kind == "iabn":
            assert ls is not None
            self.register_buffer("s_mu", ls.iabn_s_mu.clone())
            self.register_buffer("s_var", ls.iabn_s_var.clone())
        elif kind in ("tema", "rotta_rbn"):
            self.register_buffer("ema_mu", bn.running_mean.detach().clone().to(torch.float32))
            self.register_buffer("ema_var", bn.running_var.detach().clone().to(torch.float32))
            self.steps = 0
        elif kind == "unmix_tns":
            # K online unmixing components initialized from source stats (arXiv:2401.08328)
            self.unmix_k = int(unmix_k)
            self.register_buffer("comp_mu", bn.running_mean.detach().clone().to(torch.float32).unsqueeze(0).repeat(self.unmix_k, 1))
            self.register_buffer("comp_var", bn.running_var.detach().clone().to(torch.float32).unsqueeze(0).repeat(self.unmix_k, 1))
            self.register_buffer("comp_cnt", torch.ones(self.unmix_k, dtype=torch.float32))
            self.mom = 0.1

    def reset_state(self) -> None:
        if self.kind in ("tema", "rotta_rbn"):
            self.ema_mu.copy_(self.mu_s)
            self.ema_var.copy_(self.var_s)
            self.steps = 0
        elif self.kind == "unmix_tns":
            self.comp_mu.copy_(self.mu_s.unsqueeze(0).repeat(self.unmix_k, 1))
            self.comp_var.copy_(self.var_s.unsqueeze(0).repeat(self.unmix_k, 1))
            self.comp_cnt.fill_(1.0)

    def _affine(self, z: torch.Tensor) -> torch.Tensor:
        if self.weight is not None and self.bias is not None:
            d = z.shape[1]
            return z * self.weight.view(1, d, 1, 1) + self.bias.view(1, d, 1, 1)
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, d, H, W = x.shape
        if self.kind == "bn_adapt":
            return F.batch_norm(x, None, None, self.weight, self.bias, training=True, momentum=0.0, eps=self.eps)

        if self.kind == "ema_bn":
            mu_b = x.mean(dim=(0, 2, 3))
            var_b = x.var(dim=(0, 2, 3), unbiased=True)
            mu = (1.0 - self.alpha) * self.mu_s + self.alpha * mu_b
            var = (1.0 - self.alpha) * self.var_s + self.alpha * var_b
            z = (x - mu.view(1, d, 1, 1)) / torch.sqrt(var.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        if self.kind == "source_mean_batch_var":
            # 3-line steelman: exact source mean + unbiased test-batch variance
            var_b = x.var(dim=(0, 2, 3), unbiased=True)
            z = (x - self.mu_s.view(1, d, 1, 1)) / torch.sqrt(var_b.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        if self.kind == "spatial_in_source_bn":
            # 50/50 blend of per-instance spatial IN and source BN (100% label-shift invariant, 0-memory)
            if H * W > 1:
                mu_i = x.mean(dim=(2, 3), keepdim=True)
                var_i = x.var(dim=(2, 3), unbiased=False, keepdim=True)
                mu = 0.5 * self.mu_s.view(1, d, 1, 1) + 0.5 * mu_i
                var = 0.5 * self.var_s.view(1, d, 1, 1) + 0.5 * var_i
            else:
                mu = self.mu_s.view(1, d, 1, 1)
                var = self.var_s.view(1, d, 1, 1)
            z = (x - mu) / torch.sqrt(var + self.eps)
            return self._affine(z)

        if self.kind == "iabn":
            # Faithful NOTE Instance-Aware BN (Gong et al. NeurIPS 2022 Eq. 3-5)
            if H * W > 1:
                mu_i = x.mean(dim=(2, 3))
                var_i = x.var(dim=(2, 3), unbiased=False)
                d_mu = mu_i - self.mu_s.view(1, d)
                thr_mu = self.iabn_alpha * self.s_mu.view(1, d)
                psi_mu = torch.sign(d_mu) * torch.clamp(d_mu.abs() - thr_mu, min=0.0)
                mu_hat = self.mu_s.view(1, d) + psi_mu

                d_var = var_i - self.var_s.view(1, d)
                thr_var = self.iabn_alpha * self.s_var.view(1, d)
                psi_var = torch.sign(d_var) * torch.clamp(d_var.abs() - thr_var, min=0.0)
                var_hat = torch.clamp(self.var_s.view(1, d) + psi_var, min=1e-5)
                z = (x - mu_hat.view(B, d, 1, 1)) / torch.sqrt(var_hat.view(B, d, 1, 1) + self.eps)
            else:
                z = (x - self.mu_s.view(1, d, 1, 1)) / torch.sqrt(self.var_s.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        if self.kind == "medbn":
            # Stateless Median + MAD robust BN (stride-2 spatial subsample on H>=16 for fast exact median)
            xs = x[:, :, ::2, ::2] if (H >= 16 and W >= 16) else x
            flat = xs.permute(1, 0, 2, 3).reshape(d, -1)
            med = flat.median(dim=1).values
            mad = (flat - med.unsqueeze(1)).abs().median(dim=1).values
            std = (1.4826 * mad).clamp(min=1e-4)
            z = (x - med.view(1, d, 1, 1)) / std.view(1, d, 1, 1)
            return self._affine(z)

        if self.kind == "csn":
            mu_b = x.mean(dim=(0, 2, 3))
            var_b = x.var(dim=(0, 2, 3), unbiased=True)
            mu = self.csn_mask * mu_b + (1.0 - self.csn_mask) * self.mu_s
            var = self.csn_mask * var_b + (1.0 - self.csn_mask) * self.var_s
            z = (x - mu.view(1, d, 1, 1)) / torch.sqrt(var.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        if self.kind == "tema":
            # Stateful adaptive-momentum EMA BN (arXiv:2312.09486)
            with torch.no_grad():
                mu_b = x.mean(dim=(0, 2, 3))
                var_b = x.var(dim=(0, 2, 3), unbiased=True)
                self.steps += 1
                # Adaptive decaying momentum beta_t in [0.05, 0.2]
                beta = max(0.05, min(0.20, 1.0 / (self.steps + 4.0)))
                self.ema_mu.mul_(1.0 - beta).add_(mu_b, alpha=beta)
                self.ema_var.mul_(1.0 - beta).add_(var_b, alpha=beta)
            z = (x - self.ema_mu.view(1, d, 1, 1)) / torch.sqrt(self.ema_var.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        if self.kind == "rotta_rbn":
            if self.training:
                with torch.no_grad():
                    mu_b = x.mean(dim=(0, 2, 3))
                    var_b = x.var(dim=(0, 2, 3), unbiased=True)
                    a = 0.05
                    self.ema_mu.mul_(1.0 - a).add_(mu_b, alpha=a)
                    self.ema_var.mul_(1.0 - a).add_(var_b, alpha=a)
            z = (x - self.ema_mu.view(1, d, 1, 1)) / torch.sqrt(self.ema_var.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        if self.kind == "unmix_tns":
            # UnMix-TNS (arXiv:2401.08328): vectorized K-component unmixed running BN stats
            with torch.no_grad():
                inst_mu = x.mean(dim=(2, 3))  # (B, d)
                inst_var = x.var(dim=(2, 3), unbiased=False) if H * W > 1 else torch.zeros_like(inst_mu)
                a_norm = F.normalize(inst_mu, dim=1)
                c_norm = F.normalize(self.comp_mu, dim=1)
                assign = (a_norm @ c_norm.T).argmax(dim=1)  # (B,)
                W_oh = F.one_hot(assign, num_classes=self.unmix_k).to(x.dtype)  # (B, K)
                cnt = W_oh.sum(dim=0)  # (K,)
                active = (cnt > 0).to(x.dtype).unsqueeze(1)  # (K, 1)
                denom = cnt.clamp(min=1.0).unsqueeze(1)
                k_mu = (W_oh.T @ inst_mu) / denom
                k_m2 = (W_oh.T @ (inst_var + inst_mu * inst_mu)) / denom
                k_var = (k_m2 - k_mu * k_mu).clamp(min=1e-6)
                m_eff = self.mom * active
                self.comp_mu.mul_(1.0 - m_eff).add_(k_mu * m_eff)
                self.comp_var.mul_(1.0 - m_eff).add_(k_var * m_eff)
                self.comp_cnt.add_(cnt)
                unmix_mu = self.comp_mu.mean(dim=0)
                unmix_var = self.comp_var.mean(dim=0) + self.comp_mu.var(dim=0, unbiased=False)
                mu = 0.5 * self.mu_s + 0.5 * unmix_mu
                var = 0.5 * self.var_s + 0.5 * unmix_var
            z = (x - mu.view(1, d, 1, 1)) / torch.sqrt(var.view(1, d, 1, 1) + self.eps)
            return self._affine(z)

        raise ValueError(f"Unknown FlexibleBN2d kind: {self.kind}")


def wrap_model_bn(
    base_model: nn.Module,
    method: str,
    anova_stats: dict[str, LayerAnovaStats],
    prior_b0: float = 4.0,
) -> nn.Module:
    model = copy.deepcopy(base_model)
    model.eval()
    bn_list = iter_bn2d(model)
    for name, bn in bn_list:
        ls = anova_stats[name]
        if method == "euclid_anova_bn":
            rep = EuclidAnovaBN2d(bn, ls, mode="iso", p_m=2.0, p_s=4.0, prior_b0=prior_b0)
        elif method == "euclid_anova_aniso":
            rep = EuclidAnovaBN2d(bn, ls, mode="aniso", p_m=2.0, p_s=4.0, prior_b0=prior_b0)
        elif method == "euclid_anova_legacy_uncentered":
            rep = EuclidAnovaBN2d(bn, ls, mode="legacy_uncentered", p_m=2.0, p_s=4.0, prior_b0=0.0)
        elif method == "hard_orthobn":
            rep = EuclidAnovaBN2d(bn, ls, mode="hard_ortho", prior_b0=prior_b0)
        elif method == "whitened_anova_bn":
            rep = EuclidAnovaBN2d(bn, ls, mode="whitened", p_m=2.0, p_s=4.0, prior_b0=prior_b0)
        elif method in (
            "bn_adapt",
            "ema_bn",
            "source_mean_batch_var",
            "spatial_in_source_bn",
            "iabn",
            "medbn",
            "csn",
            "tema",
            "rotta_rbn",
            "unmix_tns",
        ):
            rep = FlexibleBN2d(bn, kind=method, ls=ls)
        else:
            raise ValueError(f"Unknown BN wrapper method: {method}")
        set_module_by_name(model, name, rep)
    return model


# ---------------------------------------------------------------------------
# Zero-Grad Cached Feature/Logit Probes (Source, LogitCenter, Sinkhorn, NEO, T3A)
# ---------------------------------------------------------------------------

def eval_cached_probes_on_stream(
    feats: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
    fc_weight: torch.Tensor,
    fc_bias: torch.Tensor,
    stream_idx: np.ndarray,
    batch_size: int,
    num_classes: int,
) -> dict[str, dict[str, float]]:
    """Evaluates Source, LogitCenter, Sinkhorn, NEO (ICLR'26), and T3A on exact cached Source outputs."""
    idx_t = torch.from_numpy(stream_idx).to(logits.device)
    f_s = feats[idx_t]
    l_s = logits[idx_t]
    y_s = labels[idx_t]
    n = len(idx_t)

    # T3A state (online class support sets initialized with classifier weights)
    w_norm = F.normalize(fc_weight.detach(), dim=1)  # (C, D)
    supports: list[list[tuple[float, torch.Tensor]]] = [[(-1.0, w_norm[c])] for c in range(num_classes)]
    t3a_filter_k = 20

    counts = {k: 0 for k in ("source", "logit_center", "sinkhorn", "neo", "t3a")}
    step1 = {k: 0.0 for k in counts}

    for b_idx, start in enumerate(range(0, n, batch_size)):
        end = min(start + batch_size, n)
        fb = f_s[start:end]
        lb = l_s[start:end]
        yb = y_s[start:end]
        bs = end - start

        # 1. Source
        p_src = lb.argmax(dim=1)
        c_src = int((p_src == yb).sum().item())
        counts["source"] += c_src

        # 2. 0-Grad Batch Logit Centering (PLOC-style diagnostic probe)
        lb_c = lb - lb.mean(dim=0, keepdim=True)
        p_lc = lb_c.argmax(dim=1)
        c_lc = int((p_lc == yb).sum().item())
        counts["logit_center"] += c_lc

        # 3. 0-Grad Batch Sinkhorn (SCALAR-style diagnostic probe)
        P = F.softmax(lb, dim=1).clamp(min=1e-8)
        for _ in range(10):
            P = P / P.sum(dim=1, keepdim=True).clamp(min=1e-8)
            P = P / P.sum(dim=0, keepdim=True).clamp(min=1e-8) * (float(bs) / float(num_classes))
        p_sk = P.argmax(dim=1)
        c_sk = int((p_sk == yb).sum().item())
        counts["sinkhorn"] += c_sk

        # 4. NEO (ICLR'26 arXiv:2510.05635): zero-opt penultimate latent re-centering
        fb_c = fb - fb.mean(dim=0, keepdim=True)
        lb_neo = F.linear(fb_c, fc_weight, fc_bias)
        p_neo = lb_neo.argmax(dim=1)
        c_neo = int((p_neo == yb).sum().item())
        counts["neo"] += c_neo

        # 5. T3A (NeurIPS'21): online prototype support update + cosine prediction
        probs = F.softmax(lb, dim=1)
        ent = -(probs * probs.clamp(min=1e-8).log()).sum(dim=1)
        preds = lb.argmax(dim=1)
        fn = F.normalize(fb, dim=1)
        for i in range(bs):
            ci = int(preds[i].item())
            supports[ci].append((float(ent[i].item()), fn[i]))
            if len(supports[ci]) > t3a_filter_k + 1:
                supports[ci].sort(key=lambda t: t[0])
                supports[ci] = supports[ci][: t3a_filter_k + 1]
        protos = torch.stack([torch.stack([t[1] for t in supports[c]], dim=0).mean(dim=0) for c in range(num_classes)], dim=0)
        protos = F.normalize(protos, dim=1)
        p_t3a = (fn @ protos.T).argmax(dim=1)
        c_t3a = int((p_t3a == yb).sum().item())
        counts["t3a"] += c_t3a

        if b_idx == 0:
            step1["source"] = 100.0 * c_src / bs
            step1["logit_center"] = 100.0 * c_lc / bs
            step1["sinkhorn"] = 100.0 * c_sk / bs
            step1["neo"] = 100.0 * c_neo / bs
            step1["t3a"] = 100.0 * c_t3a / bs

    return {
        k: {
            "acc_pct": round(100.0 * counts[k] / n, 4),
            "step1_acc_pct": round(step1[k], 4),
        }
        for k in counts
    }


# ---------------------------------------------------------------------------
# Zero-Grad Forward-Pass BN Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_bn_stream(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    stream_idx: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    for m in model.modules():
        if isinstance(m, FlexibleBN2d):
            m.reset_state()
    model.eval()
    n = len(stream_idx)
    correct = 0
    step1_acc = 0.0
    for b_idx, start in enumerate(range(0, n, batch_size)):
        sub = stream_idx[start : start + batch_size]
        xb = images[sub].to(device, non_blocking=True)
        yb = labels[sub].to(device, non_blocking=True)
        logits = model(xb)
        c = int((logits.argmax(dim=1) == yb).sum().item())
        correct += c
        if b_idx == 0:
            step1_acc = 100.0 * c / len(sub)
    return {
        "acc_pct": round(100.0 * correct / n, 4),
        "step1_acc_pct": round(step1_acc, 4),
    }


# ---------------------------------------------------------------------------
# Online Gradient-Based & Memory-Bank TTA Methods
# (Tent, Tent-FrozenBN, SAR, SAR-FrozenBN, ROID, ROID-FrozenBN, RoTTA, NOTE,
#  Euclid-ANOVA-BN + Tent, Euclid-ANOVA-BN + SAR)
# ---------------------------------------------------------------------------

def _collect_bn_affine_params(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, EuclidAnovaBN2d, FlexibleBN2d)):
            if getattr(m, "weight", None) is not None:
                m.weight.requires_grad_(True)
                params.append(m.weight)
            if getattr(m, "bias", None) is not None:
                m.bias.requires_grad_(True)
                params.append(m.bias)
    return params


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=1)
    p = log_p.exp()
    return -(p * log_p).sum(dim=1)


def eval_online_tta_stream(
    base_model: nn.Module,
    method: str,
    anova_stats: dict[str, LayerAnovaStats],
    images: torch.Tensor,
    labels: torch.Tensor,
    stream_idx: np.ndarray,
    batch_size: int,
    num_classes: int,
    device: torch.device,
    lr: float = 1e-3,
    prior_b0: float = 4.0,
) -> dict[str, float]:
    """Faithful online episodic TTA for Tent, SAR, ROID, RoTTA, NOTE, and Euclid-ANOVA-BN compositions."""
    if method in ("tent", "sar", "roid"):
        model = wrap_model_bn(base_model, "bn_adapt", anova_stats, prior_b0=prior_b0).to(device)
    elif method in ("tent_frozen_bn", "sar_frozen_bn", "roid_frozen_bn"):
        model = copy.deepcopy(base_model).to(device)
        model.eval()
    elif method in ("euclid_anova_tent", "euclid_anova_sar"):
        model = wrap_model_bn(base_model, "euclid_anova_bn", anova_stats, prior_b0=prior_b0).to(device)
    elif method == "euclid_anova_aniso_sar":
        model = wrap_model_bn(base_model, "euclid_anova_aniso", anova_stats, prior_b0=prior_b0).to(device)
    elif method == "rotta":
        model = wrap_model_bn(base_model, "rotta_rbn", anova_stats, prior_b0=prior_b0).to(device)
    elif method == "note":
        model = wrap_model_bn(base_model, "iabn", anova_stats, prior_b0=prior_b0).to(device)
    else:
        raise ValueError(f"Unknown online TTA method: {method}")

    params = _collect_bn_affine_params(model)
    src_state = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=lr) if method not in ("sar", "sar_frozen_bn", "euclid_anova_sar", "euclid_anova_aniso_sar") else torch.optim.SGD(params, lr=0.00025 if num_classes >= 100 else 0.001, momentum=0.9)

    # Stateful memory bank for RoTTA (CSTU) and NOTE (PBRS), capacity 64 (kept on GPU for speed)
    mem_cap = 64
    mem_x: torch.Tensor | None = None
    mem_len = 0
    mem_y: list[int] = []
    mem_ent: list[float] = []
    mem_age: list[int] = []

    # SAR state
    e_margin = 0.4 * math.log(num_classes)
    ema_ent: float | None = None
    rho = 0.05

    # ROID running output prior
    roid_prior = torch.full((num_classes,), 1.0 / num_classes, device=device, dtype=torch.float32)

    n = len(stream_idx)
    correct = 0
    step1_acc = 0.0

    for b_idx, start in enumerate(range(0, n, batch_size)):
        sub = stream_idx[start : start + batch_size]
        xb = images[sub].to(device, non_blocking=True)
        yb = labels[sub].to(device, non_blocking=True)
        bs = len(sub)

        if method in ("tent", "tent_frozen_bn", "euclid_anova_tent"):
            opt.zero_grad()
            logits = model(xb)
            c = int((logits.argmax(dim=1) == yb).sum().item())
            loss = _entropy(logits).mean()
            loss.backward()
            opt.step()

        elif method in ("sar", "sar_frozen_bn", "euclid_anova_sar", "euclid_anova_aniso_sar"):
            opt.zero_grad()
            logits = model(xb)
            c = int((logits.argmax(dim=1) == yb).sum().item())
            ent = _entropy(logits)
            keep = ent < e_margin
            if keep.any():
                loss1 = ent[keep].mean()
                loss1.backward()
                # SAM first step: perturb along normalized gradient
                grad_norm = torch.sqrt(sum((p.grad.detach().pow(2).sum() for p in params if p.grad is not None), torch.tensor(0.0, device=device)) + 1e-12)
                e_ws = []
                with torch.no_grad():
                    for p in params:
                        if p.grad is not None:
                            ew = p.grad * (rho / grad_norm)
                            p.add_(ew)
                            e_ws.append(ew)
                        else:
                            e_ws.append(None)
                opt.zero_grad()
                logits2 = model(xb)
                ent2 = _entropy(logits2)
                keep2 = ent2 < e_margin
                if keep2.any():
                    loss2 = ent2[keep2].mean()
                    loss2.backward()
                    with torch.no_grad():
                        for p, ew in zip(params, e_ws):
                            if ew is not None:
                                p.sub_(ew)
                    opt.step()
                    cur_e = float(loss2.item())
                    ema_ent = cur_e if ema_ent is None else 0.9 * ema_ent + 0.1 * cur_e
                    if ema_ent < 0.2:
                        with torch.no_grad():
                            for p, s0 in zip(params, src_state):
                                p.copy_(s0)
                        ema_ent = None
                else:
                    with torch.no_grad():
                        for p, ew in zip(params, e_ws):
                            if ew is not None:
                                p.sub_(ew)

        elif method in ("roid", "roid_frozen_bn"):
            opt.zero_grad()
            logits = model(xb)
            probs = F.softmax(logits, dim=1)
            # ROID prior correction on outputs for prediction
            with torch.no_grad():
                roid_prior = 0.9 * roid_prior + 0.1 * probs.mean(dim=0)
                corr_probs = probs / roid_prior.clamp(min=1e-4).unsqueeze(0)
                c = int((corr_probs.argmax(dim=1) == yb).sum().item())
            # Diversity + certainty weighted entropy + weight ensembling toward source
            ent = _entropy(logits)
            weights = torch.exp(-ent.detach())
            div = 1.0 - F.cosine_similarity(probs.detach(), probs.detach().mean(dim=0, keepdim=True), dim=1)
            loss = (weights * div * ent).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p, s0 in zip(params, src_state):
                    p.mul_(0.99).add_(s0, alpha=0.01)

        elif method in ("rotta", "note"):
            # Predict online first (causal, no peeking; eval mode freezes RoTTA RBN EMA)
            model.eval()
            with torch.no_grad():
                logits = model(xb)
                probs = F.softmax(logits, dim=1)
                ent = _entropy(logits)
                preds = logits.argmax(dim=1)
                c = int((preds == yb).sum().item())
            # Update category-balanced memory bank (CSTU for RoTTA / PBRS for NOTE, on GPU)
            if mem_x is None:
                mem_x = torch.empty((mem_cap,) + tuple(xb.shape[1:]), dtype=xb.dtype, device=device)
            for j in range(mem_len):
                mem_age[j] += 1
            preds_cpu = preds.tolist()
            ent_cpu = ent.tolist()
            for i in range(bs):
                yi = int(preds_cpu[i])
                ei = float(ent_cpu[i])
                if mem_len < mem_cap:
                    mem_x[mem_len].copy_(xb[i])
                    mem_y.append(yi)
                    mem_ent.append(ei)
                    mem_age.append(0)
                    mem_len += 1
                else:
                    cls_counts: dict[int, list[int]] = {}
                    for idx_m, yc in enumerate(mem_y):
                        cls_counts.setdefault(yc, []).append(idx_m)
                    maj_c = max(cls_counts.keys(), key=lambda cc: len(cls_counts[cc]))
                    cand = cls_counts[maj_c]
                    if method == "rotta":
                        evict = max(cand, key=lambda idx_m: mem_ent[idx_m] + 0.01 * mem_age[idx_m])
                    else:
                        evict = max(cand, key=lambda idx_m: mem_age[idx_m])
                    mem_x[evict].copy_(xb[i])
                    mem_y[evict] = yi
                    mem_ent[evict] = ei
                    mem_age[evict] = 0
            # Update RBN EMA (in train mode) & BN affine on balanced memory bank
            if mem_len >= min(16, mem_cap):
                model.train()
                mx = mem_x[:mem_len]
                opt.zero_grad()
                mlogits = model(mx)
                mloss = _entropy(mlogits).mean()
                mloss.backward()
                opt.step()
                model.eval()

        correct += c
        if b_idx == 0:
            step1_acc = 100.0 * c / bs

    return {
        "acc_pct": round(100.0 * correct / n, 4),
        "step1_acc_pct": round(step1_acc, 4),
    }
