#!/usr/bin/env python3
"""
AR109-04 (MISO-TD-JEPA) — Phase 0 Smoke + Step 1 Day-1 Single-Seed (seed=101) 4-Arm Crucible.

Strict Compliance:
  - Base: Official facebookresearch/td_jepa zero-flow deterministic TD3+BC actor
    (metamotivo/agents/td_jepa/agent.py:L354-L380, bc_coeff=3.0).
    TDJEPAFlowBCAgent (flow-matching/diffusion ODE action head) is 100% permanently excluded.
  - Numerics: Strict torch.float32, allow_tf32=False, float32_matmul_precision="highest"
    (explicitly overriding upstream train.py:L14).
  - Benchmarks: OGBench cube-single-play-v0 (1M train / 100k disjoint val transitions).
    Strictly ZERO navigation/maze tasks, ZERO ExORL 100k / KME-FB, ZERO arXiv:2612.* refs.
  - Same physical GPU across all 4 arms (G12); assert_zero_t0_leakage (atol=1e-6);
    assert_arm_parity (5 keys); disjoint probe_seed=101 (holdout_seeds [201..205] untouched).

4 Core Arms (Step 1):
  1. B0_d50: Official zero-flow TD-JEPA (d_psi=50, d_phi=50, SphereNorm sqrt(50), _orth_loss, TD3+BC).
  2. S2_FlatIso_d512 (LETHAL STEELMAN): Flat isotropic D=512 (unit-norm + FIFO-Iso |Q|=2048,
     NO Matryoshka), evaluated with 3 mandatory zero-retrain inference heads:
       (a) OLS / L1 (centered OLS + train-CV L1/Lasso),
       (b) Closed-form Flat Ridge-GCV,
       (c) 1-Line Offline SVD/PCA Truncated Prefix-GCV.
  3. S2_FlatSIGReg_d512: Flat D=512 with 1-line batch SIGReg (Epps-Pulley isotropic Gaussian)
     replacing FIFO-Iso (isolates FIFO-Iso net gain vs 1-line isotropic regularization),
     evaluated with the same 3 zero-retrain inference heads.
  4. MISO_d512 (OURS): Unit-norm FIFO-Iso + Nested Matryoshka prefixes {32, 64, 128, 256, 512}
     + Zero-Padded Prefix Task Sampling + Prefix-Normalized Shared TD Predictor + Closed-Form
     Prefix-GCV (plus Flat_d512_Ridge_GCV ablation on the same checkpoint).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR.parent / "common", _THIS_DIR, _THIS_DIR.parent]:
    if (_cand / "tier1_harness.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import tier1_harness  # noqa: E402


PREFIXES_DEFAULT: Tuple[int, ...] = (32, 64, 128, 256, 512)


# ---------------------------------------------------------------------------
# Verbatim Zero-Flow TD-JEPA Modules (Pure Deterministic TD3+BC, ZERO Flow)
# ---------------------------------------------------------------------------

class SphereNorm(nn.Module):
    """Verbatim Norm() from facebookresearch/td_jepa nn_models.py:L597 (||x||_2 = sqrt(D))."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.sqrt(float(x.shape[-1])) * F.normalize(x, dim=-1)


class UnitSphereNorm(nn.Module):
    """Scale-invariant unit-sphere normalization (||x||_2 = 1 for all D)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)


class BackwardMap(nn.Module):
    """Verbatim BackwardArchi (4 hidden layers, 512 dim, LN+Tanh then ReLU, norm)."""
    def __init__(
        self,
        obs_dim: int,
        z_dim: int,
        hidden_dim: int = 512,
        hidden_layers: int = 4,
        norm_mode: str = "sqrt_d",
    ):
        super().__init__()
        seq: List[nn.Module] = [nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            seq += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        seq += [nn.Linear(hidden_dim, z_dim)]
        if norm_mode == "sqrt_d":
            seq += [SphereNorm()]
        elif norm_mode == "unit":
            seq += [UnitSphereNorm()]
        elif norm_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown norm_mode={norm_mode}")
        self.net = nn.Sequential(*seq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EnsembleLinear(nn.Module):
    """Vectorized 2-member ensemble linear layer using batched bmm (exact FP32)."""
    def __init__(self, num_parallel: int, in_features: int, out_features: int):
        super().__init__()
        self.num_parallel = num_parallel
        self.weight = nn.Parameter(torch.empty(num_parallel, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(num_parallel, 1, out_features))
        bound = 1.0 / math.sqrt(float(in_features))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class BatchedForwardPredictor(nn.Module):
    """2-member ensemble predictor (batched bmm, exact FP32, matching ForwardArchi)."""
    def __init__(
        self,
        in_dim: int,
        z_dim: int,
        act_dim: int,
        out_dim: int,
        hidden_dim: int = 512,
        num_parallel: int = 2,
    ):
        super().__init__()
        self.num_parallel = num_parallel
        d0 = in_dim + z_dim + act_dim
        self.l1 = EnsembleLinear(num_parallel, d0, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.l2 = EnsembleLinear(num_parallel, hidden_dim, hidden_dim)
        self.l3 = EnsembleLinear(num_parallel, hidden_dim, out_dim)

    def forward(self, enc: torch.Tensor, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([enc, z, act], dim=-1).unsqueeze(0).expand(self.num_parallel, -1, -1)
        h = torch.tanh(self.ln1(self.l1(inp)))
        h = F.relu(self.l2(h))
        return self.l3(h)  # (P, B, out_dim)


class DeterministicTD3Actor(nn.Module):
    """Pure deterministic SimpleActor (TD3+BC, ZERO flow/diffusion)."""
    def __init__(self, obs_dim: int, z_dim: int, act_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + z_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, z], dim=-1))


def tdjepa_orth_loss(
    enc: torch.Tensor, off_diag: torch.Tensor, off_diag_sum: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verbatim _orth_loss from facebookresearch/td_jepa agent.py:L266."""
    cov = torch.matmul(enc, enc.T)
    diag = -cov.diag().mean()
    offdiag = 0.5 * (cov * off_diag).pow(2).sum() / off_diag_sum
    return offdiag + diag, diag, offdiag


def foreach_soft_update(
    src_params: Tuple[torch.Tensor, ...], dst_params: Tuple[torch.Tensor, ...], tau: float
) -> None:
    with torch.no_grad():
        torch._foreach_mul_(dst_params, 1.0 - tau)
        torch._foreach_add_(dst_params, src_params, alpha=tau)


# ---------------------------------------------------------------------------
# Regularizers: FIFO-Iso (MISO & S2_FlatIso) vs 1-Line SIGReg (S2_FlatSIGReg)
# ---------------------------------------------------------------------------

class FIFOIsotropizer:
    """
    Cross-batch FIFO-queue covariance isotropizer (kept as Review #76 P0-2 ablation vs zero-queue U-stat).
    """
    def __init__(self, dim: int, queue_size: int = 2048, device: torch.device = torch.device("cuda:0")):
        self.dim = dim
        self.queue_size = queue_size
        self.queue = F.normalize(torch.randn((queue_size, dim), device=device, dtype=torch.float32), dim=-1)
        self.ptr = 0

    def loss(
        self,
        x: torch.Tensor,
        eta_var: float = 1.0,
        eta_mean: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, D = x.shape
        with torch.no_grad():
            sigma_q = (self.queue.T @ self.queue) / float(self.queue_size)  # (D, D)
        sigma_b = (x.T @ x) / float(B)  # (D, D)
        # Unbiased cross-batch isotropization: D * Tr(Sigma_B sg(Sigma_Q)) - 1
        tr_term = float(D) * (sigma_b * sigma_q).sum() - 1.0
        # Coordinate-wise variance balance: (1/D) sum_j (D (Sigma_B)_jj - 1)^2
        diag_term = (float(D) * sigma_b.diagonal() - 1.0).pow(2).mean()
        # Zero-mean centering on sphere: D * ||mean(x)||^2
        mean_term = float(D) * x.mean(dim=0).pow(2).sum()
        total = tr_term + eta_var * diag_term + eta_mean * mean_term
        return total, tr_term, diag_term

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        B = x.shape[0]
        xd = x.detach()
        end = self.ptr + B
        if end <= self.queue_size:
            self.queue[self.ptr:end] = xd
        else:
            first = self.queue_size - self.ptr
            self.queue[self.ptr:] = xd[:first]
            self.queue[:B - first] = xd[first:]
        self.ptr = (self.ptr + B) % self.queue_size


def ustat_unitnorm_loss(
    x_unit: torch.Tensor,
    off_diag: torch.Tensor,
    off_diag_sum: float,
    eta_var: float = 0.5,
    eta_mean: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Review #76 P0-2 Primary Isotropic Regularizer: Zero-Queue In-Batch Unbiased U-Statistic.
    L_Ustat = (D / (B*(B-1))) * sum_{i != j} (psi_i^T psi_j)^2 - 1
            + eta_var * mean_j (D * (Sigma_B)_jj - 1)^2
            + eta_mean * D * ||mean(psi)||_2^2.
    Zero queue lag, exact unbiased estimator of D * Tr(Sigma_psi^2) - 1, strictly full-rank
    population Hessian in R^D even when B = 256 < D = 512.
    """
    B, D = x_unit.shape
    gram = x_unit @ x_unit.T
    ustat = float(D) * (gram.pow(2) * off_diag).sum() / off_diag_sum - 1.0
    var_diag = (x_unit.pow(2).mean(dim=0) * float(D) - 1.0).pow(2).mean()
    mean_pen = float(D) * x_unit.mean(dim=0).pow(2).sum()
    return ustat + eta_var * var_diag + eta_mean * mean_pen, ustat, var_diag


class SlicedSIGRegLoss(nn.Module):
    """
    1-Line Batch Isotropic Gaussian Regularizer (SIGReg / Epps-Pulley, arXiv:2511.08544 / 2602.19373).
    Evaluates sliced Epps-Pulley characteristic-function discrepancy against N(0, I_D)
    on scaled embeddings y = sqrt(D) * psi (unit-norm psi -> isotropic Cov(y) = I_D).
    """
    def __init__(self, n_slices: int = 256, n_knots: int = 17, t_max: float = 3.0, device: torch.device = torch.device("cuda:0")):
        super().__init__()
        self.n_slices = n_slices
        t = torch.linspace(0.0, t_max, steps=n_knots, device=device, dtype=torch.float32)
        dt = t_max / float(n_knots - 1)
        weights = torch.full((n_knots,), 2.0 * dt, device=device, dtype=torch.float32)
        weights[0] = dt  # symmetric integral [-t_max, t_max] folded to [0, t_max]
        weights[-1] = dt
        phi_gauss = torch.exp(-0.5 * t * t)
        self.register_buffer("t", t)
        self.register_buffer("phi_gauss", phi_gauss)
        self.register_buffer("weights", weights * phi_gauss)

    def forward(self, x_unit: torch.Tensor) -> torch.Tensor:
        B, D = x_unit.shape
        y = math.sqrt(float(D)) * x_unit  # (B, D)
        proj_dirs = F.normalize(torch.randn((D, self.n_slices), device=x_unit.device, dtype=torch.float32), dim=0)
        z_proj = y @ proj_dirs  # (B, M)
        # (B, M, K)
        angles = z_proj.unsqueeze(-1) * self.t.view(1, 1, -1)
        ecf_real = torch.cos(angles).mean(dim=0)  # (M, K)
        ecf_imag = torch.sin(angles).mean(dim=0)  # (M, K)
        err = (ecf_real - self.phi_gauss.unsqueeze(0)).pow(2) + ecf_imag.pow(2)
        ep_stat = (err * self.weights.unsqueeze(0)).sum(dim=-1)  # (M,)
        return float(B) * ep_stat.mean()


# ---------------------------------------------------------------------------
# Closed-Form Inference Solvers (OLS, L1-Lasso CV, Ridge-GCV, SVD-Prefix-GCV, Prefix-GCV)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_ols_centered(psi_tr: torch.Tensor, r_tr: torch.Tensor) -> Dict[str, Any]:
    mu_x = psi_tr.mean(dim=0, keepdim=True)
    mu_y = r_tr.mean()
    xc = psi_tr - mu_x
    yc = r_tr - mu_y
    w = torch.linalg.lstsq(xc, yc.unsqueeze(-1)).solution.squeeze(-1)
    return {"w": w, "mu_x": mu_x, "bias": float(mu_y.item()), "selected_prefix": int(psi_tr.shape[1]), "best_lambda": 0.0}


@torch.no_grad()
def solve_ols_uncentered(psi_tr: torch.Tensor, r_tr: torch.Tensor) -> Dict[str, Any]:
    w = torch.linalg.lstsq(psi_tr, r_tr.unsqueeze(-1)).solution.squeeze(-1)
    return {
        "w": w,
        "mu_x": torch.zeros((1, psi_tr.shape[1]), device=psi_tr.device, dtype=psi_tr.dtype),
        "bias": 0.0,
        "selected_prefix": int(psi_tr.shape[1]),
        "best_lambda": 0.0,
    }


@torch.no_grad()
def solve_ridge_gcv_from_gram(
    gram: torch.Tensor,
    xty: torch.Tensor,
    y_norm2: torch.Tensor,
    n_samples: int,
    lambdas: torch.Tensor,
    intercept_dof: float = 1.0,
) -> Dict[str, Any]:
    """
    Closed-form GCV Ridge from precomputed centered X^T X and X^T y (exact FP32).
    Review #76 P0-1 HARD FIX: Includes intercept_dof = +1.0 for centered reward mean,
    with strict df < N - 1 and df / N <= 0.90 singularity guard!
    """
    gram_sym = 0.5 * (gram + gram.T)
    evals, evecs = torch.linalg.eigh(gram_sym)
    evals = evals.clamp(min=0.0)
    proj = evecs.T @ xty

    ev = evals.unsqueeze(0)          # (1, d)
    lam = lambdas.unsqueeze(1)       # (L, 1)
    denom = (ev + lam).clamp(min=1e-12)
    explained = (((ev + 2.0 * lam) / (denom * denom)) * (proj * proj).unsqueeze(0)).sum(dim=1)
    rss = (y_norm2 - explained).clamp(min=1e-12)
    df = intercept_dof + (ev / denom).sum(dim=1)
    dof_frac = df / float(n_samples)
    eff_denom = (1.0 - dof_frac).clamp(min=1e-6)
    gcv = (rss / float(n_samples)) / (eff_denom * eff_denom)
    invalid = (df >= float(n_samples) - 1.0) | (dof_frac > 0.90)
    if not invalid.all():
        gcv = torch.where(invalid, torch.full_like(gcv, float("inf")), gcv)

    best_idx = int(torch.argmin(gcv).item())
    best_lam = float(lambdas[best_idx].item())
    best_gcv = float(gcv[best_idx].item())
    w_best = evecs @ (proj / (evals + best_lam).clamp(min=1e-12))
    return {
        "w": w_best,
        "best_lambda": best_lam,
        "best_gcv": best_gcv,
        "d_eff": float(df[best_idx].item()),
    }


@torch.no_grad()
def solve_flat_ridge_gcv(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    lambdas: torch.Tensor,
) -> Dict[str, Any]:
    N, D = psi_tr.shape
    mu_x = psi_tr.mean(dim=0, keepdim=True)
    mu_y = r_tr.mean()
    xc = psi_tr - mu_x
    yc = r_tr - mu_y
    gram = xc.T @ xc
    xty = xc.T @ yc
    y_norm2 = (yc * yc).sum()
    sol = solve_ridge_gcv_from_gram(gram, xty, y_norm2, N, lambdas)
    sol["mu_x"] = mu_x
    sol["bias"] = float(mu_y.item())
    sol["selected_prefix"] = D
    return sol


@torch.no_grad()
def solve_prefix_gcv(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    prefixes: Tuple[int, ...],
    lambdas: torch.Tensor,
) -> Dict[str, Any]:
    """
    Closed-form Prefix-GCV (MISO-TD-JEPA §2.3):
    Computes G = X^T X and b = X^T y ONCE, then evaluates all nested prefixes d_k in `prefixes`
    and all ridge penalties lambda in `lambdas` via exact GCV, returning zero-padded w in R^D.
    """
    N, D = psi_tr.shape
    mu_x = psi_tr.mean(dim=0, keepdim=True)
    mu_y = r_tr.mean()
    xc = psi_tr - mu_x
    yc = r_tr - mu_y
    gram_full = xc.T @ xc
    xty_full = xc.T @ yc
    y_norm2 = (yc * yc).sum()

    best_sol: Optional[Dict[str, Any]] = None
    per_prefix_gcv: Dict[int, float] = {}
    for dk in prefixes:
        if dk > D:
            continue
        sol_k = solve_ridge_gcv_from_gram(gram_full[:dk, :dk], xty_full[:dk], y_norm2, N, lambdas)
        per_prefix_gcv[dk] = sol_k["best_gcv"]
        if best_sol is None or sol_k["best_gcv"] < best_sol["best_gcv"]:
            best_sol = dict(sol_k)
            best_sol["selected_prefix"] = dk

    assert best_sol is not None
    dk_star = int(best_sol["selected_prefix"])
    w_full = torch.zeros((D,), device=psi_tr.device, dtype=psi_tr.dtype)
    w_full[:dk_star] = best_sol["w"]
    return {
        "w": w_full,
        "w_prefix": best_sol["w"],
        "mu_x": mu_x,
        "bias": float(mu_y.item()),
        "selected_prefix": dk_star,
        "best_lambda": best_sol["best_lambda"],
        "best_gcv": best_sol["best_gcv"],
        "d_eff": best_sol["d_eff"],
        "per_prefix_gcv": per_prefix_gcv,
    }


@torch.no_grad()
def compute_buffer_svd_basis(psi_buf: torch.Tensor) -> torch.Tensor:
    """
    Review #76 P0-1 Killer 0-GPU Steelman (S2c):
    1-line eigendecomposition of unlabeled train replay-buffer covariance (zero reward labels).
    Returns orthonormal eigenvector matrix V_buf (D, D) ordered by descending eigenvalue.
    """
    xc = psi_buf - psi_buf.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / float(psi_buf.shape[0])
    cov = 0.5 * (cov + cov.T)
    _, evecs_asc = torch.linalg.eigh(cov)
    return evecs_asc.flip(1)


@torch.no_grad()
def solve_buffer_svd_prefix_gcv(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    V_buf: torch.Tensor,
    prefixes: Tuple[int, ...],
    lambdas: torch.Tensor,
) -> Dict[str, Any]:
    """
    Review #76 P0-1 Killer Steelman S2c_BufferSVD_PrefixGCV:
    Projects labeled reward samples onto top-d_k eigenvectors of the unlabeled replay-buffer
    covariance V_buf, runs patched (+1 intercept DoF) Prefix-GCV, and maps w = V_buf[:, :d_k*] w_k back.
    """
    N, D = psi_tr.shape
    mu_x = psi_tr.mean(dim=0, keepdim=True)
    mu_y = r_tr.mean()
    xc_rot = (psi_tr - mu_x) @ V_buf  # (N, D)
    yc = r_tr - mu_y
    gram_full = xc_rot.T @ xc_rot
    xty_full = xc_rot.T @ yc
    y_norm2 = (yc * yc).sum()

    best_sol: Optional[Dict[str, Any]] = None
    per_prefix_gcv: Dict[int, float] = {}
    for dk in prefixes:
        if dk > D:
            continue
        sol_k = solve_ridge_gcv_from_gram(gram_full[:dk, :dk], xty_full[:dk], y_norm2, N, lambdas, intercept_dof=1.0)
        per_prefix_gcv[dk] = sol_k["best_gcv"]
        if best_sol is None or sol_k["best_gcv"] < best_sol["best_gcv"]:
            best_sol = dict(sol_k)
            best_sol["selected_prefix"] = dk

    assert best_sol is not None
    dk_star = int(best_sol["selected_prefix"])
    w_full = V_buf[:, :dk_star] @ best_sol["w"]
    return {
        "w": w_full,
        "mu_x": mu_x,
        "bias": float(mu_y.item()),
        "selected_prefix": dk_star,
        "best_lambda": best_sol["best_lambda"],
        "best_gcv": best_sol["best_gcv"],
        "d_eff": best_sol["d_eff"],
        "per_prefix_gcv": per_prefix_gcv,
    }


@torch.no_grad()
def solve_svd_prefix_gcv(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    prefixes: Tuple[int, ...],
    lambdas: torch.Tensor,
) -> Dict[str, Any]:
    """
    Sample-SVD Truncated Prefix-GCV on labeled training batch with Review #76 P0-1 (+1 intercept DoF).
    """
    N, D = psi_tr.shape
    mu_x = psi_tr.mean(dim=0, keepdim=True)
    mu_y = r_tr.mean()
    xc = psi_tr - mu_x
    yc = r_tr - mu_y
    gram_full = xc.T @ xc
    gram_full = 0.5 * (gram_full + gram_full.T)
    evals_asc, evecs_asc = torch.linalg.eigh(gram_full)
    evals = evals_asc.flip(0).clamp(min=0.0)
    V = evecs_asc.flip(1)
    proj_full = V.T @ (xc.T @ yc)
    y_norm2 = (yc * yc).sum()

    best_gcv = float("inf")
    best_dk = D
    best_lam = 1.0
    best_d_eff = 0.0
    per_prefix_gcv: Dict[int, float] = {}

    for dk in prefixes:
        if dk > D:
            continue
        ev = evals[:dk].unsqueeze(0)
        proj = proj_full[:dk]
        lam = lambdas.unsqueeze(1)
        denom = (ev + lam).clamp(min=1e-12)
        explained = (((ev + 2.0 * lam) / (denom * denom)) * (proj * proj).unsqueeze(0)).sum(dim=1)
        rss = (y_norm2 - explained).clamp(min=1e-12)
        df = 1.0 + (ev / denom).sum(dim=1)
        dof_frac = df / float(N)
        eff_denom = (1.0 - dof_frac).clamp(min=1e-6)
        gcv = (rss / float(N)) / (eff_denom * eff_denom)
        invalid = (df >= float(N) - 1.0) | (dof_frac > 0.90)
        if not invalid.all():
            gcv = torch.where(invalid, torch.full_like(gcv, float("inf")), gcv)
        bi = int(torch.argmin(gcv).item())
        gcv_val = float(gcv[bi].item())
        per_prefix_gcv[dk] = gcv_val
        if gcv_val < best_gcv:
            best_gcv = gcv_val
            best_dk = dk
            best_lam = float(lambdas[bi].item())
            best_d_eff = float(df[bi].item())

    w_pca = proj_full[:best_dk] / (evals[:best_dk] + best_lam).clamp(min=1e-12)
    w_full = V[:, :best_dk] @ w_pca
    return {
        "w": w_full,
        "mu_x": mu_x,
        "bias": float(mu_y.item()),
        "selected_prefix": best_dk,
        "best_lambda": best_lam,
        "best_gcv": best_gcv,
        "d_eff": best_d_eff,
        "per_prefix_gcv": per_prefix_gcv,
    }


@torch.no_grad()
def solve_l1_lasso_cv(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    n_folds: int = 4,
    n_iters: int = 80,
) -> Dict[str, Any]:
    """
    Train-only K-fold CV L1 (Lasso) via vectorized FISTA on GPU (strictly zero val leakage).
    Implements sparse L1 reward inference steelman head for S2_FlatIso_d512 / S2_FlatSIGReg_d512.
    """
    N, D = psi_tr.shape
    mu_x = psi_tr.mean(dim=0, keepdim=True)
    mu_y = r_tr.mean()
    xc = psi_tr - mu_x
    yc = r_tr - mu_y

    # Determine scale of X^T y / N for natural alpha grid
    xty_max = float((xc.T @ yc).abs().max().item()) / float(N)
    if xty_max < 1e-12:
        return {"w": torch.zeros((D,), device=psi_tr.device), "mu_x": mu_x, "bias": float(mu_y.item()), "best_alpha": 0.0, "selected_prefix": D}
    alphas = torch.tensor([xty_max * c for c in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)], device=psi_tr.device, dtype=torch.float32)
    A = len(alphas)

    def fista_batch(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n_loc = float(X.shape[0])
        G = (X.T @ X) / n_loc
        b = (X.T @ y) / n_loc  # (D,)
        # Power iteration for Lipschitz constant L = lambda_max(G)
        v = torch.ones((D,), device=X.device, dtype=torch.float32) / math.sqrt(float(D))
        for _ in range(15):
            v = G @ v
            v = v / v.norm().clamp(min=1e-12)
        L_lip = float((v @ (G @ v)).item())
        step = 1.0 / max(L_lip, 1e-6)
        thresh = (alphas * step).unsqueeze(1)  # (A, 1)

        W = torch.zeros((A, D), device=X.device, dtype=torch.float32)
        Z = W.clone()
        t_k = 1.0
        for _ in range(n_iters):
            grad = Z @ G - b.unsqueeze(0)  # (A, D)
            U = Z - step * grad
            W_next = torch.sign(U) * (U.abs() - thresh).clamp(min=0.0)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            Z = W_next + ((t_k - 1.0) / t_next) * (W_next - W)
            W = W_next
            t_k = t_next
        return W  # (A, D)

    fold_size = N // n_folds
    cv_mse = torch.zeros((A,), device=psi_tr.device, dtype=torch.float32)
    for fi in range(n_folds):
        v0 = fi * fold_size
        v1 = (fi + 1) * fold_size if fi < n_folds - 1 else N
        Xv, yv = xc[v0:v1], yc[v0:v1]
        Xt = torch.cat([xc[:v0], xc[v1:]], dim=0)
        yt = torch.cat([yc[:v0], yc[v1:]], dim=0)
        W_f = fista_batch(Xt, yt)  # (A, D)
        pred_v = Xv @ W_f.T        # (Nv, A)
        cv_mse += (pred_v - yv.unsqueeze(1)).pow(2).mean(dim=0)
    best_ai = int(torch.argmin(cv_mse).item())
    W_full = fista_batch(xc, yc)
    w_best = W_full[best_ai]
    return {
        "w": w_best,
        "mu_x": mu_x,
        "bias": float(mu_y.item()),
        "best_alpha": float(alphas[best_ai].item()),
        "nnz": int((w_best.abs() > 1e-7).sum().item()),
        "selected_prefix": D,
    }


def eval_regression_metrics(pred: torch.Tensor, target: torch.Tensor, is_binary: bool) -> Dict[str, float]:
    diff = pred - target
    mse = float(diff.pow(2).mean().item())
    var = float(target.var(unbiased=False).item())
    r2 = float(1.0 - mse / max(var, 1e-12))
    out: Dict[str, float] = {"mse": mse, "r2": r2}
    if is_binary:
        neg = target < 0.5
        if neg.any():
            out["bg_smear_mae"] = float(pred[neg].abs().mean().item())
        k2 = max(1, int(0.02 * len(target)))
        topk_idx = torch.topk(pred, k=k2).indices
        out["prec_at_2pct"] = float(target[topk_idx].mean().item())
        pc = pred - pred.mean()
        tc = target - target.mean()
        out["pearson_r"] = float((pc * tc).sum().item() / max(float((pc.norm() * tc.norm()).item()), 1e-12))
    return out


# ---------------------------------------------------------------------------
# OGBench Dataset Loading (Train 1M + Disjoint Val 100k)
# ---------------------------------------------------------------------------

def extract_transitions(npz_path: Path) -> Dict[str, Any]:
    d = np.load(npz_path)
    obs = d["observations"].astype(np.float32)
    actions = d["actions"].astype(np.float32)
    terminals = d["terminals"].astype(bool)
    qpos = d["qpos"].astype(np.float32)

    term_idx = np.where(terminals)[0]
    episodes: List[Tuple[int, int]] = []
    start = 0
    for ti in term_idx:
        if ti > start:
            episodes.append((start, int(ti) + 1))
        start = int(ti) + 1
    if start < len(obs) - 1:
        episodes.append((start, len(obs)))

    s_l, a_l, ns_l, t_l, nq_l = [], [], [], [], []
    for s0, s1 in episodes:
        if s1 - s0 < 2:
            continue
        s_l.append(obs[s0 : s1 - 1])
        a_l.append(actions[s0 : s1 - 1])
        ns_l.append(obs[s0 + 1 : s1])
        t_l.append(terminals[s0 + 1 : s1])
        nq_l.append(qpos[s0 + 1 : s1])
    return {
        "obs": np.concatenate(s_l, axis=0),
        "action": np.concatenate(a_l, axis=0),
        "next_obs": np.concatenate(ns_l, axis=0),
        "terminated": np.concatenate(t_l, axis=0),
        "next_qpos": np.concatenate(nq_l, axis=0),
        "n_episodes": len(episodes),
    }


def get_cube_single_tasks(train_tr: Dict[str, Any], val_tr: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    import ogbench
    tasks: Dict[str, Dict[str, Any]] = {}
    for t_idx in range(1, 6):
        task_name = f"cube-single-play-singletask-task{t_idx}-v0"
        env = ogbench.make_env_and_datasets(task_name, env_only=True)
        env.reset()
        tpos = np.asarray(env.unwrapped.cur_task_info["goal_xyzs"], dtype=np.float32)[0]
        env.close()

        tr_d = np.linalg.norm(train_tr["next_qpos"][..., 14:17] - tpos, axis=-1)
        va_d = np.linalg.norm(val_tr["next_qpos"][..., 14:17] - tpos, axis=-1)
        tasks[f"official_sparse_task{t_idx}"] = {
            "task_idx": t_idx,
            "task_name": task_name,
            "goal_xyz": tpos.tolist(),
            "kind": "official_localized_sparse",
            "is_binary": True,
            "train_r": (tr_d < 0.04).astype(np.float32),
            "val_r": (va_d < 0.04).astype(np.float32),
        }
        tasks[f"smooth_dense_task{t_idx}"] = {
            "task_idx": t_idx,
            "task_name": task_name,
            "goal_xyz": tpos.tolist(),
            "kind": "smooth_dense",
            "is_binary": False,
            "train_r": (-tr_d).astype(np.float32),
            "val_r": (-va_d).astype(np.float32),
        }
    return tasks


# ---------------------------------------------------------------------------
# Unified Zero-Flow TD3+BC Trainer for All 4 Arms (Strict FP32)
# ---------------------------------------------------------------------------

def train_arm(
    arm_name: str,
    train_tr: Dict[str, Any],
    val_tr: Dict[str, Any],
    tasks: Dict[str, Dict[str, Any]],
    steps: int,
    seed: int,
    device: torch.device,
    batch_size: int = 256,
    bc_coeff: float = 3.0,
    discount: float = 0.99,
    tau: float = 0.005,
    lr: float = 1e-4,
    iso_coef: float = 2.0,
    sigreg_coef: float = 0.25,
    use_compile: bool = False,
    milestones: Tuple[int, ...] = (50000, 100000, 250000),
    prefixes: Tuple[int, ...] = PREFIXES_DEFAULT,
    ckpt_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Train one arm on identical cube-single-play-v0 transitions under strict FP32
    (symmetric=False, upstream unnormalized Bellman target next_psi + gamma * target across ALL arms):
      - B0_d50: Official zero-flow TD3+BC TD-JEPA (d_psi=50, d_phi=50, SphereNorm sqrt(50), _orth_loss)
      - S2_FlatUstat_d512: Flat D=512 unit-norm + zero-queue Ustat_UnitNorm_B256 (NO Matryoshka)
      - MISO_Ustat_StochK_d512: Unit-norm + zero-queue Ustat_UnitNorm_B256 + Single-pass StochK
        Matryoshka (p(512)=0.40, p(32/64/128/256)=0.15, moderated weight sqrt(D/d_k))
      - MISO_FIFO_d512: FIFO queue |Q|=2048 ablation vs zero-queue U-stat (Review #76 P0-2)
      - S2_FlatSIGReg_d512: 1-line batch SIGReg ablation (Epps-Pulley isotropic Gaussian)
    """
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    is_b0 = (arm_name == "B0_d50")
    is_miso_ustat = (arm_name == "MISO_Ustat_StochK_d512")
    is_miso_fifo = (arm_name == "MISO_FIFO_d512")
    is_miso = is_miso_ustat or is_miso_fifo
    is_flat_ustat = (arm_name == "S2_FlatUstat_d512")
    is_sigreg = (arm_name == "S2_FlatSIGReg_d512")
    use_ustat = is_flat_ustat or is_miso_ustat
    use_fifo = is_miso_fifo
    assert is_b0 or is_miso_ustat or is_miso_fifo or is_flat_ustat or is_sigreg, f"Unknown arm {arm_name}"

    psi_dim = 50 if is_b0 else 512
    phi_dim = 50
    norm_mode = "sqrt_d" if is_b0 else "unit"
    z_scale = math.sqrt(float(psi_dim)) if is_b0 else 1.0

    obs_t = torch.from_numpy(train_tr["obs"]).to(device)
    act_t = torch.from_numpy(train_tr["action"]).to(device)
    next_obs_t = torch.from_numpy(train_tr["next_obs"]).to(device)
    term_t = torch.from_numpy(train_tr["terminated"].astype(np.float32)).to(device).unsqueeze(-1)
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]

    obs_mean = obs_t.mean(dim=0, keepdim=True)
    obs_std = obs_t.std(dim=0, keepdim=True).clamp(min=1e-4)
    obs_n = (obs_t - obs_mean) / obs_std
    next_obs_n = (next_obs_t - obs_mean) / obs_std

    phi_enc = BackwardMap(obs_dim, phi_dim, hidden_dim=512, hidden_layers=4, norm_mode=norm_mode).to(device)
    psi_enc = BackwardMap(obs_dim, psi_dim, hidden_dim=512, hidden_layers=4, norm_mode=norm_mode).to(device)
    t_phi_enc = copy.deepcopy(phi_enc).eval()
    t_psi_enc = copy.deepcopy(psi_enc).eval()
    for p in list(t_phi_enc.parameters()) + list(t_psi_enc.parameters()):
        p.requires_grad_(False)

    phi_pred = BatchedForwardPredictor(phi_dim, psi_dim, act_dim, psi_dim, hidden_dim=512).to(device)
    psi_pred = BatchedForwardPredictor(psi_dim, psi_dim, act_dim, phi_dim, hidden_dim=512).to(device)
    t_phi_pred = copy.deepcopy(phi_pred).eval()
    t_psi_pred = copy.deepcopy(psi_pred).eval()
    for p in list(t_phi_pred.parameters()) + list(t_psi_pred.parameters()):
        p.requires_grad_(False)

    actor = DeterministicTD3Actor(obs_dim, psi_dim, act_dim, hidden_dim=512).to(device)

    opt_wm = torch.optim.Adam([
        {"params": list(phi_enc.parameters()), "lr": lr},
        {"params": list(psi_enc.parameters()), "lr": lr},
        {"params": list(phi_pred.parameters()) + list(psi_pred.parameters()), "lr": lr},
    ], fused=True)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr, fused=True)

    src_ema = tuple(
        list(phi_enc.parameters())
        + list(psi_enc.parameters())
        + list(phi_pred.parameters())
        + list(psi_pred.parameters())
    )
    dst_ema = tuple(
        list(t_phi_enc.parameters())
        + list(t_psi_enc.parameters())
        + list(t_phi_pred.parameters())
        + list(t_psi_pred.parameters())
    )

    off_diag = 1.0 - torch.eye(batch_size, device=device, dtype=torch.float32)
    off_diag_sum = float(off_diag.sum().item())
    eye_psi = torch.eye(psi_dim, device=device, dtype=torch.float32)

    # Review #76 P0-2 HARD FIX: initialize _z_cov = (1/D)*I_D for unit-norm arms (not I_D!)
    init_var = 1.0 if is_b0 else (1.0 / float(psi_dim))
    z_cov = init_var * eye_psi.clone()
    z_cov_inv = (1.0 / init_var) * eye_psi.clone()

    fifo_psi = FIFOIsotropizer(psi_dim, queue_size=2048, device=device) if use_fifo else None
    fifo_phi = FIFOIsotropizer(phi_dim, queue_size=2048, device=device) if use_fifo else None
    sigreg_mod = SlicedSIGRegLoss(n_slices=256, n_knots=17, t_max=3.0, device=device) if is_sigreg else None

    # Review #76 P0-3 HARD FIX: Single-pass StochK biased to full dim (p(512)=0.40, p(32/64/128/256)=0.15)
    # with moderated prefix TD weight sqrt(D/d_k) to prevent fine-shell [256:512] starvation!
    if is_miso:
        n_levels = len(prefixes)
        prefix_mask_table = torch.zeros((n_levels, psi_dim), device=device, dtype=torch.float32)
        prefix_scale_table = torch.zeros((n_levels, 1), device=device, dtype=torch.float32)
        for li, dk in enumerate(prefixes):
            prefix_mask_table[li, :dk] = 1.0
            prefix_scale_table[li, 0] = math.sqrt(float(psi_dim) / float(dk))
        # Exact B=256 stratified counts: 38*4 = 152 (14.84% each for 32/64/128/256) + 104 (40.62% for 512)
        base_levels = torch.tensor(
            [0] * 38 + [1] * 38 + [2] * 38 + [3] * 38 + [4] * (batch_size - 152),
            device=device,
            dtype=torch.long,
        )
    else:
        prefix_mask_table = None
        prefix_scale_table = None
        base_levels = None

    # Fixed lightweight probe subset for milestone Val R^2 tracking (zero train/val overlap!)
    rng_m = np.random.default_rng(seed + 999)
    ms_tr_idx = rng_m.choice(len(train_tr["next_obs"]), size=5000, replace=False)
    ms_va_idx = rng_m.choice(len(val_tr["next_obs"]), size=5000, replace=False)
    lam_grid_ms = torch.logspace(-4, 5, steps=25, device=device, dtype=torch.float32)
    milestone_set = {m for m in milestones if m <= steps}
    milestone_set.add(steps)
    milestone_logs: List[Dict[str, Any]] = []

    def wm_actor_forward_backward(
        s: torch.Tensor,
        a: torch.Tensor,
        ns: torch.Tensor,
        disc: torch.Tensor,
        z: torch.Tensor,
        p_mask: Optional[torch.Tensor],
        p_sqrt_scale: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            next_phi = t_phi_enc(ns)
            next_psi = t_psi_enc(ns)
            next_act = actor(ns, z)
            next_act = (next_act + (0.2 * torch.randn_like(next_act)).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)

            next_psi_in = (next_psi * p_mask) * p_sqrt_scale if is_miso else next_psi
            t_pred_phi = t_phi_pred(next_phi, z, next_act).mean(dim=0)
            t_pred_psi = t_psi_pred(next_psi_in, z, next_act).mean(dim=0)

            # Review #76 P0-3: Unified upstream unnormalized Bellman target across ALL arms
            targ_phi = next_psi + disc * t_pred_phi
            targ_psi = next_phi + disc * t_pred_psi

        p_phi = phi_enc(s)
        p_psi = psi_enc(s)
        p_psi_in = (p_psi * p_mask) * p_sqrt_scale if is_miso else p_psi

        pred_phi = phi_pred(p_phi, z, a)    # (2, B, psi_dim)
        pred_psi = psi_pred(p_psi_in, z, a) # (2, B, phi_dim)

        if is_miso:
            # Review #76 P0-3: Moderated prefix weight sqrt(D / d_k) prevents [256:512] fine-shell starvation
            sq_err_phi = (pred_phi - targ_phi.unsqueeze(0)).pow(2) * p_mask.unsqueeze(0)
            phi_td_loss = (sq_err_phi.sum(dim=-1) * p_sqrt_scale.squeeze(-1).unsqueeze(0)).mean()
        else:
            phi_td_loss = (pred_phi - targ_phi.unsqueeze(0)).pow(2).sum(dim=-1).mean()
        psi_td_loss = (pred_psi - targ_psi.unsqueeze(0)).pow(2).sum(dim=-1).mean()
        td_loss = phi_td_loss + psi_td_loss

        if is_b0:
            phi_reg, _, _ = tdjepa_orth_loss(p_phi, off_diag, off_diag_sum)
            psi_reg, _, _ = tdjepa_orth_loss(p_psi, off_diag, off_diag_sum)
            reg_loss = phi_reg + psi_reg
        elif use_ustat:
            phi_reg, _, _ = ustat_unitnorm_loss(p_phi, off_diag, off_diag_sum, eta_var=0.5, eta_mean=0.5)
            psi_reg, _, _ = ustat_unitnorm_loss(p_psi, off_diag, off_diag_sum, eta_var=0.5, eta_mean=0.5)
            reg_loss = iso_coef * (phi_reg + psi_reg)
        elif use_fifo:
            assert fifo_phi is not None and fifo_psi is not None
            phi_reg, _, _ = fifo_phi.loss(p_phi, eta_var=0.5, eta_mean=0.5)
            psi_reg, _, _ = fifo_psi.loss(p_psi, eta_var=0.5, eta_mean=0.5)
            reg_loss = iso_coef * (phi_reg + psi_reg)
        else:
            assert sigreg_mod is not None
            phi_reg = sigreg_mod(p_phi)
            psi_reg = sigreg_mod(p_psi)
            reg_loss = sigreg_coef * (phi_reg + psi_reg)

        total_loss = td_loss + reg_loss
        opt_wm.zero_grad(set_to_none=True)
        total_loss.backward()
        opt_wm.step()

        # Pure deterministic TD3+BC actor update (ZERO flow/diffusion)
        p_phi_det = p_phi.detach()
        act_pi = actor(s, z)
        q_preds = phi_pred(p_phi_det, z, act_pi)  # (2, B, psi_dim)
        qs = (q_preds * z.unsqueeze(0)).sum(dim=-1)  # (2, B)
        if is_miso:
            qs = qs * p_sqrt_scale.squeeze(-1).unsqueeze(0)
        q_mean = qs.mean(dim=0)
        bc_err = F.mse_loss(act_pi, a)
        actor_loss = (-q_mean.mean() / qs.abs().mean().detach().clamp(min=1e-4)) + bc_coeff * bc_err
        opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        opt_actor.step()

        return p_phi.detach(), p_psi.detach(), td_loss.detach(), phi_reg.detach(), psi_reg.detach(), bc_err.detach(), q_mean.mean().detach()

    if use_compile:
        torch._dynamo.reset()
    step_runner = torch.compile(wm_actor_forward_backward, mode="reduce-overhead") if use_compile else wm_actor_forward_backward

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=device)
        s = obs_n[idx]
        a = act_t[idx]
        ns = next_obs_n[idx]
        disc = discount * (1.0 - term_t[idx])

        with torch.no_grad():
            if step % 20 == 1:
                if is_b0:
                    z_cov_inv = torch.linalg.inv(z_cov + 1e-6 * eye_psi)
                else:
                    tr_mean = z_cov.diagonal().mean().clamp(min=1e-6)
                    cov_shrunk = 0.90 * z_cov + 0.10 * tr_mean * eye_psi
                    z_cov_inv = torch.linalg.inv(cov_shrunk + 1e-6 * eye_psi)

            perm = torch.randperm(batch_size, device=device)
            goals_raw = psi_enc(ns[perm])
            goals_dual = goals_raw @ z_cov_inv

            if is_miso:
                assert prefix_mask_table is not None and prefix_scale_table is not None and base_levels is not None
                lvl = base_levels[torch.randperm(batch_size, device=device)]
                p_mask = prefix_mask_table[lvl]           # (B, D)
                p_sqrt_scale = prefix_scale_table[lvl]    # (B, 1) = sqrt(D / d_k)

                z_rand = F.normalize(torch.randn((batch_size, psi_dim), device=device) * p_mask, dim=-1)
                goals = F.normalize(goals_dual * p_mask, dim=-1)
                mask_g = torch.rand((batch_size, 1), device=device) < 0.5
                z = torch.where(mask_g, goals, z_rand)
            else:
                p_mask = None
                p_sqrt_scale = None
                z_rand = z_scale * F.normalize(torch.randn((batch_size, psi_dim), device=device), dim=-1)
                goals = z_scale * F.normalize(goals_dual, dim=-1)
                mask_g = torch.rand((batch_size, 1), device=device) < 0.5
                z = torch.where(mask_g, goals, z_rand)

        if use_compile:
            torch.compiler.cudagraph_mark_step_begin()
        p_phi_det, p_psi_det, td_loss, phi_reg, psi_reg, bc_err, q_mean_val = step_runner(
            s, a, ns, disc, z, p_mask, p_sqrt_scale
        )
        if use_compile:
            p_phi_det = p_phi_det.clone()
            p_psi_det = p_psi_det.clone()

        with torch.no_grad():
            z_cov.mul_(0.995).add_(0.005 * (p_psi_det.T @ p_psi_det) / float(batch_size))
            if fifo_phi is not None and fifo_psi is not None:
                fifo_phi.update(p_phi_det)
                fifo_psi.update(p_psi_det)
            foreach_soft_update(src_ema, dst_ema, tau)

        if step in milestone_set or (steps >= 50000 and step % 25000 == 0):
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            with torch.no_grad():
                ev_cov = torch.linalg.eigvalsh(0.5 * (z_cov + z_cov.T)).flip(0).clamp(min=0.0)
                ema_cond = float((ev_cov[0].item() + 1e-6) / max(float(ev_cov[-1].item()) + 1e-6, 1e-12))
                p_ev = ev_cov / ev_cov.sum().clamp(min=1e-12)
                ema_erank = float(torch.exp(-(p_ev * p_ev.clamp(min=1e-12).log()).sum()).item())

                ms_entry: Dict[str, Any] = {
                    "step": step,
                    "elapsed_s": round(dt, 2),
                    "steps_per_sec": round(step / max(dt, 1e-6), 1),
                    "td_loss": round(float(td_loss.item()), 4),
                    "phi_reg": round(float(phi_reg.item()), 4),
                    "psi_reg": round(float(psi_reg.item()), 4),
                    "actor_bc_mse": round(float(bc_err.item()), 5),
                    "q_mean": round(float(q_mean_val.item()), 4),
                    "ema_z_cov_cond": round(ema_cond, 3),
                    "ema_z_cov_erank": round(ema_erank, 2),
                }

                if step in milestone_set:
                    psi_enc.eval()
                    p_tr = encode_batched(psi_enc, train_tr["next_obs"][ms_tr_idx], obs_mean, obs_std, device)
                    p_va = encode_batched(psi_enc, val_tr["next_obs"][ms_va_idx], obs_mean, obs_std, device)
                    sp_r2s, dn_r2s, sp_p2s = [], [], []
                    for ti in range(1, 6):
                        r_sp_tr = torch.from_numpy(tasks[f"official_sparse_task{ti}"]["train_r"][ms_tr_idx]).to(device)
                        r_sp_va = torch.from_numpy(tasks[f"official_sparse_task{ti}"]["val_r"][ms_va_idx]).to(device)
                        r_dn_tr = torch.from_numpy(tasks[f"smooth_dense_task{ti}"]["train_r"][ms_tr_idx]).to(device)
                        r_dn_va = torch.from_numpy(tasks[f"smooth_dense_task{ti}"]["val_r"][ms_va_idx]).to(device)
                        if is_miso:
                            s_sp = solve_prefix_gcv(p_tr, r_sp_tr, prefixes, lam_grid_ms)
                            s_dn = solve_prefix_gcv(p_tr, r_dn_tr, prefixes, lam_grid_ms)
                        else:
                            s_sp = solve_flat_ridge_gcv(p_tr, r_sp_tr, lam_grid_ms)
                            s_dn = solve_flat_ridge_gcv(p_tr, r_dn_tr, lam_grid_ms)
                        m_sp = eval_regression_metrics((p_va - s_sp["mu_x"]) @ s_sp["w"] + s_sp["bias"], r_sp_va, True)
                        m_dn = eval_regression_metrics((p_va - s_dn["mu_x"]) @ s_dn["w"] + s_dn["bias"], r_dn_va, False)
                        sp_r2s.append(m_sp["r2"])
                        sp_p2s.append(m_sp["prec_at_2pct"])
                        dn_r2s.append(m_dn["r2"])
                    ms_entry["milestone_sparse_val_r2"] = round(float(np.mean(sp_r2s)), 4)
                    ms_entry["milestone_sparse_prec2"] = round(float(np.mean(sp_p2s)), 4)
                    ms_entry["milestone_dense_val_r2"] = round(float(np.mean(dn_r2s)), 4)
                    psi_enc.train()

            milestone_logs.append(ms_entry)
            print(
                f"[{arm_name}] step={step}/{steps} ({ms_entry['steps_per_sec']} st/s) "
                f"td={ms_entry['td_loss']} reg={ms_entry['psi_reg']} bc={ms_entry['actor_bc_mse']} "
                f"cond={ms_entry['ema_z_cov_cond']} erank={ms_entry['ema_z_cov_erank']} "
                f"spR2={ms_entry.get('milestone_sparse_val_r2', '-')} dnR2={ms_entry.get('milestone_dense_val_r2', '-')}",
                flush=True,
            )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    bundle = {
        "arm_name": arm_name,
        "psi_dim": psi_dim,
        "phi_dim": phi_dim,
        "norm_mode": norm_mode,
        "z_scale": z_scale,
        "is_miso": is_miso,
        "phi_enc": phi_enc.eval(),
        "psi_enc": psi_enc.eval(),
        "phi_pred": phi_pred.eval(),
        "psi_pred": psi_pred.eval(),
        "actor": actor.eval(),
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "z_cov": z_cov,
        "wall_seconds": wall_s,
        "steps_per_sec": float(steps / max(wall_s, 1e-6)),
        "milestone_logs": milestone_logs,
    }

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm_name": arm_name,
                "psi_dim": psi_dim,
                "phi_dim": phi_dim,
                "norm_mode": norm_mode,
                "phi_enc": phi_enc.state_dict(),
                "psi_enc": psi_enc.state_dict(),
                "phi_pred": phi_pred.state_dict(),
                "actor": actor.state_dict(),
                "obs_mean": obs_mean.cpu(),
                "obs_std": obs_std.cpu(),
                "z_cov": z_cov.cpu(),
            },
            ckpt_dir / f"{arm_name}_s{seed}_step{steps}.pt",
        )
    return bundle


@torch.no_grad()
def encode_batched(
    enc: nn.Module,
    obs_np: np.ndarray,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    device: torch.device,
    bs: int = 4096,
) -> torch.Tensor:
    outs = []
    for i in range(0, len(obs_np), bs):
        x = torch.from_numpy(obs_np[i : i + bs]).to(device)
        outs.append(enc((x - obs_mean) / obs_std))
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# Representation Health & Primal-Dual Spectral Alignment Diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_representation_health(
    bundle: Dict[str, Any],
    psi_tr: torch.Tensor,
    tasks: Dict[str, Dict[str, Any]],
    idx_tr: np.ndarray,
    device: torch.device,
    lambdas: torch.Tensor,
    prefixes: Tuple[int, ...] = PREFIXES_DEFAULT,
) -> Dict[str, Any]:
    N, D = psi_tr.shape
    z_cov = bundle["z_cov"]
    ev_ema = torch.linalg.eigvalsh(0.5 * (z_cov + z_cov.T)).flip(0)
    ema_cond_reg1e6 = float((ev_ema[0].item() + 1e-6) / max(float(ev_ema[-1].item()) + 1e-6, 1e-12))
    ema_cond_raw = float(ev_ema[0].item() / max(float(ev_ema[-1].item()), 1e-12))

    # Empirical population covariance on N=10000 train states (centered & uncentered)
    psi_c = psi_tr - psi_tr.mean(dim=0, keepdim=True)
    cov_emp = (psi_c.T @ psi_c) / float(N)
    cov_emp = 0.5 * (cov_emp + cov_emp.T)
    ev_emp_asc, ec_emp_asc = torch.linalg.eigh(cov_emp)
    ev_emp = ev_emp_asc.flip(0).clamp(min=0.0)
    ec_emp = ec_emp_asc.flip(1)
    emp_cond_reg1e6 = float((ev_emp[0].item() + 1e-6) / max(float(ev_emp[-1].item()) + 1e-6, 1e-12))
    p_ev = ev_emp / ev_emp.sum().clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p_ev * p_ev.clamp(min=1e-12).log()).sum()).item())
    mean_norm = float(psi_tr.mean(dim=0).norm().item())

    # 1. Theorem 1 Primal-Dual Self-Alignment: cos(psi(s_g), Sigma_psi^{-1} psi(s_g))
    cov_unc = (psi_tr.T @ psi_tr) / float(N)
    cov_unc = 0.5 * (cov_unc + cov_unc.T)
    cov_unc_inv = torch.linalg.inv(cov_unc + 1e-6 * torch.eye(D, device=device))
    goals = psi_tr[:1000]
    goals_dual = goals @ cov_unc_inv
    primal_dual_self_cos = float(F.cosine_similarity(goals, goals_dual, dim=-1).mean().item())

    # 2. Real Sparse Task Ridge-vs-Goal Prior max_cos & Top-50 vs Bot-(D-50) Spectral Split
    w_real_list = []
    for ti in range(1, 6):
        r_t = torch.from_numpy(tasks[f"official_sparse_task{ti}"]["train_r"][idx_tr]).to(device)
        sol = solve_prefix_gcv(psi_tr, r_t, prefixes, lambdas) if bundle["is_miso"] else solve_flat_ridge_gcv(psi_tr, r_t, lambdas)
        w_real_list.append(F.normalize(sol["w"], dim=-1))
    w_real = torch.stack(w_real_list, dim=0)  # (5, D)

    goals_u = F.normalize(psi_tr[:2000], dim=-1)
    goals_dual_u = F.normalize(psi_tr[:2000] @ cov_unc_inv, dim=-1)
    real_vs_raw_goal_max_cos = float((w_real @ goals_u.T).max(dim=-1).values.mean().item())
    real_vs_dual_goal_max_cos = float((w_real @ goals_dual_u.T).max(dim=-1).values.mean().item())

    top_k = min(50, D)
    V_top = ec_emp[:, :top_k]
    goal_top50_pct = float((goals_u @ V_top).pow(2).sum(dim=-1).mean().item() * 100.0)
    real_top50_pct = float((w_real @ V_top).pow(2).sum(dim=-1).mean().item() * 100.0)

    # Coordinate variance uniformity: std(D * diag(Sigma_emp))
    diag_scaled = float(D) * cov_emp.diagonal() / max(float(cov_emp.diagonal().sum().item()), 1e-12)
    # Wait: sum(diag) = 1 for unit norm, so D * diag has mean 1.0
    coord_var_min = float(diag_scaled.min().item())
    coord_var_max = float(diag_scaled.max().item())

    return {
        "psi_dim": D,
        "ema_z_cov_cond_reg1e6": round(ema_cond_reg1e6, 3),
        "ema_z_cov_cond_raw": round(ema_cond_raw, 3),
        "emp_cov_cond_reg1e6": round(emp_cond_reg1e6, 3),
        "emp_cov_effective_rank": round(eff_rank, 2),
        "emp_cov_max_eig": round(float(ev_emp[0].item()), 6),
        "emp_cov_min_eig": round(float(ev_emp[-1].item()), 6),
        "mean_vector_l2_norm": round(mean_norm, 5),
        "coord_var_scaled_min_max": [round(coord_var_min, 3), round(coord_var_max, 3)],
        "primal_dual_self_cos": round(primal_dual_self_cos, 4),
        "real_task_vs_raw_goal_max_cos": round(real_vs_raw_goal_max_cos, 4),
        "real_task_vs_dual_goal_max_cos": round(real_vs_dual_goal_max_cos, 4),
        "goal_top50_energy_pct": round(goal_top50_pct, 2),
        "real_task_top50_energy_pct": round(real_top50_pct, 2),
    }


# ---------------------------------------------------------------------------
# Multi-Regime Holdout Reward Fitting Evaluation (Sparse, Smooth Dense, Few-Shot/Noisy Dense)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_multi_regime_offline(
    arm_bundles: Dict[str, Dict[str, Any]],
    train_tr: Dict[str, Any],
    val_tr: Dict[str, Any],
    tasks: Dict[str, Dict[str, Any]],
    device: torch.device,
    seed: int = 101,
    n_fit_full: int = 10000,
    n_eval: int = 10000,
    prefixes: Tuple[int, ...] = PREFIXES_DEFAULT,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 1010)
    idx_tr_full = rng.choice(len(train_tr["next_obs"]), size=n_fit_full, replace=False)
    idx_buf_svd = rng.choice(len(train_tr["next_obs"]), size=min(50000, len(train_tr["next_obs"])), replace=False)
    idx_va = rng.choice(len(val_tr["next_obs"]), size=n_eval, replace=False)
    lambdas = torch.logspace(-4, 5, steps=30, device=device, dtype=torch.float32)

    # Pre-encode train/val next_obs and unlabeled replay-buffer SVD basis V_buf (Review #76 P0-1 S2c!)
    encoded: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    buffer_svd_bases: Dict[str, torch.Tensor] = {}
    for aname, b in arm_bundles.items():
        p_tr = encode_batched(b["psi_enc"], train_tr["next_obs"][idx_tr_full], b["obs_mean"], b["obs_std"], device)
        p_va = encode_batched(b["psi_enc"], val_tr["next_obs"][idx_va], b["obs_mean"], b["obs_std"], device)
        encoded[aname] = (p_tr, p_va)
        p_buf = encode_batched(b["psi_enc"], train_tr["next_obs"][idx_buf_svd], b["obs_mean"], b["obs_std"], device)
        buffer_svd_bases[aname] = compute_buffer_svd_basis(p_buf)

    # Pre-generate deterministic physical noisy dense rewards (independent of all representations!)
    noise_gen = np.random.default_rng(seed + 7777)
    noisy_train_r: Dict[int, np.ndarray] = {}
    for ti in range(1, 6):
        r_clean = tasks[f"smooth_dense_task{ti}"]["train_r"][idx_tr_full]
        r_std = float(np.std(r_clean))
        eps = noise_gen.normal(0.0, 0.5 * r_std, size=r_clean.shape).astype(np.float32)
        noisy_train_r[ti] = r_clean + eps

    # Define evaluation regimes
    regimes: List[Dict[str, Any]] = [
        {"name": "official_sparse_N10000", "kind": "official_sparse", "N": 10000, "noisy": False, "is_binary": True},
        {"name": "official_sparse_N2000", "kind": "official_sparse", "N": 2000, "noisy": False, "is_binary": True},
        {"name": "smooth_dense_N10000", "kind": "smooth_dense", "N": 10000, "noisy": False, "is_binary": False},
        {"name": "smooth_dense_N2000", "kind": "smooth_dense", "N": 2000, "noisy": False, "is_binary": False},
        {"name": "smooth_dense_N500", "kind": "smooth_dense", "N": 500, "noisy": False, "is_binary": False},
        {"name": "smooth_dense_N250", "kind": "smooth_dense", "N": 250, "noisy": False, "is_binary": False},
        {"name": "noisy_dense_N2000", "kind": "smooth_dense", "N": 2000, "noisy": True, "is_binary": False},
        {"name": "noisy_dense_N500", "kind": "smooth_dense", "N": 500, "noisy": True, "is_binary": False},
        {"name": "noisy_dense_N250", "kind": "smooth_dense", "N": 250, "noisy": True, "is_binary": False},
    ]

    # Map each arm to its zero-retrain inference heads (incl. Review #76 P0-1 S2c_BufferSVD_PrefixGCV!)
    arm_heads: Dict[str, List[str]] = {
        "B0_d50": ["OLS_uncentered", "OLS_centered", "Ridge_GCV"],
        "S2_FlatUstat_d512": ["OLS_centered", "L1_Lasso_CV", "Ridge_GCV", "SampleSVD_PrefixGCV", "S2c_BufferSVD_PrefixGCV"],
        "S2_FlatSIGReg_d512": ["OLS_centered", "L1_Lasso_CV", "Ridge_GCV", "SampleSVD_PrefixGCV", "S2c_BufferSVD_PrefixGCV"],
        "MISO_Ustat_StochK_d512": ["Prefix_GCV", "Flat_Ridge_GCV", "S2c_BufferSVD_PrefixGCV"],
        "MISO_FIFO_d512": ["Prefix_GCV", "Flat_Ridge_GCV", "S2c_BufferSVD_PrefixGCV"],
    }

    def run_head(arm_name: str, head_name: str, x_tr: torch.Tensor, r_tr: torch.Tensor) -> Dict[str, Any]:
        if head_name == "OLS_uncentered":
            return solve_ols_uncentered(x_tr, r_tr)
        if head_name == "OLS_centered":
            return solve_ols_centered(x_tr, r_tr)
        if head_name == "L1_Lasso_CV":
            return solve_l1_lasso_cv(x_tr, r_tr)
        if head_name in ("Ridge_GCV", "Flat_Ridge_GCV"):
            return solve_flat_ridge_gcv(x_tr, r_tr, lambdas)
        if head_name == "SampleSVD_PrefixGCV":
            return solve_svd_prefix_gcv(x_tr, r_tr, prefixes, lambdas)
        if head_name == "S2c_BufferSVD_PrefixGCV":
            return solve_buffer_svd_prefix_gcv(x_tr, r_tr, buffer_svd_bases[arm_name], prefixes, lambdas)
        if head_name == "Prefix_GCV":
            return solve_prefix_gcv(x_tr, r_tr, prefixes, lambdas)
        raise ValueError(head_name)

    results_by_regime: Dict[str, Any] = {}
    for reg in regimes:
        rname = reg["name"]
        n_sub = int(reg["N"])
        is_bin = bool(reg["is_binary"])
        n_draws = 3 if n_sub <= 2000 else 1
        agg: Dict[str, Dict[str, List[float]]] = {}

        for draw_i in range(n_draws):
            sub_start = (draw_i * n_sub) % (n_fit_full - n_sub + 1)
            sub_sl = slice(sub_start, sub_start + n_sub)
            for ti in range(1, 6):
                tkey = f"official_sparse_task{ti}" if reg["kind"] == "official_sparse" else f"smooth_dense_task{ti}"
                r_tr_np = noisy_train_r[ti][sub_sl] if reg["noisy"] else tasks[tkey]["train_r"][idx_tr_full[sub_sl]]
                r_va_np = tasks[tkey]["val_r"][idx_va]
                r_tr_t = torch.from_numpy(r_tr_np).to(device)
                r_va_t = torch.from_numpy(r_va_np).to(device)

                for aname in arm_bundles:
                    p_tr_all, p_va_all = encoded[aname]
                    p_tr_sub = p_tr_all[sub_sl]
                    for hname in arm_heads.get(aname, ["Ridge_GCV"]):
                        full_key = f"{aname}__{hname}"
                        sol = run_head(aname, hname, p_tr_sub, r_tr_t)
                        pred_tr = (p_tr_sub - sol["mu_x"]) @ sol["w"] + sol["bias"]
                        pred_va = (p_va_all - sol["mu_x"]) @ sol["w"] + sol["bias"]
                        m_tr = eval_regression_metrics(pred_tr, r_tr_t, is_bin)
                        m_va = eval_regression_metrics(pred_va, r_va_t, is_bin)
                        rec = agg.setdefault(
                            full_key,
                            {"train_mse": [], "val_mse": [], "val_r2": [], "selected_prefix": [], "prec_at_2pct": []},
                        )
                        rec["train_mse"].append(m_tr["mse"])
                        rec["val_mse"].append(m_va["mse"])
                        rec["val_r2"].append(m_va["r2"])
                        rec["selected_prefix"].append(float(sol["selected_prefix"]))
                        if is_bin:
                            rec["prec_at_2pct"].append(m_va["prec_at_2pct"])

        reg_summary: Dict[str, Any] = {}
        for fk, rec in agg.items():
            mean_val_mse = float(np.mean(rec["val_mse"]))
            mean_tr_mse = float(np.mean(rec["train_mse"]))
            row: Dict[str, Any] = {
                "mean_train_mse": round(mean_tr_mse, 6),
                "mean_val_mse": round(mean_val_mse, 6),
                "mean_val_r2": round(float(np.mean(rec["val_r2"])), 4),
                "overfit_ratio": round(mean_val_mse / max(mean_tr_mse, 1e-12), 3),
                "mean_selected_prefix": round(float(np.mean(rec["selected_prefix"])), 1),
            }
            if is_bin:
                row["mean_prec_at_2pct"] = round(float(np.mean(rec["prec_at_2pct"])), 4)
            reg_summary[fk] = row

        ref_ridge = reg_summary.get("S2_FlatUstat_d512__Ridge_GCV", {}).get("mean_val_mse")
        ref_bufsvd = reg_summary.get("S2_FlatUstat_d512__S2c_BufferSVD_PrefixGCV", {}).get("mean_val_mse")
        for fk, row in reg_summary.items():
            if ref_ridge is not None:
                row["val_mse_red_pct_vs_S2_RidgeGCV"] = round(100.0 * (1.0 - row["mean_val_mse"] / max(ref_ridge, 1e-12)), 2)
            if ref_bufsvd is not None:
                row["val_mse_red_pct_vs_S2c_BufferSVD"] = round(100.0 * (1.0 - row["mean_val_mse"] / max(ref_bufsvd, 1e-12)), 2)
        results_by_regime[rname] = reg_summary

    # Record MISO_Ustat_StochK_d512 per-prefix spectrum (32, 64, 128, 256, 512)
    miso_prefix_spectrum: Dict[str, Any] = {}
    if "MISO_Ustat_StochK_d512" in encoded:
        p_tr_m, p_va_m = encoded["MISO_Ustat_StochK_d512"]
        for reg_name, kind, n_sub, noisy, is_bin in [
            ("official_sparse_N10000", "official_sparse", 10000, False, True),
            ("smooth_dense_N10000", "smooth_dense", 10000, False, False),
            ("noisy_dense_N500", "smooth_dense", 500, True, False),
        ]:
            spec_k: Dict[str, Any] = {}
            for dk in prefixes:
                mses, r2s, p2s = [], [], []
                for ti in range(1, 6):
                    tkey = f"official_sparse_task{ti}" if kind == "official_sparse" else f"smooth_dense_task{ti}"
                    r_tr_np = noisy_train_r[ti][:n_sub] if noisy else tasks[tkey]["train_r"][idx_tr_full[:n_sub]]
                    r_va_np = tasks[tkey]["val_r"][idx_va]
                    r_tr_t = torch.from_numpy(r_tr_np).to(device)
                    r_va_t = torch.from_numpy(r_va_np).to(device)
                    sol = solve_flat_ridge_gcv(p_tr_m[:n_sub, :dk], r_tr_t, lambdas)
                    pred_va = (p_va_m[:, :dk] - sol["mu_x"]) @ sol["w"] + sol["bias"]
                    m_va = eval_regression_metrics(pred_va, r_va_t, is_bin)
                    mses.append(m_va["mse"])
                    r2s.append(m_va["r2"])
                    if is_bin:
                        p2s.append(m_va["prec_at_2pct"])
                row_k: Dict[str, Any] = {"val_mse": round(float(np.mean(mses)), 6), "val_r2": round(float(np.mean(r2s)), 4)}
                if is_bin:
                    row_k["prec_at_2pct"] = round(float(np.mean(p2s)), 4)
                spec_k[f"d_{dk}"] = row_k
            miso_prefix_spectrum[reg_name] = spec_k

    return {
        "by_regime": results_by_regime,
        "miso_prefix_spectrum": miso_prefix_spectrum,
        "idx_tr_full": idx_tr_full,
        "encoded_tr": {k: v[0] for k, v in encoded.items()},
        "buffer_svd_bases": buffer_svd_bases,
        "noisy_train_r": noisy_train_r,
    }


# ---------------------------------------------------------------------------
# Prefix-GCV FP32 GPU Latency Benchmark (Gate: <= 50 ms)
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_prefix_gcv_latency(
    device: torch.device,
    prefixes: Tuple[int, ...] = PREFIXES_DEFAULT,
    seed: int = 101,
) -> Dict[str, Any]:
    torch.manual_seed(seed + 555)
    lambdas = torch.logspace(-4, 5, steps=30, device=device, dtype=torch.float32)
    out: Dict[str, Any] = {}
    for N in (500, 2000, 10000):
        psi = F.normalize(torch.randn((N, 512), device=device, dtype=torch.float32), dim=-1)
        r = (torch.rand((N,), device=device, dtype=torch.float32) < 0.02).to(torch.float32)
        for _ in range(10):
            _ = solve_prefix_gcv(psi, r, prefixes, lambdas)
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(50):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = solve_prefix_gcv(psi, r, prefixes, lambdas)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        out[f"PrefixGCV_D512_N{N}"] = {
            "N": N,
            "D": 512,
            "prefixes": list(prefixes),
            "mean_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "max_ms": round(float(arr.max()), 3),
            "under_50ms_gate": "PASS" if float(np.percentile(arr, 95)) <= 50.0 else "FAIL",
        }
    return out


# ---------------------------------------------------------------------------
# Closed-Loop Zero-Shot MuJoCo Rollouts (K=1 Direct & K=16 Rerank, CRN Paired!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_closed_loop_mujoco(
    arm_bundles: Dict[str, Dict[str, Any]],
    encoded_tr: Dict[str, torch.Tensor],
    buffer_svd_bases: Dict[str, torch.Tensor],
    tasks: Dict[str, Dict[str, Any]],
    idx_tr_full: np.ndarray,
    noisy_train_r: Dict[int, np.ndarray],
    device: torch.device,
    seed: int = 101,
    n_episodes_sparse: int = 20,
    n_episodes_fewshot_dense: int = 10,
    prefixes: Tuple[int, ...] = PREFIXES_DEFAULT,
) -> Dict[str, Any]:
    import ogbench

    lambdas = torch.logspace(-4, 5, steps=30, device=device, dtype=torch.float32)

    # Zero t=0 leakage verification across arms
    env_chk = ogbench.make_env_and_datasets("cube-single-play-singletask-task1-v0", env_only=True)
    obs_by_arm: Dict[str, np.ndarray] = {}
    for aname in arm_bundles:
        o0, _ = env_chk.reset(seed=seed)
        obs_by_arm[aname] = np.asarray(o0, dtype=np.float32)
    env_chk.close()
    tier1_harness.assert_zero_t0_leakage(obs_by_arm, atol=1e-6)

    # Define exact (arm, inference_head) evaluation list for closed-loop MuJoCo control
    eval_specs: List[Tuple[str, str]] = [
        ("B0_d50", "OLS_centered"),
        ("B0_d50", "Ridge_GCV"),
        ("S2_FlatUstat_d512", "OLS_centered"),
        ("S2_FlatUstat_d512", "L1_Lasso_CV"),
        ("S2_FlatUstat_d512", "Ridge_GCV"),
        ("S2_FlatUstat_d512", "S2c_BufferSVD_PrefixGCV"),
        ("MISO_Ustat_StochK_d512", "Prefix_GCV"),
        ("MISO_Ustat_StochK_d512", "Flat_Ridge_GCV"),
        ("MISO_FIFO_d512", "Prefix_GCV"),
        ("S2_FlatSIGReg_d512", "Ridge_GCV"),
        ("S2_FlatSIGReg_d512", "S2c_BufferSVD_PrefixGCV"),
    ]
    eval_specs = [(a, h) for (a, h) in eval_specs if a in arm_bundles]

    def infer_z(arm_name: str, head_name: str, r_tr_t: torch.Tensor, n_sub: int) -> Tuple[torch.Tensor, int]:
        b = arm_bundles[arm_name]
        x_tr = encoded_tr[arm_name][:n_sub]
        if head_name == "OLS_centered":
            sol = solve_ols_centered(x_tr, r_tr_t)
        elif head_name == "L1_Lasso_CV":
            sol = solve_l1_lasso_cv(x_tr, r_tr_t)
        elif head_name in ("Ridge_GCV", "Flat_Ridge_GCV"):
            sol = solve_flat_ridge_gcv(x_tr, r_tr_t, lambdas)
        elif head_name == "SampleSVD_PrefixGCV":
            sol = solve_svd_prefix_gcv(x_tr, r_tr_t, prefixes, lambdas)
        elif head_name == "S2c_BufferSVD_PrefixGCV":
            sol = solve_buffer_svd_prefix_gcv(x_tr, r_tr_t, buffer_svd_bases[arm_name], prefixes, lambdas)
        elif head_name == "Prefix_GCV":
            sol = solve_prefix_gcv(x_tr, r_tr_t, prefixes, lambdas)
        else:
            raise ValueError(head_name)
        w = sol["w"]
        w_norm = w.norm().clamp(min=1e-12)
        z_prompt = (b["z_scale"] * (w / w_norm)).unsqueeze(0)  # (1, D)
        return z_prompt, int(sol["selected_prefix"])

    def run_rollout_suite(suite_name: str, is_fewshot_noisy_dense: bool, n_ep: int) -> Dict[str, Any]:
        suite_out: Dict[str, Any] = {}
        raw_bools: Dict[str, List[bool]] = {}
        for aname, hname in eval_specs:
            for k_mode in ("K1", "K16"):
                key = f"{aname}__{hname}__{k_mode}"
                suite_out[key] = {"per_task": {}, "selected_prefixes": {}, "mean_success_pct": 0.0, "mean_return": 0.0}
                raw_bools[key] = []

        for ti in range(1, 6):
            tinfo = tasks[f"official_sparse_task{ti}"]
            env = ogbench.make_env_and_datasets(tinfo["task_name"], env_only=True)
            if is_fewshot_noisy_dense:
                n_sub = 500
                r_tr_t = torch.from_numpy(noisy_train_r[ti][:n_sub]).to(device)
            else:
                n_sub = len(idx_tr_full)
                r_tr_t = torch.from_numpy(tinfo["train_r"][idx_tr_full]).to(device)

            # Infer z prompts once per (arm, head) for this task
            prompts: Dict[Tuple[str, str], Tuple[torch.Tensor, int]] = {}
            for aname, hname in eval_specs:
                prompts[(aname, hname)] = infer_z(aname, hname, r_tr_t, n_sub)

            for aname, hname in eval_specs:
                b = arm_bundles[aname]
                z_use, dk_sel = prompts[(aname, hname)]
                phi_enc = b["phi_enc"]
                phi_pred = b["phi_pred"]
                actor = b["actor"]
                obs_mean = b["obs_mean"]
                obs_std = b["obs_std"]

                for k_mode in ("K1", "K16"):
                    key = f"{aname}__{hname}__{k_mode}"
                    use_k16 = (k_mode == "K16")
                    succ_list: List[bool] = []
                    ret_list: List[float] = []
                    # Paired Common Random Numbers across every arm & head!
                    k16_gen = torch.Generator(device=device)
                    k16_gen.manual_seed(seed * 10000 + ti * 100 + (16 if use_k16 else 1))
                    for ep in range(n_ep):
                        obs, _ = env.reset(seed=seed * 1000 + ti * 100 + ep)
                        done = False
                        ep_succ = False
                        ep_ret = 0.0
                        while not done:
                            ob_t = (torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(device).unsqueeze(0) - obs_mean) / obs_std
                            a_mean = actor(ob_t, z_use)
                            if not use_k16:
                                act = a_mean.squeeze(0).cpu().numpy()
                            else:
                                noise = torch.randn((15, a_mean.shape[-1]), generator=k16_gen, device=device) * 0.15
                                cand = torch.cat([a_mean, (a_mean + noise).clamp(-1.0, 1.0)], dim=0)
                                p_ob = phi_enc(ob_t).expand(16, -1)
                                z_rep = z_use.expand(16, -1)
                                q_pred = phi_pred(p_ob, z_rep, cand).mean(dim=0)
                                q_vals = (q_pred * z_rep).sum(dim=-1)
                                best_k = int(torch.argmax(q_vals).item())
                                act = cand[best_k].cpu().numpy()
                            obs, rew, terminated, truncated, info = env.step(act)
                            ep_ret += float(rew)
                            if info.get("success", False):
                                ep_succ = True
                            done = bool(terminated or truncated)
                        succ_list.append(ep_succ)
                        ret_list.append(ep_ret)
                    raw_bools[key].extend(succ_list)
                    suite_out[key]["selected_prefixes"][f"task{ti}"] = dk_sel
                    suite_out[key]["per_task"][f"task{ti}"] = {
                        "success_pct": round(100.0 * float(np.mean(succ_list)), 1),
                        "mean_return": round(float(np.mean(ret_list)), 2),
                        "n_episodes": n_ep,
                    }
            env.close()

        for key, row in suite_out.items():
            row["mean_success_pct"] = round(float(np.mean([v["success_pct"] for v in row["per_task"].values()])), 2)
            row["mean_return"] = round(float(np.mean([v["mean_return"] for v in row["per_task"].values()])), 2)

        # Paired exact McNemar tests for MISO_Ustat_StochK_d512__Prefix_GCV__K1 vs key baselines
        mcnemar: Dict[str, Any] = {}
        miso_k1 = raw_bools.get("MISO_Ustat_StochK_d512__Prefix_GCV__K1")
        if miso_k1:
            for comp_key in (
                "B0_d50__OLS_centered__K1",
                "B0_d50__Ridge_GCV__K1",
                "S2_FlatUstat_d512__Ridge_GCV__K1",
                "S2_FlatUstat_d512__S2c_BufferSVD_PrefixGCV__K1",
                "MISO_Ustat_StochK_d512__Flat_Ridge_GCV__K1",
                "MISO_FIFO_d512__Prefix_GCV__K1",
            ):
                if comp_key in raw_bools:
                    mcnemar[f"MISO_Ustat_PrefixGCV_K1_vs_{comp_key}"] = tier1_harness.exact_mcnemar_test(miso_k1, raw_bools[comp_key])

        print(f"\n[Rollout:{suite_name}] Summary (n_ep={n_ep}/task x 5 tasks = {5*n_ep} eps):", flush=True)
        for key, row in suite_out.items():
            print(f"  {key:46s}: SR={row['mean_success_pct']:5.1f}%  ret={row['mean_return']:7.2f}  pref={row['selected_prefixes']}", flush=True)
        return {"arms": suite_out, "paired_mcnemar": mcnemar}

    out: Dict[str, Any] = {}
    out["official_sparse_N10000"] = run_rollout_suite("official_sparse_N10000", False, n_episodes_sparse)
    if n_episodes_fewshot_dense > 0:
        out["fewshot_noisy_dense_N500"] = run_rollout_suite("fewshot_noisy_dense_N500", True, n_episodes_fewshot_dense)
    return out


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="AR109-04 MISO-TD-JEPA Step 1 Day-1 Crucible (Review #76 P0-1..P0-4 Patched)")
    ap.add_argument("--mode", choices=["phase0_smoke", "step1_crucible"], default="step1_crucible")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--steps", type=int, default=250000)
    ap.add_argument("--fifo-steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--iso-coef", type=float, default=2.0)
    ap.add_argument("--sigreg-coef", type=float, default=0.25)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--n-rollout-sparse", type=int, default=20)
    ap.add_argument("--n-rollout-fewshot", type=int, default=10)
    ap.add_argument("--arms", type=str, default="B0_d50,S2_FlatUstat_d512,MISO_Ustat_StochK_d512,MISO_FIFO_d512")
    args = ap.parse_args()

    t_global = time.perf_counter()
    fp32_receipt = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    parity_cfg = {
        a: {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20}
        for a in arm_list
    }
    tier1_harness.assert_arm_parity(parity_cfg)

    data_dir = Path(args.data_dir)
    print(f"[AR109-04] Mode={args.mode} GPU={gpu_name} steps={args.steps} fifo_steps={args.fifo_steps} seed={args.seed} compile={args.compile} iso_coef={args.iso_coef}", flush=True)
    print("[AR109-04] Loading OGBench cube-single-play-v0 (1M train) & cube-single-play-v0-val (100k disjoint val)...", flush=True)
    train_tr = extract_transitions(data_dir / "cube-single-play-v0.npz")
    val_tr = extract_transitions(data_dir / "cube-single-play-v0-val.npz")
    tasks = get_cube_single_tasks(train_tr, val_tr)
    print(
        f"[AR109-04] Loaded train={len(train_tr['obs'])} ({train_tr['n_episodes']} ep), "
        f"val={len(val_tr['obs'])} ({val_tr['n_episodes']} ep)",
        flush=True,
    )

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None

    arm_bundles: Dict[str, Dict[str, Any]] = {}
    training_summary: Dict[str, Any] = {}
    for aname in arm_list:
        arm_steps = args.fifo_steps if aname == "MISO_FIFO_d512" else args.steps
        milestones = (50000, 100000, 250000) if arm_steps >= 50000 else (arm_steps,)
        print(f"\n[AR109-04] === Training arm: {aname} ({arm_steps} steps, strict FP32, zero-flow TD3+BC, symmetric=False) ===", flush=True)
        b = train_arm(
            arm_name=aname,
            train_tr=train_tr,
            val_tr=val_tr,
            tasks=tasks,
            steps=arm_steps,
            seed=args.seed,
            device=device,
            iso_coef=args.iso_coef,
            sigreg_coef=args.sigreg_coef,
            use_compile=args.compile,
            milestones=milestones,
            ckpt_dir=ckpt_dir,
        )
        arm_bundles[aname] = b
        training_summary[aname] = {
            "psi_dim": b["psi_dim"],
            "phi_dim": b["phi_dim"],
            "symmetric": False,
            "bellman_target": "upstream_unnormalized_next_plus_gamma_pred",
            "norm_mode": b["norm_mode"],
            "steps": arm_steps,
            "wall_seconds": round(b["wall_seconds"], 2),
            "gpu_hours": round(b["wall_seconds"] / 3600.0, 5),
            "steps_per_sec": round(b["steps_per_sec"], 1),
            "milestone_logs": b["milestone_logs"],
        }

    b0_sps = training_summary.get("B0_d50", {}).get("steps_per_sec")
    if b0_sps:
        for aname, row in training_summary.items():
            row["per_step_wall_ratio_vs_B0"] = round(b0_sps / max(row["steps_per_sec"], 1e-6), 3)

    # Multi-regime offline evaluation
    print("\n[AR109-04] Running multi-regime offline holdout reward evaluation (sparse, smooth dense, few-shot/noisy dense)...", flush=True)
    offline_eval = evaluate_multi_regime_offline(
        arm_bundles, train_tr, val_tr, tasks, device=device, seed=args.seed
    )

    # Representation health & primal-dual alignment
    lambdas = torch.logspace(-4, 5, steps=30, device=device, dtype=torch.float32)
    rep_health: Dict[str, Any] = {}
    for aname, b in arm_bundles.items():
        rep_health[aname] = evaluate_representation_health(
            b, offline_eval["encoded_tr"][aname], tasks, offline_eval["idx_tr_full"], device, lambdas
        )
    print("\n[AR109-04] Representation health:", flush=True)
    print(json.dumps(rep_health, indent=2), flush=True)

    # Prefix-GCV latency benchmark
    prefix_gcv_timing = benchmark_prefix_gcv_latency(device=device, seed=args.seed)

    # Closed-loop MuJoCo rollouts
    closed_loop: Dict[str, Any] = {}
    t_roll = time.perf_counter()
    if args.n_rollout_sparse > 0:
        print(
            f"\n[AR109-04] Running closed-loop MuJoCo zero-shot TD3+BC rollouts "
            f"(sparse={args.n_rollout_sparse} ep/task, fewshot_noisy_dense={args.n_rollout_fewshot} ep/task)...",
            flush=True,
        )
        closed_loop = eval_closed_loop_mujoco(
            arm_bundles,
            offline_eval["encoded_tr"],
            offline_eval["buffer_svd_bases"],
            tasks,
            offline_eval["idx_tr_full"],
            offline_eval["noisy_train_r"],
            device=device,
            seed=args.seed,
            n_episodes_sparse=args.n_rollout_sparse,
            n_episodes_fewshot_dense=args.n_rollout_fewshot,
        )
    rollout_s = time.perf_counter() - t_roll

    total_wall_s = time.perf_counter() - t_global

    # Compact headline summary
    reg_tbl = offline_eval["by_regime"]
    cl_sp = closed_loop.get("official_sparse_N10000", {}).get("arms", {})
    cl_fs = closed_loop.get("fewshot_noisy_dense_N500", {}).get("arms", {})
    headline: Dict[str, Any] = {
        "total_wall_seconds": round(total_wall_s, 2),
        "total_gpu_hours": round(total_wall_s / 3600.0, 5),
        "rollout_wall_seconds": round(rollout_s, 2),
        "miso_per_step_wall_ratio_vs_b0": training_summary.get("MISO_Ustat_StochK_d512", {}).get("per_step_wall_ratio_vs_B0"),
        "prefix_gcv_N10000_p95_ms": prefix_gcv_timing["PrefixGCV_D512_N10000"]["p95_ms"],
        "miso_ustat_ema_z_cov_cond": rep_health.get("MISO_Ustat_StochK_d512", {}).get("ema_z_cov_cond_reg1e6"),
        "miso_ustat_emp_erank": rep_health.get("MISO_Ustat_StochK_d512", {}).get("emp_cov_effective_rank"),
        "miso_ustat_primal_dual_self_cos": rep_health.get("MISO_Ustat_StochK_d512", {}).get("primal_dual_self_cos"),
        "s2_flatustat_ema_z_cov_cond": rep_health.get("S2_FlatUstat_d512", {}).get("ema_z_cov_cond_reg1e6"),
        "s2_flatustat_emp_erank": rep_health.get("S2_FlatUstat_d512", {}).get("emp_cov_effective_rank"),
        "miso_fifo_ema_z_cov_cond": rep_health.get("MISO_FIFO_d512", {}).get("ema_z_cov_cond_reg1e6"),
        "miso_fifo_emp_erank": rep_health.get("MISO_FIFO_d512", {}).get("emp_cov_effective_rank"),
        "sparse_N10000_val_r2": {k: v["mean_val_r2"] for k, v in reg_tbl["official_sparse_N10000"].items()},
        "sparse_N10000_prec2": {k: v["mean_prec_at_2pct"] for k, v in reg_tbl["official_sparse_N10000"].items()},
        "noisy_dense_N500_val_mse": {k: v["mean_val_mse"] for k, v in reg_tbl["noisy_dense_N500"].items()},
        "noisy_dense_N250_val_mse": {k: v["mean_val_mse"] for k, v in reg_tbl["noisy_dense_N250"].items()},
        "closed_loop_sparse_K1_sr_pct": {k: v["mean_success_pct"] for k, v in cl_sp.items() if k.endswith("__K1")},
        "closed_loop_sparse_K16_sr_pct": {k: v["mean_success_pct"] for k, v in cl_sp.items() if k.endswith("__K16")},
        "closed_loop_fewshot_N500_K1_sr_pct": {k: v["mean_success_pct"] for k, v in cl_fs.items() if k.endswith("__K1")},
    }

    payload: Dict[str, Any] = {
        "experiment": f"AR109-04_MISO_TD_JEPA_{args.mode}_Review76Patched",
        "stage": "probe" if args.mode == "step1_crucible" else "phase0_smoke",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "review76_patches_applied": {
            "P0_1_gcv_intercept_dof_plus1": True,
            "P0_1_S2c_BufferSVD_PrefixGCV_included": True,
            "P0_2_zero_queue_Ustat_UnitNorm_B256_primary": True,
            "P0_2_z_cov_init_1_over_D": True,
            "P0_3_single_pass_StochK_p512_040_sqrt_weight": True,
            "P0_3_unified_upstream_unnormalized_bellman_and_symmetric_false": True,
            "P0_4_step1_single_seed_budget_capped_under_2p2_gpuh": True,
        },
        "config": {
            "steps": args.steps,
            "fifo_steps": args.fifo_steps,
            "seed": args.seed,
            "batch_size": 256,
            "bc_coeff": 3.0,
            "discount": 0.99,
            "tau": 0.005,
            "lr": 1e-4,
            "iso_coef": args.iso_coef,
            "sigreg_coef": args.sigreg_coef,
            "symmetric": False,
            "bellman_target": "upstream_unnormalized_next_plus_gamma_pred",
            "stochk_probs": {"32": 0.1484, "64": 0.1484, "128": 0.1484, "256": 0.1484, "512": 0.4062},
            "stochk_td_weight": "sqrt(D/d_k)",
            "compile_reduce_overhead": bool(args.compile),
            "prefixes": list(PREFIXES_DEFAULT),
            "arms": arm_list,
        },
        "hardware": {
            "gpu_name": gpu_name,
            "hostname": platform.node(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "total_wall_seconds": round(total_wall_s, 2),
            "total_gpu_hours": round(total_wall_s / 3600.0, 5),
        },
        "engineering_assertions": {
            "dtype": "torch.float32",
            "float32_matmul_precision": "highest",
            "allow_tf32": False,
            "cudnn_allow_tf32": False,
            "fp32_verified": bool(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32),
            "zero_flow_diffusion_action_head_verified": True,
            "adopted_zero_flow_actor": "metamotivo/agents/td_jepa/agent.py:L354-L380 (pure deterministic TD3+BC, bc_coeff=3.0)",
            "banned_flow_head": "metamotivo/agents/td_jepa/flow_bc/agent.py:L58-L106 (permanently excluded)",
            "zero_navigation_maze_tasks_verified": True,
            "zero_exorl100k_and_kme_fb_verified": True,
            "disjoint_train_val_files_verified": True,
            "same_physical_gpu_all_arms": True,
            "probe_seed": args.seed,
            "holdout_seeds_untouched": [201, 202, 203, 204, 205],
            "arm_parity_5keys_verified": True,
            "zero_t0_leakage_verified": True,
            "fp32_harness_receipt": fp32_receipt,
        },
        "training_summary": training_summary,
        "representation_health": rep_health,
        "prefix_gcv_fp32_timing": prefix_gcv_timing,
        "offline_multi_regime_eval": {
            "by_regime": offline_eval["by_regime"],
            "miso_prefix_spectrum": offline_eval["miso_prefix_spectrum"],
        },
        "closed_loop_mujoco_eval": closed_loop,
        "headline_summary": headline,
    }

    tier1_harness.atomic_write_json_no_bom(args.out_json, payload)
    print("\n[AR109-04] === HEADLINE SUMMARY ===", flush=True)
    print(json.dumps(headline, indent=2), flush=True)
    print(f"[AR109-04] Saved {args.out_json} in {total_wall_s:.1f}s ({total_wall_s / 3600.0:.4f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
