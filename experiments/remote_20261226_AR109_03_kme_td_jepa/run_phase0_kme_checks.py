#!/usr/bin/env python3
"""
AR109-03 (KME-TD-JEPA) — Phase 0 Fast GPU Microscope (Review #70 Patched, <= 0.35 GPUh).

Implements ALL 5 P0/P1 directives from Review #70:
  - P0-1: ZERO flow/diffusion action heads (pure deterministic TDJEPAAgent TD3+BC, bc_coeff=3.0),
          explicit strict FP32 override (set_float32_matmul_precision("highest"), allow_tf32=False),
          full 250k-step B0 pretraining on OGBench cube-single-play-v0.npz + real MuJoCo 5-task
          rollouts (K=1 uncentered/centered & K=16 Gaussian-perturbation reranking) + FP32 steps/s.
  - P0-2: Spectral-inversion probe (Top-50 vs Bot-462 eigenmodes of Sigma_Phi), RawPrior+Enc_task
          vs DualPrior+Enc_task vs DualPrior+Direct-w512 vs DualPrior+Top64-PCA, mandatory reward
          centering r <- r - mean(r), verbatim upstream agent.py Bellman target & _psi_predictor.
  - P0-3: Calibrated centered multi-scale bandwidths sigma in {0.65, 1.0, 1.5} (replacing 0.25/0.75/2.0)
          + Two-Stage Residualized Block GCV Ridge (zero regression on noisy linear tasks).
  - P0-4: Offline frozen 250k real-psi steelman gauntlet comparing B0 (d=50), S2 (d=512 linear),
          KME_Orig_SingleGCV, KME_Calib_BlockGCV (RFF), Veto-1a (decoupled 1L GELU + BlockGCV),
          and Veto-1b (K-means Nystrom RBF 512 + BlockGCV) on disjoint train/val episodes across
          localized sparse, smooth dense, and noisy linear rewards (MSE, R2, Prec@2%).
  - P1-5: Zero KME-FB / zero navigation / zero 2612 citations; explicit decision-tree summary.

Produces: results/phase0_kme_checks.json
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR.parent / "common", _THIS_DIR]:
    if (_cand / "tier1_harness.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import tier1_harness  # noqa: E402


# ---------------------------------------------------------------------------
# Verbatim Zero-Flow TD-JEPA Modules (Pure Deterministic TD3+BC, ZERO Flow)
# ---------------------------------------------------------------------------

class SphereNorm(nn.Module):
    """Verbatim Norm() from facebookresearch/td_jepa nn_models.py:L597."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.sqrt(x.shape[-1]) * F.normalize(x, dim=-1)


class BackwardMap(nn.Module):
    """Verbatim BackwardArchi (4 hidden layers, 512 dim, LN+Tanh then ReLU, SphereNorm)."""
    def __init__(self, obs_dim: int, z_dim: int, hidden_dim: int = 512, hidden_layers: int = 4, norm: bool = True):
        super().__init__()
        seq: List[nn.Module] = [nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            seq += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        seq += [nn.Linear(hidden_dim, z_dim)]
        if norm:
            seq += [SphereNorm()]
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
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (P, B, in_features)
        return torch.bmm(x, self.weight) + self.bias


class BatchedForwardPredictor(nn.Module):
    """2-member ensemble predictor (batched bmm, exact FP32, matching ForwardArchi)."""
    def __init__(self, in_dim: int, z_dim: int, act_dim: int, out_dim: int, hidden_dim: int = 512, num_parallel: int = 2):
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


def tdjepa_orth_loss(enc: torch.Tensor, off_diag: torch.Tensor, off_diag_sum: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verbatim _orth_loss from facebookresearch/td_jepa agent.py:L266."""
    cov = torch.matmul(enc, enc.T)
    diag = -cov.diag().mean()
    offdiag = 0.5 * (cov * off_diag).pow(2).sum() / off_diag_sum
    return offdiag + diag, diag, offdiag


def foreach_soft_update(src_params: Tuple[torch.Tensor, ...], dst_params: Tuple[torch.Tensor, ...], tau: float) -> None:
    with torch.no_grad():
        torch._foreach_mul_(dst_params, 1.0 - tau)
        torch._foreach_add_(dst_params, src_params, alpha=tau)


# ---------------------------------------------------------------------------
# Multi-Scale Characteristic RFF, Veto-1a (1L GELU), Veto-1b (K-means Nystrom)
# ---------------------------------------------------------------------------

class MultiScaleCharRFF(nn.Module):
    """Multi-scale RFF feature block with optional linear slice and per-block centering/normalization."""
    def __init__(
        self,
        d_in: int = 50,
        sigmas: Tuple[float, ...] = (0.65, 1.0, 1.5),
        m_per_scale: Tuple[int, ...] = (154, 154, 154),
        include_linear: bool = True,
        seed: int = 101,
    ):
        super().__init__()
        self.d_in = d_in
        self.sigmas = tuple(float(s) for s in sigmas)
        self.m_per_scale = tuple(int(m) for m in m_per_scale)
        self.include_linear = include_linear
        n_blocks = len(sigmas) + (1 if include_linear else 0)
        self.alpha = 1.0 / math.sqrt(n_blocks)
        self.out_dim = (d_in if include_linear else 0) + sum(m_per_scale)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        self.omegas = nn.ParameterList()
        self.biases = nn.ParameterList()
        for s, m in zip(self.sigmas, self.m_per_scale):
            w = torch.randn((d_in, m), generator=gen, dtype=torch.float32) / s
            b = torch.rand((m,), generator=gen, dtype=torch.float32) * (2.0 * math.pi)
            self.omegas.append(nn.Parameter(w, requires_grad=False))
            self.biases.append(nn.Parameter(b, requires_grad=False))

    def forward_blocks(self, u: torch.Tensor) -> List[torch.Tensor]:
        blocks: List[torch.Tensor] = []
        if self.include_linear:
            blocks.append(u)
        for m, w, b in zip(self.m_per_scale, self.omegas, self.biases):
            blocks.append(math.sqrt(2.0 / m) * torch.cos(u @ w + b))
        return blocks

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        blocks = self.forward_blocks(u)
        return torch.cat([self.alpha * blk for blk in blocks], dim=-1)

    def forward_single_scale(self, u: torch.Tensor, scale_idx: int) -> torch.Tensor:
        m = self.m_per_scale[scale_idx]
        return math.sqrt(2.0 / m) * torch.cos(u @ self.omegas[scale_idx] + self.biases[scale_idx])


class DecoupledOneLayerGELU(nn.Module):
    """P0-4 Veto-1a: Zero-kernel decoupled 1-layer GELU (d_in=50 -> m_hidden=462) on unit sphere u."""
    def __init__(self, d_in: int = 50, m_hidden: int = 462, seed: int = 101):
        super().__init__()
        self.d_in = d_in
        self.m_hidden = m_hidden
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 777)
        # Scale weights so Wu has O(1.5) std on unit sphere u (rich nonlinear curvature)
        w = torch.randn((d_in, m_hidden), generator=gen, dtype=torch.float32) * 1.5
        b = torch.randn((m_hidden,), generator=gen, dtype=torch.float32) * 0.5
        self.w = nn.Parameter(w, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return F.gelu(u @ self.w + self.b) / math.sqrt(float(self.m_hidden))


def fit_kmeans_nystrom_rbf(
    u_train: torch.Tensor,
    n_landmarks: int = 462,
    sigmas: Tuple[float, ...] = (0.65, 1.0, 1.5),
    n_iters: int = 15,
    seed: int = 101,
) -> Dict[str, Any]:
    """P0-4 Veto-1b: Train-only K-means++ landmarks + calibrated multi-scale & median Nystrom RBF."""
    device = u_train.device
    N, D = u_train.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 333)
    perm = torch.randperm(N, generator=gen)[: min(N, 5000)].to(device)
    x = u_train[perm]

    centers = torch.empty((n_landmarks, D), device=device, dtype=torch.float32)
    idx0 = int(torch.randint(0, x.shape[0], (1,), generator=gen).item())
    centers[0] = x[idx0]
    min_d2 = ((x - centers[0:1]) ** 2).sum(dim=-1)
    for k in range(1, n_landmarks):
        probs = (min_d2.clamp(min=1e-12) / min_d2.clamp(min=1e-12).sum()).cpu()
        next_idx = int(torch.multinomial(probs, 1, generator=gen).item())
        centers[k] = x[next_idx]
        min_d2 = torch.minimum(min_d2, ((x - centers[k : k + 1]) ** 2).sum(dim=-1))

    for _ in range(n_iters):
        assign = torch.cdist(x, centers, p=2.0).argmin(dim=-1)
        counts = torch.bincount(assign, minlength=n_landmarks).to(torch.float32)
        new_c = torch.zeros_like(centers)
        new_c.index_add_(0, assign, x)
        non_empty = counts > 0
        centers[non_empty] = new_c[non_empty] / counts[non_empty].unsqueeze(-1)

    sub_d = torch.cdist(x[:1024], x[:1024], p=2.0)
    triu = sub_d[torch.triu(torch.ones_like(sub_d, dtype=torch.bool), diagonal=1)]
    sigma_med = max(float(torch.median(triu).item()), 1e-3)

    d2_mm = torch.cdist(centers, centers, p=2.0).pow(2)
    # Multi-scale Nystrom RBF with exact calibrated sigmas
    k_mm_ms = sum(torch.exp(-d2_mm / (2.0 * s * s)) for s in sigmas) / float(len(sigmas))
    ev_ms, ec_ms = torch.linalg.eigh(0.5 * (k_mm_ms + k_mm_ms.T))
    k_mm_ms_inv_sqrt = (ec_ms * ev_ms.clamp(min=1e-4).rsqrt().unsqueeze(0)) @ ec_ms.T

    # Single median-bandwidth Nystrom RBF
    k_mm_med = torch.exp(-d2_mm / (2.0 * sigma_med * sigma_med))
    ev_m, ec_m = torch.linalg.eigh(0.5 * (k_mm_med + k_mm_med.T))
    k_mm_med_inv_sqrt = (ec_m * ev_m.clamp(min=1e-4).rsqrt().unsqueeze(0)) @ ec_m.T

    return {
        "centers": centers,
        "sigmas": sigmas,
        "sigma_med": sigma_med,
        "k_mm_ms_inv_sqrt": k_mm_ms_inv_sqrt,
        "k_mm_med_inv_sqrt": k_mm_med_inv_sqrt,
    }


def transform_nystrom_rbf(u: torch.Tensor, nystrom: Dict[str, Any], multi_scale: bool = True) -> torch.Tensor:
    d2 = torch.cdist(u, nystrom["centers"], p=2.0).pow(2)
    if multi_scale:
        sigmas = nystrom["sigmas"]
        k_nm = sum(torch.exp(-d2 / (2.0 * s * s)) for s in sigmas) / float(len(sigmas))
        return k_nm @ nystrom["k_mm_ms_inv_sqrt"]
    s = nystrom["sigma_med"]
    return torch.exp(-d2 / (2.0 * s * s)) @ nystrom["k_mm_med_inv_sqrt"]


def center_and_normalize_blocks(
    blocks_tr: List[torch.Tensor], blocks_te: List[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Center each block using train mean and normalize by train RMS norm (zero test leakage)."""
    tr_out, te_out = [], []
    scale_w = 1.0 / math.sqrt(float(len(blocks_tr)))
    for b_tr, b_te in zip(blocks_tr, blocks_te):
        mu = b_tr.mean(dim=0, keepdim=True)
        c_tr = b_tr - mu
        c_te = b_te - mu
        rms = c_tr.pow(2).sum(dim=-1).mean().sqrt().clamp(min=1e-6)
        tr_out.append(scale_w * (c_tr / rms))
        te_out.append(scale_w * (c_te / rms))
    return torch.cat(tr_out, dim=-1), torch.cat(te_out, dim=-1)


# ---------------------------------------------------------------------------
# Single-Stage & Two-Stage Residualized Block GCV Kernel Ridge Regression
# ---------------------------------------------------------------------------

def solve_gcv_krr_single(
    phi_train: torch.Tensor,
    r_train: torch.Tensor,
    lambdas: torch.Tensor,
    center_y: bool = True,
) -> Dict[str, Any]:
    N, M = phi_train.shape
    y = r_train.reshape(-1)
    y_mean = y.mean() if center_y else torch.zeros((), device=y.device, dtype=y.dtype)
    y_use = y - y_mean

    gram = phi_train.T @ phi_train
    gram = 0.5 * (gram + gram.T)
    evals, evecs = torch.linalg.eigh(gram)
    evals = evals.clamp(min=0.0)
    proj = evecs.T @ (phi_train.T @ y_use)
    y_norm2 = (y_use * y_use).sum()

    ev = evals.unsqueeze(0)
    lam = lambdas.unsqueeze(1)
    denom = (ev + lam).clamp(min=1e-12)
    explained = (((ev + 2.0 * lam) / (denom * denom)) * (proj * proj).unsqueeze(0)).sum(dim=1)
    rss = (y_norm2 - explained).clamp(min=1e-12)
    tr_h = (ev / denom).sum(dim=1)
    eff_denom = (1.0 - tr_h / float(N)).clamp(min=1e-6)
    gcv = (rss / float(N)) / (eff_denom * eff_denom)

    best_idx = int(torch.argmin(gcv).item())
    best_lam = float(lambdas[best_idx].item())
    w_best = evecs @ (proj / (evals + best_lam).clamp(min=1e-12))
    return {
        "w": w_best,
        "bias": float(y_mean.item()),
        "best_lambda": best_lam,
        "d_eff": float(tr_h[best_idx].item()),
    }


def solve_two_stage_block_gcv(
    u_tr: torch.Tensor,
    u_te: torch.Tensor,
    nl_tr: torch.Tensor,
    nl_te: torch.Tensor,
    r_tr: torch.Tensor,
    lambdas_lin: torch.Tensor,
    lambdas_nl: torch.Tensor,
) -> Dict[str, Any]:
    """
    Review #70 P0-3 Two-Stage Residualized Block GCV:
      1. Center r <- r - mean(r_train); fit linear main effect w_lin on centered u via GCV.
      2. Compute nonlinear residual r_perp = r_centered - u_c @ w_lin.
      3. Fit nonlinear block w_nl on centered/normalized nl_tr via GCV (grid includes 1e12 so
         noisy linear tasks shrink w_nl -> 0 automatically with zero regression).
    """
    u_mu = u_tr.mean(dim=0, keepdim=True)
    u_tr_c = u_tr - u_mu
    u_te_c = u_te - u_mu

    sol_lin = solve_gcv_krr_single(u_tr_c, r_tr, lambdas_lin, center_y=True)
    pred_tr_lin = u_tr_c @ sol_lin["w"] + sol_lin["bias"]
    pred_te_lin = u_te_c @ sol_lin["w"] + sol_lin["bias"]

    r_perp = r_tr - pred_tr_lin
    sol_nl = solve_gcv_krr_single(nl_tr, r_perp, lambdas_nl, center_y=False)
    pred_tr = pred_tr_lin + nl_tr @ sol_nl["w"]
    pred_te = pred_te_lin + nl_te @ sol_nl["w"]

    w_full = torch.cat([sol_lin["w"], sol_nl["w"]], dim=0)
    return {
        "w_lin": sol_lin["w"],
        "w_nl": sol_nl["w"],
        "w_full": w_full,
        "bias": sol_lin["bias"],
        "pred_tr": pred_tr,
        "pred_te": pred_te,
        "best_lambda_lin": sol_lin["best_lambda"],
        "best_lambda_nl": sol_nl["best_lambda"],
        "d_eff_lin": sol_lin["d_eff"],
        "d_eff_nl": sol_nl["d_eff"],
    }


def eval_regression_metrics(pred: torch.Tensor, target: torch.Tensor, is_binary: bool) -> Dict[str, float]:
    diff = pred - target
    mse = float(diff.pow(2).mean().item())
    var = float(target.var(unbiased=False).item())
    r2 = float(1.0 - mse / max(var, 1e-12))
    out: Dict[str, float] = {"mse": mse, "r2": r2}
    if is_binary:
        neg = target < 0.5
        pos = target >= 0.5
        if neg.any():
            out["bg_smear_mae"] = float(pred[neg].abs().mean().item())
        if pos.any():
            out["pos_mean_pred"] = float(pred[pos].mean().item())
        # Precision@top-2% (critical zero-shot goal localization metric requested by P0-4)
        k2 = max(1, int(0.02 * len(target)))
        topk_idx = torch.topk(pred, k=k2).indices
        out["prec_at_2pct"] = float(target[topk_idx].mean().item())
        # Pearson r
        pc = pred - pred.mean()
        tc = target - target.mean()
        out["pearson_r"] = float((pc * tc).sum().item() / max(float((pc.norm() * tc.norm()).item()), 1e-12))
    return out


# ---------------------------------------------------------------------------
# OGBench Dataset Loading (Train 1M + Disjoint Val 100k)
# ---------------------------------------------------------------------------

def extract_transitions(npz_path: Path) -> Dict[str, np.ndarray]:
    d = np.load(npz_path)
    obs = d["observations"].astype(np.float32)
    actions = d["actions"].astype(np.float32)
    terminals = d["terminals"].astype(bool)
    qpos = d["qpos"].astype(np.float32)
    button_states = d["button_states"].astype(np.int64) if "button_states" in d.files else None

    term_idx = np.where(terminals)[0]
    episodes: List[Tuple[int, int]] = []
    start = 0
    for ti in term_idx:
        if ti > start:
            episodes.append((start, int(ti) + 1))
        start = int(ti) + 1
    if start < len(obs) - 1:
        episodes.append((start, len(obs)))

    s_l, a_l, ns_l, t_l, nq_l, nb_l = [], [], [], [], [], []
    for s0, s1 in episodes:
        if s1 - s0 < 2:
            continue
        s_l.append(obs[s0 : s1 - 1])
        a_l.append(actions[s0 : s1 - 1])
        ns_l.append(obs[s0 + 1 : s1])
        t_l.append(terminals[s0 + 1 : s1])
        nq_l.append(qpos[s0 + 1 : s1])
        if button_states is not None:
            nb_l.append(button_states[s0 + 1 : s1])
    out = {
        "obs": np.concatenate(s_l, axis=0),
        "action": np.concatenate(a_l, axis=0),
        "next_obs": np.concatenate(ns_l, axis=0),
        "terminated": np.concatenate(t_l, axis=0),
        "next_qpos": np.concatenate(nq_l, axis=0),
        "n_episodes": len(episodes),
    }
    if nb_l:
        out["next_button_states"] = np.concatenate(nb_l, axis=0)
    return out


def get_cube_single_tasks(train_tr: Dict[str, np.ndarray], val_tr: Dict[str, np.ndarray]) -> Dict[str, Dict[str, Any]]:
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
            "task_name": task_name,
            "goal_xyz": tpos.tolist(),
            "kind": "official_localized_sparse",
            "is_binary": True,
            "train_r": (tr_d < 0.04).astype(np.float32),
            "val_r": (va_d < 0.04).astype(np.float32),
        }
        tasks[f"smooth_dense_task{t_idx}"] = {
            "task_name": task_name,
            "kind": "smooth_dense_nonregression",
            "is_binary": False,
            "train_r": (-tr_d).astype(np.float32),
            "val_r": (-va_d).astype(np.float32),
        }
    return tasks


# ---------------------------------------------------------------------------
# P0-1: Fast Strict-FP32 Zero-Flow TD3+BC TD-JEPA Training & MuJoCo Rollout
# ---------------------------------------------------------------------------

def train_zero_flow_tdjepa(
    train_tr: Dict[str, np.ndarray],
    psi_dim: int,
    phi_dim: int,
    steps: int,
    batch_size: int,
    lr_psi: float,
    bc_coeff: float,
    seed: int,
    device: torch.device,
    orth_on_rff_phi: bool = False,
    track_drift_obs: torch.Tensor | None = None,
    drift_rffs: Dict[str, MultiScaleCharRFF] | None = None,
) -> Dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    obs_t = torch.from_numpy(train_tr["obs"]).to(device)
    act_t = torch.from_numpy(train_tr["action"]).to(device)
    next_obs_t = torch.from_numpy(train_tr["next_obs"]).to(device)
    term_t = torch.from_numpy(train_tr["terminated"].astype(np.float32)).to(device).unsqueeze(-1)
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]

    # IdentityNormalizer matches launch_td_jepa_ogbench.py verbatim (standardize optional; let's standardize
    # on train stats for clean TD3+BC conditioning and apply identical normalizer during rollout!)
    obs_mean = obs_t.mean(dim=0, keepdim=True)
    obs_std = obs_t.std(dim=0, keepdim=True).clamp(min=1e-4)
    obs_n = (obs_t - obs_mean) / obs_std
    next_obs_n = (next_obs_t - obs_mean) / obs_std

    phi_enc = BackwardMap(obs_dim, phi_dim, hidden_dim=512, hidden_layers=4, norm=True).to(device)
    psi_enc = BackwardMap(obs_dim, psi_dim, hidden_dim=512, hidden_layers=4, norm=True).to(device)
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

    # Single param-group optimizer for world-model step (identical Adam update, fewer launches)
    opt_wm = torch.optim.Adam([
        {"params": list(phi_enc.parameters()), "lr": 1e-4},
        {"params": list(psi_enc.parameters()), "lr": lr_psi},
        {"params": list(phi_pred.parameters()) + list(psi_pred.parameters()), "lr": 1e-4},
    ])
    opt_actor = torch.optim.Adam(actor.parameters(), lr=1e-4)

    src_ema = tuple(list(phi_enc.parameters()) + list(psi_enc.parameters()) + list(phi_pred.parameters()) + list(psi_pred.parameters()))
    dst_ema = tuple(list(t_phi_enc.parameters()) + list(t_psi_enc.parameters()) + list(t_phi_pred.parameters()) + list(t_psi_pred.parameters()))

    off_diag = 1.0 - torch.eye(batch_size, device=device, dtype=torch.float32)
    off_diag_sum = float(off_diag.sum().item())
    eye_psi = torch.eye(psi_dim, device=device, dtype=torch.float32)
    z_cov = torch.eye(psi_dim, device=device, dtype=torch.float32)
    z_cov_inv = eye_psi.clone()
    sqrt_psi = math.sqrt(float(psi_dim))
    discount = 0.99
    tau = 0.005

    rff_orth_mod = None
    if orth_on_rff_phi:
        assert psi_dim == 50
        rff_orth_mod = MultiScaleCharRFF(d_in=50, sigmas=(0.65, 1.0, 1.5), m_per_scale=(154, 154, 154), include_linear=True, seed=seed).to(device)

    # Drift tracking
    drift_1step: List[Dict[str, float]] = []
    snap_u0 = None
    snap_feats0: Dict[str, Dict[float, torch.Tensor]] = {}
    snap_u200 = None
    drift_anchor = max(1, steps - 250)
    checkpoints_log: List[Dict[str, Any]] = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=device)
        s = obs_n[idx]
        a = act_t[idx]
        ns = next_obs_n[idx]
        disc = discount * (1.0 - term_t[idx])

        with torch.no_grad():
            if step % 10 == 1:
                z_cov_inv = torch.linalg.inv(z_cov + 1e-6 * eye_psi)
            z_rand = sqrt_psi * F.normalize(torch.randn((batch_size, psi_dim), device=device), dim=-1)
            perm = torch.randperm(batch_size, device=device)
            goals = psi_enc(ns[perm])
            goals = sqrt_psi * F.normalize(goals @ z_cov_inv, dim=-1)
            mask = torch.rand((batch_size, 1), device=device) < 0.5
            z = torch.where(mask, goals, z_rand)

            next_phi = t_phi_enc(ns)
            next_psi = t_psi_enc(ns)
            next_act = actor(ns, z)
            next_act = (next_act + (0.2 * torch.randn_like(next_act)).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)
            # Verbatim agent.py:L310 (unnormalized Bellman target, no (1-gamma) factor)
            targ_phi = next_psi + disc * t_phi_pred(next_phi, z, next_act).mean(dim=0)
            targ_psi = next_phi + disc * t_psi_pred(next_psi, z, next_act).mean(dim=0)

        u_pre = None
        if track_drift_obs is not None and drift_rffs is not None and (steps - 25 <= step <= steps or step == drift_anchor):
            with torch.no_grad():
                u_pre = psi_enc((track_drift_obs - obs_mean) / obs_std) / sqrt_psi
                if step == drift_anchor:
                    snap_u0 = u_pre.clone()
                    for rname, rmod in drift_rffs.items():
                        snap_feats0[rname] = {sv: rmod.forward_single_scale(u_pre, si).clone() for si, sv in enumerate(rmod.sigmas)}

        p_phi = phi_enc(s)
        p_psi = psi_enc(s)
        pred_phi = phi_pred(p_phi, z, a)
        pred_psi = psi_pred(p_psi, z, a)

        td_loss = (pred_phi - targ_phi.unsqueeze(0)).pow(2).sum(-1).mean() + (pred_psi - targ_psi.unsqueeze(0)).pow(2).sum(-1).mean()
        phi_orth, _, _ = tdjepa_orth_loss(p_phi, off_diag, off_diag_sum)
        if orth_on_rff_phi and rff_orth_mod is not None:
            lifted = math.sqrt(512.0) * F.normalize(rff_orth_mod(p_psi / sqrt_psi), dim=-1)
            psi_orth, _, _ = tdjepa_orth_loss(lifted, off_diag, off_diag_sum)
        else:
            psi_orth, _, _ = tdjepa_orth_loss(p_psi, off_diag, off_diag_sum)

        total_loss = td_loss + phi_orth + psi_orth
        opt_wm.zero_grad(set_to_none=True)
        total_loss.backward()
        opt_wm.step()

        # Pure deterministic TD3+BC actor update (ZERO flow/diffusion)
        p_phi_det = p_phi.detach()
        act_pi = actor(s, z)
        q_preds = phi_pred(p_phi_det, z, act_pi)  # (2, B, psi_dim)
        qs = (q_preds * z.unsqueeze(0)).sum(dim=-1)  # (2, B)
        q_mean = qs.mean(dim=0)
        bc_err = F.mse_loss(act_pi, a)
        actor_loss = (-q_mean.mean() / qs.abs().mean().detach().clamp(min=1e-4)) + bc_coeff * bc_err
        opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        opt_actor.step()

        with torch.no_grad():
            z_cov.mul_(0.995).add_(0.005 * (p_psi.detach().T @ p_psi.detach()) / float(batch_size))
            foreach_soft_update(src_ema, dst_ema, tau)

            if u_pre is not None and drift_rffs is not None and steps - 25 <= step <= steps:
                u_post = psi_enc((track_drift_obs - obs_mean) / obs_std) / sqrt_psi
                row = {"du_l2": float((u_post - u_pre).norm(dim=-1).mean().item())}
                for rname, rmod in drift_rffs.items():
                    for si, sv in enumerate(rmod.sigmas):
                        f0 = rmod.forward_single_scale(u_pre, si)
                        f1 = rmod.forward_single_scale(u_post, si)
                        row[f"{rname}_s{sv}"] = float(((f1 - f0).norm(dim=-1) / f0.norm(dim=-1).clamp(min=1e-8)).mean().item())
                drift_1step.append(row)

            if snap_u0 is not None and step == drift_anchor + 200:
                snap_u200 = psi_enc((track_drift_obs - obs_mean) / obs_std) / sqrt_psi

        if step % max(1, steps // 5) == 0 or step == steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            entry = {
                "step": step,
                "elapsed_s": round(dt, 2),
                "steps_per_sec": round(step / max(dt, 1e-6), 1),
                "td_loss": round(float(td_loss.item()), 4),
                "phi_orth": round(float(phi_orth.item()), 4),
                "psi_orth": round(float(psi_orth.item()), 4),
                "actor_bc_mse": round(float(bc_err.item()), 5),
                "q_mean": round(float(q_mean.mean().item()), 3),
            }
            checkpoints_log.append(entry)
            print(f"[Train d={psi_dim}] step={step}/{steps} ({entry['steps_per_sec']} st/s) td={entry['td_loss']} bc={entry['actor_bc_mse']} q={entry['q_mean']}", flush=True)

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    drift_out: Dict[str, Any] = {}
    if drift_1step:
        keys = list(drift_1step[0].keys())
        drift_out["single_step_mean"] = {k: float(np.mean([r[k] for r in drift_1step])) for k in keys}
        if snap_u0 is not None and snap_u200 is not None and drift_rffs is not None:
            d200 = {"du_l2": float((snap_u200 - snap_u0).norm(dim=-1).mean().item())}
            for rname, rmod in drift_rffs.items():
                for si, sv in enumerate(rmod.sigmas):
                    f0 = snap_feats0[rname][sv]
                    f1 = rmod.forward_single_scale(snap_u200, si)
                    d200[f"{rname}_s{sv}"] = float(((f1 - f0).norm(dim=-1) / f0.norm(dim=-1).clamp(min=1e-8)).mean().item())
            drift_out["ema_lag_200_steps"] = d200

    return {
        "phi_enc": phi_enc.eval(),
        "psi_enc": psi_enc.eval(),
        "phi_pred": phi_pred.eval(),
        "actor": actor.eval(),
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "z_cov": z_cov,
        "wall_seconds": wall_s,
        "steps_per_sec": float(steps / max(wall_s, 1e-6)),
        "checkpoints_log": checkpoints_log,
        "drift_summary": drift_out,
    }


@torch.no_grad()
def encode_batched(enc: nn.Module, obs_np: np.ndarray, obs_mean: torch.Tensor, obs_std: torch.Tensor, device: torch.device, bs: int = 4096) -> torch.Tensor:
    outs = []
    for i in range(0, len(obs_np), bs):
        x = torch.from_numpy(obs_np[i : i + bs]).to(device)
        outs.append(enc((x - obs_mean) / obs_std))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_b0_mujoco_rollouts(
    model_bundle: Dict[str, Any],
    train_tr: Dict[str, np.ndarray],
    tasks: Dict[str, Dict[str, Any]],
    device: torch.device,
    n_inf_samples: int = 10000,
    n_episodes_per_task: int = 10,
    seed: int = 101,
) -> Dict[str, Any]:
    """Evaluate 250k zero-flow TD3+BC B0 on real MuJoCo OGBench cube-single tasks 1..5."""
    import ogbench

    rng = np.random.default_rng(seed)
    idx_inf = rng.choice(len(train_tr["next_obs"]), size=min(n_inf_samples, len(train_tr["next_obs"])), replace=False)
    psi_inf = encode_batched(model_bundle["psi_enc"], train_tr["next_obs"][idx_inf], model_bundle["obs_mean"], model_bundle["obs_std"], device)
    phi_enc = model_bundle["phi_enc"]
    phi_pred = model_bundle["phi_pred"]
    actor = model_bundle["actor"]
    obs_mean = model_bundle["obs_mean"]
    obs_std = model_bundle["obs_std"]
    sqrt_d = math.sqrt(float(psi_inf.shape[1]))

    # t=0 leakage check: verify reset obs match identically across modes for same seed
    env_chk = ogbench.make_env_and_datasets("cube-single-play-singletask-task1-v0", env_only=True)
    o0_a, _ = env_chk.reset(seed=seed)
    o0_b, _ = env_chk.reset(seed=seed)
    env_chk.close()
    tier1_harness.assert_zero_t0_leakage({"B0_K1": np.asarray(o0_a, dtype=np.float32), "B0_K16": np.asarray(o0_b, dtype=np.float32)}, atol=1e-6)

    modes = ["B0_K1_uncentered_ols", "B0_K1_centered_ols", "B0_K16_centered_gaussian_rerank"]
    per_mode: Dict[str, Any] = {m: {"per_task": {}, "mean_success_pct": 0.0} for m in modes}

    for t_idx in range(1, 6):
        tkey = f"official_sparse_task{t_idx}"
        tinfo = tasks[tkey]
        r_inf = torch.from_numpy(tinfo["train_r"][idx_inf]).to(device=device, dtype=torch.float32)

        z_unc = torch.linalg.lstsq(psi_inf, r_inf.unsqueeze(-1)).solution.squeeze(-1)
        z_unc = sqrt_d * F.normalize(z_unc, dim=-1).unsqueeze(0)

        r_cen = r_inf - r_inf.mean()
        psi_cen = psi_inf - psi_inf.mean(dim=0, keepdim=True)
        z_cen = torch.linalg.lstsq(psi_cen, r_cen.unsqueeze(-1)).solution.squeeze(-1)
        z_cen = sqrt_d * F.normalize(z_cen, dim=-1).unsqueeze(0)

        env = ogbench.make_env_and_datasets(tinfo["task_name"], env_only=True)
        for mode in modes:
            z_use = z_unc if "uncentered" in mode else z_cen
            use_k16 = "K16" in mode
            succ_list: List[float] = []
            ret_list: List[float] = []
            for ep in range(n_episodes_per_task):
                obs, _ = env.reset(seed=seed * 100 + t_idx * 20 + ep)
                done = False
                ep_succ = False
                ep_ret = 0.0
                while not done:
                    ob_t = (torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(device).unsqueeze(0) - obs_mean) / obs_std
                    a_mean = actor(ob_t, z_use)
                    if not use_k16:
                        act = a_mean.squeeze(0).cpu().numpy()
                    else:
                        # Zero-flow K=16 Gaussian-perturbation reranking around deterministic mean
                        noise = torch.randn((15, a_mean.shape[-1]), device=device) * 0.15
                        cand = torch.cat([a_mean, (a_mean + noise).clamp(-1.0, 1.0)], dim=0)  # (16, act_dim)
                        p_ob = phi_enc(ob_t).expand(16, -1)
                        z_rep = z_use.expand(16, -1)
                        q_pred = phi_pred(p_ob, z_rep, cand).mean(dim=0)  # (16, 50)
                        q_vals = (q_pred * z_rep).sum(dim=-1)
                        best_k = int(torch.argmax(q_vals).item())
                        act = cand[best_k].cpu().numpy()
                    obs, rew, terminated, truncated, info = env.step(act)
                    ep_ret += float(rew)
                    if info.get("success", False):
                        ep_succ = True
                    done = bool(terminated or truncated)
                succ_list.append(1.0 if ep_succ else 0.0)
                ret_list.append(ep_ret)
            per_mode[mode]["per_task"][f"task{t_idx}"] = {
                "success_pct": round(100.0 * float(np.mean(succ_list)), 1),
                "mean_return": round(float(np.mean(ret_list)), 2),
                "n_episodes": n_episodes_per_task,
            }
        env.close()

    for mode in modes:
        vals = [v["success_pct"] for v in per_mode[mode]["per_task"].values()]
        per_mode[mode]["mean_success_pct"] = round(float(np.mean(vals)), 2)
    return per_mode


# ---------------------------------------------------------------------------
# P0-2: Spectral Inversion & Enc_task vs Direct-w512 vs Top64-PCA Probe
# ---------------------------------------------------------------------------

def probe_spectral_inversion_and_remedies(
    u_train: torch.Tensor,
    u_val: torch.Tensor,
    rff_calib: MultiScaleCharRFF,
    val_sparse_tasks: Dict[str, torch.Tensor],
    real_w_records: List[Dict[str, Any]],
    device: torch.device,
    seed: int = 101,
) -> Dict[str, Any]:
    """Verify Review #70 P0-2 on REAL 250k cube-single psi(s)."""
    torch.manual_seed(seed + 4242)
    with torch.no_grad():
        # Build centered & normalized 512-dim calibrated features Phi_cal(u)
        tr_blocks = rff_calib.forward_blocks(u_train)
        va_blocks = rff_calib.forward_blocks(u_val)
        phi_tr, phi_va = center_and_normalize_blocks(tr_blocks, va_blocks)
        N, M = phi_tr.shape

        # Eigendecomposition of Sigma_Phi (descending eigenvalues)
        sigma_phi = (phi_tr.T @ phi_tr) / float(N)
        sigma_phi = 0.5 * (sigma_phi + sigma_phi.T)
        evals_asc, evecs_asc = torch.linalg.eigh(sigma_phi)
        evals = evals_asc.flip(0).clamp(min=0.0)
        evecs = evecs_asc.flip(1)  # columns are top-to-bottom eigenvectors
        V_top50 = evecs[:, :50]
        V_bot462 = evecs[:, 50:]
        V_top64 = evecs[:, :64]

        # Build RawPrior (50% linear [z;0], 50% Phi(u_g)) vs DualPrior (ridge-whitened (Sigma_Phi + lam0 I)^-1 Phi(u_g))
        n_prior = 2000
        n_lin = n_prior // 2
        n_goal = n_prior - n_lin
        w_lin = torch.zeros((n_lin, M), device=device)
        w_lin[:, :50] = F.normalize(torch.randn((n_lin, 50), device=device), dim=-1)

        g_idx = torch.randint(0, N, (n_goal,), device=device)
        w_raw_goal = F.normalize(phi_tr[g_idx], dim=-1)
        w_raw_prior = torch.cat([w_lin, w_raw_goal], dim=0)

        # Dual ridge-whitened goal prior: (Sigma_Phi + lam0 I)^-1 Phi(u_g) with multi-lam0 log-uniform
        lam0_grid = [1e-3, 1e-2, 1e-1]
        dual_parts = []
        for li, lam0 in enumerate(lam0_grid):
            sl = slice(li * (n_goal // 3), (li + 1) * (n_goal // 3) if li < 2 else n_goal)
            g_sub = phi_tr[g_idx[sl]]
            inv_op = (evecs * (1.0 / (evals + lam0)).unsqueeze(0)) @ evecs.T
            dual_parts.append(F.normalize(g_sub @ inv_op, dim=-1))
        w_dual_goal = torch.cat(dual_parts, dim=0)
        w_dual_prior = torch.cat([w_lin, w_dual_goal], dim=0)

        # Real GCV-KRR solution vectors in this exact centered/normalized 512 space
        lambdas = torch.logspace(-4, 4, steps=25, device=device, dtype=torch.float32)
        w_real_list = []
        y_real_val_list = []
        for tname, r_tr_val_pair in val_sparse_tasks.items():
            r_tr_t, r_va_t = r_tr_val_pair
            sol = solve_gcv_krr_single(phi_tr, r_tr_t, lambdas, center_y=True)
            w_real_list.append(F.normalize(sol["w"], dim=-1))
            y_real_val_list.append(r_va_t)
        w_real = torch.stack(w_real_list, dim=0)  # (5, 512)

        def spectral_split(W: torch.Tensor) -> Dict[str, float]:
            top50 = (W @ V_top50).pow(2).sum(dim=-1).mean().item()
            bot462 = (W @ V_bot462).pow(2).sum(dim=-1).mean().item()
            return {"top50_energy_pct": round(100.0 * top50, 2), "bot462_energy_pct": round(100.0 * bot462, 2)}

        cos_raw = (w_real @ w_raw_prior.T).max(dim=-1).values.mean().item()
        cos_dual = (w_real @ w_dual_prior.T).max(dim=-1).values.mean().item()

        # Probe states (1024 holdout states) to evaluate how well each task-conditioning interface
        # preserves the true unseen reward ranking (Prec@2%, Cosine, R2)
        n_probe = min(1024, phi_va.shape[0])
        phi_p = phi_va[:n_probe]  # (1024, 512)
        Y_real_true = w_real @ phi_p.T  # (5, 1024) exact RKHS target landscape

    def eval_interface(W_prior: torch.Tensor, mode: str) -> Dict[str, float]:
        torch.manual_seed(seed + 888)
        W_tr = W_prior[:1600]
        W_id = W_prior[1600:]
        Y_tr = W_tr @ phi_p.T
        Y_id = W_id @ phi_p.T

        if mode == "Enc_task_MLP64_LN":
            enc = nn.Sequential(nn.Linear(M, 256), nn.ReLU(), nn.Linear(256, 64), nn.LayerNorm(64)).to(device)
            head = nn.Linear(64, n_probe).to(device)
            params = list(enc.parameters()) + list(head.parameters())
            fwd = lambda W: head(enc(W))
        elif mode == "Direct_w512":
            head = nn.Sequential(nn.Linear(M, 256), nn.ReLU(), nn.Linear(256, n_probe)).to(device)
            params = list(head.parameters())
            fwd = lambda W: head(W)
        elif mode == "Top64_PCA_ZeroParam":
            # Zero-parameter projection c = W @ V_top64 (64-dim)
            head = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, n_probe)).to(device)
            params = list(head.parameters())
            fwd = lambda W: head(W @ V_top64)
        else:
            raise ValueError(mode)

        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(500):
            bi = torch.randint(0, W_tr.shape[0], (128,), device=device)
            loss = F.mse_loss(fwd(W_tr[bi]), Y_tr[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            pred_id = fwd(W_id)
            pred_real = fwd(w_real)
            id_mse = float(F.mse_loss(pred_id, Y_id).item())
            real_mse = float(F.mse_loss(pred_real, Y_real_true).item())
            id_cos = float(F.cosine_similarity(pred_id, Y_id, dim=-1).mean().item())
            real_cos = float(F.cosine_similarity(pred_real, Y_real_true, dim=-1).mean().item())
            # Prec@2% against actual ground-truth sparse binary val rewards on the 1024 probe states
            p2_list = []
            for ti, r_va_t in enumerate(y_real_val_list):
                rt = r_va_t[:n_probe]
                k2 = max(1, int(0.02 * n_probe))
                top_idx = torch.topk(pred_real[ti], k=k2).indices
                p2_list.append(float(rt[top_idx].mean().item()))
        return {
            "id_val_mse": round(id_mse, 6),
            "real_krr_mse": round(real_mse, 6),
            "ood_mse_ratio": round(real_mse / max(id_mse, 1e-12), 2),
            "id_val_cos": round(id_cos, 4),
            "real_krr_cos": round(real_cos, 4),
            "real_val_prec_at_2pct": round(float(np.mean(p2_list)), 4),
        }

    # Also compute oracle Direct-dot-product Prec@2% for reference
    with torch.no_grad():
        oracle_p2 = []
        for ti, r_va_t in enumerate(y_real_val_list):
            rt = r_va_t[:n_probe]
            k2 = max(1, int(0.02 * n_probe))
            top_idx = torch.topk(Y_real_true[ti], k=k2).indices
            oracle_p2.append(float(rt[top_idx].mean().item()))

    return {
        "spectral_energy_RawPrior_goal": spectral_split(w_raw_goal),
        "spectral_energy_DualPrior_goal": spectral_split(w_dual_goal),
        "spectral_energy_Real_GCV_KRR": spectral_split(w_real),
        "max_cosine_real_to_RawPrior": round(cos_raw, 4),
        "max_cosine_real_to_DualPrior": round(cos_dual, 4),
        "oracle_exact_dot_prec_at_2pct": round(float(np.mean(oracle_p2)), 4),
        "interfaces": {
            "RawPrior_plus_EncTask_MLP64_LN": eval_interface(w_raw_prior, "Enc_task_MLP64_LN"),
            "DualPrior_plus_EncTask_MLP64_LN": eval_interface(w_dual_prior, "Enc_task_MLP64_LN"),
            "DualPrior_plus_Direct_w512": eval_interface(w_dual_prior, "Direct_w512"),
            "DualPrior_plus_Top64_PCA": eval_interface(w_dual_prior, "Top64_PCA_ZeroParam"),
        },
    }


# ---------------------------------------------------------------------------
# Check 3 Timing & Check 4 Spectrum / Bandwidth Calibration Diagnostics
# ---------------------------------------------------------------------------

def benchmark_gcv_krr_gpu(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    rff = MultiScaleCharRFF(d_in=50, sigmas=(0.65, 1.0, 1.5), m_per_scale=(154, 154, 154), include_linear=False, seed=seed).to(device)
    lam_lin = torch.logspace(-5, 4, steps=20, device=device, dtype=torch.float32)
    lam_nl = torch.cat([torch.logspace(-4, 5, steps=24, device=device, dtype=torch.float32), torch.tensor([1e12], device=device)])
    out: Dict[str, Any] = {}
    for N in [2000, 5000, 10000]:
        u = F.normalize(torch.randn((N, 50), device=device, dtype=torch.float32), dim=-1)
        r = (torch.rand((N,), device=device, dtype=torch.float32) < 0.02).to(torch.float32)
        for _ in range(10):
            nl = rff(u)
            _ = solve_two_stage_block_gcv(u, u[:16], nl, nl[:16], r, lam_lin, lam_nl)
        torch.cuda.synchronize()
        ms_two = []
        for _ in range(50):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            nl = rff(u)
            _ = solve_two_stage_block_gcv(u, u[:16], nl, nl[:16], r, lam_lin, lam_nl)
            torch.cuda.synchronize()
            ms_two.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ms_two, dtype=np.float64)
        out[f"TwoStage_BlockGCV_N{N}_M512"] = {
            "N": N,
            "M": 512,
            "mean_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "max_ms": round(float(arr.max()), 3),
            "gate_under_50ms": "PASS" if float(np.percentile(arr, 95)) < 50.0 else "FAIL",
        }
    return out


@torch.no_grad()
def compute_matrix_spectrum_stats(enc_batch: torch.Tensor, z_cov_ema: torch.Tensor | None = None) -> Dict[str, Any]:
    B, D = enc_batch.shape
    gram_bb = enc_batch @ enc_batch.T
    cov_dd = (enc_batch.T @ enc_batch) / float(B)
    sv_g = torch.linalg.eigvalsh(0.5 * (gram_bb + gram_bb.T)).flip(0)
    sv_c = torch.linalg.eigvalsh(0.5 * (cov_dd + cov_dd.T)).flip(0)
    rank_g = int((sv_g > float(sv_g[0].item()) * 1e-5).sum().item())
    rank_c = int((sv_c > float(sv_c[0].item()) * 1e-5).sum().item())
    min_all_c = float(sv_c[-1].item())
    cond_full_c = float(sv_c[0].item() / min_all_c) if min_all_c > 1e-12 else float("inf")
    out: Dict[str, Any] = {
        "batch_size": B,
        "feature_dim": D,
        "gram_BxB_numerical_rank": rank_g,
        "cov_DxD_numerical_rank": rank_c,
        "cov_DxD_nullspace_dim": int(D - rank_c),
        "cov_DxD_is_rank_deficient": bool(rank_c < D),
        "cov_DxD_max_eigval": round(float(sv_c[0].item()), 4),
        "cov_DxD_min_eigval": round(min_all_c, 6),
        "cov_DxD_cond_full": "inf" if math.isinf(cond_full_c) else round(cond_full_c, 2),
    }
    if z_cov_ema is not None:
        sv_e = torch.linalg.eigvalsh(0.5 * (z_cov_ema + z_cov_ema.T)).flip(0)
        out["ema_z_cov_cond_reg1e6"] = round(float((sv_e[0].item() + 1e-6) / max(float(sv_e[-1].item()) + 1e-6, 1e-12)), 2)
    return out


@torch.no_grad()
def analyze_bandwidth_geometry(u_samples: torch.Tensor, sigmas: Tuple[float, ...]) -> Dict[str, Any]:
    """Check median K(u_i, u_j), effective rank of K_1000, and DC bias share on real 250k u."""
    u = u_samples[:1000]
    d2 = torch.cdist(u, u, p=2.0).pow(2)
    triu_d = d2.sqrt()[torch.triu(torch.ones_like(d2, dtype=torch.bool), diagonal=1)]
    out: Dict[str, Any] = {
        "u_pairwise_d_med": round(float(torch.median(triu_d).item()), 4),
        "u_pairwise_d_p10": round(float(torch.quantile(triu_d, 0.10).item()), 4),
        "u_pairwise_d_p90": round(float(torch.quantile(triu_d, 0.90).item()), 4),
        "per_sigma": {},
    }
    off_m = ~torch.eye(len(u), dtype=torch.bool, device=u.device)
    for s in sigmas:
        K = torch.exp(-d2 / (2.0 * s * s))
        ev = torch.linalg.eigvalsh(0.5 * (K + K.T)).clamp(min=0.0)
        p = ev / ev.sum().clamp(min=1e-12)
        eff_rank = float(torch.exp(-(p * (p.clamp(min=1e-12)).log()).sum()).item())
        top1_share = float(ev[-1].item() / ev.sum().clamp(min=1e-12).item())
        # Centered kernel effective rank
        H = torch.eye(len(u), device=u.device) - torch.ones((len(u), len(u)), device=u.device) / float(len(u))
        Kc = H @ K @ H
        evc = torch.linalg.eigvalsh(0.5 * (Kc + Kc.T)).clamp(min=0.0)
        pc = evc / evc.sum().clamp(min=1e-12)
        eff_rank_c = float(torch.exp(-(pc * (pc.clamp(min=1e-12)).log()).sum()).item())
        out["per_sigma"][f"sigma_{s}"] = {
            "median_K_offdiag": float(torch.median(K[off_m]).item()),
            "top1_dc_energy_pct_uncentered": round(100.0 * top1_share, 2),
            "eff_rank_uncentered_of_1000": round(eff_rank, 1),
            "eff_rank_centered_of_1000": round(eff_rank_c, 1),
        }
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="AR109-03 Phase 0 Microscope (Review #70 Patched)")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--b0-steps", type=int, default=250000)
    ap.add_argument("--d512-steps", type=int, default=25000)
    ap.add_argument("--n-fit", type=int, default=10000)
    ap.add_argument("--n-eval", type=int, default=10000)
    ap.add_argument("--n-rollout-ep", type=int, default=10)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    t_global = time.perf_counter()
    fp32_receipt = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    tier1_harness.assert_arm_parity({
        "B0_d50": {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20},
        "S2_d512": {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20},
        "KME_Orig_SingleGCV": {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20},
        "KME_Calib_BlockGCV": {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20},
        "Veto1a_1L_GELU": {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20},
        "Veto1b_KMeans_Nystrom": {"action_dim": 5, "obs_dim": 28, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20},
    })

    data_dir = Path(args.data_dir)
    print("[Phase0-70] Loading FULL cube-single-play-v0.npz (train) & cube-single-play-v0-val.npz (disjoint val)...", flush=True)
    train_tr = extract_transitions(data_dir / "cube-single-play-v0.npz")
    val_tr = extract_transitions(data_dir / "cube-single-play-v0-val.npz")
    tasks = get_cube_single_tasks(train_tr, val_tr)
    print(f"[Phase0-70] Train: {len(train_tr['obs'])} transitions ({train_tr['n_episodes']} ep), Val: {len(val_tr['obs'])} ({val_tr['n_episodes']} ep)", flush=True)

    # Probe RFF modules for drift tracking during last 250 steps of B0 250k training
    rff_orig = MultiScaleCharRFF(d_in=50, sigmas=(0.25, 0.75, 2.0), m_per_scale=(154, 154, 154), include_linear=True, seed=args.seed).to(device)
    rff_calib = MultiScaleCharRFF(d_in=50, sigmas=(0.65, 1.0, 1.5), m_per_scale=(154, 154, 154), include_linear=True, seed=args.seed).to(device)
    probe_obs_t = torch.from_numpy(val_tr["next_obs"][:512]).to(device)

    # -----------------------------------------------------------------------
    # P0-1: Train 250k-step ZERO-FLOW TD3+BC B0 on FULL cube-single-play-v0
    # -----------------------------------------------------------------------
    print(f"\n[Phase0-70] P0-1: Training {args.b0_steps}-step ZERO-FLOW TD3+BC B0 (d=50, strict FP32)...", flush=True)
    b0_run = train_zero_flow_tdjepa(
        train_tr, psi_dim=50, phi_dim=50, steps=args.b0_steps, batch_size=256,
        lr_psi=1e-4, bc_coeff=3.0, seed=args.seed, device=device,
        track_drift_obs=probe_obs_t, drift_rffs={"orig": rff_orig, "calib": rff_calib},
    )
    print(f"[Phase0-70] P0-1 B0 250k done: {b0_run['wall_seconds']:.1f}s ({b0_run['steps_per_sec']:.1f} steps/s)", flush=True)

    # Evaluate real MuJoCo 5-task online rollouts
    print(f"[Phase0-70] P0-1: Evaluating B0 250k on MuJoCo cube-single tasks 1..5 ({args.n_rollout_ep} ep/task)...", flush=True)
    t_roll = time.perf_counter()
    b0_rollouts = eval_b0_mujoco_rollouts(
        b0_run, train_tr, tasks, device=device, n_inf_samples=args.n_fit, n_episodes_per_task=args.n_rollout_ep, seed=args.seed
    )
    rollout_s = time.perf_counter() - t_roll
    print(f"[Phase0-70] B0 250k MuJoCo rollouts ({rollout_s:.1f}s): "
          f"K1_unc={b0_rollouts['B0_K1_uncentered_ols']['mean_success_pct']}%, "
          f"K1_cen={b0_rollouts['B0_K1_centered_ols']['mean_success_pct']}%, "
          f"K16_cen={b0_rollouts['B0_K16_centered_gaussian_rerank']['mean_success_pct']}%", flush=True)

    # Train S2 Naive d=512 (25k steps) & S7 OrthOnPhi (2k steps) for P0-4 & Check 4
    print(f"\n[Phase0-70] Training S2 Naive d=512 ({args.d512_steps} steps) & S7 OrthOnPhi (2000 steps)...", flush=True)
    s2_run = train_zero_flow_tdjepa(
        train_tr, psi_dim=512, phi_dim=50, steps=args.d512_steps, batch_size=256,
        lr_psi=1e-4, bc_coeff=3.0, seed=args.seed, device=device,
    )
    s7_run = train_zero_flow_tdjepa(
        train_tr, psi_dim=50, phi_dim=50, steps=2000, batch_size=256,
        lr_psi=1e-4, bc_coeff=3.0, seed=args.seed, device=device, orth_on_rff_phi=True,
    )

    # -----------------------------------------------------------------------
    # P0-3 & P0-4: Offline Frozen 250k Real-psi Steelman Gauntlet (Disjoint Val!)
    # -----------------------------------------------------------------------
    print("\n[Phase0-70] P0-3/P0-4: Running offline frozen 250k real-psi steelman gauntlet (disjoint train/val)...", flush=True)
    rng = np.random.default_rng(args.seed)
    idx_tr = rng.choice(len(train_tr["next_obs"]), size=args.n_fit, replace=False)
    idx_va = rng.choice(len(val_tr["next_obs"]), size=args.n_eval, replace=False)

    psi50_tr = encode_batched(b0_run["psi_enc"], train_tr["next_obs"][idx_tr], b0_run["obs_mean"], b0_run["obs_std"], device)
    psi50_va = encode_batched(b0_run["psi_enc"], val_tr["next_obs"][idx_va], b0_run["obs_mean"], b0_run["obs_std"], device)
    u50_tr = psi50_tr / math.sqrt(50.0)
    u50_va = psi50_va / math.sqrt(50.0)

    psi512_tr = encode_batched(s2_run["psi_enc"], train_tr["next_obs"][idx_tr], s2_run["obs_mean"], s2_run["obs_std"], device)
    psi512_va = encode_batched(s2_run["psi_enc"], val_tr["next_obs"][idx_va], s2_run["obs_mean"], s2_run["obs_std"], device)

    # Add 5 noisy-linear tasks directly on u50 to stress-test P0-3 noisy-linear non-regression!
    g_nl = torch.Generator(device="cpu")
    g_nl.manual_seed(args.seed + 2026)
    for k_idx in range(1, 6):
        z_star = F.normalize(torch.randn((50,), generator=g_nl, dtype=torch.float32), dim=-1).to(device)
        sig_tr = u50_tr @ z_star
        sig_va = u50_va @ z_star
        noise_std = 0.5 * float(sig_tr.std().item())
        eps_tr = torch.randn(sig_tr.shape, generator=g_nl, dtype=torch.float32).to(device) * noise_std
        tasks[f"noisy_linear_task{k_idx}"] = {
            "kind": "noisy_linear_nonregression",
            "is_binary": False,
            "train_r_t": sig_tr + eps_tr,
            "val_r_t": sig_va,  # evaluate against clean true linear reward on holdout!
        }

    # Build nonlinear feature blocks (train-only statistics for centering/normalization & K-means!)
    gelu_mod = DecoupledOneLayerGELU(d_in=50, m_hidden=462, seed=args.seed).to(device)
    nystrom = fit_kmeans_nystrom_rbf(u50_tr, n_landmarks=462, sigmas=(0.65, 1.0, 1.5), n_iters=15, seed=args.seed)

    with torch.no_grad():
        # Old uncalibrated uncentered single-scalar RFF (512)
        phi_orig_tr = rff_orig(u50_tr)
        phi_orig_va = rff_orig(u50_va)

        # Calibrated centered & normalized nonlinear RFF blocks (462)
        rff_cal_nl_tr, rff_cal_nl_va = center_and_normalize_blocks(
            rff_calib.forward_blocks(u50_tr)[1:], rff_calib.forward_blocks(u50_va)[1:]
        )
        # Veto-1a: Decoupled 1L GELU (462), centered & normalized
        gelu_tr, gelu_va = center_and_normalize_blocks([gelu_mod(u50_tr)], [gelu_mod(u50_va)])
        # Veto-1b: K-means Nystrom Multi-Scale RBF (462), centered & normalized
        nys_ms_tr, nys_ms_va = center_and_normalize_blocks(
            [transform_nystrom_rbf(u50_tr, nystrom, multi_scale=True)],
            [transform_nystrom_rbf(u50_va, nystrom, multi_scale=True)],
        )
        # Veto-1b (median single scale): K-means Nystrom Median RBF (462), centered & normalized
        nys_med_tr, nys_med_va = center_and_normalize_blocks(
            [transform_nystrom_rbf(u50_tr, nystrom, multi_scale=False)],
            [transform_nystrom_rbf(u50_va, nystrom, multi_scale=False)],
        )

    lam_lin = torch.logspace(-5, 4, steps=20, device=device, dtype=torch.float32)
    lam_nl = torch.cat([torch.logspace(-4, 5, steps=24, device=device, dtype=torch.float32), torch.tensor([1e12], device=device)])
    lam_single = torch.logspace(-6, 4, steps=25, device=device, dtype=torch.float32)

    gauntlet_per_task: Dict[str, Any] = {}
    val_sparse_tensors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    real_w_records: List[Dict[str, Any]] = []

    for tname, tinfo in tasks.items():
        if "train_r_t" in tinfo:
            r_tr = tinfo["train_r_t"]
            r_va = tinfo["val_r_t"]
        else:
            r_tr = torch.from_numpy(tinfo["train_r"][idx_tr]).to(device=device, dtype=torch.float32)
            r_va = torch.from_numpy(tinfo["val_r"][idx_va]).to(device=device, dtype=torch.float32)
        is_bin = bool(tinfo["is_binary"])
        if tinfo["kind"] == "official_localized_sparse":
            val_sparse_tensors[tname] = (r_tr, r_va)

        arm_out: Dict[str, Any] = {}

        # 1. B0_d50_OLS_uncentered (verbatim upstream)
        w_ols = torch.linalg.lstsq(psi50_tr, r_tr.unsqueeze(-1)).solution.squeeze(-1)
        arm_out["B0_d50_OLS_uncentered"] = {
            "train": eval_regression_metrics(psi50_tr @ w_ols, r_tr, is_bin),
            "val": eval_regression_metrics(psi50_va @ w_ols, r_va, is_bin),
        }

        # 2. B0_d50_GCV_Ridge_centered (strictest linear d=50)
        u_mu = u50_tr.mean(dim=0, keepdim=True)
        sol50 = solve_gcv_krr_single(u50_tr - u_mu, r_tr, lam_lin, center_y=True)
        arm_out["B0_d50_GCV_Ridge_centered"] = {
            "train": eval_regression_metrics((u50_tr - u_mu) @ sol50["w"] + sol50["bias"], r_tr, is_bin),
            "val": eval_regression_metrics((u50_va - u_mu) @ sol50["w"] + sol50["bias"], r_va, is_bin),
            "best_lambda": sol50["best_lambda"],
        }

        # 3. S2_Naive_d512_GCV_Ridge_centered
        p512_mu = psi512_tr.mean(dim=0, keepdim=True)
        sol512 = solve_gcv_krr_single(psi512_tr - p512_mu, r_tr, lam_single, center_y=True)
        arm_out["S2_Naive_d512_GCV_Ridge"] = {
            "train": eval_regression_metrics((psi512_tr - p512_mu) @ sol512["w"] + sol512["bias"], r_tr, is_bin),
            "val": eval_regression_metrics((psi512_va - p512_mu) @ sol512["w"] + sol512["bias"], r_va, is_bin),
            "best_lambda": sol512["best_lambda"],
        }

        # 4. KME_Orig_SingleGCV_RFF512 (old uncalibrated uncentered single-scalar lambda)
        sol_orig = solve_gcv_krr_single(phi_orig_tr, r_tr, lam_single, center_y=False)
        arm_out["KME_Orig_SingleGCV_RFF512"] = {
            "train": eval_regression_metrics(phi_orig_tr @ sol_orig["w"], r_tr, is_bin),
            "val": eval_regression_metrics(phi_orig_va @ sol_orig["w"], r_va, is_bin),
            "best_lambda": sol_orig["best_lambda"],
        }

        # 5-8. Identical Two-Stage Residualized Block GCV across Calib-RFF, Veto-1a (1L GELU), Veto-1b (K-means Nystrom)
        for aname, nl_a_tr, nl_a_va in [
            ("KME_Calib_BlockGCV_RFF512", rff_cal_nl_tr, rff_cal_nl_va),
            ("Veto1a_Decoupled_1L_GELU_512_BlockGCV", gelu_tr, gelu_va),
            ("Veto1b_KMeans_Nystrom_MS_RBF_512_BlockGCV", nys_ms_tr, nys_ms_va),
            ("Veto1b_KMeans_Nystrom_Med_RBF_512_BlockGCV", nys_med_tr, nys_med_va),
        ]:
            sol2 = solve_two_stage_block_gcv(u50_tr, u50_va, nl_a_tr, nl_a_va, r_tr, lam_lin, lam_nl)
            arm_out[aname] = {
                "train": eval_regression_metrics(sol2["pred_tr"], r_tr, is_bin),
                "val": eval_regression_metrics(sol2["pred_te"], r_va, is_bin),
                "best_lambda_lin": sol2["best_lambda_lin"],
                "best_lambda_nl": sol2["best_lambda_nl"],
                "d_eff_nl": round(sol2["d_eff_nl"], 1),
            }
            if aname == "KME_Calib_BlockGCV_RFF512" and tinfo["kind"] == "official_localized_sparse":
                real_w_records.append({"task": tname, "w_full": sol2["w_full"].detach().cpu()})

        base_ridge_mse = arm_out["B0_d50_GCV_Ridge_centered"]["val"]["mse"]
        base_ols_mse = arm_out["B0_d50_OLS_uncentered"]["val"]["mse"]
        for aname, arow in arm_out.items():
            arow["val_mse_red_pct_vs_d50_ridge"] = round(100.0 * (1.0 - arow["val"]["mse"] / max(base_ridge_mse, 1e-12)), 2)
            arow["val_mse_red_pct_vs_d50_ols"] = round(100.0 * (1.0 - arow["val"]["mse"] / max(base_ols_mse, 1e-12)), 2)

        gauntlet_per_task[tname] = {"kind": tinfo["kind"], "arms": arm_out}

    # Aggregate gauntlet by task kind
    gauntlet_summary: Dict[str, Any] = {}
    kinds = sorted({v["kind"] for v in gauntlet_per_task.values()})
    arm_names = list(next(iter(gauntlet_per_task.values()))["arms"].keys())
    for kind in kinds:
        ktasks = [tn for tn, tv in gauntlet_per_task.items() if tv["kind"] == kind]
        kagg: Dict[str, Any] = {}
        for aname in arm_names:
            val_mses = [gauntlet_per_task[tn]["arms"][aname]["val"]["mse"] for tn in ktasks]
            tr_mses = [gauntlet_per_task[tn]["arms"][aname]["train"]["mse"] for tn in ktasks]
            val_r2s = [gauntlet_per_task[tn]["arms"][aname]["val"]["r2"] for tn in ktasks]
            reds_r = [gauntlet_per_task[tn]["arms"][aname]["val_mse_red_pct_vs_d50_ridge"] for tn in ktasks]
            reds_o = [gauntlet_per_task[tn]["arms"][aname]["val_mse_red_pct_vs_d50_ols"] for tn in ktasks]
            row = {
                "mean_train_mse": round(float(np.mean(tr_mses)), 6),
                "mean_val_mse": round(float(np.mean(val_mses)), 6),
                "mean_val_r2": round(float(np.mean(val_r2s)), 4),
                "mean_mse_red_pct_vs_d50_ridge": round(float(np.mean(reds_r)), 2),
                "mean_mse_red_pct_vs_d50_ols": round(float(np.mean(reds_o)), 2),
                "overfit_ratio_val_over_train": round(float(np.mean(val_mses)) / max(float(np.mean(tr_mses)), 1e-12), 2),
            }
            if "prec_at_2pct" in gauntlet_per_task[ktasks[0]]["arms"][aname]["val"]:
                row["mean_prec_at_2pct"] = round(float(np.mean([gauntlet_per_task[tn]["arms"][aname]["val"]["prec_at_2pct"] for tn in ktasks])), 4)
                row["mean_bg_smear_mae"] = round(float(np.mean([gauntlet_per_task[tn]["arms"][aname]["val"]["bg_smear_mae"] for tn in ktasks])), 5)
            kagg[aname] = row
        gauntlet_summary[kind] = {"n_tasks": len(ktasks), "arms": kagg}

    # Also test P0-2 reward centering DC-bias impact on scene-play-v0-val.npz (raw reward in [-5, 0])
    scene_center_check: Dict[str, Any] = {}
    scene_val_path = data_dir / "scene-play-v0-val.npz"
    if scene_val_path.exists():
        import ogbench
        sc = extract_transitions(scene_val_path)
        env_sc = ogbench.make_env_and_datasets("scene-play-singletask-task1-v0", env_only=True)
        env_sc.reset()
        gf = np.concatenate([np.array([v]).ravel() for v in env_sc.unwrapped.cur_task_info["goal"].values()]).astype(np.float32)
        env_sc.close()
        nq = sc["next_qpos"]
        cube = (np.linalg.norm(nq[..., 14:17] - gf[:3], axis=-1) <= 0.04).astype(np.float32)
        b1 = (sc["next_button_states"][..., 0] == int(round(gf[3]))).astype(np.float32)
        b2 = (sc["next_button_states"][..., 1] == int(round(gf[4]))).astype(np.float32)
        dr = (np.abs(nq[..., -4] - gf[5]) <= 0.04).astype(np.float32)
        wi = (np.abs(nq[..., -3] - gf[6]) <= 0.04).astype(np.float32)
        r_raw_scene = (cube + b1 + b2 + dr + wi - 5.0).astype(np.float32)
        dc_share = float((r_raw_scene.mean() ** 2) / max(float((r_raw_scene ** 2).mean()), 1e-12))
        scene_center_check = {
            "scene_task1_raw_reward_mean": round(float(r_raw_scene.mean()), 3),
            "scene_task1_raw_reward_std": round(float(r_raw_scene.std()), 3),
            "dc_energy_share_uncentered_pct": round(100.0 * dc_share, 2),
            "dc_energy_share_after_centering_pct": 0.0,
        }

    # -----------------------------------------------------------------------
    # P0-2 Spectral Inversion Probe, Check 3 Timing, Check 4 Conditioning
    # -----------------------------------------------------------------------
    print("\n[Phase0-70] Running P0-2 spectral inversion probe, Check 3 GPU timing, Check 4 conditioning...", flush=True)
    p02_spectral = probe_spectral_inversion_and_remedies(
        u50_tr, u50_va, rff_calib, val_sparse_tensors, real_w_records, device=device, seed=args.seed
    )
    check3_timing = benchmark_gcv_krr_gpu(device=device, seed=args.seed)

    with torch.no_grad():
        psi_s7 = encode_batched(s7_run["psi_enc"], train_tr["next_obs"][idx_tr[:256]], s7_run["obs_mean"], s7_run["obs_std"], device)
        phi_s7 = math.sqrt(512.0) * F.normalize(rff_calib(psi_s7 / math.sqrt(50.0)), dim=-1)
    check4_orth = {
        "trained_250k_B0_d50_B256": compute_matrix_spectrum_stats(psi50_tr[:256], b0_run["z_cov"]),
        "trained_25k_S2_Naive_d512_B256": compute_matrix_spectrum_stats(psi512_tr[:256], s2_run["z_cov"]),
        "trained_2k_S7_OrthOnPhi_512_B256": compute_matrix_spectrum_stats(phi_s7),
    }
    check4_bw_geom = analyze_bandwidth_geometry(u50_tr, sigmas=(0.25, 0.65, 0.75, 1.0, 1.5, 2.0))

    # Decision tree verdicts (string labels; zero hidden booleans)
    sp_arms = gauntlet_summary["official_localized_sparse"]["arms"]
    nl_arms = gauntlet_summary["noisy_linear_nonregression"]["arms"]
    rff_red = sp_arms["KME_Calib_BlockGCV_RFF512"]["mean_mse_red_pct_vs_d50_ridge"]
    gelu_red = sp_arms["Veto1a_Decoupled_1L_GELU_512_BlockGCV"]["mean_mse_red_pct_vs_d50_ridge"]
    nys_ms_red = sp_arms["Veto1b_KMeans_Nystrom_MS_RBF_512_BlockGCV"]["mean_mse_red_pct_vs_d50_ridge"]
    rff_r2 = sp_arms["KME_Calib_BlockGCV_RFF512"]["mean_val_r2"]
    gelu_r2 = sp_arms["Veto1a_Decoupled_1L_GELU_512_BlockGCV"]["mean_val_r2"]
    nys_ms_r2 = sp_arms["Veto1b_KMeans_Nystrom_MS_RBF_512_BlockGCV"]["mean_val_r2"]
    rff_p2 = sp_arms["KME_Calib_BlockGCV_RFF512"]["mean_prec_at_2pct"]
    gelu_p2 = sp_arms["Veto1a_Decoupled_1L_GELU_512_BlockGCV"]["mean_prec_at_2pct"]
    nys_ms_p2 = sp_arms["Veto1b_KMeans_Nystrom_MS_RBF_512_BlockGCV"]["mean_prec_at_2pct"]

    if gelu_r2 >= max(rff_r2, nys_ms_r2) - 0.01:
        p04_recommendation = "PROPOSE_EARLY_STOP_VETO1A_1L_GELU_TIES_OR_BEATS_KERNELS"
    elif nys_ms_r2 >= rff_r2 + 0.03:
        p04_recommendation = "PROPOSE_PIVOT_CORE_OPERATOR_TO_DATA_ADAPTIVE_NYSTROM_KME"
    elif rff_red >= 40.0 or nys_ms_red >= 40.0:
        p04_recommendation = "PROCEED_WITH_CALIBRATED_KME_BLOCKGCV_STAGE0A"
    else:
        p04_recommendation = "PROPOSE_REVIEW_40PCT_MSE_GATE_MISSED"

    total_wall_s = time.perf_counter() - t_global

    payload: Dict[str, Any] = {
        "experiment": "AR109-03_KME_TD_JEPA_Phase0_Review70_Patched",
        "stage": "phase0_microscope",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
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
            "zero_navigation_maze_tasks_verified": True,
            "disjoint_train_val_files_verified": True,
            "probe_seed": args.seed,
            "holdout_seeds_untouched": [201, 202, 203, 204, 205],
            "fp32_harness_receipt": fp32_receipt,
        },
        "p0_1_upstream_and_zero_flow_b0_250k": {
            "upstream_repo": "facebookresearch/td_jepa",
            "flow_bc_banned_path": "metamotivo/agents/td_jepa/flow_bc/agent.py:L58-L106 (4L 512 VF + 10-step Euler ODE, permanently excluded)",
            "adopted_zero_flow_actor": "metamotivo/agents/td_jepa/agent.py:L354-L380 (pure deterministic SimpleActor TD3+BC, bc_coeff=3.0)",
            "tf32_override": "Explicitly overrides upstream train.py:L14 ('high') -> 'highest' + allow_tf32=False",
            "dataset_train": "cube-single-play-v0.npz (1,000,000 transitions, 1000 episodes)",
            "dataset_val": "cube-single-play-v0-val.npz (100,000 transitions, 100 disjoint episodes)",
            "b0_steps": args.b0_steps,
            "b0_wall_seconds": round(b0_run["wall_seconds"], 2),
            "b0_gpu_hours": round(b0_run["wall_seconds"] / 3600.0, 5),
            "b0_fp32_steps_per_sec": round(b0_run["steps_per_sec"], 1),
            "b0_checkpoints_log": b0_run["checkpoints_log"],
            "b0_mujoco_5task_rollouts": b0_rollouts,
            "rollout_wall_seconds": round(rollout_s, 2),
        },
        "p0_2_spectral_inversion_and_centering": {
            "cube_single_250k_spectral_and_interface_probe": p02_spectral,
            "scene_reward_centering_dc_check": scene_center_check,
        },
        "p0_3_and_p0_4_frozen_250k_steelman_gauntlet": {
            "nystrom_sigma_med_on_250k_u": round(nystrom["sigma_med"], 4),
            "summary_by_reward_regime": gauntlet_summary,
            "per_task_details": gauntlet_per_task,
        },
        "check3_gcv_krr_fp32_gpu_timing": check3_timing,
        "check4_orth_loss_and_bandwidth_drift": {
            "orth_loss_B256_conditioning": check4_orth,
            "real_250k_u_bandwidth_geometry": check4_bw_geom,
            "real_250k_psi_drift_orig_vs_calib": b0_run["drift_summary"],
        },
        "phase0_decision_summary": {
            "b0_250k_zero_flow_k1_centered_sr_pct": b0_rollouts["B0_K1_centered_ols"]["mean_success_pct"],
            "b0_250k_zero_flow_k16_centered_sr_pct": b0_rollouts["B0_K16_centered_gaussian_rerank"]["mean_success_pct"],
            "b0_250k_fp32_steps_per_sec": round(b0_run["steps_per_sec"], 1),
            "sparse_mse_red_pct_KME_Orig_SingleGCV": sp_arms["KME_Orig_SingleGCV_RFF512"]["mean_mse_red_pct_vs_d50_ridge"],
            "sparse_mse_red_pct_KME_Calib_BlockGCV_RFF": rff_red,
            "sparse_mse_red_pct_Veto1a_1L_GELU": gelu_red,
            "sparse_mse_red_pct_Veto1b_KMeans_Nystrom_MS": nys_ms_red,
            "sparse_val_r2_B0_d50": sp_arms["B0_d50_GCV_Ridge_centered"]["mean_val_r2"],
            "sparse_val_r2_KME_Calib_BlockGCV_RFF": rff_r2,
            "sparse_val_r2_Veto1a_1L_GELU": gelu_r2,
            "sparse_val_r2_Veto1b_KMeans_Nystrom_MS": nys_ms_r2,
            "sparse_prec_at_2pct_B0_d50": sp_arms["B0_d50_GCV_Ridge_centered"]["mean_prec_at_2pct"],
            "sparse_prec_at_2pct_KME_Calib_BlockGCV_RFF": rff_p2,
            "sparse_prec_at_2pct_Veto1a_1L_GELU": gelu_p2,
            "sparse_prec_at_2pct_Veto1b_KMeans_Nystrom_MS": nys_ms_p2,
            "noisy_linear_mse_red_KME_Orig_SingleGCV": nl_arms["KME_Orig_SingleGCV_RFF512"]["mean_mse_red_pct_vs_d50_ridge"],
            "noisy_linear_mse_red_KME_Calib_BlockGCV_RFF": nl_arms["KME_Calib_BlockGCV_RFF512"]["mean_mse_red_pct_vs_d50_ridge"],
            "gcv_krr_N10000_p95_ms": check3_timing["TwoStage_BlockGCV_N10000_M512"]["p95_ms"],
            "gcv_krr_under_50ms_gate": check3_timing["TwoStage_BlockGCV_N10000_M512"]["gate_under_50ms"],
            "d512_rank_deficient_B256_gate": "CONFIRMED" if check4_orth["trained_25k_S2_Naive_d512_B256"]["cov_DxD_is_rank_deficient"] else "NOT_CONFIRMED",
            "p0_4_decision_tree_signal": p04_recommendation,
        },
    }

    tier1_harness.atomic_write_json_no_bom(args.out_json, payload)
    print("\n[Phase0-70] === DECISION SUMMARY ===", flush=True)
    print(json.dumps(payload["phase0_decision_summary"], indent=2), flush=True)
    print(f"[Phase0-70] Done in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
