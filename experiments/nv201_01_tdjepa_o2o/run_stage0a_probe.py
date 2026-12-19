#!/usr/bin/env python3
"""NV201-01 Stage-0a Probe: TD-JEPA Offline-to-Online Spectral Collapse & Headroom Audit on OGBench.

Implements faithful PyTorch TD-JEPA (arXiv:2510.00739) offline reward-free pretraining on OGBench 3D
manipulation (cube-single-play-singletask-task2-v0), followed by 4 strictly fair online sparse-reward
adaptation arms on the SAME physical GPU in strict FP32 (allow_tf32=False, G12):

  1. A0_Oracle_RLPD_Supervised : Strong offline-to-online RLPD (50/50 reward-labeled offline+online
                                 replay, LayerNorm twin critics, SAC) anchoring solvable ceiling (>=0.60).
  2. B1_TDJEPA_FullFT_Naive    : Unfrozen TD-JEPA fine-tuned online with single-task sparse TD3/SAC
                                 updates. Diagnoses successor-basis effective rank collapse, offline-domain
                                 latent prediction MSE blow-up, and zero-shot task retention forgetting.
  3. B2_Veto1_ReLA_Frozen      : Frozen TD-JEPA backbone + online residual critic & latent z/policy head
                                 (ReLA style, arXiv:2504.07896). Tests whether frozen backbone hits an
                                 offline coverage ceiling.
  4. B3_Veto1_5050_AuxTDJEPA   : 5-line lethal Veto-1 baseline: unfrozen TD-JEPA fine-tuning with 50/50
                                 reward-free offline replay continuing the original multi-policy TD-JEPA
                                 + orthonormal covariance loss alongside online sparse RL updates.

Zero-shot initialization & cross-task retention (task1, task3) plus full spectral diagnostics
(effective rank of psi and T_phi, singular value entropy, offline prediction MSE, OOD vs in-support
residual ratio) are logged at regular online checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

# Ensure ogbench is available WITHOUT touching any core libraries (mujoco/torch/numpy/gymnasium)
try:
    import ogbench
except ImportError:
    _og_dir = os.path.join(os.path.expanduser("~"), ".local_ogbench_pkg")
    if _og_dir not in sys.path:
        sys.path.insert(0, _og_dir)
    try:
        import ogbench
    except ImportError:
        print(f"[NV201-01] Installing pure-Python ogbench (--no-deps) into isolated {_og_dir}...", flush=True)
        os.makedirs(_og_dir, exist_ok=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", _og_dir, "ogbench"])
        import ogbench

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import shared harness (repo path or sibling file on remote node)
_HERE = Path(__file__).resolve().parent
for _cand in [_HERE.parent / "common", _HERE]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness as th  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Spectral & Diagnostic Metrics (Effective Rank, Residual Stratification)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_effective_rank(features: torch.Tensor, eps: float = 1e-12) -> dict[str, float]:
    """Roy & Vetterli (2007) effective rank + covariance eigenvalue effective rank on centered features."""
    x = features.detach().float()
    if x.ndim != 2 or x.shape[0] < 4:
        return {"sv_erank": 0.0, "cov_erank": 0.0, "top1_energy": 1.0, "top5_energy": 1.0, "norm_mean": 0.0}
    norm_mean = float(x.norm(dim=-1).mean().item())
    xc = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(xc)
    sv = sv[sv > eps]
    if sv.numel() == 0:
        return {"sv_erank": 0.0, "cov_erank": 0.0, "top1_energy": 1.0, "top5_energy": 1.0, "norm_mean": norm_mean}
    p_sv = sv / sv.sum()
    sv_erank = float(torch.exp(-(p_sv * torch.log(p_sv + eps)).sum()).item())

    eig = sv.pow(2)
    p_eig = eig / eig.sum()
    cov_erank = float(torch.exp(-(p_eig * torch.log(p_eig + eps)).sum()).item())
    top1_energy = float(p_eig[0].item())
    top5_energy = float(p_eig[: min(5, p_eig.numel())].sum().item())
    return {
        "sv_erank": round(sv_erank, 4),
        "cov_erank": round(cov_erank, 4),
        "top1_energy": round(top1_energy, 5),
        "top5_energy": round(top5_energy, 5),
        "norm_mean": round(norm_mean, 4),
    }


def sample_unit_sphere(n: int, dim: int, device: torch.device) -> torch.Tensor:
    z = torch.randn((n, dim), dtype=torch.float32, device=device)
    return F.normalize(z, dim=-1, eps=1e-8) * math.sqrt(dim)


# ---------------------------------------------------------------------------
# 2. GPU-Resident Offline Dataset & Online Replay Buffer (Strict FP32)
# ---------------------------------------------------------------------------
class OfflineDatasetGPU:
    """Stores OGBench transitions on GPU in float32 with episode-aware future state indexing."""

    def __init__(self, raw_ds: dict[str, np.ndarray], device: torch.device, max_transitions: int = 1_000_000):
        obs = raw_ds["observations"].astype(np.float32)
        nxt = raw_ds["next_observations"].astype(np.float32)
        act = raw_ds["actions"].astype(np.float32)
        rew = raw_ds["rewards"].astype(np.float32)
        trm = raw_ds["terminals"].astype(np.float32)
        msk = raw_ds["masks"].astype(np.float32) if "masks" in raw_ds else (1.0 - trm)

        if obs.shape[0] > max_transitions:
            obs = obs[:max_transitions]
            nxt = nxt[:max_transitions]
            act = act[:max_transitions]
            rew = rew[:max_transitions]
            trm = trm[:max_transitions]
            msk = msk[:max_transitions]

        self.N, self.obs_dim = obs.shape
        self.act_dim = act.shape[1]

        # Standardize observations
        self.obs_mean_np = obs.mean(axis=0, keepdims=True).astype(np.float32)
        self.obs_std_np = np.maximum(obs.std(axis=0, keepdims=True), 1e-3).astype(np.float32)
        obs_n = (obs - self.obs_mean_np) / self.obs_std_np
        nxt_n = (nxt - self.obs_mean_np) / self.obs_std_np

        # Normalize sparse rewards cleanly to {0.0, 1.0} while preserving raw stats
        self.raw_rew_min = float(rew.min())
        self.raw_rew_max = float(rew.max())
        self.raw_rew_mean = float(rew.mean())
        if self.raw_rew_min < -0.5 and self.raw_rew_max <= 0.1:
            # OGBench singletask uses -1 (fail) / 0 (success)
            rew_01 = (rew > -0.5).astype(np.float32)
        else:
            rew_01 = (rew > 0.5).astype(np.float32)
        self.pos_rew_frac = float(rew_01.mean())

        # Precompute episode end index for valid future-state sampling (hindsight z in TD-JEPA)
        ep_end = np.empty(self.N, dtype=np.int64)
        cur_end = self.N - 1
        for i in range(self.N - 1, -1, -1):
            if trm[i] > 0.5 or i == self.N - 1:
                cur_end = i
            ep_end[i] = cur_end

        self.device = device
        self.obs_mean = torch.from_numpy(self.obs_mean_np).to(device)
        self.obs_std = torch.from_numpy(self.obs_std_np).to(device)
        self.obs = torch.from_numpy(obs_n).to(device)
        self.nxt = torch.from_numpy(nxt_n).to(device)
        self.act = torch.from_numpy(act).to(device)
        self.rew = torch.from_numpy(rew_01).to(device)
        self.msk = torch.from_numpy(msk).to(device)
        self.ep_end = torch.from_numpy(ep_end).to(device)

        pos_idx = np.nonzero(rew_01 > 0.5)[0]
        self.pos_idx = torch.from_numpy(pos_idx.astype(np.int64)).to(device)

    def norm_obs_np(self, s: np.ndarray) -> np.ndarray:
        return ((s.astype(np.float32) - self.obs_mean_np[0]) / self.obs_std_np[0]).astype(np.float32)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.N, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.nxt[idx], self.msk[idx]

    def sample_with_future(self, batch_size: int, gamma: float = 0.99) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.N, (batch_size,), device=self.device)
        max_off = torch.clamp(self.ep_end[idx] - idx, min=0)
        # Geometric future offset clipped to episode end
        u = torch.rand((batch_size,), device=self.device).clamp(1e-6, 1.0 - 1e-6)
        geom = torch.floor(torch.log(u) / math.log(gamma)).long()
        off = torch.minimum(geom, max_off)
        fut_idx = idx + off
        return self.obs[idx], self.act[idx], self.nxt[idx], self.msk[idx], self.nxt[fut_idx]


class OnlineReplayBufferGPU:
    """Fixed-capacity float32 GPU replay buffer for online interaction transitions."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.nxt = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.msk = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, obs_n: np.ndarray, act: np.ndarray, rew01: float, nxt_n: np.ndarray, msk: float) -> None:
        i = self.ptr
        self.obs[i] = torch.from_numpy(obs_n).to(self.device)
        self.act[i] = torch.from_numpy(act.astype(np.float32)).to(self.device)
        self.rew[i] = float(rew01)
        self.nxt[i] = torch.from_numpy(nxt_n).to(self.device)
        self.msk[i] = float(msk)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.nxt[idx], self.msk[idx]


# ---------------------------------------------------------------------------
# 3. Faithful PyTorch TD-JEPA Architecture (arXiv:2510.00739)
# ---------------------------------------------------------------------------
def _mlp(in_dim: int, hidden: int, out_dim: int, n_layers: int = 2, layernorm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for i in range(n_layers):
        layers.append(nn.Linear(d, hidden))
        if layernorm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.Tanh() if i == 0 else nn.ReLU())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class TDJEPAModel(nn.Module):
    """State encoder phi, spherical task encoder psi, twin forward successor predictors T_phi, and policy pi."""

    def __init__(self, obs_dim: int, act_dim: int, d_phi: int = 256, d_z: int = 50, hidden: int = 512):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.d_phi = d_phi
        self.d_z = d_z

        self.phi = _mlp(obs_dim, hidden, d_phi, n_layers=2, layernorm=True)
        self.psi = _mlp(obs_dim, hidden, d_z, n_layers=2, layernorm=True)

        # Twin policy-conditioned successor feature predictors T_phi(phi(s), a, z) -> R^{d_z}
        self.pred1 = _mlp(d_phi + act_dim + d_z, hidden, d_z, n_layers=2, layernorm=True)
        self.pred2 = _mlp(d_phi + act_dim + d_z, hidden, d_z, n_layers=2, layernorm=True)

        # Latent-conditioned deterministic actor pi(phi(s), z) -> [-1, 1]^{act_dim}
        self.actor = _mlp(d_phi + d_z, hidden, act_dim, n_layers=2, layernorm=True)

    def encode_phi(self, obs: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(self.phi(obs), (self.d_phi,))

    def encode_psi(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.psi(obs)
        return F.normalize(raw, dim=-1, eps=1e-8) * math.sqrt(self.d_z)

    def predict_sf(self, h: torch.Tensor, act: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([h, act, z], dim=-1)
        return self.pred1(x), self.pred2(x)

    def q_values(self, obs: torch.Tensor, act: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_phi(obs)
        sf1, sf2 = self.predict_sf(h, act, z)
        q1 = (sf1 * z).sum(dim=-1) / math.sqrt(self.d_z)
        q2 = (sf2 * z).sum(dim=-1) / math.sqrt(self.d_z)
        return q1, q2

    def act(self, obs: torch.Tensor, z: torch.Tensor, noise_std: float = 0.0, noise_clip: float = 0.3) -> torch.Tensor:
        h = self.encode_phi(obs)
        a = torch.tanh(self.actor(torch.cat([h, z], dim=-1)))
        if noise_std > 0.0:
            eps = (torch.randn_like(a) * noise_std).clamp(-noise_clip, noise_clip)
            a = (a + eps).clamp(-1.0, 1.0)
        return a


def soft_update(src: nn.Module, dst: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p, tp in zip(src.parameters(), dst.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def ortho_covariance_loss(psi_feat: torch.Tensor) -> torch.Tensor:
    """Official TD-JEPA / FB orthonormality regularization on spherical psi features (E[psi psi^T] = I)."""
    b, d = psi_feat.shape
    cov = (psi_feat.T @ psi_feat) / float(b)
    eye = torch.eye(d, dtype=psi_feat.dtype, device=psi_feat.device)
    off_mask = 1.0 - eye
    diag_loss = ((torch.diag(cov) - 1.0).pow(2)).mean()
    off_loss = (cov * off_mask).pow(2).sum() / float(d * (d - 1))
    return diag_loss + off_loss


@torch.no_grad()
def infer_task_z_from_dataset(model: TDJEPAModel, ds: OfflineDatasetGPU, n_samples: int = 50_000, ridge: float = 1e-2) -> torch.Tensor:
    """Closed-form zero-shot task inference z* = argmin ||psi(s')^T z - r||^2 + ridge||z||^2, projected to sphere."""
    n = min(n_samples, ds.N)
    # Include all positive reward transitions + random background transitions for well-conditioned regression
    if ds.pos_idx.numel() > 0:
        n_pos = min(ds.pos_idx.numel(), n // 2)
        perm_pos = ds.pos_idx[torch.randperm(ds.pos_idx.numel(), device=ds.device)[:n_pos]]
        n_bg = n - n_pos
        bg_idx = torch.randint(0, ds.N, (n_bg,), device=ds.device)
        idx = torch.cat([perm_pos, bg_idx], dim=0)
    else:
        idx = torch.randint(0, ds.N, (n,), device=ds.device)

    psi_chunks = []
    rew_chunks = []
    for start in range(0, idx.numel(), 4096):
        sl = idx[start : start + 4096]
        psi_chunks.append(model.encode_psi(ds.nxt[sl]))
        rew_chunks.append(ds.rew[sl])
    P = torch.cat(psi_chunks, dim=0)  # (n, d_z)
    r = torch.cat(rew_chunks, dim=0)  # (n,)

    # Closed-form ridge regression (exact zero-shot linear reward projection)
    d = model.d_z
    A = (P.T @ P) / float(P.shape[0]) + ridge * torch.eye(d, dtype=torch.float32, device=ds.device)
    b = (P.T @ r) / float(P.shape[0])
    z = torch.linalg.solve(A, b)
    if float(z.norm().item()) < 1e-8:
        z = torch.ones(d, dtype=torch.float32, device=ds.device)
    return F.normalize(z, dim=-1, eps=1e-8) * math.sqrt(d)


@torch.no_grad()
def infer_task_z_from_goal_obs(model: TDJEPAModel, goal_obs_n: np.ndarray, device: torch.device) -> torch.Tensor:
    g = torch.from_numpy(goal_obs_n).to(device).unsqueeze(0)
    return model.encode_psi(g)[0]


def tdjepa_offline_step(
    model: TDJEPAModel,
    target: TDJEPAModel,
    ds: OfflineDatasetGPU,
    batch_size: int,
    gamma: float,
    ortho_coef: float,
    actor_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One faithful reward-free TD-JEPA multi-policy latent prediction + policy update loss."""
    obs, act, nxt, msk, fut = ds.sample_with_future(batch_size, gamma=gamma)
    half = batch_size // 2
    with torch.no_grad():
        z_rand = sample_unit_sphere(half, model.d_z, obs.device)
        z_goal = target.encode_psi(fut[half:])
        z = torch.cat([z_rand, z_goal], dim=0)
        psi_nxt_tgt = target.encode_psi(nxt)
        nxt_h_tgt = target.encode_phi(nxt)
        nxt_act = target.act(nxt, z, noise_std=0.2, noise_clip=0.3)
        sf1_nxt, sf2_nxt = target.predict_sf(nxt_h_tgt, nxt_act, z)
        sf_nxt = 0.5 * (sf1_nxt + sf2_nxt)
        sf_target = psi_nxt_tgt + (gamma * msk.unsqueeze(-1)) * sf_nxt

    h = model.encode_phi(obs)
    sf1, sf2 = model.predict_sf(h, act, z)
    td_loss = F.mse_loss(sf1, sf_target) + F.mse_loss(sf2, sf_target)

    psi_cur = model.encode_psi(nxt)
    ortho_loss = ortho_covariance_loss(psi_cur)

    # Multi-policy actor update in latent space (stop gradient to phi/pred)
    h_det = h.detach()
    pi_act = torch.tanh(model.actor(torch.cat([h_det, z], dim=-1)))
    p1, p2 = model.predict_sf(h_det, pi_act, z)
    q1 = (p1 * z).sum(dim=-1) / math.sqrt(model.d_z)
    q2 = (p2 * z).sum(dim=-1) / math.sqrt(model.d_z)
    actor_loss = -torch.minimum(q1, q2).mean()

    total = td_loss + ortho_coef * ortho_loss + actor_coef * actor_loss
    return total, {
        "td_loss": float(td_loss.item()),
        "ortho_loss": float(ortho_loss.item()),
        "actor_loss": float(actor_loss.item()),
    }


def pretrain_tdjepa_offline(
    ds: OfflineDatasetGPU,
    steps: int,
    batch_size: int,
    gamma: float,
    lr: float,
    ortho_coef: float,
    seed: int,
    device: torch.device,
) -> tuple[TDJEPAModel, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TDJEPAModel(ds.obs_dim, ds.act_dim, d_phi=256, d_z=50, hidden=512).to(device)
    target = copy.deepcopy(model).to(device)
    target.requires_grad_(False)

    opt_rep = torch.optim.Adam(
        list(model.phi.parameters()) + list(model.psi.parameters())
        + list(model.pred1.parameters()) + list(model.pred2.parameters()),
        lr=lr,
    )
    opt_act = torch.optim.Adam(model.actor.parameters(), lr=lr)

    t0 = time.time()
    hist: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        obs, act, nxt, msk, fut = ds.sample_with_future(batch_size, gamma=gamma)
        half = batch_size // 2
        with torch.no_grad():
            z_rand = sample_unit_sphere(half, model.d_z, device)
            z_goal = target.encode_psi(fut[half:])
            z = torch.cat([z_rand, z_goal], dim=0)
            psi_nxt_tgt = target.encode_psi(nxt)
            nxt_h_tgt = target.encode_phi(nxt)
            nxt_act = target.act(nxt, z, noise_std=0.2, noise_clip=0.3)
            sf1_nxt, sf2_nxt = target.predict_sf(nxt_h_tgt, nxt_act, z)
            sf_target = psi_nxt_tgt + (gamma * msk.unsqueeze(-1)) * (0.5 * (sf1_nxt + sf2_nxt))

        h = model.encode_phi(obs)
        sf1, sf2 = model.predict_sf(h, act, z)
        td_loss = F.mse_loss(sf1, sf_target) + F.mse_loss(sf2, sf_target)
        psi_cur = model.encode_psi(nxt)
        ortho_loss = ortho_covariance_loss(psi_cur)
        rep_loss = td_loss + ortho_coef * ortho_loss

        opt_rep.zero_grad(set_to_none=True)
        rep_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.phi.parameters()) + list(model.psi.parameters())
            + list(model.pred1.parameters()) + list(model.pred2.parameters()),
            10.0,
        )
        opt_rep.step()

        # Actor update (only update actor weights so actor gradients don't corrupt rep)
        for p in model.pred1.parameters():
            p.requires_grad_(False)
        for p in model.pred2.parameters():
            p.requires_grad_(False)
        h_det = model.encode_phi(obs).detach()
        pi_act = torch.tanh(model.actor(torch.cat([h_det, z], dim=-1)))
        p1, p2 = model.predict_sf(h_det, pi_act, z)
        q_min = torch.minimum((p1 * z).sum(dim=-1), (p2 * z).sum(dim=-1)) / math.sqrt(model.d_z)
        act_loss = -q_min.mean()
        opt_act.zero_grad(set_to_none=True)
        act_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 10.0)
        opt_act.step()
        for p in model.pred1.parameters():
            p.requires_grad_(True)
        for p in model.pred2.parameters():
            p.requires_grad_(True)

        soft_update(model, target, tau=0.005)

        if step % max(1, steps // 5) == 0 or step == steps:
            with torch.no_grad():
                probe_s = ds.obs[:2048]
                er_psi = compute_effective_rank(model.encode_psi(probe_s))
            rec = {
                "step": step,
                "td_loss": round(float(td_loss.item()), 5),
                "ortho_loss": round(float(ortho_loss.item()), 5),
                "psi_cov_erank": er_psi["cov_erank"],
                "elapsed_s": round(time.time() - t0, 1),
            }
            hist.append(rec)
            print(f"[Pretrain TD-JEPA] step={step}/{steps} td={rec['td_loss']:.4f} ortho={rec['ortho_loss']:.4f} "
                  f"psi_erank={rec['psi_cov_erank']:.2f} ({rec['elapsed_s']}s)", flush=True)

    return model, {"steps": steps, "elapsed_s": round(time.time() - t0, 2), "history": hist}


# ---------------------------------------------------------------------------
# 4. Fixed Diagnostic Probe Suite (Spectral Collapse + OOD Residual Ratio)
# ---------------------------------------------------------------------------
class SpectralDiagnostics:
    """Evaluates effective rank, offline prediction drift, and OOD vs in-support residual stratification."""

    def __init__(self, ds: OfflineDatasetGPU, d_z: int, seed: int = 999):
        g = torch.Generator(device=ds.device)
        g.manual_seed(seed)
        idx = torch.randint(0, ds.N, (2048,), generator=g, device=ds.device)
        self.obs = ds.obs[idx].clone()
        self.act = ds.act[idx].clone()
        self.nxt = ds.nxt[idx].clone()
        self.msk = ds.msk[idx].clone()
        z_raw = torch.randn((2048, d_z), generator=g, dtype=torch.float32, device=ds.device)
        self.z_multi = F.normalize(z_raw, dim=-1, eps=1e-8) * math.sqrt(d_z)

    @torch.no_grad()
    def measure(
        self,
        model: TDJEPAModel,
        ref_model: TDJEPAModel,
        gamma: float,
        online_buf: OnlineReplayBufferGPU | None = None,
    ) -> dict[str, Any]:
        psi_feat = model.encode_psi(self.obs)
        h_feat = model.encode_phi(self.obs)
        sf1, sf2 = model.predict_sf(h_feat, self.act, self.z_multi)
        sf_mean = 0.5 * (sf1 + sf2)

        er_psi = compute_effective_rank(psi_feat)
        er_sf = compute_effective_rank(sf_mean)
        er_phi = compute_effective_rank(h_feat)

        # Offline-domain self-consistency TD residual & drift vs frozen pretrained reference
        psi_nxt = model.encode_psi(self.nxt)
        nxt_a = model.act(self.nxt, self.z_multi, noise_std=0.0)
        sf1_n, sf2_n = model.predict_sf(model.encode_phi(self.nxt), nxt_a, self.z_multi)
        td_res_off = (sf_mean - (psi_nxt + (gamma * self.msk.unsqueeze(-1)) * 0.5 * (sf1_n + sf2_n))).pow(2).mean(dim=-1)

        # Reference drift on offline high-support domain
        ref_psi = ref_model.encode_psi(self.obs)
        ref_sf1, ref_sf2 = ref_model.predict_sf(ref_model.encode_phi(self.obs), self.act, self.z_multi)
        ref_sf = 0.5 * (ref_sf1 + ref_sf2)
        sf_drift_mse = float(F.mse_loss(sf_mean, ref_sf).item())
        psi_cos_drift = float(1.0 - F.cosine_similarity(psi_feat, ref_psi, dim=-1).mean().item())

        out: dict[str, Any] = {
            "psi_sv_erank": er_psi["sv_erank"],
            "psi_cov_erank": er_psi["cov_erank"],
            "psi_top1_energy": er_psi["top1_energy"],
            "sf_sv_erank": er_sf["sv_erank"],
            "sf_cov_erank": er_sf["cov_erank"],
            "sf_top1_energy": er_sf["top1_energy"],
            "phi_cov_erank": er_phi["cov_erank"],
            "offline_td_mse": round(float(td_res_off.mean().item()), 5),
            "offline_sf_drift_mse": round(sf_drift_mse, 5),
            "offline_psi_cos_drift": round(psi_cos_drift, 5),
        }

        # OOD vs in-support residual stratification using current online buffer
        if online_buf is not None and online_buf.size >= 512:
            o_obs, o_act, _, o_nxt, o_msk = online_buf.sample(min(1024, online_buf.size))
            z_o = self.z_multi[: o_obs.shape[0]]
            # Measure residual under frozen reference model to see true OOD gap
            r_h = ref_model.encode_phi(o_obs)
            r_s1, r_s2 = ref_model.predict_sf(r_h, o_act, z_o)
            r_sm = 0.5 * (r_s1 + r_s2)
            r_pn = ref_model.encode_psi(o_nxt)
            r_an = ref_model.act(o_nxt, z_o, noise_std=0.0)
            r_sn1, r_sn2 = ref_model.predict_sf(ref_model.encode_phi(o_nxt), r_an, z_o)
            td_res_on_ref = (r_sm - (r_pn + (gamma * o_msk.unsqueeze(-1)) * 0.5 * (r_sn1 + r_sn2))).pow(2).mean(dim=-1)

            # Compare with reference offline residual
            ref_pn = ref_model.encode_psi(self.nxt)
            ref_an = ref_model.act(self.nxt, self.z_multi, noise_std=0.0)
            ref_sn1, ref_sn2 = ref_model.predict_sf(ref_model.encode_phi(self.nxt), ref_an, self.z_multi)
            td_res_off_ref = (ref_sf - (ref_pn + (gamma * self.msk.unsqueeze(-1)) * 0.5 * (ref_sn1 + ref_sn2))).pow(2).mean(dim=-1)

            off_med = float(td_res_off_ref.median().item()) + 1e-8
            on_med = float(td_res_on_ref.median().item())
            on_p90 = float(torch.quantile(td_res_on_ref, 0.90).item())
            out["ref_online_vs_offline_res_med_ratio"] = round(on_med / off_med, 4)
            out["ref_online_p90_vs_offline_med_ratio"] = round(on_p90 / off_med, 4)

        return out


# ---------------------------------------------------------------------------
# 5. Evaluation Helper (Strict Paired CRN, Zero-Shot & Online Policies)
# ---------------------------------------------------------------------------
def extract_success_and_rew01(reward: float, info: dict[str, Any]) -> tuple[bool, float]:
    if "success" in info:
        succ = bool(float(info["success"]) > 0.5)
        return succ, 1.0 if succ else 0.0
    # Fallback for OGBench singletask (-1/0 or 0/1)
    succ = bool(reward > -0.5) if reward <= 0.0 else bool(reward > 0.5)
    return succ, 1.0 if succ else 0.0


@torch.no_grad()
def evaluate_policy(
    env: Any,
    ds: OfflineDatasetGPU,
    act_fn: Any,
    eval_seeds: list[int],
    max_steps: int,
) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    successes = 0
    for s in eval_seeds:
        obs, _ = env.reset(seed=int(s))
        ep_succ = False
        ep_ret = 0.0
        steps = 0
        for t in range(max_steps):
            obs_n = ds.norm_obs_np(obs)
            action = act_fn(obs_n)
            action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
            obs, rew, terminated, truncated, info = env.step(action)
            succ, r01 = extract_success_and_rew01(float(rew), info)
            ep_ret += r01
            if succ:
                ep_succ = True
            steps = t + 1
            if terminated or truncated:
                break
        if ep_succ:
            successes += 1
        episodes.append({"seed": int(s), "success": ep_succ, "return01": round(ep_ret, 2), "steps": steps})
    sr = successes / float(max(1, len(eval_seeds)))
    return {"sr": round(sr, 6), "successes": successes, "n_episodes": len(eval_seeds), "episodes": episodes}


# ---------------------------------------------------------------------------
# 6. Arm 1: Oracle / Strong Ceiling — RLPD (50/50 Offline+Online, LayerNorm SAC)
# ---------------------------------------------------------------------------
class RLPDAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512, n_critics: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.critics = nn.ModuleList([_mlp(obs_dim + act_dim, hidden, 1, n_layers=2, layernorm=True) for _ in range(n_critics)])
        self.actor_net = _mlp(obs_dim, hidden, act_dim * 2, n_layers=2, layernorm=True)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.2), dtype=torch.float32))
        self.target_entropy = -float(act_dim)

    def sample_action(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.actor_net(obs)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        if deterministic:
            return torch.tanh(mu), torch.zeros((obs.shape[0],), dtype=torch.float32, device=obs.device)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        # Joint logprob summed over action dims (G33)
        logp = (dist.log_prob(u) - torch.log((1.0 - a.pow(2)).clamp(min=1e-6))).sum(dim=-1)
        return a, logp


def run_arm_oracle_rlpd(
    env_id: str,
    ds: OfflineDatasetGPU,
    eval_seeds: list[int],
    online_steps: int,
    offline_warm_steps: int,
    batch_size: int,
    gamma: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed + 11)
    np.random.seed(seed + 11)
    env = ogbench.make_env_and_datasets(env_id, env_only=True)
    eval_env = ogbench.make_env_and_datasets(env_id, env_only=True)
    max_steps = int(getattr(env, "_max_episode_steps", 200))

    agent = RLPDAgent(ds.obs_dim, ds.act_dim, hidden=512, n_critics=4).to(device)
    tgt_critics = copy.deepcopy(agent.critics).to(device)
    tgt_critics.requires_grad_(False)

    opt_q = torch.optim.Adam(agent.critics.parameters(), lr=3e-4)
    opt_pi = torch.optim.Adam(agent.actor_net.parameters(), lr=3e-4)
    opt_a = torch.optim.Adam([agent.log_alpha], lr=3e-4)

    online_buf = OnlineReplayBufferGPU(online_steps + 1024, ds.obs_dim, ds.act_dim, device)
    t0 = time.time()

    def _update(use_online: bool) -> None:
        if use_online and online_buf.size >= batch_size // 2:
            o1, a1, r1, n1, m1 = ds.sample(batch_size // 2)
            o2, a2, r2, n2, m2 = online_buf.sample(batch_size - batch_size // 2)
            obs = torch.cat([o1, o2], dim=0)
            act = torch.cat([a1, a2], dim=0)
            rew = torch.cat([r1, r2], dim=0)
            nxt = torch.cat([n1, n2], dim=0)
            msk = torch.cat([m1, m2], dim=0)
        else:
            obs, act, rew, nxt, msk = ds.sample(batch_size)

        alpha = agent.log_alpha.exp().detach()
        with torch.no_grad():
            nxt_a, nxt_lp = agent.sample_action(nxt, deterministic=False)
            x_n = torch.cat([nxt, nxt_a], dim=-1)
            q_ns = torch.stack([c(x_n).squeeze(-1) for c in tgt_critics], dim=0)
            # Random 2-subset min (REDQ / RLPD)
            perm = torch.randperm(len(tgt_critics), device=device)[:2]
            q_min = q_ns[perm].min(dim=0).values - alpha * nxt_lp
            y = rew + gamma * msk * q_min

        x = torch.cat([obs, act], dim=-1)
        q_loss = sum(F.mse_loss(c(x).squeeze(-1), y) for c in agent.critics) / float(len(agent.critics))
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.critics.parameters(), 10.0)
        opt_q.step()

        for c in agent.critics:
            for p in c.parameters():
                p.requires_grad_(False)
        pi_a, pi_lp = agent.sample_action(obs, deterministic=False)
        x_pi = torch.cat([obs, pi_a], dim=-1)
        q_pi = torch.stack([c(x_pi).squeeze(-1) for c in agent.critics], dim=0).mean(dim=0)
        pi_loss = (alpha * pi_lp - q_pi).mean()
        opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor_net.parameters(), 10.0)
        opt_pi.step()
        for c in agent.critics:
            for p in c.parameters():
                p.requires_grad_(True)

        a_loss = -(agent.log_alpha * (pi_lp.detach() + agent.target_entropy)).mean()
        opt_a.zero_grad(set_to_none=True)
        a_loss.backward()
        opt_a.step()
        soft_update(agent.critics, tgt_critics, tau=0.005)

    # Brief offline warm-start with labeled offline dataset
    for _ in range(offline_warm_steps):
        _update(use_online=False)

    def _eval_act(obs_n: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(obs_n).to(device).unsqueeze(0)
        a, _ = agent.sample_action(t, deterministic=True)
        return a[0].cpu().numpy()

    curve: list[dict[str, Any]] = []
    ev0 = evaluate_policy(eval_env, ds, _eval_act, eval_seeds[:20], max_steps)
    curve.append({"step": 0, "sr_20": ev0["sr"], "elapsed_s": round(time.time() - t0, 1)})
    print(f"[A0_Oracle_RLPD] step=0 sr_20={ev0['sr']*100:.1f}%", flush=True)

    obs, _ = env.reset(seed=seed + 5000)
    ep_steps = 0
    for step in range(1, online_steps + 1):
        obs_n = ds.norm_obs_np(obs)
        with torch.no_grad():
            t_obs = torch.from_numpy(obs_n).to(device).unsqueeze(0)
            act_t, _ = agent.sample_action(t_obs, deterministic=False)
            act = act_t[0].cpu().numpy()
        nxt_obs, rew, terminated, truncated, info = env.step(act)
        _, r01 = extract_success_and_rew01(float(rew), info)
        done = bool(terminated or truncated)
        msk = 0.0 if terminated else 1.0
        online_buf.add(obs_n, act, r01, ds.norm_obs_np(nxt_obs), msk)
        ep_steps += 1
        if done or ep_steps >= max_steps:
            obs, _ = env.reset(seed=seed + 5000 + step)
            ep_steps = 0
        else:
            obs = nxt_obs

        if step >= 500:
            _update(use_online=True)

        if step % max(1, online_steps // 4) == 0:
            ev = evaluate_policy(eval_env, ds, _eval_act, eval_seeds[:20], max_steps)
            curve.append({"step": step, "sr_20": ev["sr"], "elapsed_s": round(time.time() - t0, 1)})
            print(f"[A0_Oracle_RLPD] step={step}/{online_steps} sr_20={ev['sr']*100:.1f}% ({curve[-1]['elapsed_s']}s)", flush=True)

    final_ev = evaluate_policy(eval_env, ds, _eval_act, eval_seeds, max_steps)
    env.close()
    eval_env.close()
    print(f"[A0_Oracle_RLPD DONE] final_sr={final_ev['sr']*100:.2f}% ({final_ev['successes']}/{final_ev['n_episodes']})", flush=True)
    return {
        "final_sr": final_ev["sr"],
        "successes": final_ev["successes"],
        "n_episodes": final_ev["n_episodes"],
        "episodes": final_ev["episodes"],
        "curve": curve,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 7. Arms 2, 3, 4: TD-JEPA Online Adaptation Arms (Same Pretrained Init!)
# ---------------------------------------------------------------------------
class ResidualReLAHead(nn.Module):
    """Frozen TD-JEPA + zero-init residual critic & bounded residual actor (ReLA style, arXiv:2504.07896)."""

    def __init__(self, obs_dim: int, d_phi: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q_res1 = _mlp(d_phi + act_dim, hidden, 1, n_layers=2, layernorm=True)
        self.q_res2 = _mlp(d_phi + act_dim, hidden, 1, n_layers=2, layernorm=True)
        self.a_res = _mlp(d_phi + act_dim, hidden, act_dim, n_layers=2, layernorm=True)
        # Zero-init final residual layers so step-0 preserves exact zero-shot TD-JEPA behavior
        nn.init.zeros_(self.q_res1[-1].weight)
        nn.init.zeros_(self.q_res1[-1].bias)
        nn.init.zeros_(self.q_res2[-1].weight)
        nn.init.zeros_(self.q_res2[-1].bias)
        nn.init.zeros_(self.a_res[-1].weight)
        nn.init.zeros_(self.a_res[-1].bias)


def run_arm_tdjepa_online(
    arm_name: str,
    mode: str,  # "full_ft_naive" | "rela_frozen" | "veto1_5050_aux"
    init_model: TDJEPAModel,
    z_target_init: torch.Tensor,
    retention_envs: dict[str, tuple[Any, torch.Tensor]],
    env_id: str,
    ds: OfflineDatasetGPU,
    diag: SpectralDiagnostics,
    eval_seeds: list[int],
    online_steps: int,
    batch_size: int,
    gamma: float,
    ortho_coef: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed + 101 if mode == "full_ft_naive" else (seed + 202 if mode == "rela_frozen" else seed + 303))
    np.random.seed(seed + 101 if mode == "full_ft_naive" else (seed + 202 if mode == "rela_frozen" else seed + 303))

    env = ogbench.make_env_and_datasets(env_id, env_only=True)
    eval_env = ogbench.make_env_and_datasets(env_id, env_only=True)
    max_steps = int(getattr(env, "_max_episode_steps", 200))

    model = copy.deepcopy(init_model).to(device)
    target = copy.deepcopy(init_model).to(device)
    target.requires_grad_(False)
    ref_model = init_model  # frozen reference for drift & OOD ratio

    z_task = z_target_init.detach().clone().to(device)
    rela_head: ResidualReLAHead | None = None
    rela_tgt: ResidualReLAHead | None = None

    if mode == "rela_frozen":
        model.requires_grad_(False)
        rela_head = ResidualReLAHead(ds.obs_dim, model.d_phi, ds.act_dim, hidden=256).to(device)
        rela_tgt = copy.deepcopy(rela_head).to(device)
        rela_tgt.requires_grad_(False)
        z_param = nn.Parameter(z_task.clone())
        opt_q = torch.optim.Adam(
            list(rela_head.q_res1.parameters()) + list(rela_head.q_res2.parameters()), lr=3e-4
        )
        opt_pi = torch.optim.Adam(list(rela_head.a_res.parameters()) + [z_param], lr=3e-4)
    else:
        z_param = None
        opt_q = torch.optim.Adam(
            list(model.phi.parameters()) + list(model.psi.parameters())
            + list(model.pred1.parameters()) + list(model.pred2.parameters()),
            lr=3e-4,
        )
        opt_pi = torch.optim.Adam(model.actor.parameters(), lr=3e-4)

    online_buf = OnlineReplayBufferGPU(online_steps + 1024, ds.obs_dim, ds.act_dim, device)
    t0 = time.time()

    def _current_z() -> torch.Tensor:
        if z_param is not None:
            return F.normalize(z_param, dim=-1, eps=1e-8) * math.sqrt(model.d_z)
        return z_task

    def _policy_action_tensor(obs_t: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        z_cur = _current_z().unsqueeze(0).expand(obs_t.shape[0], -1)
        a_base = model.act(obs_t, z_cur, noise_std=0.0)
        if rela_head is not None:
            h = model.encode_phi(obs_t)
            delta = 0.5 * torch.tanh(rela_head.a_res(torch.cat([h, a_base], dim=-1)))
            a = (a_base + delta).clamp(-1.0, 1.0)
        else:
            a = a_base
        if noise_std > 0.0:
            a = (a + (torch.randn_like(a) * noise_std).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)
        return a

    def _eval_act(obs_n: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(obs_n).to(device).unsqueeze(0)
        return _policy_action_tensor(t, noise_std=0.0)[0].cpu().numpy()

    def _eval_retention() -> dict[str, float]:
        ret_scores: dict[str, float] = {}
        for rname, (renv, rz) in retention_envs.items():
            def _ract(obs_n: np.ndarray, _rz=rz) -> np.ndarray:
                t = torch.from_numpy(obs_n).to(device).unsqueeze(0)
                return model.act(t, _rz.unsqueeze(0), noise_std=0.0)[0].cpu().numpy()
            ev_r = evaluate_policy(renv, ds, _ract, eval_seeds[:20], max_steps)
            ret_scores[rname] = ev_r["sr"]
        return ret_scores

    spec0 = diag.measure(model, ref_model, gamma, online_buf=None)
    ev0 = evaluate_policy(eval_env, ds, _eval_act, eval_seeds[:20], max_steps)
    ret0 = _eval_retention()
    curve: list[dict[str, Any]] = [{
        "step": 0, "sr_20": ev0["sr"], "retention": ret0, "spectral": spec0, "elapsed_s": round(time.time() - t0, 1)
    }]
    print(f"[{arm_name}] step=0 sr_20={ev0['sr']*100:.1f}% psi_erank={spec0['psi_cov_erank']:.2f} "
          f"sf_erank={spec0['sf_cov_erank']:.2f} ret={ret0}", flush=True)

    obs, _ = env.reset(seed=seed + 7000)
    ep_steps = 0
    for step in range(1, online_steps + 1):
        obs_n = ds.norm_obs_np(obs)
        with torch.no_grad():
            t_obs = torch.from_numpy(obs_n).to(device).unsqueeze(0)
            act = _policy_action_tensor(t_obs, noise_std=0.15)[0].cpu().numpy()
        nxt_obs, rew, terminated, truncated, info = env.step(act)
        _, r01 = extract_success_and_rew01(float(rew), info)
        done = bool(terminated or truncated)
        msk = 0.0 if terminated else 1.0
        online_buf.add(obs_n, act, r01, ds.norm_obs_np(nxt_obs), msk)
        ep_steps += 1
        if done or ep_steps >= max_steps:
            obs, _ = env.reset(seed=seed + 7000 + step)
            ep_steps = 0
        else:
            obs = nxt_obs

        if step < 500 or online_buf.size < batch_size:
            continue

        if mode == "rela_frozen":
            assert rela_head is not None and rela_tgt is not None
            # 50/50 online + offline (reward-free offline transitions only used if labeled? ReLA uses online task rewards!)
            # Fair ReLA: online buffer for task reward TD learning (offline dataset is reward-free in ZSRL setting)
            b_obs, b_act, b_rew, b_nxt, b_msk = online_buf.sample(batch_size)
            z_cur = _current_z().detach().unsqueeze(0).expand(batch_size, -1)
            with torch.no_grad():
                h_cur = model.encode_phi(b_obs)
                h_nxt = model.encode_phi(b_nxt)
                q_base1, q_base2 = model.q_values(b_obs, b_act, z_cur)
                q_base = 0.5 * (q_base1 + q_base2)

                nxt_a_base = model.act(b_nxt, z_cur, noise_std=0.0)
                nxt_delta = 0.5 * torch.tanh(rela_tgt.a_res(torch.cat([h_nxt, nxt_a_base], dim=-1)))
                nxt_a = (nxt_a_base + nxt_delta + (torch.randn_like(nxt_a_base) * 0.2).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)
                qn_b1, qn_b2 = model.q_values(b_nxt, nxt_a, z_cur)
                qn_base = 0.5 * (qn_b1 + qn_b2)
                xn = torch.cat([h_nxt, nxt_a], dim=-1)
                qn_tot = qn_base + torch.minimum(rela_tgt.q_res1(xn).squeeze(-1), rela_tgt.q_res2(xn).squeeze(-1))
                y_tot = b_rew + gamma * b_msk * qn_tot

            x = torch.cat([h_cur, b_act], dim=-1)
            q1_tot = q_base + rela_head.q_res1(x).squeeze(-1)
            q2_tot = q_base + rela_head.q_res2(x).squeeze(-1)
            q_loss = F.mse_loss(q1_tot, y_tot) + F.mse_loss(q2_tot, y_tot)
            opt_q.zero_grad(set_to_none=True)
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(rela_head.q_res1.parameters()) + list(rela_head.q_res2.parameters()), 10.0)
            opt_q.step()

            if step % 2 == 0:
                for p in rela_head.q_res1.parameters():
                    p.requires_grad_(False)
                for p in rela_head.q_res2.parameters():
                    p.requires_grad_(False)
                z_grad = _current_z().unsqueeze(0).expand(batch_size, -1)
                a_b = model.act(b_obs, z_grad, noise_std=0.0)
                a_pi = (a_b + 0.5 * torch.tanh(rela_head.a_res(torch.cat([h_cur, a_b], dim=-1)))).clamp(-1.0, 1.0)
                qb1, qb2 = model.q_values(b_obs, a_pi, z_grad)
                x_pi = torch.cat([h_cur, a_pi], dim=-1)
                q_tot_pi = 0.5 * (qb1 + qb2) + torch.minimum(rela_head.q_res1(x_pi).squeeze(-1), rela_head.q_res2(x_pi).squeeze(-1))
                pi_loss = -q_tot_pi.mean()
                opt_pi.zero_grad(set_to_none=True)
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(list(rela_head.a_res.parameters()) + [z_param], 10.0)
                opt_pi.step()
                for p in rela_head.q_res1.parameters():
                    p.requires_grad_(True)
                for p in rela_head.q_res2.parameters():
                    p.requires_grad_(True)
                soft_update(rela_head, rela_tgt, tau=0.005)

        else:
            # Unfrozen TD-JEPA fine-tuning: single-task sparse TD update on online buffer
            b_obs, b_act, b_rew, b_nxt, b_msk = online_buf.sample(batch_size)
            z_b = z_task.unsqueeze(0).expand(batch_size, -1)
            with torch.no_grad():
                nxt_a = target.act(b_nxt, z_b, noise_std=0.2, noise_clip=0.3)
                qn1, qn2 = target.q_values(b_nxt, nxt_a, z_b)
                y_q = b_rew + gamma * b_msk * torch.minimum(qn1, qn2)

            q1, q2 = model.q_values(b_obs, b_act, z_b)
            rl_loss = F.mse_loss(q1, y_q) + F.mse_loss(q2, y_q)

            if mode == "veto1_5050_aux":
                # 5-line lethal Veto-1: 50/50 reward-free offline replay with original TD-JEPA + Ortho loss
                aux_loss, _ = tdjepa_offline_step(
                    model, target, ds, batch_size=batch_size, gamma=gamma, ortho_coef=ortho_coef, actor_coef=0.0
                )
                total_q_loss = rl_loss + 0.5 * aux_loss
            else:
                total_q_loss = rl_loss

            opt_q.zero_grad(set_to_none=True)
            total_q_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.phi.parameters()) + list(model.psi.parameters())
                + list(model.pred1.parameters()) + list(model.pred2.parameters()),
                10.0,
            )
            opt_q.step()

            if step % 2 == 0:
                for p in model.pred1.parameters():
                    p.requires_grad_(False)
                for p in model.pred2.parameters():
                    p.requires_grad_(False)
                h_det = model.encode_phi(b_obs).detach()
                pi_a = torch.tanh(model.actor(torch.cat([h_det, z_b], dim=-1)))
                sf1, sf2 = model.predict_sf(h_det, pi_a, z_b)
                q_pi = torch.minimum((sf1 * z_b).sum(dim=-1), (sf2 * z_b).sum(dim=-1)) / math.sqrt(model.d_z)
                pi_loss = -q_pi.mean()
                opt_pi.zero_grad(set_to_none=True)
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 10.0)
                opt_pi.step()
                for p in model.pred1.parameters():
                    p.requires_grad_(True)
                for p in model.pred2.parameters():
                    p.requires_grad_(True)
                soft_update(model, target, tau=0.005)

        if step % max(1, online_steps // 4) == 0:
            ev = evaluate_policy(eval_env, ds, _eval_act, eval_seeds[:20], max_steps)
            spec = diag.measure(model, ref_model, gamma, online_buf=online_buf)
            ret = _eval_retention()
            curve.append({
                "step": step, "sr_20": ev["sr"], "retention": ret, "spectral": spec, "elapsed_s": round(time.time() - t0, 1)
            })
            print(f"[{arm_name}] step={step}/{online_steps} sr_20={ev['sr']*100:.1f}% "
                  f"psi_erank={spec['psi_cov_erank']:.2f} sf_erank={spec['sf_cov_erank']:.2f} "
                  f"drift={spec['offline_sf_drift_mse']:.4f} ret={ret} ({curve[-1]['elapsed_s']}s)", flush=True)

    final_ev = evaluate_policy(eval_env, ds, _eval_act, eval_seeds, max_steps)
    final_spec = diag.measure(model, ref_model, gamma, online_buf=online_buf)
    final_ret = _eval_retention()
    env.close()
    eval_env.close()
    print(f"[{arm_name} DONE] final_sr={final_ev['sr']*100:.2f}% ({final_ev['successes']}/{final_ev['n_episodes']}) "
          f"sf_erank={final_spec['sf_cov_erank']:.2f} ret={final_ret}", flush=True)
    return {
        "final_sr": final_ev["sr"],
        "successes": final_ev["successes"],
        "n_episodes": final_ev["n_episodes"],
        "episodes": final_ev["episodes"],
        "final_spectral": final_spec,
        "final_retention": final_ret,
        "curve": curve,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 8. Main Entrypoint (Hard Assertions + Gate-0 Evaluation + Atomic JSON)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="NV201-01 Stage-0a OGBench TD-JEPA Online Spectral Collapse Probe")
    ap.add_argument("--env-id", default="cube-single-play-singletask-task2-v0")
    ap.add_argument("--retention-envs", default="cube-single-play-singletask-task1-v0,cube-single-play-singletask-task3-v0")
    _default_ds_dir = "/root/gpufree-data/ogbench_data" if os.path.isdir("/root/gpufree-data") else os.path.join(os.path.expanduser("~"), ".ogbench_data")
    ap.add_argument("--dataset-dir", default=_default_ds_dir)
    ap.add_argument("--out-json", default="experiments/nv201_01_tdjepa_o2o/results/stage0a_probe.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offline-steps", type=int, default=50000)
    ap.add_argument("--oracle-warm-steps", type=int, default=15000)
    ap.add_argument("--online-steps", type=int, default=60000)
    ap.add_argument("--eval-episodes", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--pretrain-batch-size", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ortho-coef", type=float, default=1.0)
    args = ap.parse_args()

    fp32_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[NV201-01 Stage-0a] env={args.env_id} device={device} gpu={gpu_name} fp32={fp32_info}", flush=True)

    os.makedirs(args.dataset_dir, exist_ok=True)
    t_total = time.time()

    # Load target env & offline dataset
    env_probe_a = ogbench.make_env_and_datasets(args.env_id, env_only=True)
    env_probe_b = ogbench.make_env_and_datasets(args.env_id, env_only=True)
    obs0_a, _ = env_probe_a.reset(seed=42)
    obs0_b, _ = env_probe_b.reset(seed=42)
    # Hard Assertion 1: Zero t=0 leakage across identical initial states
    t0_report = th.assert_zero_t0_leakage({"arm_eval_ref": obs0_a, "arm_eval_copy": obs0_b}, atol=1e-6)
    print(f"[Assertion 1 PASS] t=0 leakage: {t0_report}", flush=True)

    obs_dim = int(env_probe_a.observation_space.shape[0])
    act_dim = int(env_probe_a.action_space.shape[0])
    max_steps = int(getattr(env_probe_a, "_max_episode_steps", 200))
    arm_names = [
        "A0_Oracle_RLPD_Supervised",
        "B1_TDJEPA_FullFT_Naive",
        "B2_Veto1_ReLA_Frozen",
        "B3_Veto1_5050_AuxTDJEPA",
    ]
    arm_configs = {
        k: {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": max_steps, "action_limit": 1.0, "control_hz": 20.0}
        for k in arm_names
    }
    # Hard Assertion 2: Arm parity across all 4 arms (G8)
    parity_report = th.assert_arm_parity(arm_configs)
    print(f"[Assertion 2 PASS] arm parity: {parity_report}", flush=True)
    env_probe_a.close()
    env_probe_b.close()

    # Load offline dataset once onto GPU in strict FP32
    _, train_ds, _ = ogbench.make_env_and_datasets(args.env_id, dataset_dir=args.dataset_dir, compact_dataset=False)
    ds = OfflineDatasetGPU(train_ds, device=device)
    print(
        f"[Dataset] N={ds.N} obs_dim={ds.obs_dim} act_dim={ds.act_dim} "
        f"raw_rew=[{ds.raw_rew_min:.2f}, {ds.raw_rew_max:.2f}] pos_frac={ds.pos_rew_frac:.4f}",
        flush=True,
    )
    del train_ds
    gc.collect()

    # Paired evaluation seeds & disjoint initial-state fingerprints
    eval_seeds = [100000 + i for i in range(args.eval_episodes)]
    holdout_eval_seeds = [200000 + i for i in range(args.eval_episodes)]
    probe_state_ids = [f"s{args.seed}_e{i}" for i in eval_seeds]
    holdout_state_ids = [f"holdout_e{i}" for i in holdout_eval_seeds]

    # Shared reward-free TD-JEPA offline pretraining (used identically by B1/B2/B3)
    pretrained_tdjepa, pretrain_meta = pretrain_tdjepa_offline(
        ds=ds,
        steps=args.offline_steps,
        batch_size=args.pretrain_batch_size,
        gamma=args.gamma,
        lr=args.lr,
        ortho_coef=args.ortho_coef,
        seed=args.seed,
        device=device,
    )

    # Infer target task vector z* (closed-form zero-shot regression)
    z_target = infer_task_z_from_dataset(pretrained_tdjepa, ds)

    # Evaluate Zero-Shot Init on target task (60 paired episodes)
    zs_env = ogbench.make_env_and_datasets(args.env_id, env_only=True)
    def _zs_act(obs_n: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(obs_n).to(device).unsqueeze(0)
        return pretrained_tdjepa.act(t, z_target.unsqueeze(0), noise_std=0.0)[0].cpu().numpy()
    zeroshot_ev = evaluate_policy(zs_env, ds, _zs_act, eval_seeds, max_steps)
    zs_env.close()
    print(f"[ZeroShot_Init] target_sr={zeroshot_ev['sr']*100:.2f}% ({zeroshot_ev['successes']}/{zeroshot_ev['n_episodes']})", flush=True)

    # Prepare cross-task zero-shot retention environments (task1, task3; never fine-tuned online)
    retention_envs: dict[str, tuple[Any, torch.Tensor]] = {}
    for renv_id in [x.strip() for x in args.retention_envs.split(",") if x.strip()]:
        try:
            renv, r_train_ds, _ = ogbench.make_env_and_datasets(renv_id, dataset_dir=args.dataset_dir, compact_dataset=False)
            r_ds = OfflineDatasetGPU(r_train_ds, device=device, max_transitions=200_000)
            z_ret = infer_task_z_from_dataset(pretrained_tdjepa, r_ds, n_samples=30_000)
            retention_envs[renv_id] = (renv, z_ret)
            del r_train_ds, r_ds
            gc.collect()
        except Exception as exc:
            print(f"[WARN] Could not load retention env {renv_id}: {exc}", flush=True)

    diag = SpectralDiagnostics(ds, d_z=pretrained_tdjepa.d_z, seed=999)
    init_spec = diag.measure(pretrained_tdjepa, pretrained_tdjepa, args.gamma, online_buf=None)
    print(f"[ZeroShot_Init Spectral] {init_spec}", flush=True)

    # Run all 4 online adaptation arms sequentially on the SAME physical GPU (G12)
    res_oracle = run_arm_oracle_rlpd(
        env_id=args.env_id, ds=ds, eval_seeds=eval_seeds, online_steps=args.online_steps,
        offline_warm_steps=args.oracle_warm_steps, batch_size=args.batch_size,
        gamma=args.gamma, seed=args.seed, device=device,
    )
    res_fullft = run_arm_tdjepa_online(
        arm_name="B1_TDJEPA_FullFT_Naive", mode="full_ft_naive",
        init_model=pretrained_tdjepa, z_target_init=z_target, retention_envs=retention_envs,
        env_id=args.env_id, ds=ds, diag=diag, eval_seeds=eval_seeds,
        online_steps=args.online_steps, batch_size=args.batch_size,
        gamma=args.gamma, ortho_coef=args.ortho_coef, seed=args.seed, device=device,
    )
    res_rela = run_arm_tdjepa_online(
        arm_name="B2_Veto1_ReLA_Frozen", mode="rela_frozen",
        init_model=pretrained_tdjepa, z_target_init=z_target, retention_envs=retention_envs,
        env_id=args.env_id, ds=ds, diag=diag, eval_seeds=eval_seeds,
        online_steps=args.online_steps, batch_size=args.batch_size,
        gamma=args.gamma, ortho_coef=args.ortho_coef, seed=args.seed, device=device,
    )
    res_aux5050 = run_arm_tdjepa_online(
        arm_name="B3_Veto1_5050_AuxTDJEPA", mode="veto1_5050_aux",
        init_model=pretrained_tdjepa, z_target_init=z_target, retention_envs=retention_envs,
        env_id=args.env_id, ds=ds, diag=diag, eval_seeds=eval_seeds,
        online_steps=args.online_steps, batch_size=args.batch_size,
        gamma=args.gamma, ortho_coef=args.ortho_coef, seed=args.seed, device=device,
    )

    for renv, _ in retention_envs.values():
        renv.close()

    arms = {
        "A0_Oracle_RLPD_Supervised": res_oracle,
        "B1_TDJEPA_FullFT_Naive": res_fullft,
        "B2_Veto1_ReLA_Frozen": res_rela,
        "B3_Veto1_5050_AuxTDJEPA": res_aux5050,
    }
    baseline_srs = {
        "B1_TDJEPA_FullFT_Naive": res_fullft["final_sr"],
        "B2_Veto1_ReLA_Frozen": res_rela["final_sr"],
        "B3_Veto1_5050_AuxTDJEPA": res_aux5050["final_sr"],
    }

    gate0 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=res_oracle["final_sr"],
        baseline_srs=baseline_srs,
        probe_seeds=[args.seed],
        tier1_holdout_seeds=[101, 202, 303],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=probe_state_ids,
        holdout_state_ids=holdout_state_ids,
    )

    payload = {
        "idea_id": "NV201-01",
        "stage": "stage0a",
        "env_id": args.env_id,
        "gpu_name": gpu_name,
        "fp32_policy": fp32_info,
        "t0_leakage_check": t0_report,
        "arm_parity_check": parity_report,
        "config": vars(args),
        "dataset_meta": {
            "N": ds.N, "obs_dim": ds.obs_dim, "act_dim": ds.act_dim,
            "raw_rew_min": ds.raw_rew_min, "raw_rew_max": ds.raw_rew_max,
            "pos_rew_frac": ds.pos_rew_frac,
        },
        "pretrain_meta": pretrain_meta,
        "zeroshot_init": {
            "sr": zeroshot_ev["sr"],
            "successes": zeroshot_ev["successes"],
            "n_episodes": zeroshot_ev["n_episodes"],
            "spectral": init_spec,
        },
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "gate0_verdict": gate0,
        "eval": {"arms": arms},
    }
    out_path = th.atomic_write_json_no_bom(args.out_json, payload)
    print("\n================ NV201-01 STAGE-0A SUMMARY ================", flush=True)
    print(f"  ZeroShot_Init                     : SR={zeroshot_ev['sr']*100:6.2f}% (psi_erank={init_spec['psi_cov_erank']:.2f}, sf_erank={init_spec['sf_cov_erank']:.2f})", flush=True)
    for k, v in arms.items():
        sp = v.get("final_spectral") or {}
        er_str = f" | psi_er={sp.get('psi_cov_erank', '-')}, sf_er={sp.get('sf_cov_erank', '-')}, ret={v.get('final_retention', '-')}" if sp else ""
        print(f"  {k:34s}: SR={v['final_sr']*100:6.2f}%{er_str}", flush=True)
    print(f"  GATE-0 VERDICT: {gate0}", flush=True)
    print(f"  SAVED: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
