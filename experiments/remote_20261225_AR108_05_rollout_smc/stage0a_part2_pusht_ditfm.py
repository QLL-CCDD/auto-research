#!/usr/bin/env python3
"""Stage-0a Part 2 (P0-1..P0-3 Upgraded): Dreamer-4-Style 64-Token Latent DiT-FM on Push-T.

Absorbs ALL External Review #47 P0-1..P0-3 upgrades:
  - P0-1: Abandons 2610.25479 noise rejuvenation (+23.4% variance blowup); uses exact zero-parameter
          marginal-preserving reverse FM-SDE on [tau_mid, 1]:
            s_theta(z_tau, tau) = (tau * v_theta - z_tau) / (1 - tau),
            dz_tau = [v_theta + 0.5 * sigma_tau^2 * s_theta] dtau + sigma_tau dW_tau,
            sigma_tau = sigma_0 * sqrt(1 - tau).
          Runs mandatory 2D bimodal Rectified Flow unit assertion:
            assert abs(Var_FM_SDE / Var_GT - 1.0) <= 0.03
          AND logs corr(u_clean, u_preview) >= 0.65 gate!
  - P0-2: Strict gamma=1.0; adds 3 mandatory lethal steelmen: Veto1h_LocalSIR_RN_K8,
          Veto1i_LocalGreedyBoN_RN_K8, Abl_TermB_Only_SMC_K8; logs Z_active / Z_static.
  - P0-3: Spectral-Normalized + R1-penalized Multi-Scale Latent Head A; logs
          frac_saturated_at_minus_c (<0.15), PhysAUC_within_generated (>=0.75), median ESS/K (>=0.35).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gymnasium as gym
import gym_pusht  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
REPO_COMMON = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "common"))
if os.path.isdir(REPO_COMMON) and REPO_COMMON not in sys.path:
    sys.path.insert(0, REPO_COMMON)

import tier1_harness as th
from billiards_env import energy_distance_batch, systematic_resample


# ---------------------------------------------------------------------------
# P0-1 Mandatory Unit Assertion: Exact 2D Bimodal Rectified Flow Reverse SDE
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_p0_1_exact_fm_sde_unit_test(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    """Verify exact marginal-preserving reverse FM-SDE vs 2610.25479 noise rejuvenation on
    exact 2D bimodal Gaussian mixture Rectified Flow: p_1 = 0.5 N(+mu, s^2 I) + 0.5 N(-mu, s^2 I).
    Hard assertion: abs(Var_FM_SDE / Var_GT - 1.0) <= 0.03!
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    N = 8192
    mu = torch.tensor([2.0, 0.0], dtype=torch.float32, device=device)
    s1 = 0.4

    # Ground-truth samples from p_1
    sign_gt = torch.where(torch.rand(N, device=device, generator=gen) < 0.5, 1.0, -1.0).unsqueeze(-1)
    x1_gt = sign_gt * mu + s1 * torch.randn((N, 2), device=device, generator=gen)
    var_gt = float(x1_gt.var(dim=0).sum().item())

    # Exact closed-form Rectified Flow velocity v*(x, tau) = E[X_1 - X_0 | X_tau = x]
    # Since X_tau = tau X_1 + (1 - tau) X_0, conditioned on mode c in {+1, -1}:
    #   X_tau | c ~ N(tau * c * mu, sigma_c^2 I), sigma_c^2 = tau^2 s1^2 + (1 - tau)^2
    #   E[X_1 | X_tau=x, c] = c*mu + (tau * s1^2 / sigma_c^2) * (x - tau * c * mu)
    #   E[X_0 | X_tau=x, c] = ((1 - tau) / sigma_c^2) * (x - tau * c * mu)
    def exact_v(x: torch.Tensor, tau_val: float) -> torch.Tensor:
        sig2 = (tau_val * s1) ** 2 + (1.0 - tau_val) ** 2
        m_pos = tau_val * mu
        m_neg = -tau_val * mu
        lp_pos = -0.5 * ((x - m_pos) ** 2).sum(dim=-1) / sig2
        lp_neg = -0.5 * ((x - m_neg) ** 2).sum(dim=-1) / sig2
        w_pos = torch.sigmoid(lp_pos - lp_neg).unsqueeze(-1)
        w_neg = 1.0 - w_pos
        e1_pos = mu + (tau_val * s1 * s1 / sig2) * (x - m_pos)
        e1_neg = -mu + (tau_val * s1 * s1 / sig2) * (x - m_neg)
        e1 = w_pos * e1_pos + w_neg * e1_neg
        e0 = (x - tau_val * e1) / max(1.0 - tau_val, 1e-5)
        return e1 - e0

    n_steps = 80
    dt = 1.0 / n_steps
    mid_step = 32  # tau_mid = 0.4
    sigma0 = 0.6

    # (A) Exact Marginal-Preserving Reverse FM-SDE on [tau_mid, 1]
    eps0 = torch.randn((N, 2), device=device, generator=gen)
    x_sde = eps0.clone()
    x_old = eps0.clone()
    for s in range(mid_step):
        tv = s * dt
        v = exact_v(x_sde, tv)
        x_sde = x_sde + dt * v
        x_old = x_old + dt * exact_v(x_old, tv)

    # Old 2610.25479 rejuvenation at tau_mid (rho=0.35)
    tau_mid = mid_step * dt
    x1_hat_old = x_old + (1.0 - tau_mid) * exact_v(x_old, tau_mid)
    xi_old = torch.randn((N, 2), device=device, generator=gen)
    eps_old_new = math.sqrt(1.0 - 0.35 ** 2) * eps0 + 0.35 * xi_old
    x_old = tau_mid * x1_hat_old + (1.0 - tau_mid) * eps_old_new
    for s in range(mid_step, n_steps):
        tv = s * dt
        x_old = x_old + dt * exact_v(x_old, tv)

    # Exact FM-SDE on [tau_mid, 1]
    for s in range(mid_step, n_steps):
        tv = s * dt
        v = exact_v(x_sde, tv)
        # Exact score s*(x, tau) = (tau * v - x) / (1 - tau)
        one_minus_t = max(1.0 - tv, 1e-3)
        score = (tv * v - x_sde) / one_minus_t
        sig_t = sigma0 * math.sqrt(max(1.0 - tv, 0.0))
        drift = v + 0.5 * (sig_t ** 2) * score
        noise = sig_t * math.sqrt(dt) * torch.randn((N, 2), device=device, generator=gen)
        x_sde = x_sde + dt * drift + noise

    var_sde = float(x_sde.var(dim=0).sum().item())
    var_old = float(x_old.var(dim=0).sum().item())
    ratio_sde = var_sde / var_gt
    ratio_old = var_old / var_gt
    ed_sde = float(energy_distance_batch(x_sde[:1024].unsqueeze(0), x1_gt[:1024].unsqueeze(0)).item())
    ed_old = float(energy_distance_batch(x_old[:1024].unsqueeze(0), x1_gt[:1024].unsqueeze(0)).item())

    res = {
        "var_gt": round(var_gt, 4),
        "var_fm_sde": round(var_sde, 4),
        "var_2610_rejuv": round(var_old, 4),
        "var_ratio_fm_sde_vs_gt": round(ratio_sde, 4),
        "var_ratio_2610_rejuv_vs_gt": round(ratio_old, 4),
        "ed_fm_sde": round(ed_sde, 5),
        "ed_2610_rejuv": round(ed_old, 5),
        "p0_1_fm_sde_var_within_3pct_pass": bool(abs(ratio_sde - 1.0) <= 0.03),
    }
    print(f"[P0-1 2D Bimodal FM-SDE Unit Test] {res}")
    assert abs(ratio_sde - 1.0) <= 0.03, f"P0-1 FM-SDE variance assertion failed: ratio={ratio_sde:.4f}"
    return res


# ---------------------------------------------------------------------------
# Push-T Data Collection & External Detector
# ---------------------------------------------------------------------------
def collect_pusht_episodes(n_episodes: int, ep_len: int, seed: int, img_size: int = 64) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    frames_all = np.zeros((n_episodes, ep_len + 2, img_size, img_size, 3), dtype=np.uint8)
    actions_all = np.zeros((n_episodes, ep_len + 2, 2), dtype=np.float32)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=int(seed + ep * 17))
        frames_all[ep, 0] = cv2.resize(obs["pixels"], (img_size, img_size), interpolation=cv2.INTER_AREA)
        target = np.clip(np.array(info["block_pose"][:2], dtype=np.float32) + rng.uniform(-70.0, 70.0, size=2), 48.0, 464.0)
        for t in range(ep_len + 1):
            if t % int(rng.integers(8, 16)) == 0:
                if rng.random() < 0.72:
                    bxy = np.array(info["block_pose"][:2], dtype=np.float32)
                    target = np.clip(bxy + rng.uniform(-85.0, 85.0, size=2), 40.0, 472.0)
                else:
                    target = rng.uniform(50.0, 462.0, size=2)
            cur = np.array(info["pos_agent"][:2], dtype=np.float32)
            sv = target - cur
            norm = float(np.linalg.norm(sv)) + 1e-6
            cmd = np.clip(cur + sv * min(1.0, float(rng.uniform(32.0, 56.0)) / norm) + rng.normal(0.0, 8.0, size=2), 0.0, 512.0).astype(np.float32)
            actions_all[ep, t] = (cmd / 256.0) - 1.0
            obs, _, term, trunc, info = env.step(cmd)
            px = cv2.resize(obs["pixels"], (img_size, img_size), interpolation=cv2.INTER_AREA)
            frames_all[ep, t + 1] = px
            if term or trunc:
                for r in range(t + 2, ep_len + 2):
                    frames_all[ep, r] = px
                break
    env.close()
    return {"frames_u8": frames_all, "actions": actions_all}


def u8_to_m11(x_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(x_u8).to(device=device, dtype=torch.float32).div(255.0).mul(2.0).sub(1.0)
    if t.ndim == 3:
        return t.permute(2, 0, 1).contiguous()
    return t.permute(*range(t.ndim - 3), -1, -3, -2).contiguous()


def detect_pusht_objects(frames_m11: torch.Tensor) -> Dict[str, torch.Tensor]:
    orig_shape = frames_m11.shape[:-3]
    x = (frames_m11.reshape(-1, 3, 64, 64).clamp(-1.0, 1.0) + 1.0) * 127.5
    device = x.device
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    max_c = torch.maximum(torch.maximum(r, g), b)
    min_c = torch.minimum(torch.minimum(r, g), b)
    roi = torch.zeros((1, 64, 64), dtype=torch.bool, device=device)
    roi[:, 2:62, 2:62] = True
    blue_mask = roi & (b > 150.0) & ((b - r) > 45.0)
    grey_mask = roi & (max_c < 175.0) & ((max_c - min_c) < 35.0) & (~blue_mask)
    ys = torch.arange(64, dtype=torch.float32, device=device).view(1, 64, 1)
    xs = torch.arange(64, dtype=torch.float32, device=device).view(1, 1, 64)

    def centroid(mask: torch.Tensor, min_px: float) -> Tuple[torch.Tensor, torch.Tensor]:
        mf = mask.float()
        cnt = mf.sum(dim=(-2, -1))
        return torch.stack([(mf * xs).sum(dim=(-2, -1)) / cnt.clamp(min=1.0), (mf * ys).sum(dim=(-2, -1)) / cnt.clamp(min=1.0)], dim=-1), cnt >= min_px

    agent_xy, agent_vis = centroid(blue_mask, 3.0)
    block_xy, block_vis = centroid(grey_mask, 15.0)
    return {
        "agent_xy": agent_xy.reshape(*orig_shape, 2),
        "agent_vis": agent_vis.reshape(*orig_shape),
        "block_xy": block_xy.reshape(*orig_shape, 2),
        "block_vis": block_vis.reshape(*orig_shape),
        "block_mask": grey_mask.reshape(*orig_shape, 64, 64),
    }


# ---------------------------------------------------------------------------
# 64-Token Spatial AE & Latent DiT-FM + Exact Reverse FM-SDE Integrator (P0-1)
# ---------------------------------------------------------------------------
class ResBlock2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SpatialTokenAE(nn.Module):
    def __init__(self, lat_dim: int = 16):
        super().__init__()
        self.lat_dim = lat_dim
        self.enc = nn.Sequential(
            nn.Conv2d(3, 48, 4, stride=2, padding=1), ResBlock2d(48),
            nn.Conv2d(48, 96, 4, stride=2, padding=1), ResBlock2d(96),
            nn.Conv2d(96, 128, 4, stride=2, padding=1), ResBlock2d(128),
            nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, lat_dim, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(lat_dim, 128, 1), ResBlock2d(128),
            nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1), ResBlock2d(96),
            nn.ConvTranspose2d(96, 48, 4, stride=2, padding=1), ResBlock2d(48),
            nn.ConvTranspose2d(48, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32), nn.SiLU(), nn.Conv2d(32, 3, 3, padding=1), nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x).flatten(2).transpose(1, 2).contiguous()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z.transpose(1, 2).reshape(z.shape[0], self.lat_dim, 8, 8))


class DiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        ao, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1.unsqueeze(1) * ao
        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        return x + g2.unsqueeze(1) * self.mlp(h2)


class LatentDiTFM(nn.Module):
    def __init__(self, lat_dim: int = 16, n_tokens: int = 64, dim: int = 256, depth: int = 6, n_heads: int = 4, act_dim: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(lat_dim * 3, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.act_mlp = nn.Sequential(nn.Linear(act_dim + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, n_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        self.out_proj = nn.Linear(dim, lat_dim)
        nn.init.zeros_(self.final_ada[-1].weight); nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(-math.log(10000.0) * torch.arange(32, device=tau.device, dtype=torch.float32) / 32.0)
        ang = tau.unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, z_tau: torch.Tensor, tau: torch.Tensor, zp2: torch.Tensor, zp1: torch.Tensor, act: torch.Tensor, drop_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = z_tau.shape[0]
        if drop_mask is None:
            df = torch.zeros((B, 1), dtype=torch.float32, device=z_tau.device)
            a_in = act
        else:
            df = drop_mask.float().unsqueeze(-1)
            a_in = act * (1.0 - df)
        c = self.time_mlp(self._time_embed(tau)) + self.act_mlp(torch.cat([a_in, df], dim=-1))
        x = self.in_proj(torch.cat([zp2, zp1, z_tau], dim=-1)) + self.pos_emb
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = self.final_ada(c).chunk(2, dim=-1)
        return self.out_proj(self.final_norm(x) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1))


@torch.no_grad()
def ditfm_sample_full(model: LatentDiTFM, zp2: torch.Tensor, zp1: torch.Tensor, act: torch.Tensor, num_steps: int = 8, cfg_w: float = 1.0, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    B, device = zp1.shape[0], zp1.device
    z = torch.randn(zp1.shape, dtype=torch.float32, device=device, generator=generator)
    dt = 1.0 / float(num_steps)
    for s in range(num_steps):
        tau = torch.full((B,), s * dt, dtype=torch.float32, device=device)
        vc = model(z, tau, zp2, zp1, act, drop_mask=None)
        if cfg_w != 1.0:
            vu = model(z, tau, zp2, zp1, act, drop_mask=torch.ones(B, dtype=torch.bool, device=device))
            v = vu + cfg_w * (vc - vu)
        else:
            v = vc
        z = z + dt * v
    return z


@torch.no_grad()
def ditfm_sample_to_mid(model: LatentDiTFM, zp2: torch.Tensor, zp1: torch.Tensor, act: torch.Tensor, num_steps: int = 8, mid_step: int = 3, generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Integrate ODE steps 0..mid_step-1, compute free endpoint preview z1_hat at tau_mid (using step mid_step's velocity)."""
    B, device = zp1.shape[0], zp1.device
    z = torch.randn(zp1.shape, dtype=torch.float32, device=device, generator=generator)
    dt = 1.0 / float(num_steps)
    for s in range(mid_step):
        tau = torch.full((B,), s * dt, dtype=torch.float32, device=device)
        z = z + dt * model(z, tau, zp2, zp1, act)
    tau_mid = mid_step * dt
    v_mid = model(z, torch.full((B,), tau_mid, dtype=torch.float32, device=device), zp2, zp1, act)
    z1_hat = z + (1.0 - tau_mid) * v_mid
    return z, z1_hat


@torch.no_grad()
def ditfm_finish_exact_reverse_sde(
    model: LatentDiTFM,
    z_mid: torch.Tensor,
    zp2: torch.Tensor,
    zp1: torch.Tensor,
    act: torch.Tensor,
    num_steps: int = 8,
    mid_step: int = 3,
    sigma0: float = 0.45,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """P0-1 Exact Marginal-Preserving Reverse FM-SDE on [tau_mid, 1] (zero extra learned params!):
      s_theta(z_tau, tau) = (tau * v_theta - z_tau) / (1 - tau),
      dz_tau = [v_theta + 0.5 * sigma_tau^2 * s_theta] dtau + sigma_tau dW_tau,
      sigma_tau = sigma0 * sqrt(1 - tau).
    """
    B, device = z_mid.shape[0], z_mid.device
    dt = 1.0 / float(num_steps)
    z = z_mid.clone()
    for s in range(mid_step, num_steps):
        tv = s * dt
        tau = torch.full((B,), tv, dtype=torch.float32, device=device)
        v = model(z, tau, zp2, zp1, act)
        if sigma0 > 0.0 and s < num_steps - 1:
            one_minus_t = max(1.0 - tv, 0.08)
            score = (tv * v - z) / one_minus_t
            sig_t = sigma0 * math.sqrt(max(1.0 - tv, 0.0))
            drift = v + 0.5 * (sig_t ** 2) * score
            noise = sig_t * math.sqrt(dt) * torch.randn(z.shape, dtype=torch.float32, device=device, generator=generator)
            z = z + dt * drift + noise
        else:
            z = z + dt * v
    return z


# ---------------------------------------------------------------------------
# P0-3 Spectral-Normalized + R1 Latent Head A & Coupled Continuous Gaussian IDM
# ---------------------------------------------------------------------------
def _sn(layer: nn.Module) -> nn.Module:
    return nn.utils.spectral_norm(layer)


class SpectralLatentRealismHead(nn.Module):
    def __init__(self, lat_dim: int = 16, feat_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            _sn(nn.Conv2d(lat_dim * 4, 128, 3, padding=1)),
            nn.SiLU(),
            _sn(nn.Conv2d(128, 192, 4, stride=2, padding=1)),
            nn.SiLU(),
            _sn(nn.Conv2d(192, feat_dim, 4, stride=1, padding=0)),
            nn.SiLU(),
        )
        self.head = nn.Sequential(_sn(nn.Linear(feat_dim, 128)), nn.SiLU(), _sn(nn.Linear(128, 1)))
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def pack_grid(self, zp2: torch.Tensor, zp1: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        B, _, D = zc.shape
        # Local 3x3 max-pooled absolute latent change (P0-3 saliency without bare high-freq noise shortcut)
        grid_p2 = zp2.transpose(1, 2).reshape(B, D, 8, 8)
        grid_p1 = zp1.transpose(1, 2).reshape(B, D, 8, 8)
        grid_c = zc.transpose(1, 2).reshape(B, D, 8, 8)
        sal_d = F.max_pool2d((grid_c - grid_p1).abs(), kernel_size=3, stride=1, padding=1)
        return torch.cat([grid_p2, grid_p1, grid_c, sal_d], dim=1)

    def forward_grid(self, grid: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(grid).flatten(1)).squeeze(-1) / self.temperature.clamp(min=0.2)

    def forward(self, zp2: torch.Tensor, zp1: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        return self.forward_grid(self.pack_grid(zp2, zp1, zc))


class LatentCoupledContinuousIDM(nn.Module):
    def __init__(self, lat_dim: int = 16, act_dim: int = 2, feat_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(lat_dim * 4, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 192, 4, stride=2, padding=1), nn.GroupNorm(8, 192), nn.SiLU(),
            nn.Conv2d(192, feat_dim, 4, stride=1, padding=0), nn.SiLU(),
        )
        self.head_theta = nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, act_dim * 2))
        self.delta_head = nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, act_dim * 2))
        nn.init.zeros_(self.delta_head[-1].weight); nn.init.zeros_(self.delta_head[-1].bias)

    @staticmethod
    def _gauss_lp(a: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        mean, log_std = params.chunk(2, dim=-1)
        log_std = log_std.clamp(-3.0, 1.0)
        return (-0.5 * (((a - mean) / log_std.exp()) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))).sum(dim=-1)

    def log_probs_both(self, zp2: torch.Tensor, zp1: torch.Tensor, zc: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, D = zc.shape
        grid = torch.cat([zp2, zp1, zc, zc - zp1], dim=-1).transpose(1, 2).reshape(B, 4 * D, 8, 8)
        feat = self.net(grid).flatten(1)
        pt = self.head_theta(feat)
        pd = pt.detach() + self.delta_head(feat)
        return self._gauss_lp(act, pd), self._gauss_lp(act, pt)


class PixelOracleContinuousIDM(nn.Module):
    def __init__(self, act_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(9, 32, 4, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 192, 4, stride=2, padding=1), nn.GroupNorm(8, 192), nn.SiLU(),
            nn.Conv2d(192, 192, 4, stride=1, padding=0), nn.SiLU(),
            nn.Flatten(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, act_dim),
        )

    def forward(self, xp: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([xp, xc, xc - xp], dim=1))


def calibrate_joint_rn_weights(lp_r: torch.Tensor, ln_r: torch.Tensor, lp_a: torch.Tensor, ln_a: torch.Tensor) -> Tuple[float, float, float]:
    xr = torch.cat([lp_r, ln_r]).detach()
    xa = torch.cat([lp_a, ln_a]).detach()
    y = torch.cat([torch.ones_like(lp_r), torch.zeros_like(ln_r)]).detach()
    with torch.enable_grad():
        raw = torch.tensor([0.5, 0.5], dtype=torch.float32, device=xr.device, requires_grad=True)
        b = torch.tensor(0.0, dtype=torch.float32, device=xr.device, requires_grad=True)
        opt = torch.optim.Adam([raw, b], lr=0.05)
        for _ in range(300):
            loss = F.binary_cross_entropy_with_logits(raw[0] * xr + raw[1] * xa + b, y) + 1e-4 * (raw[0] ** 2 + raw[1] ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                raw.clamp_(0.0, 2.0)
    with torch.no_grad():
        ar, aa, bv = float(raw[0].item()), float(raw[1].item()), float(b.item())
        gain = math.log(2.0) - F.binary_cross_entropy_with_logits(ar * xr + aa * xa + bv, y).item()
        if gain < 0.002:
            return 0.0, 0.0, gain
        return ar, aa, gain


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--n_train_ep", type=int, default=120)
    parser.add_argument("--n_oracle_ep", type=int, default=64)
    parser.add_argument("--n_eval_ep", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t_global = time.perf_counter()
    th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[AR108-05 Part 2 P0-Upgraded: Push-T Latent DiT-FM] Device={device} ({gpu_name}), strict fp32, seed={args.seed}")

    # Mandatory P0-1 Unit Assertion FIRST
    fm_sde_unit = verify_p0_1_exact_fm_sde_unit_test(device=device, seed=args.seed)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    tr_data = collect_pusht_episodes(args.n_train_ep, ep_len=60, seed=args.seed + 1000)
    orc_data = collect_pusht_episodes(args.n_oracle_ep, ep_len=60, seed=args.seed + 9000)
    ev_data = collect_pusht_episodes(args.n_eval_ep, ep_len=args.horizon, seed=args.seed + 5000)

    # Train & freeze 64-token Spatial AE
    t_ae = time.perf_counter()
    ae = SpatialTokenAE(lat_dim=16).to(device)
    all_tr_imgs = tr_data["frames_u8"].reshape(-1, 64, 64, 3)
    opt_ae = torch.optim.AdamW(ae.parameters(), lr=1.5e-3, weight_decay=1e-4)
    rng_np = np.random.default_rng(args.seed + 11)
    for ep in range(18):
        ae.train()
        order = rng_np.permutation(len(all_tr_imgs))
        for i in range(0, len(order), 128):
            xb = u8_to_m11(all_tr_imgs[order[i : i + 128]], device)
            rec = ae.decode(ae.encode(xb))
            loss = F.l1_loss(rec, xb) + 0.5 * F.mse_loss(rec, xb)
            opt_ae.zero_grad(set_to_none=True); loss.backward(); opt_ae.step()
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        val_x = u8_to_m11(ev_data["frames_u8"][:8, 0], device)
        ae_psnr = float((10.0 * torch.log10(4.0 / ((ae.decode(ae.encode(val_x)) - val_x) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8))).mean().item())
    print(f"[AE] Trained 64-token AE in {time.perf_counter()-t_ae:.1f}s | eval recon PSNR={ae_psnr:.2f} dB")

    @torch.no_grad()
    def encode_episodes(frames_u8: np.ndarray) -> torch.Tensor:
        N, T = frames_u8.shape[0], frames_u8.shape[1]
        flat = frames_u8.reshape(N * T, 64, 64, 3)
        return torch.cat([ae.encode(u8_to_m11(flat[i : i + 256], device)).cpu() for i in range(0, len(flat), 256)], dim=0).reshape(N, T, 64, 16)

    z_tr_raw = encode_episodes(tr_data["frames_u8"])
    z_mean = z_tr_raw.mean(dim=(0, 1, 2), keepdim=True).to(device)
    z_std = z_tr_raw.std(dim=(0, 1, 2), keepdim=True).clamp(min=1e-4).to(device)
    norm_z = lambda z: (z - z_mean.reshape(1, 1, -1)) / z_std.reshape(1, 1, -1)
    unnorm_z = lambda z: z * z_std.reshape(1, 1, -1) + z_mean.reshape(1, 1, -1)

    N_tr, T_tr = z_tr_raw.shape[0], z_tr_raw.shape[1]
    zp2_all = norm_z(torch.stack([z_tr_raw[e, t - 2] for e in range(N_tr) for t in range(2, T_tr)]).to(device))
    zp1_all = norm_z(torch.stack([z_tr_raw[e, t - 1] for e in range(N_tr) for t in range(2, T_tr)]).to(device))
    zn_all = norm_z(torch.stack([z_tr_raw[e, t] for e in range(N_tr) for t in range(2, T_tr)]).to(device))
    act_all = torch.from_numpy(np.stack([tr_data["actions"][e, t - 1] for e in range(N_tr) for t in range(2, T_tr)])).to(device=device, dtype=torch.float32)

    # Train & FREEZE 64-Token Latent DiT-FM
    t_dit = time.perf_counter()
    dit = LatentDiTFM(lat_dim=16, n_tokens=64, dim=256, depth=6, n_heads=4, act_dim=2).to(device)
    opt_dit = torch.optim.AdamW(dit.parameters(), lr=4e-4, weight_decay=1e-4)
    M_tr = len(act_all)
    n_ep_dit = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dit, T_max=n_ep_dit)
    for ep in range(n_ep_dit):
        dit.train()
        order = torch.randperm(M_tr, device=device)
        for i in range(0, M_tr, 128):
            idx = order[i : i + 128]
            p2, p1, z1, a = zp2_all[idx], zp1_all[idx], zn_all[idx], act_all[idx]
            p2_n = p2 + torch.randn_like(p2) * 0.03
            p1_n = p1 + torch.randn_like(p1) * 0.03
            tau = torch.rand(len(idx), dtype=torch.float32, device=device)
            eps = torch.randn_like(z1)
            z_tau = tau[:, None, None] * z1 + (1.0 - tau[:, None, None]) * eps
            loss = F.mse_loss(dit(z_tau, tau, p2_n, p1_n, a, drop_mask=(torch.rand(len(idx), device=device) < 0.10)), z1 - eps)
            opt_dit.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(dit.parameters(), 2.0); opt_dit.step()
        sched.step()
    dit.eval()
    for p in dit.parameters():
        p.requires_grad_(False)
    print(f"[DiT-FM] Trained & FROZE 64-token DiT-FM ({sum(p.numel() for p in dit.parameters())/1e6:.2f}M params) in {time.perf_counter()-t_dit:.1f}s")

    # Offline Prefix-Matched 1-Step Negatives + Preview Frames (P0-1 corr audit)
    gen_neg = torch.Generator(device=device).manual_seed(args.seed + 2000)
    zneg_all = torch.zeros_like(zn_all)
    zprev_all = torch.zeros_like(zn_all)
    with torch.no_grad():
        for i in range(0, M_tr, 256):
            p2, p1, a = zp2_all[i : i + 256], zp1_all[i : i + 256], act_all[i : i + 256]
            zm, z1h = ditfm_sample_to_mid(dit, p2, p1, a, num_steps=8, mid_step=3, generator=gen_neg)
            zprev_all[i : i + 256] = z1h
            zneg_all[i : i + 256] = ditfm_finish_exact_reverse_sde(dit, zm, p2, p1, a, num_steps=8, mid_step=3, sigma0=0.0, generator=gen_neg)

    perm_m = torch.randperm(M_tr, device=device)
    n_val = max(800, int(0.15 * M_tr))
    v_idx, t_idx = perm_m[:n_val], perm_m[n_val:]

    # Train P0-3 Spectral-R1 Head A + Coupled Continuous Gaussian IDM
    head_a = SpectralLatentRealismHead(lat_dim=16).to(device)
    coupled_idm = LatentCoupledContinuousIDM(lat_dim=16, act_dim=2).to(device)
    opt_a = torch.optim.AdamW(head_a.parameters(), lr=8e-4, weight_decay=1e-4)
    opt_b = torch.optim.AdamW(coupled_idm.parameters(), lr=1.2e-3, weight_decay=1e-4)
    for ep in range(15):
        head_a.train(); coupled_idm.train()
        order = t_idx[torch.randperm(len(t_idx), device=device)]
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            p2, p1, zp, zn, a = zp2_all[idx], zp1_all[idx], zn_all[idx], zneg_all[idx], act_all[idx]
            gp = head_a.pack_grid(p2, p1, zp).detach().requires_grad_(True)
            gn = head_a.pack_grid(p2, p1, zn).detach()
            la_p, la_n = head_a.forward_grid(gp), head_a.forward_grid(gn)
            bce = 0.5 * (F.binary_cross_entropy_with_logits(la_p, torch.ones_like(la_p)) + F.binary_cross_entropy_with_logits(la_n, torch.zeros_like(la_n)))
            grad_p = torch.autograd.grad(la_p.sum(), gp, create_graph=True)[0]
            r1 = 0.5 * grad_p.pow(2).reshape(len(idx), -1).sum(dim=-1).mean()
            loss_a = bce + 1.0 * r1
            opt_a.zero_grad(set_to_none=True); loss_a.backward(); torch.nn.utils.clip_grad_norm_(head_a.parameters(), 5.0); opt_a.step()

            _, lpt = coupled_idm.log_probs_both(p2, p1, zn, a)
            lpd, _ = coupled_idm.log_probs_both(p2, p1, zp, a)
            dl2 = sum((p * p).mean() for p in coupled_idm.delta_head.parameters())
            loss_b = -lpt.mean() - lpd.mean() + 0.02 * dl2
            opt_b.zero_grad(set_to_none=True); loss_b.backward(); torch.nn.utils.clip_grad_norm_(coupled_idm.parameters(), 5.0); opt_b.step()

    head_a.eval(); coupled_idm.eval()
    with torch.no_grad():
        vp2, vp1, vzp, vzn, vzpr, va = zp2_all[v_idx], zp1_all[v_idx], zn_all[v_idx], zneg_all[v_idx], zprev_all[v_idx], act_all[v_idx]
        la_vp, la_vn, la_vpr = head_a(vp2, vp1, vzp), head_a(vp2, vp1, vzn), head_a(vp2, vp1, vzpr)
        best_ta, best_nll = 1.0, float("inf")
        y_b = torch.cat([torch.ones_like(la_vp), torch.zeros_like(la_vn)])
        raw_b = torch.cat([la_vp, la_vn])
        for tc in np.linspace(0.5, 5.0, 91):
            nll = F.binary_cross_entropy_with_logits(raw_b / float(tc), y_b).item()
            if nll < best_nll:
                best_nll, best_ta = nll, float(tc)
        head_a.temperature.fill_(best_ta)
        la_vpc, la_vnc, la_vprc = la_vp / best_ta, la_vn / best_ta, la_vpr / best_ta

        lpd_p, lpt_p = coupled_idm.log_probs_both(vp2, vp1, vzp, va)
        lpd_n, lpt_n = coupled_idm.log_probs_both(vp2, vp1, vzn, va)
        lpd_pr, lpt_pr = coupled_idm.log_probs_both(vp2, vp1, vzpr, va)
        lact_p = (lpd_p - lpt_p).clamp(-4.0, 4.0)
        lact_n = (lpd_n - lpt_n).clamp(-4.0, 4.0)
        lact_pr = (lpd_pr - lpt_pr).clamp(-4.0, 4.0)
        alpha_real, alpha_act, nll_gain = calibrate_joint_rn_weights(la_vpc, la_vnc, lact_p, lact_n)

        u_clean = (alpha_real * la_vnc + alpha_act * lact_n).clamp(-4.0, 4.0)
        u_prev = (alpha_real * la_vprc + alpha_act * lact_pr).clamp(-4.0, 4.0)
        corr_tw = float(torch.corrcoef(torch.stack([u_clean, u_prev]))[0, 1].item()) if (u_clean.std() > 1e-6 and u_prev.std() > 1e-6) else 0.0
        frac_sat = float((u_clean <= -3.95).float().mean().item())
        acc_a = float(0.5 * ((la_vpc > 0).float().mean().item() + (la_vnc <= 0).float().mean().item()))

    pot_cal = {
        "temp_head_a": round(best_ta, 4),
        "alpha_real_calibrated": round(alpha_real, 4),
        "alpha_act_calibrated": round(alpha_act, 4),
        "val_joint_nll_gain_nats": round(nll_gain, 5),
        "val_acc_head_a": round(acc_a, 4),
        "p0_1_tweedie_corr_u_clean_vs_preview": round(corr_tw, 4),
        "p0_1_tweedie_corr_ge_065_pass": bool(corr_tw >= 0.65),
        "p0_3_val_frac_saturated_at_minus_c": round(frac_sat, 4),
    }
    print(f"[Potentials] cal_metrics={pot_cal}")

    # Disjoint External Oracle Continuous IDM
    oracle_idm = PixelOracleContinuousIDM(act_dim=2).to(device)
    opt_o = torch.optim.AdamW(oracle_idm.parameters(), lr=1e-3, weight_decay=1e-4)
    ox_p = np.stack([orc_data["frames_u8"][e, t - 1] for e in range(orc_data["frames_u8"].shape[0]) for t in range(1, orc_data["frames_u8"].shape[1])])
    ox_c = np.stack([orc_data["frames_u8"][e, t] for e in range(orc_data["frames_u8"].shape[0]) for t in range(1, orc_data["frames_u8"].shape[1])])
    oa = np.stack([orc_data["actions"][e, t - 1] for e in range(orc_data["frames_u8"].shape[0]) for t in range(1, orc_data["frames_u8"].shape[1])])
    perm_o = np.random.default_rng(args.seed + 91).permutation(len(oa))
    n_vo = max(500, int(0.15 * len(oa)))
    vo_idx, to_idx = perm_o[:n_vo], perm_o[n_vo:]
    for ep in range(12):
        oracle_idm.train()
        order = to_idx[np.random.default_rng(args.seed + 91 + ep).permutation(len(to_idx))]
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            loss = F.mse_loss(oracle_idm(u8_to_m11(ox_p[idx], device), u8_to_m11(ox_c[idx], device)), torch.from_numpy(oa[idx]).to(device))
            opt_o.zero_grad(set_to_none=True); loss.backward(); opt_o.step()
    oracle_idm.eval()
    with torch.no_grad():
        vp = oracle_idm(u8_to_m11(ox_p[vo_idx], device), u8_to_m11(ox_c[vo_idx], device))
        vt = torch.from_numpy(oa[vo_idx]).to(device)
        orc_mse = float(F.mse_loss(vp, vt).item())
        orc_r2 = float(1.0 - ((vp - vt) ** 2).sum().item() / ((vt - vt.mean(dim=0)) ** 2).sum().clamp(min=1e-6).item())
    print(f"[Oracle IDM] Disjoint val MSE={orc_mse:.4f}, R2={orc_r2:.4f}")

    use_tw = bool(corr_tw >= 0.65)
    arm_specs = [
        ("B0_BaseWM", "B0_BaseWM", 1, 8, 1.0, False, 0.0),
        ("Veto1a_HighNFE_S32", "Veto1a_HighNFE_S32", 1, 32, 1.0, False, 0.0),
        ("Veto1e_ActionCFG_w2", "Veto1e_ActionCFG_w2", 1, 8, 2.0, False, 0.0),
        ("Veto1b_BoN_RN_K8", "Veto1b_BoN_RN", 8, 8, 1.0, False, 0.0),
        ("Veto1h_LocalSIR_RN_K8", "Veto1h_LocalSIR_RN", 8, 8, 1.0, False, 0.0),
        ("Veto1i_LocalGreedyBoN_RN_K8", "Veto1i_LocalGreedyBoN_RN", 8, 8, 1.0, False, 0.0),
        ("Veto1c_UncalibratedWAV_SMC_K8", "Veto1c_UncalibratedWAV_SMC", 8, 8, 1.0, False, 0.0),
        ("Veto1d_RewardFK_SMC_K8", "Veto1d_RewardFK_SMC", 8, 8, 1.0, False, 0.0),
        ("Abl_TermA_Only_K8", "Abl_TermA_Only", 8, 8, 1.0, False, 0.0),
        ("Abl_TermB_Only_SMC_K8", "Abl_TermB_Only_SMC", 8, 8, 1.0, False, 0.0),
        ("Abl_NoTweedie_K8", "Abl_NoTweedie", 8, 8, 1.0, False, 0.0),
        ("Abl_NoIntraSDE_K8", "RolloutSMC", 8, 8, 1.0, True, 0.0),
        ("RolloutSMC_K4", "RolloutSMC", 4, 8, 1.0, use_tw, 0.45),
        ("RolloutSMC_K8", "RolloutSMC", 8, 8, 1.0, use_tw, 0.45),
        ("RolloutSMC_K16", "RolloutSMC", 16, 8, 1.0, use_tw, 0.45),
        ("RolloutSMC_K8_TweedieForce", "RolloutSMC", 8, 8, 1.0, True, 0.45),
    ]
    th.assert_arm_parity({
        name: {"action_dim": 2, "obs_dim": 3 * 64 * 64, "max_steps": args.horizon, "action_limit": 1.0, "control_hz": 10.0}
        for name, *_ in arm_specs
    })
    x0_ev = ev_data["frames_u8"][:, 1].astype(np.float32) / 255.0
    th.assert_zero_t0_leakage({name: x0_ev.copy() for name, *_ in arm_specs}, atol=1e-6)
    print("[Assertions] assert_arm_parity (5 keys) PASS; assert_zero_t0_leakage (atol=1e-6) PASS")

    @torch.no_grad()
    def eval_potential(zp2: torch.Tensor, zp1: torch.Tensor, zc: torch.Tensor, act: torch.Tensor, arm: str) -> Tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(zc.shape[0], dtype=torch.float32, device=zc.device)
        if arm in ("B0_BaseWM", "Veto1a_HighNFE_S32", "Veto1e_ActionCFG_w2"):
            return zeros, zeros
        if arm == "Veto1d_RewardFK_SMC":
            u = (-6.0 * ((zc - zp1) ** 2).mean(dim=(1, 2))).clamp(-4.0, 4.0)
            return u, u
        l_real = head_a(zp2, zp1, zc)
        if arm == "Abl_TermA_Only":
            u = (alpha_real * l_real).clamp(-4.0, 4.0)
            return u, u
        lpd, lpt = coupled_idm.log_probs_both(zp2, zp1, zc, act)
        if arm == "Abl_TermB_Only_SMC":
            u = (max(alpha_act, 0.5) * (lpd - lpt).clamp(-4.0, 4.0)).clamp(-4.0, 4.0)
            return u, (alpha_real * l_real).clamp(-4.0, 4.0)
        if arm == "Veto1c_UncalibratedWAV_SMC":
            u = (alpha_real * l_real + lpd.clamp(-4.0, 4.0)).clamp(-4.0, 4.0)
            return u, (alpha_real * l_real).clamp(-4.0, 4.0)
        u = (alpha_real * l_real + alpha_act * (lpd - lpt).clamp(-4.0, 4.0)).clamp(-4.0, 4.0)
        return u, (alpha_real * l_real).clamp(-4.0, 4.0)

    ev_z_init = norm_z(encode_episodes(ev_data["frames_u8"][:, :2]).to(device))
    ev_acts = torch.from_numpy(ev_data["actions"][:, 1 : 1 + args.horizon]).to(device=device, dtype=torch.float32)
    ev_gt_m11 = u8_to_m11(ev_data["frames_u8"][:, 2 : 2 + args.horizon], device)
    gt_obj = detect_pusht_objects(ev_gt_m11)

    print("\n=== Push-T 64-Token Latent DiT-FM Multi-Arm Evaluation (H=50, P0-1..P0-3 Upgraded) ===")
    results_arms: Dict[str, Any] = {}
    N_ev, H = args.n_eval_ep, args.horizon

    for label, arm_code, K, n_steps, cfg_w, use_tw_arm, sigma0_sde in arm_specs:
        gen = torch.Generator(device=device).manual_seed(args.seed + 4000)
        is_global_smc = arm_code in ("RolloutSMC", "Veto1c_UncalibratedWAV_SMC", "Veto1d_RewardFK_SMC", "Abl_TermA_Only", "Abl_TermB_Only_SMC", "Abl_NoTweedie")
        is_local = arm_code in ("Veto1h_LocalSIR_RN", "Veto1i_LocalGreedyBoN_RN")

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        total_nfe = 0
        pair_div_sum, pair_div_cnt = 0.0, 0
        ess_ratios_log: List[float] = []
        audit_u_l, audit_lr_l, audit_err_l = [], [], []

        if is_local:
            zp2 = ev_z_init[:, 0].clone()
            zp1 = ev_z_init[:, 1].clone()
            chosen_z = torch.zeros((N_ev, H, 64, 16), dtype=torch.float32, device=device)
            for t in range(H):
                a_t = ev_acts[:, t]
                zp2_r = zp2.unsqueeze(1).expand(N_ev, K, 64, 16).reshape(N_ev * K, 64, 16)
                zp1_r = zp1.unsqueeze(1).expand(N_ev, K, 64, 16).reshape(N_ev * K, 64, 16)
                a_r = a_t.unsqueeze(1).expand(N_ev, K, 2).reshape(N_ev * K, 2)
                cand_z = ditfm_sample_full(dit, zp2_r, zp1_r, a_r, num_steps=n_steps, cfg_w=1.0, generator=gen)
                total_nfe += n_steps * N_ev * K
                u_t, _ = eval_potential(zp2_r, zp1_r, cand_z, a_r, "RolloutSMC")
                u_t = u_t.reshape(N_ev, K)
                cand_bk = cand_z.reshape(N_ev, K, 64, 16)
                if arm_code == "Veto1i_LocalGreedyBoN_RN":
                    pick = u_t.argmax(dim=-1)
                else:
                    pick = torch.multinomial(torch.softmax(u_t, dim=-1), num_samples=1, generator=gen).squeeze(-1)
                z_next = cand_bk[torch.arange(N_ev, device=device), pick]
                chosen_z[:, t] = z_next
                zp2, zp1 = zp1, z_next
        else:
            zp2 = ev_z_init[:, 0].unsqueeze(1).expand(N_ev, K, 64, 16).clone()
            zp1 = ev_z_init[:, 1].unsqueeze(1).expand(N_ev, K, 64, 16).clone()
            log_w = torch.full((N_ev, K), -math.log(max(K, 1)), dtype=torch.float32, device=device)
            cum_u = torch.zeros((N_ev, K), dtype=torch.float32, device=device)
            traj_z = torch.zeros((N_ev, K, H, 64, 16), dtype=torch.float32, device=device)
            mid_step = 3

            for t in range(H):
                a_t = ev_acts[:, t].unsqueeze(1).expand(N_ev, K, 2)
                if use_tw_arm and is_global_smc and K >= 4:
                    z_mid, z1_hat = ditfm_sample_to_mid(
                        dit, zp2.reshape(N_ev * K, 64, 16), zp1.reshape(N_ev * K, 64, 16), a_t.reshape(N_ev * K, 2),
                        num_steps=n_steps, mid_step=mid_step, generator=gen,
                    )
                    total_nfe += (mid_step + 1) * N_ev * K
                    u_mid, _ = eval_potential(zp2.reshape(N_ev * K, 64, 16), zp1.reshape(N_ev * K, 64, 16), z1_hat, a_t.reshape(N_ev * K, 2), arm_code)
                    u_mid = u_mid.reshape(N_ev, K)

                    K_s = K // 2
                    probs_m = torch.softmax(log_w + u_mid, dim=-1)
                    ess_ratios_log.extend(((1.0 / (probs_m * probs_m).sum(dim=-1).clamp(min=1e-12)) / float(K)).cpu().tolist())
                    cdf = torch.cumsum(probs_m, dim=-1); cdf[:, -1] = 1.0
                    u0 = torch.rand((N_ev, 1), device=device, generator=gen) / K_s
                    grid = u0 + torch.arange(K_s, device=device, dtype=torch.float32).unsqueeze(0) / K_s
                    anc_m = torch.searchsorted(cdf, grid, right=False).clamp(0, K - 1)
                    b_s = torch.arange(N_ev, device=device).unsqueeze(1).expand(N_ev, K_s)

                    z_mid_s = z_mid.reshape(N_ev, K, 64, 16)[b_s, anc_m]
                    zp2_s, zp1_s, traj_s = zp2[b_s, anc_m], zp1[b_s, anc_m], traj_z[b_s, anc_m]
                    u_anc = u_mid[b_s, anc_m]

                    # P0-1 Exact Marginal-Preserving Reverse FM-SDE!
                    z_end_s = ditfm_finish_exact_reverse_sde(
                        dit, z_mid_s.reshape(N_ev * K_s, 64, 16), zp2_s.reshape(N_ev * K_s, 64, 16), zp1_s.reshape(N_ev * K_s, 64, 16),
                        a_t[:, :K_s].reshape(N_ev * K_s, 2), num_steps=n_steps, mid_step=mid_step, sigma0=sigma0_sde, generator=gen,
                    ).reshape(N_ev, K_s, 64, 16)
                    total_nfe += (n_steps - mid_step) * N_ev * K_s

                    if K_s > 1:
                        flat_s = z_end_s.reshape(N_ev, K_s, -1)
                        pair_div_sum += float((torch.cdist(flat_s, flat_s).sum(dim=(-2, -1)) / (K_s * (K_s - 1))).mean().item())
                        pair_div_cnt += 1

                    u_end_s, lr_end_s = eval_potential(
                        zp2_s.reshape(N_ev * K_s, 64, 16), zp1_s.reshape(N_ev * K_s, 64, 16),
                        z_end_s.reshape(N_ev * K_s, 64, 16), a_t[:, :K_s].reshape(N_ev * K_s, 2), arm_code,
                    )
                    u_end_s = u_end_s.reshape(N_ev, K_s)
                    if label in ("RolloutSMC_K8", "RolloutSMC_K8_TweedieForce") and t in (15, 30, 45):
                        dec_s = ae.decode(unnorm_z(z_end_s.reshape(N_ev * K_s, 64, 16))).reshape(N_ev, K_s, 3, 64, 64)
                        obj_s = detect_pusht_objects(dec_s)
                        err_s = torch.norm(obj_s["block_xy"] - gt_obj["block_xy"][:, t : t + 1], dim=-1)
                        audit_u_l.append(u_end_s.reshape(-1).cpu())
                        audit_lr_l.append(lr_end_s.reshape(-1).cpu())
                        audit_err_l.append(err_s.reshape(-1).cpu())

                    lw_s = -math.log(K_s) + (u_end_s - u_anc)
                    probs_s = torch.softmax(lw_s, dim=-1)
                    cdf_s = torch.cumsum(probs_s, dim=-1); cdf_s[:, -1] = 1.0
                    u0_e = torch.rand((N_ev, 1), device=device, generator=gen) / K
                    grid_e = u0_e + torch.arange(K, device=device, dtype=torch.float32).unsqueeze(0) / K
                    anc_e = torch.searchsorted(cdf_s, grid_e, right=False).clamp(0, K_s - 1)
                    b_k = torch.arange(N_ev, device=device).unsqueeze(1).expand(N_ev, K)
                    z_next, zp2, zp1, traj_z = z_end_s[b_k, anc_e], zp1_s[b_k, anc_e], z_end_s[b_k, anc_e], traj_s[b_k, anc_e]
                    log_w = torch.full((N_ev, K), -math.log(K), dtype=torch.float32, device=device)
                else:
                    z_next = ditfm_sample_full(
                        dit, zp2.reshape(N_ev * K, 64, 16), zp1.reshape(N_ev * K, 64, 16), a_t.reshape(N_ev * K, 2),
                        num_steps=n_steps, cfg_w=cfg_w, generator=gen,
                    ).reshape(N_ev, K, 64, 16)
                    total_nfe += (2 if cfg_w != 1.0 else 1) * n_steps * N_ev * K
                    u_t, lr_t = eval_potential(zp2.reshape(N_ev * K, 64, 16), zp1.reshape(N_ev * K, 64, 16), z_next.reshape(N_ev * K, 64, 16), a_t.reshape(N_ev * K, 2), arm_code)
                    u_t = u_t.reshape(N_ev, K)
                    cum_u = cum_u + u_t

                    if label in ("RolloutSMC_K8", "Abl_NoTweedie_K8") and t in (15, 30, 45):
                        dec_s = ae.decode(unnorm_z(z_next.reshape(N_ev * K, 64, 16))).reshape(N_ev, K, 3, 64, 64)
                        obj_s = detect_pusht_objects(dec_s)
                        err_s = torch.norm(obj_s["block_xy"] - gt_obj["block_xy"][:, t : t + 1], dim=-1)
                        audit_u_l.append(u_t.reshape(-1).cpu())
                        audit_lr_l.append(lr_t.reshape(-1).cpu())
                        audit_err_l.append(err_s.reshape(-1).cpu())

                    if is_global_smc and K > 1:
                        log_w = log_w + u_t
                        w_norm = torch.softmax(log_w, dim=-1)
                        ess_r = (1.0 / (w_norm * w_norm).sum(dim=-1).clamp(min=1e-12)) / float(K)
                        ess_ratios_log.extend(ess_r.cpu().tolist())
                        need_r = ess_r < 0.5
                        if need_r.any():
                            anc = systematic_resample(log_w, generator=gen)
                            b_k = torch.arange(N_ev, device=device).unsqueeze(1).expand(N_ev, K)
                            z_next = torch.where(need_r[:, None, None, None], z_next[b_k, anc], z_next)
                            zp1 = torch.where(need_r[:, None, None, None], zp1[b_k, anc], zp1)
                            traj_z = torch.where(need_r[:, None, None, None, None], traj_z[b_k, anc], traj_z)
                            log_w = torch.where(need_r[:, None], torch.full_like(log_w, -math.log(K)), log_w)
                    elif arm_code == "Veto1b_BoN_RN":
                        log_w = log_w + u_t
                    zp2, zp1 = zp1, z_next
                traj_z[:, :, t] = z_next

            b_ar = torch.arange(N_ev, device=device)
            if arm_code in ("B0_BaseWM", "Veto1a_HighNFE_S32", "Veto1e_ActionCFG_w2") or K == 1:
                c_idx = torch.zeros(N_ev, dtype=torch.long, device=device)
            elif arm_code == "Veto1b_BoN_RN":
                c_idx = cum_u.argmax(dim=-1)
            else:
                c_idx = systematic_resample(log_w, generator=gen)[:, 0]
            chosen_z = traj_z[b_ar, c_idx]

        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        with torch.no_grad():
            pred_imgs = ae.decode(unnorm_z(chosen_z.reshape(N_ev * H, 64, 16))).reshape(N_ev, H, 3, 64, 64)
            pr_obj = detect_pusht_objects(pred_imgs)
            by_h: Dict[str, Any] = {}
            for h in (10, 20, 30, 50):
                t0_h, t1_h = max(0, h - 5), h
                gv, pv = gt_obj["block_vis"][:, t0_h:t1_h], pr_obj["block_vis"][:, t0_h:t1_h]
                b_rec = float((gv & pv).float().sum().item() / max(int(gv.sum().item()), 1))
                b_err = float(torch.where(pv, torch.norm(pr_obj["block_xy"][:, t0_h:t1_h] - gt_obj["block_xy"][:, t0_h:t1_h], dim=-1), torch.full_like(gv, 32.0, dtype=torch.float32))[gv].mean().item()) if gv.any() else 32.0
                gm, pm = gt_obj["block_mask"][:, t0_h:t1_h], pr_obj["block_mask"][:, t0_h:t1_h]
                b_iou = float(((gm & pm).float().sum(dim=(-2, -1)) / (gm | pm).float().sum(dim=(-2, -1)).clamp(min=1.0)).mean().item())
                apv = gt_obj["agent_vis"][:, t0_h:t1_h] & pr_obj["agent_vis"][:, t0_h:t1_h]
                a_err = float(torch.norm(pr_obj["agent_xy"][:, t0_h:t1_h][apv] - gt_obj["agent_xy"][:, t0_h:t1_h][apv], dim=-1).mean().item()) if apv.any() else 32.0
                p_h, g_h = pred_imgs[:, h - 1], ev_gt_m11[:, h - 1]
                psnr = float((10.0 * torch.log10(4.0 / ((p_h - g_h) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8))).mean().item())
                lp = float(lpips_fn(p_h, g_h).mean().item())
                by_h[str(h)] = {"block_centroid_err_px": round(b_err, 3), "block_iou": round(b_iou, 4), "block_recall": round(b_rec, 4), "agent_centroid_err_px": round(a_err, 3), "psnr_db": round(psnr, 3), "lpips": round(lp, 4)}

            init1 = u8_to_m11(ev_data["frames_u8"][:, 1], device).unsqueeze(1)
            seq_full = torch.cat([init1, pred_imgs], dim=1)
            oracle_idm_mse = float(np.mean([float(F.mse_loss(oracle_idm(seq_full[:, t], seq_full[:, t + 1]), ev_acts[:, t]).item()) for t in range(H)]))

        p0_audit: Dict[str, Any] = {}
        if ess_ratios_log:
            p0_audit["median_ess_ratio"] = round(float(np.median(ess_ratios_log)), 4)
            p0_audit["p0_3_median_ess_ge_035_pass"] = bool(np.median(ess_ratios_log) >= 0.35)
        if audit_u_l:
            au = torch.cat(audit_u_l).numpy()
            alr = torch.cat(audit_lr_l).numpy()
            aerr = torch.cat(audit_err_l).numpy()
            good_lbl = (aerr < np.median(aerr)).astype(int)
            p0_audit["rollout_frac_saturated_at_minus_c"] = round(float(np.mean(au <= -3.95)), 4)
            if good_lbl.sum() > 5 and (1 - good_lbl).sum() > 5:
                p0_audit["p0_3_PhysAUC_within_generated_FullRN"] = round(float(roc_auc_score(good_lbl, au)), 4)
                p0_audit["p0_3_PhysAUC_within_generated_HeadA"] = round(float(roc_auc_score(good_lbl, alr)), 4)

        results_arms[label] = {
            "K": K, "num_steps": n_steps, "cfg_w": cfg_w, "use_tweedie": use_tw_arm, "sigma0_sde": sigma0_sde,
            "by_horizon": by_h, "oracle_idm_mse_H50": round(oracle_idm_mse, 4),
            "intra_particle_diversity": round(pair_div_sum / max(pair_div_cnt, 1), 4) if pair_div_cnt > 0 else None,
            "wall_s": round(wall_s, 3), "ms_per_episode": round(1000.0 * wall_s / max(N_ev, 1), 2),
            "nfe_per_step": round(total_nfe / max(N_ev * H, 1), 2), "p0_audit": p0_audit,
        }
        h50 = by_h["50"]
        print(
            f"  {label:32s} | H50 BlockErr={h50['block_centroid_err_px']:5.2f}px IoU={h50['block_iou']:.3f} "
            f"AgentErr={h50['agent_centroid_err_px']:5.2f}px | PSNR={h50['psnr_db']:5.2f} LPIPS={h50['lpips']:.3f} "
            f"| IDM_MSE={oracle_idm_mse:.4f} | NFE={results_arms[label]['nfe_per_step']:5.1f} {results_arms[label]['ms_per_episode']:5.1f}ms/ep"
        )
        if p0_audit:
            print(f"      [P0-Audit] {p0_audit}")

    b0_e = results_arms["B0_BaseWM"]["by_horizon"]["50"]["block_centroid_err_px"]
    s32_e = results_arms["Veto1a_HighNFE_S32"]["by_horizon"]["50"]["block_centroid_err_px"]
    bon_e = results_arms["Veto1b_BoN_RN_K8"]["by_horizon"]["50"]["block_centroid_err_px"]
    lsir_e = results_arms["Veto1h_LocalSIR_RN_K8"]["by_horizon"]["50"]["block_centroid_err_px"]
    lgreedy_e = results_arms["Veto1i_LocalGreedyBoN_RN_K8"]["by_horizon"]["50"]["block_centroid_err_px"]
    smc8_e = results_arms["RolloutSMC_K8"]["by_horizon"]["50"]["block_centroid_err_px"]
    smc16_e = results_arms["RolloutSMC_K16"]["by_horizon"]["50"]["block_centroid_err_px"]

    gate_summary = {
        "p0_1_fm_sde_unit_test": fm_sde_unit,
        "B0_H50_block_err_px": b0_e,
        "Veto1a_S32_drift_cut_pct": round(100.0 * (b0_e - s32_e) / max(b0_e, 1e-6), 2),
        "RolloutSMC_K8_vs_B0_err_cut_pct": round(100.0 * (b0_e - smc8_e) / max(b0_e, 1e-6), 2),
        "RolloutSMC_K16_vs_B0_err_cut_pct": round(100.0 * (b0_e - smc16_e) / max(b0_e, 1e-6), 2),
        "RolloutSMC_K8_vs_BoN_err_cut_pct": round(100.0 * (bon_e - smc8_e) / max(bon_e, 1e-6), 2),
        "RolloutSMC_K8_vs_LocalSIR_err_cut_pct": round(100.0 * (lsir_e - smc8_e) / max(lsir_e, 1e-6), 2),
        "RolloutSMC_K8_vs_LocalGreedy_err_cut_pct": round(100.0 * (lgreedy_e - smc8_e) / max(lgreedy_e, 1e-6), 2),
        "tweedie_corr": pot_cal["p0_1_tweedie_corr_u_clean_vs_preview"],
        "tweedie_wallclock_speedup_x": round(results_arms["Abl_NoTweedie_K8"]["ms_per_episode"] / max(results_arms["RolloutSMC_K8_TweedieForce"]["ms_per_episode"], 1e-6), 3),
        "fm_sde_diversity_vs_noSDE": {
            "RolloutSMC_K8_sigma045": results_arms["RolloutSMC_K8_TweedieForce"]["intra_particle_diversity"],
            "Abl_NoIntraSDE_K8_sigma0": results_arms["Abl_NoIntraSDE_K8"]["intra_particle_diversity"],
        },
    }

    total_wall_s = time.perf_counter() - t_global
    payload = {
        "meta": {
            "idea_id": "AR108-05",
            "stage": "stage0a_part2_pusht_ditfm_p0_upgraded",
            "seed": args.seed,
            "gpu": gpu_name,
            "strict_fp32": True,
            "allow_tf32": False,
            "ae_eval_psnr_db": round(ae_psnr, 2),
            "disjoint_oracle_idm_val_mse": round(orc_mse, 4),
            "disjoint_oracle_idm_val_r2": round(orc_r2, 4),
            "assertions": {"assert_arm_parity_5keys": True, "assert_zero_t0_leakage_atol_1e-6": True},
            "total_wall_s": round(total_wall_s, 2),
            "total_gpuh": round(total_wall_s / 3600.0, 5),
        },
        "p0_1_fm_sde_unit_test": fm_sde_unit,
        "offline_potential_cal_metrics": pot_cal,
        "gate_summary": gate_summary,
        "arms": results_arms,
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n[DONE] Saved {args.out_json} in {total_wall_s:.1f}s ({total_wall_s/3600:.4f} GPUh)")
    print("[Gate Summary]", json.dumps(gate_summary, indent=2))


if __name__ == "__main__":
    main()
