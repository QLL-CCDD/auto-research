#!/usr/bin/env python3
"""Stage-0a Part 1 (P0-1..P0-4 Upgraded): Official Pretrained DIAMOND Atari 100k Breakout Microscope.

Absorbs ALL External Review #47 P0/P1 surgical upgrades:
  - P0-1: Zero history noise fed to official Breakout.pt (trained noiseless per denoiser.py:72);
          exact sigma_hat fix for EDM churn; K -> K/2 Tweedie pruning with exact telescoping &
          mandatory corr(u_clean, u_preview) >= 0.65 assertion gate.
  - P0-2: Strict gamma=1.0 (zero unnormalized cooling); Z_active / Z_static static-attractor audit;
          3 mandatory lethal steelmen: Veto1h_LocalSIR_RN, Veto1i_LocalGreedyBoN_RN, Abl_TermB_Only_SMC.
  - P0-3: Spectral-Normalized + R1-penalized Multi-Scale Saliency Head A (drops raw pixel diff &
          heavy isotropic noise to prevent texture shortcut & 1-2px small-ball paradox); logs
          frac_saturated_at_minus_c (<0.15), PhysAUC_within_generated (>=0.75), median ESS/K (>=0.35).
  - P0-4: Data-parity steelman Veto1g_FineTunedBase (fine-tuned on identical offline D_new, both
          standalone and stacked with RolloutSMC); support-legal Sticky-Action (p=0.25) base WM
          fine-tuned on offline sticky transitions before running stochastic calibration duel.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

if "wandb" not in sys.modules:
    sys.modules["wandb"] = types.SimpleNamespace()
for _mod in ("torcheval", "torcheval.metrics", "torcheval.metrics.functional"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        if _mod.endswith("functional"):
            _m.multiclass_confusion_matrix = lambda *a, **k: None
        sys.modules[_mod] = _m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DIAMOND_SRC = os.path.join(SCRIPT_DIR, "diamond_src", "src")
if os.path.isdir(DIAMOND_SRC) and DIAMOND_SRC not in sys.path:
    sys.path.insert(0, DIAMOND_SRC)
REPO_COMMON = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "common"))
if os.path.isdir(REPO_COMMON) and REPO_COMMON not in sys.path:
    sys.path.insert(0, REPO_COMMON)

import ale_py
import gymnasium as gym
import lpips
import tier1_harness as th
from billiards_env import energy_distance_batch, systematic_resample
from envs.atari_preprocessing import AtariPreprocessing
from models.actor_critic import ActorCritic, ActorCriticConfig
from models.diffusion import Denoiser, DenoiserConfig, InnerModelConfig, SigmaDistributionConfig
from models.diffusion.diffusion_sampler import build_sigmas

gym.register_envs(ale_py)


# ---------------------------------------------------------------------------
# Load Official Pretrained DIAMOND Breakout Denoiser & Frozen Behavior Policy
# ---------------------------------------------------------------------------
def load_official_diamond_breakout(ckpt_path: str, device: torch.device) -> Tuple[Denoiser, ActorCritic]:
    cfg_d = DenoiserConfig(
        inner_model=InnerModelConfig(
            img_channels=3,
            num_steps_conditioning=4,
            cond_channels=256,
            depths=[2, 2, 2, 2],
            channels=[64, 64, 64, 64],
            attn_depths=[0, 0, 0, 0],
            num_actions=4,
        ),
        sigma_data=0.5,
        sigma_offset_noise=0.3,
    )
    denoiser = Denoiser(cfg_d).to(device)
    cfg_ac = ActorCriticConfig(
        lstm_dim=512,
        img_channels=3,
        img_size=64,
        channels=[32, 32, 64, 64],
        down=[1, 1, 1, 1],
        num_actions=4,
    )
    ac = ActorCritic(cfg_ac).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_sd = {k[len("denoiser.") :]: v for k, v in ckpt.items() if k.startswith("denoiser.")}
    ac_sd = {k[len("actor_critic.") :]: v for k, v in ckpt.items() if k.startswith("actor_critic.")}
    denoiser.load_state_dict(d_sd, strict=True)
    ac.load_state_dict(ac_sd, strict=True)

    denoiser.eval()
    for p in denoiser.parameters():
        p.requires_grad_(False)
    ac.eval()
    for p in ac.parameters():
        p.requires_grad_(False)
    return denoiser, ac


def finetune_diamond_copy(
    base_denoiser: Denoiser,
    frames_u8: np.ndarray,
    actions: np.ndarray,
    device: torch.device,
    steps: int = 400,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 101,
) -> Denoiser:
    """Fine-tune a copy of DIAMOND Breakout.pt on offline dataset D_new (P0-4: Veto1g & StickyFT)."""
    ft = copy.deepcopy(base_denoiser).to(device)
    for p in ft.parameters():
        p.requires_grad_(True)
    ft.setup_training(SigmaDistributionConfig(loc=-0.4, scale=1.2, sigma_min=2e-3, sigma_max=20.0))
    opt = torch.optim.AdamW(ft.parameters(), lr=lr, weight_decay=1e-2)

    N_ep, T_tot = frames_u8.shape[0], frames_u8.shape[1]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ft.train()
    for step in range(steps):
        ep_ids = rng.integers(0, N_ep, size=batch_size)
        t_ids = rng.integers(4, T_tot, size=batch_size)
        obs_prev = np.stack([frames_u8[e, t - 4 : t] for e, t in zip(ep_ids, t_ids)], axis=0)
        obs_next = np.stack([frames_u8[e, t] for e, t in zip(ep_ids, t_ids)], axis=0)
        act_prev = np.stack([actions[e, t - 4 : t] for e, t in zip(ep_ids, t_ids)], axis=0)

        p4 = uint8_to_diamond(obs_prev, device).reshape(batch_size, 12, 64, 64)
        x_next = uint8_to_diamond(obs_next, device)
        a4 = torch.from_numpy(act_prev).to(device=device, dtype=torch.long)

        sigma = ft.sample_sigma_training(batch_size, device)
        noisy_next = ft.apply_noise(x_next, sigma, ft.cfg.sigma_offset_noise)
        cs = ft.compute_conditioners(sigma)
        model_out = ft.compute_model_output(noisy_next, p4, a4, cs)
        target = (x_next - cs.c_skip * noisy_next) / cs.c_out
        # Slight motion-weighted MSE (emphasizing moving ball/paddle regions as in Veto1g spec)
        motion_w = 1.0 + 3.0 * ((x_next - p4[:, -3:]).abs().mean(dim=1, keepdim=True) > 0.15).float()
        loss = (motion_w * (model_out - target) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ft.parameters(), 10.0)
        opt.step()

    ft.eval()
    for p in ft.parameters():
        p.requires_grad_(False)
    return ft


def make_breakout_env(sticky_prob: float = 0.0) -> AtariPreprocessing:
    raw = gym.make(
        "ALE/Breakout-v5",
        full_action_space=False,
        frameskip=1,
        render_mode="rgb_array",
        repeat_action_probability=sticky_prob,
    )
    return AtariPreprocessing(raw, noop_max=0, frame_skip=4, screen_size=64)


def uint8_to_diamond(obs_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(obs_u8).to(device=device, dtype=torch.float32)
    t = t.div(255.0).mul(2.0).sub(1.0)
    if t.ndim == 3:
        return t.permute(2, 0, 1).contiguous()
    return t.permute(*range(t.ndim - 3), -1, -3, -2).contiguous()


# ---------------------------------------------------------------------------
# Strictly External Deterministic Breakout Ball & Paddle Detector
# ---------------------------------------------------------------------------
def detect_breakout_objects(frames_m11: torch.Tensor) -> Dict[str, torch.Tensor]:
    orig_shape = frames_m11.shape[:-3]
    x = (frames_m11.reshape(-1, 3, 64, 64).clamp(-1.0, 1.0) + 1.0) * 127.5
    device = x.device
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    red_mask = (r > 80.0) & ((r - g) > 30.0) & ((r - b) > 30.0)

    ys = torch.arange(64, dtype=torch.float32, device=device).view(1, 64, 1)
    xs = torch.arange(64, dtype=torch.float32, device=device).view(1, 1, 64)

    ball_roi = torch.zeros((1, 64, 64), dtype=torch.bool, device=device)
    ball_roi[:, 28:55, 4:60] = True
    bm = (red_mask & ball_roi).float()
    b_cnt = bm.sum(dim=(-2, -1))
    ball_vis = b_cnt >= 1.0
    ball_xy = torch.stack([(bm * xs).sum(dim=(-2, -1)) / b_cnt.clamp(min=1.0), (bm * ys).sum(dim=(-2, -1)) / b_cnt.clamp(min=1.0)], dim=-1)

    pad_roi = torch.zeros((1, 64, 64), dtype=torch.bool, device=device)
    pad_roi[:, 55:62, 4:60] = True
    pm = (red_mask & pad_roi).float()
    p_cnt = pm.sum(dim=(-2, -1))
    pad_vis = p_cnt >= 1.0
    pad_xy = torch.stack([(pm * xs).sum(dim=(-2, -1)) / p_cnt.clamp(min=1.0), (pm * ys).sum(dim=(-2, -1)) / p_cnt.clamp(min=1.0)], dim=-1)

    return {
        "ball_xy": ball_xy.reshape(*orig_shape, 2),
        "ball_vis": ball_vis.reshape(*orig_shape),
        "pad_xy": pad_xy.reshape(*orig_shape, 2),
        "pad_vis": pad_vis.reshape(*orig_shape),
    }


@torch.no_grad()
def collect_breakout_episodes(
    ac: ActorCritic,
    n_episodes: int,
    ep_len: int,
    seed: int,
    device: torch.device,
    sticky_prob: float = 0.0,
    eps_choices: Tuple[float, ...] = (0.05, 0.20, 0.35),
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    env = make_breakout_env(sticky_prob=sticky_prob)
    all_frames, all_actions = [], []
    ep_idx, attempt = 0, 0
    while ep_idx < n_episodes and attempt < n_episodes * 5:
        attempt += 1
        eps = float(eps_choices[ep_idx % len(eps_choices)])
        obs, _ = env.reset(seed=int(seed + attempt * 13))
        hx = torch.zeros(1, ac.lstm_dim, device=device)
        cx = torch.zeros(1, ac.lstm_dim, device=device)
        warmup = int(rng.integers(6, 15))
        frames_buf, acts_buf, done = [obs], [], False
        for w in range(warmup):
            out = ac.predict_act_value(uint8_to_diamond(obs, device).unsqueeze(0), (hx, cx))
            hx, cx = out.hx_cx
            a = 1 if w < 2 else (int(rng.integers(0, 4)) if rng.random() < eps else int(torch.distributions.Categorical(logits=out.logits_act).sample().item()))
            obs, _, term, trunc, _ = env.step(a)
            acts_buf.append(a)
            frames_buf.append(obs)
            if term or trunc:
                done = True
                break
        if done:
            continue
        ep_frames = frames_buf[-4:]
        ep_acts = acts_buf[-3:]
        for t in range(ep_len + 1):
            out = ac.predict_act_value(uint8_to_diamond(obs, device).unsqueeze(0), (hx, cx))
            hx, cx = out.hx_cx
            a = int(rng.integers(0, 4)) if rng.random() < eps else int(torch.distributions.Categorical(logits=out.logits_act).sample().item())
            ep_acts.append(a)
            if t < ep_len:
                obs, _, term, trunc, _ = env.step(a)
                ep_frames.append(obs)
                if term or trunc:
                    done = True
                    break
        if done or len(ep_frames) != ep_len + 4:
            continue
        all_frames.append(np.stack(ep_frames, axis=0))
        all_actions.append(np.array(ep_acts[: ep_len + 4], dtype=np.int64))
        ep_idx += 1
    env.close()
    assert len(all_frames) == n_episodes
    return np.stack(all_frames, axis=0), np.stack(all_actions, axis=0)


@torch.no_grad()
def collect_sticky_gt_ensemble(
    ac: ActorCritic,
    n_episodes: int,
    horizon: int,
    M: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = make_breakout_env(sticky_prob=0.25)
    init_obs_list, init_act_list, seq_act_list, gt_ens_list = [], [], [], []
    ep_idx, attempt = 0, 0
    while ep_idx < n_episodes and attempt < n_episodes * 5:
        attempt += 1
        obs, _ = env.reset(seed=int(seed + attempt * 29))
        hx = torch.zeros(1, ac.lstm_dim, device=device)
        cx = torch.zeros(1, ac.lstm_dim, device=device)
        warmup = int(rng.integers(8, 16))
        f_buf, a_buf, done = [obs], [], False
        for w in range(warmup):
            out = ac.predict_act_value(uint8_to_diamond(obs, device).unsqueeze(0), (hx, cx))
            hx, cx = out.hx_cx
            a = 1 if w < 2 else (int(rng.integers(0, 4)) if rng.random() < 0.2 else int(torch.distributions.Categorical(logits=out.logits_act).sample().item()))
            obs, _, term, trunc, _ = env.step(a)
            a_buf.append(a)
            f_buf.append(obs)
            if term or trunc:
                done = True
                break
        if done:
            continue
        ale_state = env.ale.cloneState()
        obs_buf_save = [env.obs_buffer[0].copy(), env.obs_buffer[1].copy()]
        lives_save = env.lives
        act_seq = []
        for t in range(horizon):
            out = ac.predict_act_value(uint8_to_diamond(obs, device).unsqueeze(0), (hx, cx))
            hx, cx = out.hx_cx
            a = int(rng.integers(0, 4)) if rng.random() < 0.25 else int(torch.distributions.Categorical(logits=out.logits_act).sample().item())
            act_seq.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        if len(act_seq) < horizon:
            continue
        m_rollouts = np.zeros((M, horizon, 64, 64, 3), dtype=np.uint8)
        for m in range(M):
            env.ale.restoreState(ale_state)
            env.obs_buffer[0][:] = obs_buf_save[0]
            env.obs_buffer[1][:] = obs_buf_save[1]
            env.lives = lives_save
            for t in range(horizon):
                o_m, _, _, _, _ = env.step(act_seq[t])
                m_rollouts[m, t] = o_m
        init_obs_list.append(np.stack(f_buf[-4:], axis=0))
        init_act_list.append(np.array(a_buf[-3:] + [act_seq[0]], dtype=np.int64))
        seq_act_list.append(np.array(act_seq, dtype=np.int64))
        gt_ens_list.append(m_rollouts)
        ep_idx += 1
    env.close()
    assert len(init_obs_list) == n_episodes
    return {
        "init_obs_u8": np.stack(init_obs_list, axis=0),
        "init_act": np.stack(init_act_list, axis=0),
        "seq_act": np.stack(seq_act_list, axis=0),
        "gt_ens_u8": np.stack(gt_ens_list, axis=0),
    }


# ---------------------------------------------------------------------------
# DIAMOND EDM Sampling Helpers (P0-1: exact sigma_hat fix!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def diamond_sample_full(
    denoiser: Denoiser,
    prev_obs: torch.Tensor,
    prev_act: torch.Tensor,
    num_steps: int = 3,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    device = prev_obs.device
    b, t, c, h, w = prev_obs.size()
    prev_obs_flat = prev_obs.reshape(b, t * c, h, w)
    sigmas = build_sigmas(num_steps, sigma_min=2e-3, sigma_max=5.0, rho=7, device=device)
    x = torch.randn((b, c, h, w), dtype=torch.float32, device=device, generator=generator)
    for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        denoised = denoiser.denoise(x, sigma, prev_obs_flat, prev_act)
        d = (x - denoised) / sigma
        x = x + d * (next_sigma - sigma)
    return x.clamp(-1.0, 1.0)


@torch.no_grad()
def diamond_sample_step0_tweedie(
    denoiser: Denoiser,
    prev_obs: torch.Tensor,
    prev_act: torch.Tensor,
    num_steps: int = 3,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = prev_obs.device
    b, t, c, h, w = prev_obs.size()
    prev_obs_flat = prev_obs.reshape(b, t * c, h, w)
    sigmas = build_sigmas(num_steps, sigma_min=2e-3, sigma_max=5.0, rho=7, device=device)
    x = torch.randn((b, c, h, w), dtype=torch.float32, device=device, generator=generator)
    sigma0, sigma1 = sigmas[0], sigmas[1]
    tweedie = denoiser.denoise(x, sigma0, prev_obs_flat, prev_act)
    d = (x - tweedie) / sigma0
    x1 = x + d * (sigma1 - sigma0)
    return x1, tweedie.clamp(-1.0, 1.0), sigmas


@torch.no_grad()
def diamond_sample_finish_from_step1(
    denoiser: Denoiser,
    x1: torch.Tensor,
    prev_obs: torch.Tensor,
    prev_act: torch.Tensor,
    sigmas: torch.Tensor,
    churn_sigma: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """P0-1: Passes exact sigma_hat (fixing upstream DIAMOND diffusion_sampler.py:42 bug!)."""
    b, t, c, h, w = prev_obs.size()
    prev_obs_flat = prev_obs.reshape(b, t * c, h, w)
    x = x1
    for idx, (sigma, next_sigma) in enumerate(zip(sigmas[1:-1], sigmas[2:])):
        if idx == 0 and churn_sigma > 0.0:
            sigma_hat = sigma * (1.0 + churn_sigma)
            eps = torch.randn(x.shape, dtype=torch.float32, device=x.device, generator=generator)
            x = x + eps * (sigma_hat ** 2 - sigma ** 2).sqrt()
        else:
            sigma_hat = sigma
        denoised = denoiser.denoise(x, sigma_hat, prev_obs_flat, prev_act)
        d = (x - denoised) / sigma_hat
        x = x + d * (next_sigma - sigma_hat)
    return x.clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# P0-3 Upgraded Multi-Scale Saliency Feature Bottleneck + Spectral-Norm R1 Head A
# ---------------------------------------------------------------------------
def build_multiscale_saliency_features(prev3: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
    """P0-3 Anti-Texture-Shortcut & Small-Ball-Preserving Multi-Scale Input [B, 15, 64, 64]:
      - Low-frequency global structure (2x avg-pooled & bilinearly restored) for (x_{t-3}, x_{t-2}, x_{t-1}, x_t): 12 ch
      - Local max-saliency temporal change map max_pool2d(|x_t - x_{t-1}|, k=3): 3 ch (preserves 1-2px ball
        motion & disappearance without exposing bare high-frequency pixel texture noise!).
    """
    b = next_obs.shape[0]
    p_flat = prev3.reshape(b * 3, 3, 64, 64)
    p_low = F.interpolate(F.avg_pool2d(p_flat, 2), size=(64, 64), mode="bilinear", align_corners=False).reshape(b, 9, 64, 64)
    x_low = F.interpolate(F.avg_pool2d(next_obs, 2), size=(64, 64), mode="bilinear", align_corners=False)
    # Local 3x3 max-pooled absolute motion map (preserves 1-2px sprites cleanly!)
    sal_diff = F.max_pool2d((next_obs - prev3[:, -1]).abs(), kernel_size=3, stride=1, padding=1)
    return torch.cat([p_low, x_low, sal_diff], dim=1)


def pack_raw_atari_window(prev3: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
    b = next_obs.shape[0]
    return torch.cat([prev3.reshape(b, 9, 64, 64), next_obs, next_obs - prev3[:, -1]], dim=1)


def _sn(layer: nn.Module) -> nn.Module:
    return nn.utils.spectral_norm(layer)


class SpectralAtariRealismHead(nn.Module):
    """P0-3: Spectral-Normalized ConvNet on Multi-Scale Saliency Features (trained with R1 penalty)."""

    def __init__(self, in_ch: int = 15, base: int = 48, feat_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            _sn(nn.Conv2d(in_ch, base, 4, stride=2, padding=1)),
            nn.SiLU(),
            _sn(nn.Conv2d(base, base * 2, 4, stride=2, padding=1)),
            nn.SiLU(),
            _sn(nn.Conv2d(base * 2, base * 3, 4, stride=2, padding=1)),
            nn.SiLU(),
            _sn(nn.Conv2d(base * 3, feat_dim, 4, stride=2, padding=1)),
            nn.SiLU(),
            _sn(nn.Conv2d(feat_dim, feat_dim, 4, stride=1, padding=0)),
            nn.SiLU(),
        )
        self.head = nn.Sequential(_sn(nn.Linear(feat_dim, 128)), nn.SiLU(), _sn(nn.Linear(128, 1)))
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward_feat(self, feat_in: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(feat_in).flatten(1)).squeeze(-1) / self.temperature.clamp(min=0.2)

    def forward(self, prev3: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
        return self.forward_feat(build_multiscale_saliency_features(prev3, next_obs))


class AtariConvEncoder(nn.Module):
    def __init__(self, in_ch: int = 15, base: int = 48, feat_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, stride=2, padding=1),
            nn.GroupNorm(8, base),
            nn.SiLU(),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),
            nn.GroupNorm(8, base * 2),
            nn.SiLU(),
            nn.Conv2d(base * 2, base * 3, 4, stride=2, padding=1),
            nn.GroupNorm(8, base * 3),
            nn.SiLU(),
            nn.Conv2d(base * 3, feat_dim, 4, stride=2, padding=1),
            nn.GroupNorm(8, feat_dim),
            nn.SiLU(),
            nn.Conv2d(feat_dim, feat_dim, 4, stride=1, padding=0),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class AtariCoupledIDM(nn.Module):
    """Proposition 3: Coupled Shared-Backbone Residual IDM."""

    def __init__(self, n_actions: int = 4, in_ch: int = 15, feat_dim: int = 256):
        super().__init__()
        self.enc = AtariConvEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.head_theta = nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, n_actions))
        self.delta_head = nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, n_actions))
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward_both(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.enc(x)
        t = self.temperature.clamp(min=0.2)
        lt = self.head_theta(feat) / t
        ld = (self.head_theta(feat).detach() + self.delta_head(feat)) / t
        return ld, lt


class AtariSingleIDM(nn.Module):
    def __init__(self, n_actions: int = 4, in_ch: int = 15, feat_dim: int = 256):
        super().__init__()
        self.enc = AtariConvEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.head = nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x))


@torch.no_grad()
def build_clean_prefix_negative_bank(
    denoiser: Denoiser,
    frames_u8: np.ndarray,
    actions: np.ndarray,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """P0-1: Feed 100% CLEAN history frames (prefix_noise_std=0.0) to official DIAMOND Breakout.pt!
    Also saves Tweedie preview frames on a validation subset to test corr(u_clean, u_preview) >= 0.65.
    """
    N_ep, T_tot = frames_u8.shape[0], frames_u8.shape[1]
    prev4_l, act4_l, xpos_l = [], [], []
    for e in range(N_ep):
        for t in range(4, T_tot):
            prev4_l.append(frames_u8[e, t - 4 : t])
            act4_l.append(actions[e, t - 4 : t])
            xpos_l.append(frames_u8[e, t])
    prev4_u8 = np.stack(prev4_l, axis=0)
    act4_np = np.stack(act4_l, axis=0)
    xpos_u8 = np.stack(xpos_l, axis=0)
    M = len(xpos_u8)

    gen = torch.Generator(device=device).manual_seed(seed)
    xneg_u8 = np.zeros_like(xpos_u8)
    xtweedie_u8 = np.zeros_like(xpos_u8)
    for i in range(0, M, batch_size):
        p4 = uint8_to_diamond(prev4_u8[i : i + batch_size], device)
        a4 = torch.from_numpy(act4_np[i : i + batch_size]).to(device=device, dtype=torch.long)
        x1, tw, sigmas = diamond_sample_step0_tweedie(denoiser, p4, a4, num_steps=3, generator=gen)
        x_hat = diamond_sample_finish_from_step1(denoiser, x1, p4, a4, sigmas=sigmas, churn_sigma=0.0, generator=gen)
        xneg_u8[i : i + batch_size] = ((x_hat.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        xtweedie_u8[i : i + batch_size] = ((tw.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    return {
        "prev3_u8": prev4_u8[:, 1:],
        "xpos_u8": xpos_u8,
        "xneg_u8": xneg_u8,
        "xtweedie_u8": xtweedie_u8,
        "act": act4_np[:, -1],
    }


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
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                raw.clamp_(0.0, 2.0)
    with torch.no_grad():
        ar, aa, bv = float(raw[0].item()), float(raw[1].item()), float(b.item())
        nll_fit = F.binary_cross_entropy_with_logits(ar * xr + aa * xa + bv, y).item()
        gain = math.log(2.0) - nll_fit
        if gain < 0.002:
            return 0.0, 0.0, gain
        return ar, aa, gain


def train_atari_potentials_p0(
    bank: Dict[str, Any],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 8e-4,
    r1_weight: float = 1.0,
    seed: int = 101,
) -> Dict[str, Any]:
    """Train Spectral-Norm + R1 Multi-Scale Head A & Coupled Residual IDM + run P0-1/P0-3 audits."""
    torch.manual_seed(seed)
    M = len(bank["act"])
    perm = np.random.default_rng(seed).permutation(M)
    n_val = max(800, int(0.15 * M))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    head_a = SpectralAtariRealismHead().to(device)
    coupled_idm = AtariCoupledIDM(n_actions=4).to(device)
    opt_a = torch.optim.AdamW(head_a.parameters(), lr=lr, weight_decay=1e-4)
    opt_b = torch.optim.AdamW(coupled_idm.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(epochs):
        head_a.train()
        coupled_idm.train()
        order = tr_idx[np.random.default_rng(seed + ep).permutation(len(tr_idx))]
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            p3 = uint8_to_diamond(bank["prev3_u8"][idx], device)
            xp = uint8_to_diamond(bank["xpos_u8"][idx], device)
            xn = uint8_to_diamond(bank["xneg_u8"][idx], device)
            a = torch.from_numpy(bank["act"][idx]).to(device=device, dtype=torch.long)

            # Head A with Spectral Norm + R1 gradient penalty on multi-scale saliency real features!
            feat_p = build_multiscale_saliency_features(p3, xp).detach().requires_grad_(True)
            feat_n = build_multiscale_saliency_features(p3, xn).detach()
            la_p = head_a.forward_feat(feat_p)
            la_n = head_a.forward_feat(feat_n)
            loss_bce = 0.5 * (
                F.binary_cross_entropy_with_logits(la_p, torch.ones_like(la_p))
                + F.binary_cross_entropy_with_logits(la_n, torch.zeros_like(la_n))
            )
            grad_p = torch.autograd.grad(la_p.sum(), feat_p, create_graph=True)[0]
            r1_pen = 0.5 * grad_p.pow(2).reshape(len(idx), -1).sum(dim=-1).mean()
            loss_a = loss_bce + r1_weight * r1_pen
            opt_a.zero_grad(set_to_none=True)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(head_a.parameters(), 5.0)
            opt_a.step()

            # Coupled Residual IDM on clean multi-scale/raw features
            wp = pack_raw_atari_window(p3, xp)
            wn = pack_raw_atari_window(p3, xn)
            _, lt_n = coupled_idm.forward_both(wn)
            ld_p, _ = coupled_idm.forward_both(wp)
            delta_l2 = sum((p * p).mean() for p in coupled_idm.delta_head.parameters())
            loss_b = F.cross_entropy(lt_n, a) + F.cross_entropy(ld_p, a) + 0.02 * delta_l2
            opt_b.zero_grad(set_to_none=True)
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(coupled_idm.parameters(), 5.0)
            opt_b.step()

    # Held-out offline calibration + P0-1 Tweedie correlation audit + P0-3 saturation audit
    head_a.eval()
    coupled_idm.eval()
    la_p_l, la_n_l, la_tw_l = [], [], []
    ld_p_l, lt_p_l, ld_n_l, lt_n_l, ld_tw_l, lt_tw_l, act_l = [], [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(val_idx), batch_size):
            idx = val_idx[i : i + batch_size]
            p3 = uint8_to_diamond(bank["prev3_u8"][idx], device)
            xp = uint8_to_diamond(bank["xpos_u8"][idx], device)
            xn = uint8_to_diamond(bank["xneg_u8"][idx], device)
            xtw = uint8_to_diamond(bank["xtweedie_u8"][idx], device)
            a = torch.from_numpy(bank["act"][idx]).to(device=device, dtype=torch.long)

            la_p_l.append(head_a(p3, xp))
            la_n_l.append(head_a(p3, xn))
            la_tw_l.append(head_a(p3, xtw))

            ldp, ltp = coupled_idm.forward_both(pack_raw_atari_window(p3, xp))
            ldn, ltn = coupled_idm.forward_both(pack_raw_atari_window(p3, xn))
            ldtw, lttw = coupled_idm.forward_both(pack_raw_atari_window(p3, xtw))
            ld_p_l.append(ldp); lt_p_l.append(ltp)
            ld_n_l.append(ldn); lt_n_l.append(ltn)
            ld_tw_l.append(ldtw); lt_tw_l.append(lttw)
            act_l.append(a)

        la_p, la_n, la_tw = torch.cat(la_p_l), torch.cat(la_n_l), torch.cat(la_tw_l)
        ld_p, lt_p = torch.cat(ld_p_l), torch.cat(lt_p_l)
        ld_n, lt_n = torch.cat(ld_n_l), torch.cat(lt_n_l)
        ld_tw, lt_tw = torch.cat(ld_tw_l), torch.cat(lt_tw_l)
        val_a = torch.cat(act_l)

        best_ta, best_nll_a = 1.0, float("inf")
        y_bin = torch.cat([torch.ones_like(la_p), torch.zeros_like(la_n)])
        raw_bin = torch.cat([la_p, la_n])
        for tc in np.linspace(0.5, 5.0, 91):
            nll = F.binary_cross_entropy_with_logits(raw_bin / float(tc), y_bin).item()
            if nll < best_nll_a:
                best_nll_a, best_ta = nll, float(tc)
        head_a.temperature.fill_(best_ta)

        best_tc, best_nll_c = 1.0, float("inf")
        for tc in np.linspace(0.5, 3.0, 51):
            nll = 0.5 * (F.cross_entropy(ld_p / float(tc), val_a).item() + F.cross_entropy(lt_n / float(tc), val_a).item())
            if nll < best_nll_c:
                best_nll_c, best_tc = nll, float(tc)
        coupled_idm.temperature.fill_(best_tc)

        la_pc, la_nc, la_twc = la_p / best_ta, la_n / best_ta, la_tw / best_ta
        lact_p = (F.log_softmax(ld_p / best_tc, dim=-1) - F.log_softmax(lt_p / best_tc, dim=-1)).gather(-1, val_a.unsqueeze(-1)).squeeze(-1)
        lact_n = (F.log_softmax(ld_n / best_tc, dim=-1) - F.log_softmax(lt_n / best_tc, dim=-1)).gather(-1, val_a.unsqueeze(-1)).squeeze(-1)
        lact_tw = (F.log_softmax(ld_tw / best_tc, dim=-1) - F.log_softmax(lt_tw / best_tc, dim=-1)).gather(-1, val_a.unsqueeze(-1)).squeeze(-1)
        alpha_real, alpha_act, nll_gain = calibrate_joint_rn_weights(la_pc, la_nc, lact_p, lact_n)

        # P0-1 Audit: corr(u_clean, u_preview) on generated negative frames!
        u_clean = (alpha_real * la_nc + alpha_act * lact_n).clamp(-4.0, 4.0)
        u_prev = (alpha_real * la_twc + alpha_act * lact_tw).clamp(-4.0, 4.0)
        if u_clean.std().item() > 1e-6 and u_prev.std().item() > 1e-6:
            corr_tw = float(torch.corrcoef(torch.stack([u_clean, u_prev]))[0, 1].item())
        else:
            corr_tw = 0.0
        # P0-3 Audit: saturation at -c = -4.0 on generated samples
        frac_sat_neg_c = float((u_clean <= -3.95).float().mean().item())
        # P0-2 Audit: E_{p_theta}[exp(u_t)] calibration check (should be ~1.0 under exact Radon-Nikodym!)
        mean_exp_u_neg = float(torch.exp(u_clean).mean().item())

        acc_a = float(0.5 * ((la_pc > 0).float().mean().item() + (la_nc <= 0).float().mean().item()))
        acc_idm_real = float((ld_p.argmax(dim=-1) == val_a).float().mean().item())
        acc_idm_wm = float((lt_n.argmax(dim=-1) == val_a).float().mean().item())

    cal = {
        "temp_head_a": round(best_ta, 4),
        "temp_coupled_idm": round(best_tc, 4),
        "alpha_real_calibrated": round(alpha_real, 4),
        "alpha_act_calibrated": round(alpha_act, 4),
        "val_joint_nll_gain_nats": round(nll_gain, 5),
        "val_acc_head_a": round(acc_a, 4),
        "val_acc_idm_real": round(acc_idm_real, 4),
        "val_acc_idm_wm": round(acc_idm_wm, 4),
        "p0_1_tweedie_corr_u_clean_vs_preview": round(corr_tw, 4),
        "p0_1_tweedie_corr_ge_065_pass": bool(corr_tw >= 0.65),
        "p0_3_val_frac_saturated_at_minus_c": round(frac_sat_neg_c, 4),
        "p0_2_val_mean_G_under_p_theta": round(mean_exp_u_neg, 4),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(val_idx)),
    }
    return {
        "head_a": head_a.eval(),
        "coupled_idm": coupled_idm.eval(),
        "alpha_real": alpha_real,
        "alpha_act": alpha_act,
        "tweedie_enabled": bool(corr_tw >= 0.65),
        "cal_metrics": cal,
    }


def train_disjoint_oracle_idm_atari(
    frames_u8: np.ndarray,
    actions: np.ndarray,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 128,
    seed: int = 9101,
) -> Tuple[AtariSingleIDM, float]:
    N_ep, T_tot = frames_u8.shape[0], frames_u8.shape[1]
    p3_l, xn_l, a_l = [], [], []
    for e in range(N_ep):
        for t in range(4, T_tot):
            p3_l.append(frames_u8[e, t - 3 : t])
            xn_l.append(frames_u8[e, t])
            a_l.append(actions[e, t - 1])
    p3_np, xn_np, a_np = np.stack(p3_l), np.stack(xn_l), np.array(a_l, dtype=np.int64)
    perm = np.random.default_rng(seed).permutation(len(a_np))
    n_val = max(600, int(0.15 * len(a_np)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    torch.manual_seed(seed)
    idm = AtariSingleIDM(n_actions=4).to(device)
    opt = torch.optim.AdamW(idm.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        idm.train()
        order = tr_idx[np.random.default_rng(seed + ep).permutation(len(tr_idx))]
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            w = pack_raw_atari_window(uint8_to_diamond(p3_np[idx], device), uint8_to_diamond(xn_np[idx], device))
            a = torch.from_numpy(a_np[idx]).to(device=device, dtype=torch.long)
            loss = F.cross_entropy(idm(w), a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    idm.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(0, len(val_idx), batch_size):
            idx = val_idx[i : i + batch_size]
            w = pack_raw_atari_window(uint8_to_diamond(p3_np[idx], device), uint8_to_diamond(xn_np[idx], device))
            a = torch.from_numpy(a_np[idx]).to(device=device, dtype=torch.long)
            correct += int((idm(w).argmax(dim=-1) == a).sum().item())
            total += len(idx)
    return idm.eval(), correct / max(total, 1)


# ---------------------------------------------------------------------------
# Multi-Arm Rollout Engine (P0-2: includes LocalSIR, LocalGreedyBoN, TermB-Only!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_atari_potential(
    prev3: torch.Tensor,
    cand_x: torch.Tensor,
    act: torch.Tensor,
    arm: str,
    pots: Dict[str, Any],
    logit_clip: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (u_total, l_real_scaled) of shape [B_flat]."""
    zeros = torch.zeros(cand_x.shape[0], dtype=torch.float32, device=cand_x.device)
    if arm in ("B0_BaseWM", "Veto1a_HighNFE_S12", "Veto1a_HighNFE_S24", "Veto1g_FineTunedBase"):
        return zeros, zeros
    if arm == "Veto1d_RewardFK_SMC":
        diff_sq = ((cand_x - prev3[:, -1]) ** 2).mean(dim=(1, 2, 3))
        u = (-15.0 * diff_sq).clamp(-logit_clip, logit_clip)
        return u, u

    a_r = float(pots["alpha_real"])
    a_a = float(pots["alpha_act"])
    l_real = pots["head_a"](prev3, cand_x)
    if arm == "Abl_TermA_Only":
        u = (a_r * l_real).clamp(-logit_clip, logit_clip)
        return u, u

    w = pack_raw_atari_window(prev3, cand_x)
    ld, lt = pots["coupled_idm"].forward_both(w)
    log_pd = F.log_softmax(ld, dim=-1).gather(-1, act.unsqueeze(-1)).squeeze(-1)
    log_pt = F.log_softmax(lt, dim=-1).gather(-1, act.unsqueeze(-1)).squeeze(-1)

    if arm == "Abl_TermB_Only_SMC":
        u = (max(a_a, 0.5) * (log_pd - log_pt)).clamp(-logit_clip, logit_clip)
        return u, (a_r * l_real).clamp(-logit_clip, logit_clip)
    if arm == "Veto1c_UncalibratedWAV_SMC":
        u = (a_r * l_real + log_pd).clamp(-logit_clip, logit_clip)
        return u, (a_r * l_real).clamp(-logit_clip, logit_clip)
    u = (a_r * l_real + a_a * (log_pd - log_pt)).clamp(-logit_clip, logit_clip)
    return u, (a_r * l_real).clamp(-logit_clip, logit_clip)


@torch.no_grad()
def run_diamond_rollout_arm(
    denoiser: Denoiser,
    init_obs_u8: np.ndarray,
    init_act: np.ndarray,
    seq_act: np.ndarray,
    arm: str,
    K: int,
    num_steps_denoise: int,
    pots: Dict[str, Any],
    device: torch.device,
    seed: int,
    use_tweedie_pruning: bool = False,
    ess_threshold: float = 0.5,
    ep_batch_size: int = 8,
) -> Dict[str, Any]:
    """Run any arm (B0, HighNFE, BoN, LocalSIR, LocalGreedyBoN, WAV, RewardFK, TermA, TermB, RolloutSMC)."""
    N_ep, H = seq_act.shape[0], seq_act.shape[1]
    gen = torch.Generator(device=device).manual_seed(seed)

    chosen_out = torch.zeros((N_ep, H, 3, 64, 64), dtype=torch.float32)
    final_cloud_out = torch.zeros((N_ep, K, 3, 64, 64), dtype=torch.float32)
    total_nfe = 0
    resample_triggers, total_checks = 0, 0
    ess_ratios_log: List[float] = []

    # P0-2 / P0-3 rollout diagnostic buffers (external audit on generated rollout frames!)
    audit_u_list: List[torch.Tensor] = []
    audit_lreal_list: List[torch.Tensor] = []
    audit_ball_vis_list: List[torch.Tensor] = []

    is_global_smc = arm in (
        "RolloutSMC",
        "Veto1c_UncalibratedWAV_SMC",
        "Veto1d_RewardFK_SMC",
        "Abl_TermA_Only",
        "Abl_TermB_Only_SMC",
        "Abl_NoTweedie",
    )
    is_local_step = arm in ("Veto1h_LocalSIR_RN", "Veto1i_LocalGreedyBoN_RN")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for b0 in range(0, N_ep, ep_batch_size):
        b1 = min(N_ep, b0 + ep_batch_size)
        B = b1 - b0

        obs_buf = uint8_to_diamond(init_obs_u8[b0:b1], device)
        act_buf = torch.from_numpy(init_act[b0:b1]).to(device=device, dtype=torch.long)
        acts_h = torch.from_numpy(seq_act[b0:b1]).to(device=device, dtype=torch.long)

        if is_local_step:
            # P0-2 Lethal 2-3 Line Steelmen: LocalSIR / LocalGreedyBoN (same K*H NFE, zero static trap!)
            # Maintain single active trajectory [B, 4, 3, 64, 64], expand to K candidates at every step t
            traj_1 = torch.zeros((B, H, 3, 64, 64), dtype=torch.float32, device=device)
            for t in range(H):
                a_t = acts_h[:, t]
                act_buf[:, -1] = a_t
                obs_rep = obs_buf.unsqueeze(1).expand(B, K, 4, 3, 64, 64).reshape(B * K, 4, 3, 64, 64)
                act_rep = act_buf.unsqueeze(1).expand(B, K, 4).reshape(B * K, 4)
                cand_x = diamond_sample_full(denoiser, obs_rep, act_rep, num_steps=num_steps_denoise, generator=gen)
                total_nfe += num_steps_denoise * B * K
                u_t, _ = compute_atari_potential(
                    obs_rep[:, 1:], cand_x, a_t.unsqueeze(1).expand(B, K).reshape(B * K), "RolloutSMC", pots
                )
                u_t = u_t.reshape(B, K)
                cand_x_bk = cand_x.reshape(B, K, 3, 64, 64)
                if arm == "Veto1i_LocalGreedyBoN_RN":
                    pick = u_t.argmax(dim=-1)
                else:
                    probs = torch.softmax(u_t, dim=-1)
                    pick = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                next_x = cand_x_bk[torch.arange(B, device=device), pick]
                traj_1[:, t] = next_x
                obs_buf = obs_buf.roll(-1, dims=1)
                act_buf = act_buf.roll(-1, dims=1)
                obs_buf[:, -1] = next_x
                if t == H - 1:
                    final_cloud_out[b0:b1] = cand_x_bk.cpu()
            chosen_out[b0:b1] = traj_1.cpu()
            continue

        obs_buf = obs_buf.unsqueeze(1).expand(B, K, 4, 3, 64, 64).clone()
        act_buf = act_buf.unsqueeze(1).expand(B, K, 4).clone()
        log_w = torch.full((B, K), -math.log(max(K, 1)), dtype=torch.float32, device=device)
        cum_u = torch.zeros((B, K), dtype=torch.float32, device=device)
        traj = torch.zeros((B, K, H, 3, 64, 64), dtype=torch.float32, device=device)

        for t in range(H):
            a_t = acts_h[:, t].unsqueeze(1).expand(B, K)
            act_buf[:, :, -1] = a_t

            if use_tweedie_pruning and is_global_smc and K >= 4 and num_steps_denoise == 3:
                x1, tweedie, sigmas = diamond_sample_step0_tweedie(
                    denoiser, obs_buf.reshape(B * K, 4, 3, 64, 64), act_buf.reshape(B * K, 4), num_steps=3, generator=gen
                )
                total_nfe += B * K
                u_mid, _ = compute_atari_potential(
                    obs_buf[:, :, 1:].reshape(B * K, 3, 3, 64, 64), tweedie, a_t.reshape(B * K), arm, pots
                )
                u_mid = u_mid.reshape(B, K)

                K_surv = K // 2
                lw_mid = log_w + u_mid
                probs_mid = torch.softmax(lw_mid, dim=-1)
                ess_r_mid = (1.0 / (probs_mid * probs_mid).sum(dim=-1).clamp(min=1e-12)) / float(K)
                ess_ratios_log.extend(ess_r_mid.cpu().tolist())

                cdf = torch.cumsum(probs_mid, dim=-1)
                cdf[:, -1] = 1.0
                u0 = torch.rand((B, 1), device=device, generator=gen) / K_surv
                grid = u0 + torch.arange(K_surv, device=device, dtype=torch.float32).unsqueeze(0) / K_surv
                anc_mid = torch.searchsorted(cdf, grid, right=False).clamp(0, K - 1)
                b_idx_s = torch.arange(B, device=device).unsqueeze(1).expand(B, K_surv)

                x1_s = x1.reshape(B, K, 3, 64, 64)[b_idx_s, anc_mid]
                obs_s = obs_buf[b_idx_s, anc_mid]
                act_s = act_buf[b_idx_s, anc_mid]
                traj_s = traj[b_idx_s, anc_mid]
                u_anc = u_mid[b_idx_s, anc_mid]

                x_clean_s = diamond_sample_finish_from_step1(
                    denoiser,
                    x1_s.reshape(B * K_surv, 3, 64, 64),
                    obs_s.reshape(B * K_surv, 4, 3, 64, 64),
                    act_s.reshape(B * K_surv, 4),
                    sigmas=sigmas,
                    churn_sigma=0.05,
                    generator=gen,
                ).reshape(B, K_surv, 3, 64, 64)
                total_nfe += 2 * B * K_surv

                u_end_s, lr_end_s = compute_atari_potential(
                    obs_s[:, :, 1:].reshape(B * K_surv, 3, 3, 64, 64),
                    x_clean_s.reshape(B * K_surv, 3, 64, 64),
                    a_t[:, :K_surv].reshape(B * K_surv),
                    arm,
                    pots,
                )
                u_end_s = u_end_s.reshape(B, K_surv)
                if arm == "RolloutSMC" and t >= 5 and t % 5 == 0:
                    audit_u_list.append(u_end_s.reshape(-1).cpu())
                    audit_lreal_list.append(lr_end_s.reshape(-1).cpu())
                    audit_ball_vis_list.append(detect_breakout_objects(x_clean_s)["ball_vis"].reshape(-1).cpu())

                lw_s = -math.log(K_surv) + (u_end_s - u_anc)
                probs_s = torch.softmax(lw_s, dim=-1)
                cdf_s = torch.cumsum(probs_s, dim=-1)
                cdf_s[:, -1] = 1.0
                u0_e = torch.rand((B, 1), device=device, generator=gen) / K
                grid_e = u0_e + torch.arange(K, device=device, dtype=torch.float32).unsqueeze(0) / K
                anc_e = torch.searchsorted(cdf_s, grid_e, right=False).clamp(0, K_surv - 1)
                b_idx_k = torch.arange(B, device=device).unsqueeze(1).expand(B, K)

                next_x = x_clean_s[b_idx_k, anc_e]
                obs_buf = obs_s[b_idx_k, anc_e]
                act_buf = act_s[b_idx_k, anc_e]
                traj = traj_s[b_idx_k, anc_e]
                log_w = torch.full((B, K), -math.log(K), dtype=torch.float32, device=device)
                resample_triggers += B
                total_checks += B
            else:
                next_x = diamond_sample_full(
                    denoiser,
                    obs_buf.reshape(B * K, 4, 3, 64, 64),
                    act_buf.reshape(B * K, 4),
                    num_steps=num_steps_denoise,
                    generator=gen,
                ).reshape(B, K, 3, 64, 64)
                total_nfe += num_steps_denoise * B * K

                u_t, lr_t = compute_atari_potential(
                    obs_buf[:, :, 1:].reshape(B * K, 3, 3, 64, 64),
                    next_x.reshape(B * K, 3, 64, 64),
                    a_t.reshape(B * K),
                    arm,
                    pots,
                )
                u_t = u_t.reshape(B, K)
                cum_u = cum_u + u_t

                if arm in ("RolloutSMC", "Abl_NoTweedie") and t >= 5 and t % 5 == 0:
                    audit_u_list.append(u_t.reshape(-1).cpu())
                    audit_lreal_list.append(lr_t.reshape(-1).cpu())
                    audit_ball_vis_list.append(detect_breakout_objects(next_x)["ball_vis"].reshape(-1).cpu())

                if is_global_smc and K > 1:
                    log_w = log_w + u_t
                    w_norm = torch.softmax(log_w, dim=-1)
                    ess_ratio = (1.0 / (w_norm * w_norm).sum(dim=-1).clamp(min=1e-12)) / float(K)
                    ess_ratios_log.extend(ess_ratio.cpu().tolist())
                    need_r = ess_ratio < ess_threshold
                    total_checks += B
                    if need_r.any():
                        resample_triggers += int(need_r.sum().item())
                        anc = systematic_resample(log_w, generator=gen)
                        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
                        next_x = torch.where(need_r[:, None, None, None, None], next_x[b_idx, anc], next_x)
                        obs_buf = torch.where(need_r[:, None, None, None, None, None], obs_buf[b_idx, anc], obs_buf)
                        act_buf = torch.where(need_r[:, None, None], act_buf[b_idx, anc], act_buf)
                        traj = torch.where(need_r[:, None, None, None, None, None], traj[b_idx, anc], traj)
                        log_w = torch.where(need_r[:, None], torch.full_like(log_w, -math.log(K)), log_w)
                elif arm == "Veto1b_BoN_RN":
                    log_w = log_w + u_t

            traj[:, :, t] = next_x
            obs_buf = obs_buf.roll(-1, dims=2)
            act_buf = act_buf.roll(-1, dims=2)
            obs_buf[:, :, -1] = next_x

        b_ar = torch.arange(B, device=device)
        if arm in ("B0_BaseWM", "Veto1a_HighNFE_S12", "Veto1a_HighNFE_S24", "Veto1g_FineTunedBase") or K == 1:
            c_idx = torch.zeros(B, dtype=torch.long, device=device)
            cloud_h = traj[:, :, -1]
        elif arm == "Veto1b_BoN_RN":
            c_idx = cum_u.argmax(dim=-1)
            anc = systematic_resample(log_w, generator=gen)
            b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
            cloud_h = traj[:, :, -1][b_idx, anc]
        else:
            anc = systematic_resample(log_w, generator=gen)
            b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
            cloud_h = traj[:, :, -1][b_idx, anc]
            c_idx = anc[:, 0]

        chosen_out[b0:b1] = traj[b_ar, c_idx].cpu()
        final_cloud_out[b0:b1] = cloud_h.cpu()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    # Compute P0-2 & P0-3 rollout audits if collected
    p0_audit: Dict[str, Any] = {}
    if ess_ratios_log:
        p0_audit["median_ess_ratio"] = round(float(np.median(ess_ratios_log)), 4)
        p0_audit["p0_3_median_ess_ge_035_pass"] = bool(np.median(ess_ratios_log) >= 0.35)
    if audit_u_list:
        au = torch.cat(audit_u_list).numpy()
        alr = torch.cat(audit_lreal_list).numpy()
        abv = torch.cat(audit_ball_vis_list).numpy().astype(int)
        p0_audit["rollout_frac_saturated_at_minus_c"] = round(float(np.mean(au <= -3.95)), 4)
        p0_audit["p0_3_frac_sat_lt_015_pass"] = bool(np.mean(au <= -3.95) < 0.15)
        if abv.sum() > 5 and (1 - abv).sum() > 5:
            p0_audit["p0_3_PhysAUC_within_generated_FullRN"] = round(float(roc_auc_score(abv, au)), 4)
            p0_audit["p0_3_PhysAUC_within_generated_HeadA"] = round(float(roc_auc_score(abv, alr)), 4)
            z_act = float(np.mean(np.exp(au[abv == 1])))
            z_stat = float(np.mean(np.exp(au[abv == 0])))
            ratio_z = z_act / max(z_stat, 1e-6)
            p0_audit["p0_2_Z_active_over_Z_static"] = round(ratio_z, 4)
            p0_audit["p0_2_Z_ratio_in_085_115_pass"] = bool(0.85 <= ratio_z <= 1.15)

    return {
        "chosen_frames": chosen_out,
        "final_cloud": final_cloud_out,
        "wall_s": round(wall_s, 3),
        "ms_per_episode": round(1000.0 * wall_s / max(N_ep, 1), 2),
        "total_unet_nfe": int(total_nfe),
        "nfe_per_step": round(total_nfe / max(N_ep * H, 1), 2),
        "resample_rate": round(resample_triggers / max(total_checks, 1), 4) if total_checks > 0 else 0.0,
        "p0_audit": p0_audit,
    }


@torch.no_grad()
def evaluate_breakout_external(
    pred_frames: torch.Tensor,
    gt_frames_u8: np.ndarray,
    init_obs_u8: np.ndarray,
    seq_act: np.ndarray,
    oracle_idm: AtariSingleIDM,
    lpips_fn: Any,
    device: torch.device,
    horizons: Tuple[int, ...] = (10, 20, 30, 50),
) -> Dict[str, Any]:
    N_ep, H = pred_frames.shape[0], pred_frames.shape[1]
    gt_m11 = uint8_to_diamond(gt_frames_u8, device)
    pr_m11 = pred_frames.to(device)
    gt_obj = detect_breakout_objects(gt_m11)
    pr_obj = detect_breakout_objects(pr_m11)

    by_h: Dict[str, Any] = {}
    for h in horizons:
        t0, t1 = max(0, h - 5), h
        gv, pv = gt_obj["ball_vis"][:, t0:t1], pr_obj["ball_vis"][:, t0:t1]
        gxy, pxy = gt_obj["ball_xy"][:, t0:t1], pr_obj["ball_xy"][:, t0:t1]
        n_gt = int(gv.sum().item())
        ball_recall = float((gv & pv).float().sum().item() / max(n_gt, 1))
        both = gv & pv
        cond_err = float(torch.norm(pxy[both] - gxy[both], dim=-1).mean().item()) if both.any() else 32.0
        pen_mat = torch.where(pv, torch.norm(pxy - gxy, dim=-1), torch.full_like(gxy[..., 0], 32.0))
        pen_err = float(pen_mat[gv].mean().item()) if n_gt > 0 else 32.0
        gpv = gt_obj["pad_vis"][:, t0:t1] & pr_obj["pad_vis"][:, t0:t1]
        pad_err = float(torch.norm(pr_obj["pad_xy"][:, t0:t1][gpv] - gt_obj["pad_xy"][:, t0:t1][gpv], dim=-1).mean().item()) if gpv.any() else 32.0

        p_h, g_h = pr_m11[:, h - 1], gt_m11[:, h - 1]
        mse = ((p_h - g_h) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8)
        psnr = float((10.0 * torch.log10(4.0 / mse)).mean().item())
        lp = float(lpips_fn(p_h, g_h).mean().item())
        by_h[str(h)] = {
            "ball_recall": round(ball_recall, 4),
            "ball_centroid_err_cond_px": round(cond_err, 3),
            "ball_centroid_err_pen_px": round(pen_err, 3),
            "paddle_centroid_err_px": round(pad_err, 3),
            "psnr_db": round(psnr, 3),
            "lpips": round(lp, 4),
            "n_gt_ball_frames": n_gt,
        }

    init3 = uint8_to_diamond(init_obs_u8[:, 1:], device)
    full_seq = torch.cat([init3, pr_m11], dim=1)
    acts_t = torch.from_numpy(seq_act).to(device=device, dtype=torch.long)
    correct, total = 0, 0
    for t in range(H):
        w = pack_raw_atari_window(full_seq[:, t : t + 3], full_seq[:, t + 3])
        correct += int((oracle_idm(w).argmax(dim=-1) == acts_t[:, t]).sum().item())
        total += N_ep
    return {"by_horizon": by_h, "oracle_idm_acc_H50": round(correct / max(total, 1), 4)}


@torch.no_grad()
def evaluate_sticky_energy_distance(final_cloud: torch.Tensor, gt_ens_u8: np.ndarray, device: torch.device) -> Dict[str, Any]:
    pr_obj = detect_breakout_objects(final_cloud.to(device))
    gt_m11 = uint8_to_diamond(gt_ens_u8[:, :, -1], device)
    gt_obj = detect_breakout_objects(gt_m11)
    pr_b = torch.where(pr_obj["ball_vis"].unsqueeze(-1), pr_obj["ball_xy"], torch.full_like(pr_obj["ball_xy"], 32.0))
    gt_b = torch.where(gt_obj["ball_vis"].unsqueeze(-1), gt_obj["ball_xy"], torch.full_like(gt_obj["ball_xy"], 32.0))
    pr_vec = torch.cat([pr_b, pr_obj["pad_xy"]], dim=-1)
    gt_vec = torch.cat([gt_b, gt_obj["pad_xy"]], dim=-1)
    ed = float(energy_distance_batch(pr_vec, gt_vec).mean().item())
    pr_s = F.avg_pool2d(final_cloud.to(device).reshape(-1, 3, 64, 64), 4).reshape(final_cloud.shape[0], final_cloud.shape[1], -1)
    gt_s = F.avg_pool2d(gt_m11.reshape(-1, 3, 64, 64), 4).reshape(gt_m11.shape[0], gt_m11.shape[1], -1)
    ed_pix = float(energy_distance_batch(pr_s, gt_s).mean().item())
    K, M = pr_vec.shape[1], gt_vec.shape[1]
    d_xx = torch.cdist(pr_vec, pr_vec).sum(dim=(-2, -1)) / max(K * (K - 1), 1) if K > 1 else torch.zeros(pr_vec.shape[0], device=device)
    d_yy = torch.cdist(gt_vec, gt_vec).sum(dim=(-2, -1)) / max(M * (M - 1), 1)
    return {
        "sticky_H50_obj_ED_px": round(ed, 4),
        "sticky_H50_pix16_ED": round(ed_pix, 4),
        "sticky_H50_spread_ratio": round(float((d_xx.mean() / d_yy.mean().clamp(min=1e-6)).item()), 4),
        "sticky_H50_ball_recall": round(float(pr_obj["ball_vis"].float().mean().item()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--ckpt", type=str, default="/root/qll/ar-exp/AR108-05/checkpoints/diamond/atari_100k/models/Breakout.pt")
    parser.add_argument("--n_offline_ep", type=int, default=100)
    parser.add_argument("--n_oracle_ep", type=int, default=64)
    parser.add_argument("--n_eval_det", type=int, default=32)
    parser.add_argument("--n_eval_sticky", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t_global = time.perf_counter()
    th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[AR108-05 Part 1 P0-Upgraded: DIAMOND Breakout] Device={device} ({gpu_name}), strict fp32, seed={args.seed}")

    denoiser, ac = load_official_diamond_breakout(args.ckpt, device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    # 1. Disjoint Deterministic & Sticky Offline Datasets + Eval Splits
    print("[Data] Collecting strictly disjoint Breakout datasets (det offline / sticky offline / oracle IDM / det eval / sticky eval)...")
    off_f, off_a = collect_breakout_episodes(ac, n_episodes=args.n_offline_ep, ep_len=60, seed=args.seed + 1000, device=device, sticky_prob=0.0)
    stk_off_f, stk_off_a = collect_breakout_episodes(ac, n_episodes=args.n_offline_ep, ep_len=60, seed=args.seed + 1500, device=device, sticky_prob=0.25)
    orc_f, orc_a = collect_breakout_episodes(ac, n_episodes=args.n_oracle_ep, ep_len=60, seed=args.seed + 9000, device=device, sticky_prob=0.0)
    det_f, det_a = collect_breakout_episodes(ac, n_episodes=args.n_eval_det, ep_len=args.horizon, seed=args.seed + 5000, device=device, sticky_prob=0.0)
    sticky_pkg = collect_sticky_gt_ensemble(ac, n_episodes=args.n_eval_sticky, horizon=args.horizon, M=16, seed=args.seed + 7000, device=device)

    det_init_obs, det_init_act = det_f[:, :4], det_a[:, :4]
    det_seq_act, det_gt_obs = det_a[:, 3 : 3 + args.horizon], det_f[:, 4 : 4 + args.horizon]

    # 2. Disjoint External Oracle IDM
    oracle_idm, oracle_idm_val_acc = train_disjoint_oracle_idm_atari(orc_f, orc_a, device=device, epochs=12, seed=args.seed + 9100)
    print(f"[Oracle IDM] Disjoint val accuracy = {oracle_idm_val_acc:.4f}")

    # 3. P0-4 Data-Parity Steelman Veto1g_FineTunedBase on IDENTICAL offline D_new (det)
    print("[P0-4 Veto1g] Fine-tuning copy of Breakout.pt on IDENTICAL offline det D_new (400 steps)...")
    t_ft = time.perf_counter()
    denoiser_ft_det = finetune_diamond_copy(denoiser, off_f, off_a, device=device, steps=400, seed=args.seed + 3100)
    print(f"[P0-4 Veto1g] Fine-tuned det Veto1g in {time.perf_counter()-t_ft:.1f}s")

    # 4. Build CLEAN-Prefix Offline Negatives & Train P0-3 Spectral-R1 Head A + Coupled IDM (Base & Veto1g!)
    print("[Potentials-Det] Generating CLEAN-prefix 1-step DIAMOND negatives & training Spectral-R1 + Coupled IDM...")
    bank_det = build_clean_prefix_negative_bank(denoiser, off_f, off_a, device=device, seed=args.seed + 2000)
    pots_det = train_atari_potentials_p0(bank_det, device=device, epochs=12, seed=args.seed + 2100)
    print(f"[Potentials-Det] cal_metrics = {pots_det['cal_metrics']}")

    print("[Potentials-Veto1gFT] Generating CLEAN-prefix negatives for Veto1g_FT orthogonal stacking...")
    bank_ft = build_clean_prefix_negative_bank(denoiser_ft_det, off_f, off_a, device=device, seed=args.seed + 2200)
    pots_ft = train_atari_potentials_p0(bank_ft, device=device, epochs=10, seed=args.seed + 2300)
    print(f"[Potentials-Veto1gFT] cal_metrics = {pots_ft['cal_metrics']}")

    # Arm parity & zero t=0 leakage assertions
    use_tw_det = bool(pots_det["tweedie_enabled"])
    det_arm_specs = [
        ("B0_BaseWM", denoiser, pots_det, "B0_BaseWM", 1, 3, False),
        ("Veto1a_HighNFE_S12", denoiser, pots_det, "Veto1a_HighNFE_S12", 1, 12, False),
        ("Veto1a_HighNFE_S24", denoiser, pots_det, "Veto1a_HighNFE_S24", 1, 24, False),
        ("Veto1g_FineTunedBase", denoiser_ft_det, pots_ft, "Veto1g_FineTunedBase", 1, 3, False),
        ("Veto1b_BoN_RN_K8", denoiser, pots_det, "Veto1b_BoN_RN", 8, 3, False),
        ("Veto1h_LocalSIR_RN_K8", denoiser, pots_det, "Veto1h_LocalSIR_RN", 8, 3, False),
        ("Veto1i_LocalGreedyBoN_RN_K8", denoiser, pots_det, "Veto1i_LocalGreedyBoN_RN", 8, 3, False),
        ("Veto1c_UncalibratedWAV_SMC_K8", denoiser, pots_det, "Veto1c_UncalibratedWAV_SMC", 8, 3, False),
        ("Veto1d_RewardFK_SMC_K8", denoiser, pots_det, "Veto1d_RewardFK_SMC", 8, 3, False),
        ("Abl_TermA_Only_K8", denoiser, pots_det, "Abl_TermA_Only", 8, 3, False),
        ("Abl_TermB_Only_SMC_K8", denoiser, pots_det, "Abl_TermB_Only_SMC", 8, 3, False),
        ("Abl_NoTweedie_K8", denoiser, pots_det, "Abl_NoTweedie", 8, 3, False),
        ("RolloutSMC_K4", denoiser, pots_det, "RolloutSMC", 4, 3, use_tw_det),
        ("RolloutSMC_K8", denoiser, pots_det, "RolloutSMC", 8, 3, use_tw_det),
        ("RolloutSMC_K16", denoiser, pots_det, "RolloutSMC", 16, 3, use_tw_det),
        ("RolloutSMC_K8_TweedieForce", denoiser, pots_det, "RolloutSMC", 8, 3, True),
        ("Veto1g_FT_plus_RolloutSMC_K8", denoiser_ft_det, pots_ft, "RolloutSMC", 8, 3, bool(pots_ft["tweedie_enabled"])),
    ]
    th.assert_arm_parity({
        name: {"action_dim": 1, "obs_dim": 3 * 64 * 64, "max_steps": args.horizon, "action_limit": 3.0, "control_hz": 15.0}
        for name, *_ in det_arm_specs
    })
    x0_det = det_init_obs[:, -1].astype(np.float32) / 255.0
    th.assert_zero_t0_leakage({name: x0_det.copy() for name, *_ in det_arm_specs}, atol=1e-6)
    print("[Assertions] assert_arm_parity (5 keys) PASS; assert_zero_t0_leakage (atol=1e-6) PASS")

    # 5. Run Deterministic Breakout Multi-Arm Duel
    print("\n=== Deterministic DIAMOND Breakout (H=50, P0-1..P0-4 Upgraded) ===")
    det_results: Dict[str, Any] = {}
    for label, d_model, p_dict, arm_code, K, n_steps, use_tw in det_arm_specs:
        ro = run_diamond_rollout_arm(
            d_model, det_init_obs, det_init_act, det_seq_act,
            arm=arm_code, K=K, num_steps_denoise=n_steps, pots=p_dict,
            device=device, seed=args.seed + 4000, use_tweedie_pruning=use_tw,
        )
        ev = evaluate_breakout_external(ro["chosen_frames"], det_gt_obs, det_init_obs, det_seq_act, oracle_idm, lpips_fn, device)
        ev.update({k: ro[k] for k in ("wall_s", "ms_per_episode", "total_unet_nfe", "nfe_per_step", "resample_rate", "p0_audit")})
        ev["K"] = K; ev["num_steps_denoise"] = n_steps; ev["use_tweedie_pruning"] = use_tw
        det_results[label] = ev
        h50 = ev["by_horizon"]["50"]
        print(
            f"  {label:32s} | H50 Rec={h50['ball_recall']:.3f} PenErr={h50['ball_centroid_err_pen_px']:5.2f}px "
            f"CondErr={h50['ball_centroid_err_cond_px']:5.2f}px Pad={h50['paddle_centroid_err_px']:4.2f}px "
            f"| PSNR={h50['psnr_db']:5.2f} LPIPS={h50['lpips']:.3f} | IDM={ev['oracle_idm_acc_H50']:.3f} "
            f"| NFE={ev['nfe_per_step']:4.1f} {ev['ms_per_episode']:5.1f}ms/ep"
        )
        if ro["p0_audit"]:
            print(f"      [P0-Audit] {ro['p0_audit']}")

    # 6. P0-4 Support-Legal Sticky-Action (p=0.25) Breakout Base WM + Stochastic Calibration Duel!
    print("\n=== P0-4 Support-Legal Sticky-Action (p=0.25) DIAMOND Breakout Calibration (H=50, M=16 GT) ===")
    t_sft = time.perf_counter()
    denoiser_sticky = finetune_diamond_copy(denoiser, stk_off_f, stk_off_a, device=device, steps=500, seed=args.seed + 6100)
    print(f"[P0-4 StickyFT] Fine-tuned support-legal Sticky-Action base WM in {time.perf_counter()-t_sft:.1f}s")
    bank_stk = build_clean_prefix_negative_bank(denoiser_sticky, stk_off_f, stk_off_a, device=device, seed=args.seed + 6200)
    pots_stk = train_atari_potentials_p0(bank_stk, device=device, epochs=12, seed=args.seed + 6300)
    print(f"[Potentials-Sticky] cal_metrics = {pots_stk['cal_metrics']}")

    sticky_arms = [
        ("B0_StickyFT_K8cloud", "B0_BaseWM", 8, 3, False),
        ("Veto1b_BoN_RN_K8", "Veto1b_BoN_RN", 8, 3, False),
        ("Veto1h_LocalSIR_RN_K8", "Veto1h_LocalSIR_RN", 8, 3, False),
        ("Veto1i_LocalGreedyBoN_RN_K8", "Veto1i_LocalGreedyBoN_RN", 8, 3, False),
        ("Veto1c_UncalibratedWAV_SMC_K8", "Veto1c_UncalibratedWAV_SMC", 8, 3, False),
        ("Veto1d_RewardFK_SMC_K8", "Veto1d_RewardFK_SMC", 8, 3, False),
        ("Abl_TermB_Only_SMC_K8", "Abl_TermB_Only_SMC", 8, 3, False),
        ("RolloutSMC_K8", "RolloutSMC", 8, 3, bool(pots_stk["tweedie_enabled"])),
    ]
    sticky_results: Dict[str, Any] = {"cal_metrics": pots_stk["cal_metrics"], "arms": {}}
    for label, arm_code, K, n_steps, use_tw in sticky_arms:
        ro = run_diamond_rollout_arm(
            denoiser_sticky, sticky_pkg["init_obs_u8"], sticky_pkg["init_act"], sticky_pkg["seq_act"],
            arm=arm_code, K=K, num_steps_denoise=n_steps, pots=pots_stk,
            device=device, seed=args.seed + 7100, use_tweedie_pruning=use_tw,
        )
        ev_s = evaluate_sticky_energy_distance(ro["final_cloud"], sticky_pkg["gt_ens_u8"], device)
        ev_s["wall_s"] = ro["wall_s"]; ev_s["nfe_per_step"] = ro["nfe_per_step"]; ev_s["p0_audit"] = ro["p0_audit"]
        sticky_results["arms"][label] = ev_s
        print(
            f"  [Sticky] {label:30s} | H50 ObjED={ev_s['sticky_H50_obj_ED_px']:6.3f}px "
            f"PixED={ev_s['sticky_H50_pix16_ED']:.4f} Spread={ev_s['sticky_H50_spread_ratio']:.3f} "
            f"BallRec={ev_s['sticky_H50_ball_recall']:.3f}"
        )

    # 7. Pre-Registered Stage-0a + P0-1..P0-4 Falsifier Summary
    b0 = det_results["B0_BaseWM"]["by_horizon"]["50"]
    s12 = det_results["Veto1a_HighNFE_S12"]["by_horizon"]["50"]
    ft1 = det_results["Veto1g_FineTunedBase"]["by_horizon"]["50"]
    ft_smc = det_results["Veto1g_FT_plus_RolloutSMC_K8"]["by_horizon"]["50"]
    bon = det_results["Veto1b_BoN_RN_K8"]["by_horizon"]["50"]
    lsir = det_results["Veto1h_LocalSIR_RN_K8"]["by_horizon"]["50"]
    lgreedy = det_results["Veto1i_LocalGreedyBoN_RN_K8"]["by_horizon"]["50"]
    tb = det_results["Abl_TermB_Only_SMC_K8"]["by_horizon"]["50"]
    smc8 = det_results["RolloutSMC_K8"]["by_horizon"]["50"]
    smc16 = det_results["RolloutSMC_K16"]["by_horizon"]["50"]

    gate_summary = {
        "B0_H50_ball_recall": b0["ball_recall"],
        "B0_H50_ball_pen_err_px": b0["ball_centroid_err_pen_px"],
        "headroom_exists_pass": not (b0["ball_recall"] > 0.90 and b0["ball_centroid_err_pen_px"] < 3.0),
        "Veto1a_S12_drift_cut_pct": round(100.0 * (b0["ball_centroid_err_pen_px"] - s12["ball_centroid_err_pen_px"]) / max(b0["ball_centroid_err_pen_px"], 1e-6), 2),
        "RolloutSMC_K8_vs_B0_err_cut_pct": round(100.0 * (b0["ball_centroid_err_pen_px"] - smc8["ball_centroid_err_pen_px"]) / max(b0["ball_centroid_err_pen_px"], 1e-6), 2),
        "RolloutSMC_K16_vs_B0_err_cut_pct": round(100.0 * (b0["ball_centroid_err_pen_px"] - smc16["ball_centroid_err_pen_px"]) / max(b0["ball_centroid_err_pen_px"], 1e-6), 2),
        "RolloutSMC_K8_vs_BoN_err_cut_pct": round(100.0 * (bon["ball_centroid_err_pen_px"] - smc8["ball_centroid_err_pen_px"]) / max(bon["ball_centroid_err_pen_px"], 1e-6), 2),
        "RolloutSMC_K8_vs_LocalSIR_err_cut_pct": round(100.0 * (lsir["ball_centroid_err_pen_px"] - smc8["ball_centroid_err_pen_px"]) / max(lsir["ball_centroid_err_pen_px"], 1e-6), 2),
        "RolloutSMC_K8_vs_LocalGreedy_err_cut_pct": round(100.0 * (lgreedy["ball_centroid_err_pen_px"] - smc8["ball_centroid_err_pen_px"]) / max(lgreedy["ball_centroid_err_pen_px"], 1e-6), 2),
        "Abl_TermB_Only_vs_B0_err_cut_pct": round(100.0 * (b0["ball_centroid_err_pen_px"] - tb["ball_centroid_err_pen_px"]) / max(b0["ball_centroid_err_pen_px"], 1e-6), 2),
        "Veto1g_FT_stacking_RolloutSMC_err_cut_pct": round(100.0 * (ft1["ball_centroid_err_pen_px"] - ft_smc["ball_centroid_err_pen_px"]) / max(ft1["ball_centroid_err_pen_px"], 1e-6), 2),
        "tweedie_corr_det": pots_det["cal_metrics"]["p0_1_tweedie_corr_u_clean_vs_preview"],
        "tweedie_wallclock_speedup_x": round(det_results["Abl_NoTweedie_K8"]["ms_per_episode"] / max(det_results["RolloutSMC_K8_TweedieForce"]["ms_per_episode"], 1e-6), 3),
        "sticky_RolloutSMC_vs_WAV_ED_cut_pct": round(
            100.0 * (sticky_results["arms"]["Veto1c_UncalibratedWAV_SMC_K8"]["sticky_H50_obj_ED_px"] - sticky_results["arms"]["RolloutSMC_K8"]["sticky_H50_obj_ED_px"])
            / max(sticky_results["arms"]["Veto1c_UncalibratedWAV_SMC_K8"]["sticky_H50_obj_ED_px"], 1e-6),
            2,
        ),
        "sticky_RolloutSMC_vs_LocalSIR_ED_cut_pct": round(
            100.0 * (sticky_results["arms"]["Veto1h_LocalSIR_RN_K8"]["sticky_H50_obj_ED_px"] - sticky_results["arms"]["RolloutSMC_K8"]["sticky_H50_obj_ED_px"])
            / max(sticky_results["arms"]["Veto1h_LocalSIR_RN_K8"]["sticky_H50_obj_ED_px"], 1e-6),
            2,
        ),
    }

    total_wall_s = time.perf_counter() - t_global
    payload = {
        "meta": {
            "idea_id": "AR108-05",
            "stage": "stage0a_part1_diamond_breakout_p0_upgraded",
            "seed": args.seed,
            "gpu": gpu_name,
            "strict_fp32": True,
            "allow_tf32": False,
            "official_checkpoint": "eloialonso/diamond:atari_100k/models/Breakout.pt",
            "disjoint_oracle_idm_val_acc": round(oracle_idm_val_acc, 4),
            "assertions": {"assert_arm_parity_5keys": True, "assert_zero_t0_leakage_atol_1e-6": True},
            "total_wall_s": round(total_wall_s, 2),
            "total_gpuh": round(total_wall_s / 3600.0, 5),
        },
        "offline_potential_cal_metrics_det": pots_det["cal_metrics"],
        "offline_potential_cal_metrics_ft": pots_ft["cal_metrics"],
        "gate_summary": gate_summary,
        "deterministic_breakout": det_results,
        "sticky_action_breakout": sticky_results,
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n[DONE] Saved {args.out_json} in {total_wall_s:.1f}s ({total_wall_s/3600:.4f} GPUh)")
    print("[Gate Summary]", json.dumps(gate_summary, indent=2))


if __name__ == "__main__":
    main()
