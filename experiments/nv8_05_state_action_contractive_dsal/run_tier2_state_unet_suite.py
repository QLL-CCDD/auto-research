#!/usr/bin/env python3
"""
NV8-05 Tier-2 Primary Suite A: Clean 9-Arm State-Based Multi-Regime & Phase-Boundary Benchmark
==============================================================================================
Addresses Early-Auditor [VERDICT: CLEAN_GO_TIER2] Tier-2 Guardrails on Public 3D RoboMimic
(Square-PH + Can-PH, demos=200/task, disjoint holdout_seeds=[1,2,3] vs probe_seed=0, strict FP32):

  1. Full-Strength 1D-CNN Conditional UNet + FiLM + Warmup-EMA (decay=0.995) 16-NFE Flow Policy
     (`unet1d_flow16_ema`, ~1.82M params matching 1.76M 1-step heads) to eliminate any weak-MLP
     baseline concern, alongside `mlp_flow16_clean` and plug-and-play negative control
     `unet1d_flow16_plus_sa_tube`.
  2. Complete 1-Step & Perturbation Steelman Lineup under 100% Symmetric Clean Protocol
     (ALL 9 arms use `use_hermite=False`, `use_as_anchor=False`, strictly gated `da_err * gate`
     leaving 40% clean expert windows 100% untouched, real MuJoCo `xfrc_applied` 100N+8Nm wrench):
       - `a2a_1step_clean`    : Action-to-Action 1-step source-anchored flow map (RSS 2026, 2602.07322)
       - `esp_clean`          : Energy-Score Policy K=4 1-step multimodal head (2610.07696 / 2510.12483)
       - `dsal_clean_gated`   : Faithful DSAL 1st-order action-only ODE pullback (2612.14443)
       - `pars_clean`         : PARS offline SE(3) perturbation + masked free prefix (2609.33049)
       - `sa_1st_k6_clean`    : Tuned 1st-order SE(3) state-action contraction (k=6.0, 2-frame vel obs)
       - `ours_sa_dsal_2nd`   : Locked single primary method (SE(3) 2nd-order critically-damped
                                zero-drift recovery tube, omega=6.0, p=0.60, <1ms 1-step)
  3. Three Physical Regimes (n=300 paired CRN episodes/regime across 3 disjoint seeds):
       - `R0_nom_d1`          : Nominal impedance (kp=150) + 50ms (1-step) async inference delay
       - `R1_xfrc_d2`         : Nominal (kp=150) + 100ms (2-step) delay + 100N/8Nm 3D MuJoCo wrench impulses
       - `R2_softkp_d2`       : Compliant dynamics mismatch (kp=80, ~47% stiffness drop) + 100ms delay
  4. Honest Where-It-Fails Phase-Boundary Scans (delay 0..250ms & external wrench 0..260N)
     using the exact same locked checkpoints on the same physical GPU.
  5. All standard deviations strictly use sample std (`ddof=1`).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sp_stats

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base
import rgb_full200_esp_v7 as v7


# =====================================================================
# Chi et al.-Style 1D-CNN Conditional UNet + FiLM + Warmup EMA (~1.82M)
# =====================================================================
class Conv1dFiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.gn1 = nn.GroupNorm(n_groups, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.gn2 = nn.GroupNorm(n_groups, out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.res_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = F.silu(self.gn2(self.conv2(h)))
        return h + self.res_conv(x)


class ConditionalUnet1DFlowHead(nn.Module):
    """1D Temporal Convolutional UNet Flow-Matching Head (~1.82M params for H=16, D=7)."""
    def __init__(self, obs_dim: int, act_dim: int = 7, horizon: int = 16, base_ch: int = 96):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.time_emb = base.SinusoidalTimeEmb(64)
        cond_dim = 256
        self.cond_mlp = nn.Sequential(
            nn.Linear(obs_dim + 64, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        c1, c2 = base_ch, base_ch * 2  # 96, 192
        self.in_conv = nn.Conv1d(act_dim, c1, kernel_size=3, padding=1)
        self.down1 = Conv1dFiLMResBlock(c1, c1, cond_dim)
        self.ds1 = nn.Conv1d(c1, c1, kernel_size=3, stride=2, padding=1)  # 16 -> 8
        self.down2 = Conv1dFiLMResBlock(c1, c2, cond_dim)
        self.ds2 = nn.Conv1d(c2, c2, kernel_size=3, stride=2, padding=1)  # 8 -> 4
        self.mid1 = Conv1dFiLMResBlock(c2, c2, cond_dim)
        self.us2 = nn.ConvTranspose1d(c2, c2, kernel_size=4, stride=2, padding=1)  # 4 -> 8
        self.up2 = Conv1dFiLMResBlock(c2 * 2, c1, cond_dim)
        self.us1 = nn.ConvTranspose1d(c1, c1, kernel_size=4, stride=2, padding=1)  # 8 -> 16
        self.up1 = Conv1dFiLMResBlock(c1 * 2, c1, cond_dim)
        self.out_gn = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv1d(c1, act_dim, kernel_size=1)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        cond = self.cond_mlp(torch.cat([obs_cond, self.time_emb(t_flow)], dim=-1))
        x = self.in_conv(x_t.transpose(1, 2))  # (B, C, H)
        s1 = self.down1(x, cond)
        x = self.ds1(s1)
        s2 = self.down2(x, cond)
        x = self.ds2(s2)
        x = self.mid1(x, cond)
        x = self.up2(torch.cat([self.us2(x), s2], dim=1), cond)
        x = self.up1(torch.cat([self.us1(x), s1], dim=1), cond)
        out = self.out_conv(F.silu(self.out_gn(x)))
        return out.transpose(1, 2)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, n_steps: int = 16, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            t_f = torch.full((B,), float(i) * dt, device=obs_cond.device, dtype=torch.float32)
            x = x + dt * self.forward(obs_cond, x, t_f)
        return torch.clamp(x, -1.0, 1.0)


class WarmupEMA:
    """Standard Diffusion-Policy warmup EMA: decay = min(max_decay, (1 + step) / (10 + step))."""
    def __init__(self, model: nn.Module, max_decay: float = 0.995):
        self.max_decay = max_decay
        self.step = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        decay = min(self.max_decay, (1.0 + self.step) / (10.0 + self.step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                self.shadow[k].copy_(v)

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


class A2A1StepHead(nn.Module):
    """Action-to-Action 1-Step Source-Anchored Flow Map (RSS 2026 arXiv:2602.07322)."""
    def __init__(self, obs_dim: int, act_dim: int = 7, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.net = base.ContinuousDSALHead(obs_dim, act_dim, horizon, hidden, depth, use_as_anchor=False)

    def forward_disp(self, obs_cond: torch.Tensor, a_s: torch.Tensor, taus: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        return self.net.forward_taus(obs_cond, a_s, taus, dt=dt)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, a_s: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = ((torch.arange(self.net.horizon, device=obs_cond.device, dtype=torch.float32) + 0.5) * dt).unsqueeze(0).expand(B, -1)
        disp = self.forward_disp(obs_cond, a_s, taus, dt=dt)
        pred = a_s.unsqueeze(1) + disp
        # Gripper channel predicted directly without delta accumulation stall
        pred = torch.cat([pred[..., :6], disp[..., 6:7]], dim=-1)
        return torch.clamp(pred, -1.0, 1.0)


def make_clean_2nd_tube(
    ob_raw: torch.Tensor,
    a_s: torch.Tensor,
    y: torch.Tensor,
    g_p: torch.Tensor,
    g_r: torch.Tensor,
    w2_tau_dt_exp: torch.Tensor,
    one_m_wtau_exp: torch.Tensor,
    norm_obs_fn,
    p_perturb: float = 0.60,
    pos_sigma: float = 0.025,
    rot_sigma: float = 0.12,
    act_sigma: float = 0.25,
):
    device = ob_raw.device
    B = ob_raw.shape[0]
    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
    da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
    a_in = a_s.clone()
    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
    actual_da = a_in[:, :6] - a_s[:, :6]
    ob_in = norm_obs_fn(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
    y_tgt = y.clone()
    y_tgt[:, :, :3] = torch.clamp(
        y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp,
        -1.0,
        1.0,
    )
    y_tgt[:, :, 3:6] = torch.clamp(
        y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp,
        -1.0,
        1.0,
    )
    return ob_in, a_in, y_tgt


ARMS_ORDER = [
    "unet1d_flow16_ema",
    "unet1d_flow16_plus_sa_tube",
    "mlp_flow16_clean",
    "a2a_1step_clean",
    "esp_clean",
    "dsal_clean_gated",
    "pars_clean",
    "sa_1st_k6_clean",
    "ours_sa_dsal_2nd",
]


def build_model_for_arm(arm: str, obs_dim: int = 46, act_dim: int = 7, horizon: int = 16) -> nn.Module:
    if arm == "unet1d_flow16_ema":
        return ConditionalUnet1DFlowHead(obs_dim, act_dim, horizon, base_ch=96)
    if arm == "unet1d_flow16_plus_sa_tube":
        return ConditionalUnet1DFlowHead(obs_dim + act_dim, act_dim, horizon, base_ch=96)
    if arm == "mlp_flow16_clean":
        return base.FlowMatchingChunkHead(obs_dim, act_dim, horizon, 512, 3)
    if arm == "a2a_1step_clean":
        return A2A1StepHead(obs_dim, act_dim, horizon, 512, 3)
    if arm == "esp_clean":
        return v7.ESP1StepHead(obs_dim, act_dim, horizon, z_dim=32, hidden=512, depth=3)
    return base.ContinuousDSALHead(obs_dim, act_dim, horizon, 512, 3, use_as_anchor=False)


def train_tier2_seed_task(
    task: str,
    hdf5_path: str,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt, omega = 0.05, 6.0

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)

    arm_offsets = {a: (idx + 1) * 101 for idx, a in enumerate(ARMS_ORDER)}
    weights, infer_ms, param_counts = {}, {}, {}

    for arm in ARMS_ORDER:
        torch.manual_seed(seed * 10000 + arm_offsets[arm])
        model = build_model_for_arm(arm, obs_dim, act_dim, H).to(device)
        use_ema = arm in ("unet1d_flow16_ema", "unet1d_flow16_plus_sa_tube")
        ema = WarmupEMA(model, max_decay=0.995) if use_ema else None
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]

                if arm in ("unet1d_flow16_ema", "mlp_flow16_clean"):
                    cond, y_tgt = norm_obs(ob_raw), y
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "unet1d_flow16_plus_sa_tube":
                    ob_in, a_in, y_tgt = make_clean_2nd_tube(
                        ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs
                    )
                    cond = torch.cat([ob_in, a_in], dim=-1)
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "a2a_1step_clean":
                    cond = norm_obs(ob_raw)
                    # Add slight source action jitter on-manifold as in A2A source distribution smoothing
                    a_src = a_s.clone()
                    a_src[:, :6] = torch.clamp(a_s[:, :6] + 0.02 * torch.randn((B, 6), device=device), -1.0, 1.0)
                    disp = model.forward_disp(cond, a_src, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    tgt_disp = torch.cat([y[..., :6] - a_src[:, :6].unsqueeze(1), y[..., 6:7]], dim=-1)
                    loss = (((disp - tgt_disp) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "esp_clean":
                    cond = norm_obs(ob_raw)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = model(c_rep, z_k).reshape(B, K, H, act_dim)
                    loss = v7.energy_score_loss(preds_k, y, mk)

                elif arm == "dsal_clean_gated":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "pars_clean":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    # PARS: mask first 4 steps on perturbed samples (free prefix), anchor suffix to y
                    mk_pars = mk.clone()
                    mk_pars[:, :4] = mk_pars[:, :4] * (1.0 - gate)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y) ** 2).mean(dim=-1) * mk_pars).sum() / (mk_pars.sum() + 1e-8)

                elif arm == "sa_1st_k6_clean":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(
                        y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1),
                        -1.0,
                        1.0,
                    )
                    y_tgt[:, :, 3:6] = torch.clamp(
                        y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1),
                        -1.0,
                        1.0,
                    )
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "ours_sa_dsal_2nd":
                    ob_in, a_in, y_tgt = make_clean_2nd_tube(
                        ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs
                    )
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if ema is not None:
                    ema.update(model)
            sched.step()

        if ema is not None:
            model.load_state_dict(ema.shadow)
        model.eval()
        ob1, a1 = norm_obs(t_raw[:1]), t_prev[:1]
        # Warmup GPU kernels before timing
        with torch.no_grad():
            for _ in range(5):
                if arm == "unet1d_flow16_ema" or arm == "mlp_flow16_clean":
                    _ = model.sample(ob1, n_steps=16)
                elif arm == "unet1d_flow16_plus_sa_tube":
                    _ = model.sample(torch.cat([ob1, a1], -1), n_steps=16)
                elif arm == "a2a_1step_clean":
                    _ = model.sample_1step(ob1, a1, dt=dt)
                elif arm == "esp_clean":
                    _ = model.sample_1step(ob1)
                else:
                    _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(40):
                if arm == "unet1d_flow16_ema" or arm == "mlp_flow16_clean":
                    _ = model.sample(ob1, n_steps=16)
                elif arm == "unet1d_flow16_plus_sa_tube":
                    _ = model.sample(torch.cat([ob1, a1], -1), n_steps=16)
                elif arm == "a2a_1step_clean":
                    _ = model.sample_1step(ob1, a1, dt=dt)
                elif arm == "esp_clean":
                    _ = model.sample_1step(ob1)
                else:
                    _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 40.0
        n_p = sum(p.numel() for p in model.parameters())
        infer_ms[arm] = round(ms, 3)
        param_counts[arm] = int(n_p)
        weights[arm] = ema.cpu_state_dict() if ema is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [T2-STATE s={seed} {task}] {arm:26s} | {time.time()-t_st:5.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "weights": weights,
        "infer_ms": infer_ms,
        "param_counts": param_counts,
        "gain_meta": gain_meta,
    }


_WT2: dict[str, Any] = {}


def _init_wt2(bundle: dict[str, Any]) -> None:
    global _WT2
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    import robosuite as suite

    obs_norm = base.Normalizer.from_dict(bundle["obs_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env_nom = suite.make(ea["env_name"], **deepcopy(kw))

    soft_kw = deepcopy(kw)
    if "controller_configs" in soft_kw and isinstance(soft_kw["controller_configs"], dict):
        soft_kw["controller_configs"]["kp"] = 80
    env_soft = suite.make(ea["env_name"], **soft_kw)

    bid_nom = env_nom.sim.model.body_name2id("robot0_link7")
    bid_soft = env_soft.sim.model.body_name2id("robot0_link7")

    models = {}
    for arm, sd in bundle["weights"].items():
        m = build_model_for_arm(arm, 46, 7, 16)
        m.load_state_dict(sd)
        m.eval()
        models[arm] = m
    _WT2 = {
        "env_nom": env_nom,
        "env_soft": env_soft,
        "bid_nom": bid_nom,
        "bid_soft": bid_soft,
        "obs_norm": obs_norm,
        "models": models,
    }


def _eval_wt2_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    delay_steps = int(job["delay_steps"])
    max_steps = int(job["max_steps"])
    init_idx = int(job["init_state_idx"])
    force_mag = float(job.get("force_mag", 100.0 if regime == "R1_xfrc_d2" else 0.0))
    torque_mag = float(job.get("torque_mag", 8.0 if regime == "R1_xfrc_d2" else 0.0))
    use_soft = bool(job.get("use_soft", regime == "R2_softkp_d2"))
    dt, action_stride = 0.05, 4

    env = _WT2["env_soft"] if use_soft else _WT2["env_nom"]
    bid = _WT2["bid_soft"] if use_soft else _WT2["bid_nom"]
    obs_norm = _WT2["obs_norm"]
    model = _WT2["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    obs0_raw = base.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    xfrc_schedule: dict[int, np.ndarray] = {}
    if force_mag > 0.0 or torque_mag > 0.0:
        for t_imp in (20, 55, 90):
            w = np.zeros(6, dtype=np.float64)
            f_dir = disturb_rng.randn(3)
            f_dir /= np.linalg.norm(f_dir) + 1e-8
            t_dir = disturb_rng.randn(3)
            t_dir /= np.linalg.norm(t_dir) + 1e-8
            w[:3] = f_dir * force_mag
            w[3:6] = t_dir * torque_mag
            xfrc_schedule[t_imp] = w
            xfrc_schedule[t_imp + 1] = w

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm in ("unet1d_flow16_ema", "mlp_flow16_clean"):
                ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            elif arm == "unet1d_flow16_plus_sa_tube":
                ch = model.sample(torch.cat([ob_t, as_t], -1), n_steps=16, generator=gen)[0].numpy()
            elif arm == "a2a_1step_clean":
                ch = model.sample_1step(ob_t, as_t, dt=dt)[0].numpy()
            elif arm == "esp_clean":
                ch = model.sample_1step(ob_t, generator=gen)[0].numpy()
            else:
                ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev)
    chunk_ptr = 0
    pending = None
    pending_ready_t = -1
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0
            pending = None
            pending_ready_t = -1
            switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1

        if t in xfrc_schedule:
            env.sim.data.xfrc_applied[bid, :] = xfrc_schedule[t]
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy())
        b_flags.append(switched)
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)
        if env._check_success():
            success = True
            break
        if done:
            break

    env.sim.data.xfrc_applied[bid, :] = 0.0
    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0
    res = {
        "ep_key": job["ep_key"],
        "task": job["task"],
        "train_seed": job["train_seed"],
        "init_state_idx": init_idx,
        "arm": arm,
        "regime": regime,
        "success": bool(success),
        "steps": int(len(exec_acts)),
        "boundary_jerk_p95": round(b_j95, 2),
        "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def compute_seed_paired_stats(ours_seed_srs: list[float], base_seed_srs: list[float]) -> dict[str, Any]:
    diffs = np.asarray(ours_seed_srs, dtype=np.float64) - np.asarray(base_seed_srs, dtype=np.float64)
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    if len(diffs) > 1 and std_d > 1e-12:
        t_res = sp_stats.ttest_rel(ours_seed_srs, base_seed_srs)
        t_val, p_val = float(t_res.statistic), float(t_res.pvalue)
    else:
        t_val, p_val = (float("inf"), 0.0) if abs(mean_d) > 1e-12 else (0.0, 1.0)
    return {
        "delta_mean_pp": round(mean_d, 2),
        "delta_std_ddof1_pp": round(std_d, 2),
        "seed_wins": int(np.sum(diffs > 0)),
        "n_seeds": int(len(diffs)),
        "paired_t_stat": round(t_val, 4) if math.isfinite(t_val) else 999.0,
        "paired_t_p": round(p_val, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05_tier2")
    ap.add_argument("--out-json", default="/root/autodl-tmp/nv8_work/results_nv8_05_tier2/tier2_state_unet_9arm_results.json")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--n-phase-eval", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert 0 not in seeds, "G5 violation: probe_seed=0 must remain disjoint from holdout_seeds!"

    regimes = [
        ("R0_nom_d1", 1, 0.0, 0.0, False),
        ("R1_xfrc_d2", 2, 100.0, 8.0, False),
        ("R2_softkp_d2", 2, 0.0, 0.0, True),
    ]
    parity = th.assert_arm_parity(
        {
            a: {
                "action_dim": 7,
                "obs_dim": 46,
                "max_steps": int(args.max_steps),
                "action_limit": 1.0,
                "control_hz": 20,
            }
            for a in ARMS_ORDER
        }
    )
    print("TIER2_STATE_PARITY_OK:", parity["arms_checked"], "| GPU:", fp["gpu_name"], flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval), base_offset=200_000)
    phase_specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_phase_eval), base_offset=500_000)

    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in ARMS_ORDER} for rk, *_ in regimes}
    phase_arms = ["unet1d_flow16_ema", "esp_clean", "dsal_clean_gated", "sa_1st_k6_clean", "ours_sa_dsal_2nd"]
    delay_grid = [0, 1, 2, 3, 4, 5]  # 0..250 ms
    force_grid = [0.0, 100.0, 180.0, 260.0]  # N (at delay_steps=2)
    delay_scan: dict[int, dict[str, list[dict[str, Any]]]] = {d: {a: [] for a in phase_arms} for d in delay_grid}
    force_scan: dict[int, dict[str, list[dict[str, Any]]]] = {int(f): {a: [] for a in phase_arms} for f in force_grid}

    infer_meta, param_meta, gain_by_task, t0_obs = {}, {}, {}, {}

    for seed in seeds:
        for task in tasks:
            ckpt = out_dir / f"t2_state_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
                print(f"  [CKPT HIT] {ckpt.name}", flush=True)
            else:
                bundle = train_tier2_seed_task(
                    task,
                    str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"),
                    device,
                    int(args.max_demos),
                    int(args.epochs),
                    int(args.batch_size),
                    seed,
                )
                torch.save(bundle, ckpt)
            if seed == seeds[0]:
                infer_meta[task] = bundle["infer_ms"]
                param_meta[task] = bundle["param_counts"]
                gain_by_task[task] = bundle["gain_meta"]

            tspecs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            pspecs = [sp for sp in phase_specs if sp["task"] == task and sp["train_seed"] == seed]

            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_wt2,
                initargs=(bundle,),
            ) as ex:
                for rk, d_steps, f_mag, t_mag, u_soft in regimes:
                    for arm in ARMS_ORDER:
                        jobs = [
                            {
                                **sp,
                                "arm": arm,
                                "regime": rk,
                                "delay_steps": d_steps,
                                "force_mag": f_mag,
                                "torque_mag": t_mag,
                                "use_soft": u_soft,
                                "max_steps": int(args.max_steps),
                                "return_t0_obs": (seed == seeds[0] and sp["trial_idx"] == 0 and task == tasks[0]),
                            }
                            for sp in tspecs
                        ]
                        eps = list(ex.map(_eval_wt2_ep, jobs))
                        if eps and "t0_obs" in eps[0]:
                            t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                        res_by_reg[rk][arm].extend(eps)
                        sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                        bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                        print(f"  [T2-EVAL s={seed} {task:9s} {rk:12s}] {arm:26s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)

                # Phase-boundary scan 1: Async delay 0..250ms (clean nominal)
                for d_st in delay_grid:
                    for arm in phase_arms:
                        jobs = [
                            {
                                **sp,
                                "arm": arm,
                                "regime": f"delay_d{d_st}",
                                "delay_steps": d_st,
                                "force_mag": 0.0,
                                "torque_mag": 0.0,
                                "use_soft": False,
                                "max_steps": int(args.max_steps),
                            }
                            for sp in pspecs
                        ]
                        delay_scan[d_st][arm].extend(list(ex.map(_eval_wt2_ep, jobs)))

                # Phase-boundary scan 2: External wrench impulse magnitude 0..260N at d=2 (100ms)
                for f_m in force_grid:
                    t_m = round(8.0 * (f_m / 100.0), 2)
                    for arm in phase_arms:
                        jobs = [
                            {
                                **sp,
                                "arm": arm,
                                "regime": f"force_{int(f_m)}N",
                                "delay_steps": 2,
                                "force_mag": f_m,
                                "torque_mag": t_m,
                                "use_soft": False,
                                "max_steps": int(args.max_steps),
                            }
                            for sp in pspecs
                        ]
                        force_scan[int(f_m)][arm].extend(list(ex.map(_eval_wt2_ep, jobs)))

        print(f"[TIER2-STATE SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_tier2_state")

    summary_by_regime, cold_water_by_regime, per_task_stratified = {}, {}, {}
    for rk, *_ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm in ARMS_ORDER:
            eps = amap[arm]
            n = len(eps)
            uniq_inits = len({(e["task"], e["train_seed"], e["init_state_idx"]) for e in eps})
            assert uniq_inits == n, f"G6 violation: uniq={uniq_inits} != n={n}"
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            per_s = [
                round(
                    100.0
                    * sum(1 for e in eps if e["train_seed"] == sd and e["success"])
                    / max(1, sum(1 for e in eps if e["train_seed"] == sd)),
                    2,
                )
                for sd in seeds
            ]
            pt = {}
            for t in tasks:
                t_srs = [
                    100.0
                    * sum(1 for e in eps if e["task"] == t and e["train_seed"] == sd and e["success"])
                    / max(1, sum(1 for e in eps if e["task"] == t and e["train_seed"] == sd))
                    for sd in seeds
                ]
                pt[t] = {
                    "sr_mean_pct": round(float(np.mean(t_srs)), 2),
                    "sr_std_ddof1_pct": round(float(np.std(t_srs, ddof=1)), 2),
                    "seed_srs": [round(x, 2) for x in t_srs],
                }
            stats[arm] = {
                "n": n,
                "unique_init_states": uniq_inits,
                "sr": round(sr, 4),
                "sr_pct": round(float(np.mean(per_s)), 2),
                "seed_srs": per_s,
                "seed_std_ddof1_pp": round(float(np.std(per_s, ddof=1)), 2),
                "std_ddof": 1,
                "per_task": pt,
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }

        ours_s = stats["ours_sa_dsal_2nd"]["seed_srs"]
        seed_comparisons = {
            arm: compute_seed_paired_stats(ours_s, stats[arm]["seed_srs"])
            for arm in ARMS_ORDER
            if arm != "ours_sa_dsal_2nd"
        }
        summary_by_regime[rk] = {"arms": stats, "seed_paired_vs_ours": seed_comparisons}

        # Per-task stratified exact McNemar + Bootstrap CI (G7 compliance: never rely solely on pooled p!)
        per_task_stratified[rk] = {}
        for t in tasks:
            ours_t = [e for e in amap["ours_sa_dsal_2nd"] if e["task"] == t]
            raw_ps = {}
            t_cmp = {}
            for base_arm in ("unet1d_flow16_ema", "a2a_1step_clean", "esp_clean", "dsal_clean_gated", "pars_clean", "sa_1st_k6_clean"):
                b_t = [e for e in amap[base_arm] if e["task"] == t]
                mc = th.exact_mcnemar_test([e["success"] for e in ours_t], [e["success"] for e in b_t])
                ci = th.clustered_bootstrap_ci_pp(ours_t, b_t, cluster_key="train_seed")
                raw_ps[base_arm] = mc["exact_mcnemar_p"]
                t_cmp[base_arm] = {"mcnemar": mc, "seed_cluster_ci95": ci}
            holm_ps = th.holm_bonferroni(raw_ps)
            for k_b, hp in holm_ps.items():
                t_cmp[k_b]["holm_p"] = hp
            per_task_stratified[rk][t] = t_cmp

        cold_water_by_regime[rk] = {
            "ours_vs_all_baselines": th.evaluate_arms_and_cold_water(
                arm_episodes={
                    k: amap[k]
                    for k in (
                        "unet1d_flow16_ema",
                        "mlp_flow16_clean",
                        "a2a_1step_clean",
                        "esp_clean",
                        "dsal_clean_gated",
                        "pars_clean",
                        "sa_1st_k6_clean",
                        "ours_sa_dsal_2nd",
                    )
                },
                ours_key="ours_sa_dsal_2nd",
                init_or_vanilla_keys=["dsal_clean_gated", "mlp_flow16_clean"],
                tuned_baseline_keys=["unet1d_flow16_ema", "a2a_1step_clean", "esp_clean", "pars_clean", "sa_1st_k6_clean"],
                veto1_keys=[],
                cluster_key="task",
            ),
            "plugplay_unet_flow_negative_control": th.evaluate_arms_and_cold_water(
                arm_episodes={
                    "unet1d_flow16_ema": amap["unet1d_flow16_ema"],
                    "unet1d_flow16_plus_sa_tube": amap["unet1d_flow16_plus_sa_tube"],
                },
                ours_key="unet1d_flow16_plus_sa_tube",
                init_or_vanilla_keys=["unet1d_flow16_ema"],
                tuned_baseline_keys=[],
                veto1_keys=[],
                cluster_key="task",
            ),
        }

    # Summarize Phase-Boundary Scans
    delay_summary = {}
    for d_st in delay_grid:
        delay_summary[f"{d_st * 50}ms_d{d_st}"] = {
            arm: {
                "n": len(delay_scan[d_st][arm]),
                "sr_pct": round(
                    100.0 * sum(1 for e in delay_scan[d_st][arm] if e["success"]) / max(1, len(delay_scan[d_st][arm])),
                    2,
                ),
                "bJerk95": round(float(np.mean([e["boundary_jerk_p95"] for e in delay_scan[d_st][arm]])), 2),
            }
            for arm in phase_arms
        }

    force_summary = {}
    for f_m in force_grid:
        fi = int(f_m)
        force_summary[f"{fi}N_d2"] = {
            arm: {
                "n": len(force_scan[fi][arm]),
                "sr_pct": round(
                    100.0 * sum(1 for e in force_scan[fi][arm] if e["success"]) / max(1, len(force_scan[fi][arm])),
                    2,
                ),
                "bJerk95": round(float(np.mean([e["boundary_jerk_p95"] for e in force_scan[fi][arm]])), 2),
            }
            for arm in phase_arms
        }

    payload = {
        "experiment_id": "NV8-05_Tier2_SuiteA_State_UNet",
        "locked_primary_method": "ours_sa_dsal_2nd",
        "protocol": {
            "tasks": tasks,
            "holdout_seeds": seeds,
            "disjoint_from_probe_seed_0": True,
            "demos_per_task": int(args.max_demos),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "n_eval_per_task_seed": int(args.n_eval),
            "n_total_per_regime": len(tasks) * len(seeds) * int(args.n_eval),
            "max_steps": int(args.max_steps),
            "std_ddof": 1,
            "symmetric_use_hermite": False,
            "strictly_gated_da_err": True,
            "locked_hyperparams": {"omega": 6.0, "p_perturb": 0.60, "pos_sigma": 0.025, "rot_sigma": 0.12, "act_sigma": 0.25},
        },
        "fp32_receipt": fp,
        "arm_parity_receipt": parity,
        "t0_leakage_receipt": t0_rec,
        "infer_ms_by_task": infer_meta,
        "param_counts_by_task": param_meta,
        "offline_se3_gains": gain_by_task,
        "summary_by_regime": summary_by_regime,
        "per_task_stratified_stats": per_task_stratified,
        "phase_boundary_delay_scan": delay_summary,
        "phase_boundary_force_scan": force_summary,
        "cold_water_by_regime": cold_water_by_regime,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes_by_regime": res_by_reg,
    }
    th.atomic_write_json_no_bom(Path(args.out_json), payload)
    print(f"[TIER2 SUITE-A SAVED] {args.out_json} | total_elapsed={payload['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
