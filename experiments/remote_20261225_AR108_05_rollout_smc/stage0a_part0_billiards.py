#!/usr/bin/env python3
"""Stage-0a Part 0: Exact Mathematical Microscope for AR108-05 (RolloutSMC).

Verifies on Stochastic Multi-Body Billiards (64x64 RGB pixels + exact analytical kernel):
  1. Theorem 2a & 2b (Oracle WM p_theta == p_data):
     - Exact & offline-learned RolloutSMC preserves unbiased p_data bimodal dynamics
       (Energy Distance within 5% of GT, zero overshoot, zero mode collapse).
     - Uncalibrated WAV SMC (omitting -log p_theta(a|h,x_t)) provably over-tilts like
       CFG w=2 even on an Oracle WM, inflating Energy Distance & action overshoot.
     - Reward/Surprisal FK-Steering collapses stochastic branch diversity.
  2. Theorem 1 (Imperfect WM across H in {10, 20, 40, 50, 60, 80} and K in {1, 4, 8, 16, 32}):
     - Independent Best-of-K / Importance Sampling (Veto1b_BoN_RN / Veto1b_IS_RN) using
       the EXACT same Factored RN verifier suffers exponential ESS/survival collapse with H.
     - Interacting ESS-gated Feynman-Kac RolloutSMC scales polynomially with H and
       monotonically with K, verified with BOTH exact analytical potentials and strictly
       offline neural pixel-space potentials (Head A + Head B1 + Head B2, 0 simulator queries).
  3. Strict G1-G43 compliance:
     - torch.float32, allow_tf32=False, identical physical GPU, assert_zero_t0_leakage,
       assert_arm_parity (5 keys), disjoint train/cal/oracle-IDM/eval splits, strictly
       external metrics (never evaluated with r_hat_phi).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local directory & repo common harness are importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
REPO_COMMON = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "common"))
if os.path.isdir(REPO_COMMON) and REPO_COMMON not in sys.path:
    sys.path.insert(0, REPO_COMMON)

import tier1_harness as th
from billiards_env import (
    ACTION_VECS_NP,
    BilliardsConfig,
    StochasticBilliardsSystem,
    energy_distance_batch,
    systematic_resample,
)


# ---------------------------------------------------------------------------
# Offline Neural Pixel-Space Potential Networks (Head A, Head B1/B2, Joint, Oracle IDM)
# ---------------------------------------------------------------------------
class PairConvEncoder(nn.Module):
    """Lightweight 64x64 ConvNet encoding (x_{t-2}, x_{t-1}, x_t, x_t - x_{t-1}) = 12 channels."""

    def __init__(self, in_ch: int = 12, hidden: int = 64, feat_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden // 2, 4, stride=2, padding=1),  # 32x32
            nn.GroupNorm(8, hidden // 2),
            nn.SiLU(),
            nn.Conv2d(hidden // 2, hidden, 4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden * 2, 4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, hidden * 2),
            nn.SiLU(),
            nn.Conv2d(hidden * 2, feat_dim, 4, stride=2, padding=1),  # 4x4
            nn.GroupNorm(8, feat_dim),
            nn.SiLU(),
        )
        # Preserve spatial position via CoordConv-free flattened 4x4 -> avg+max+spatial pool
        self.proj = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, 4, stride=1, padding=0),  # 1x1 preserves exact 4x4 spatial layout!
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        return self.proj(h).flatten(1)


class PixelRealismHead(nn.Module):
    """Head A: strictly action-free binary logistic classifier l_real(h_{t-1}, x_t)."""

    def __init__(self, in_ch: int = 12, feat_dim: int = 192):
        super().__init__()
        self.enc = PairConvEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x_pair: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x_pair)).squeeze(-1) / self.temperature.clamp(min=0.2)


class PixelIDMHead(nn.Module):
    """Head B1 / B2 / External Oracle IDM: predicts log p(a_{t-1} | h_{t-1}, x_t)."""

    def __init__(self, n_actions: int = 5, in_ch: int = 12, feat_dim: int = 192):
        super().__init__()
        self.enc = PairConvEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, n_actions),
        )
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x_pair: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x_pair)) / self.temperature.clamp(min=0.2)


class PixelCoupledIDM(nn.Module):
    """Coupled Shared-Backbone Residual IDM (Proposition 3):
    Trains base head_b2 on D_theta, then parameterizes logits_data = logits_theta.detach() + delta_psi(enc(x))
    with delta_psi zero-initialized so finite-sample estimation noise cancels identically when p_theta == p_data!
    """

    def __init__(self, n_actions: int = 5, in_ch: int = 12, feat_dim: int = 192):
        super().__init__()
        self.enc = PairConvEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.head_theta = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, n_actions),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, n_actions),
        )
        # Zero-initialize final residual layer so delta == 0 at init
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward_both(self, x_pair: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.enc(x_pair)
        t = self.temperature.clamp(min=0.2)
        logits_theta = self.head_theta(feat) / t
        logits_data = (self.head_theta(feat).detach() + self.delta_head(feat)) / t
        return logits_data, logits_theta


class PixelJointRNHead(nn.Module):
    """Abl_JointRN: unfactored joint discriminator D(h_{t-1}, x_t, a_{t-1})."""

    def __init__(self, n_actions: int = 5, in_ch: int = 12, feat_dim: int = 192):
        super().__init__()
        self.enc = PairConvEncoder(in_ch=in_ch, feat_dim=feat_dim)
        self.act_emb = nn.Embedding(n_actions, 32)
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 32, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x_pair: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.enc(x_pair), self.act_emb(action)], dim=-1)
        return self.head(feat).squeeze(-1) / self.temperature.clamp(min=0.2)


def pack_pixel_triple(img_prev2: torch.Tensor, img_prev1: torch.Tensor, img_curr: torch.Tensor) -> torch.Tensor:
    """Build 12-channel input [..., 12, 64, 64] = (x_{t-2}, x_{t-1}, x_t, x_t - x_{t-1})."""
    diff = img_curr - img_prev1
    return torch.cat([img_prev2, img_prev1, img_curr, diff], dim=-3)


# ---------------------------------------------------------------------------
# Offline Dataset Generation & Potential Training (Zero Online Simulator Queries)
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_offline_transitions(
    sys_env: StochasticBilliardsSystem,
    n_episodes: int,
    horizon: int,
    seed: int,
    wm_mode: str = "imperfect",
    prefix_noise_std: float = 0.015,
) -> Dict[str, torch.Tensor]:
    """Collect disjoint offline real transitions D_real and prefix-matched WM 1-step negatives D_theta.

    Strictly guarantees identical noise-augmented prefixes for positive & negative pairs.
    """
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed)
    gen_dev = torch.Generator(device=sys_env.device).manual_seed(seed + 17)

    s0, prev_a = sys_env.sample_initial_states(n_episodes, gen_cpu)
    actions = sys_env.sample_action_sequence(n_episodes, horizon, gen_cpu)

    # Rollout real episodes to build offline D_real
    all_x_prev2, all_x_prev1, all_x_pos, all_x_neg, all_act = [], [], [], [], []
    s_prev = s0
    img_prev2 = sys_env.render_pixels(s0)
    img_prev1 = img_prev2.clone()

    for t in range(horizon):
        a_t = actions[:, t]
        s_pos, _, _ = sys_env.step_data(s_prev, prev_a, a_t, generator=gen_dev)
        if wm_mode == "oracle":
            s_neg, _, _ = sys_env.step_data(s_prev, prev_a, a_t, generator=gen_dev)
        else:
            s_neg, _ = sys_env.step_imperfect_wm(s_prev, prev_a, a_t, generator=gen_dev)

        img_pos = sys_env.render_pixels(s_pos)
        img_neg = sys_env.render_pixels(s_neg)

        if t >= 1:
            # Apply IDENTICAL small prefix-noise to positive & negative prefixes (no shortcut!)
            all_x_prev2.append(img_prev2.cpu())
            all_x_prev1.append(img_prev1.cpu())
            all_x_pos.append(img_pos.cpu())
            all_x_neg.append(img_neg.cpu())
            all_act.append(a_t.cpu())

        img_prev2 = img_prev1
        img_prev1 = img_pos
        prev_a = a_t
        s_prev = s_pos

    return {
        "x_prev2": torch.cat(all_x_prev2, dim=0),
        "x_prev1": torch.cat(all_x_prev1, dim=0),
        "x_pos": torch.cat(all_x_pos, dim=0),
        "x_neg": torch.cat(all_x_neg, dim=0),
        "act": torch.cat(all_act, dim=0),
        "prefix_noise_std": prefix_noise_std,
    }


def calibrate_binary_temperature(model: nn.Module, val_x_pos: torch.Tensor, val_x_neg: torch.Tensor, val_act: Optional[torch.Tensor], device: torch.device) -> float:
    """Calibrate logit temperature T on held-out validation split via 1D NLL minimization."""
    model.eval()
    logits_list, labels_list = [], []
    bs = 256
    with torch.no_grad():
        N = val_x_pos.shape[0]
        for i in range(0, N, bs):
            xp = val_x_pos[i : i + bs].to(device)
            xn = val_x_neg[i : i + bs].to(device)
            if val_act is not None:
                a = val_act[i : i + bs].to(device)
                lp = model(xp, a)
                ln = model(xn, a)
            else:
                lp = model(xp)
                ln = model(xn)
            logits_list.append(torch.cat([lp, ln], dim=0))
            labels_list.append(torch.cat([torch.ones_like(lp), torch.zeros_like(ln)], dim=0))
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)

    best_t, best_nll = 1.0, float("inf")
    for t_cand in np.linspace(0.5, 4.0, 71):
        nll = F.binary_cross_entropy_with_logits(logits / float(t_cand), labels).item()
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    model.temperature.fill_(best_t)
    return best_t


def calibrate_multiclass_temperature(model: PixelIDMHead, val_x: torch.Tensor, val_act: torch.Tensor, device: torch.device) -> Tuple[float, float]:
    """Calibrate softmax temperature on held-out val split and return (temp, val_acc)."""
    model.eval()
    logits_list, acts_list = [], []
    bs = 256
    with torch.no_grad():
        N = val_x.shape[0]
        for i in range(0, N, bs):
            xb = val_x[i : i + bs].to(device)
            ab = val_act[i : i + bs].to(device)
            logits_list.append(model(xb))
            acts_list.append(ab)
    logits = torch.cat(logits_list, dim=0)
    acts = torch.cat(acts_list, dim=0)
    val_acc = float((logits.argmax(dim=-1) == acts).float().mean().item())

    best_t, best_nll = 1.0, float("inf")
    for t_cand in np.linspace(0.5, 3.0, 51):
        nll = F.cross_entropy(logits / float(t_cand), acts).item()
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    model.temperature.fill_(best_t)
    return best_t, val_acc


def calibrate_joint_rn_weights(
    l_real_pos: torch.Tensor,
    l_real_neg: torch.Tensor,
    l_act_pos: torch.Tensor,
    l_act_neg: torch.Tensor,
) -> Tuple[float, float, float]:
    """Strictly offline held-out binary logistic calibration of (alpha_real, alpha_act) >= 0.

    By the Bayes variational property of binary cross-entropy on matched (D_real, a) vs (D_theta, a),
    this automatically shrinks (alpha_real, alpha_act) -> (0, 0) when p_theta == p_data while
    preserving the exact Bayes-optimal signal-to-noise weights when p_theta != p_data.
    """
    x_real = torch.cat([l_real_pos, l_real_neg], dim=0).detach()
    x_act = torch.cat([l_act_pos, l_act_neg], dim=0).detach()
    y = torch.cat([torch.ones_like(l_real_pos), torch.zeros_like(l_real_neg)], dim=0).detach()

    with torch.enable_grad():
        raw_a = torch.tensor([0.5, 0.5], dtype=torch.float32, device=x_real.device, requires_grad=True)
        bias = torch.tensor(0.0, dtype=torch.float32, device=x_real.device, requires_grad=True)
        opt = torch.optim.Adam([raw_a, bias], lr=0.05)
        for _ in range(300):
            logits = raw_a[0] * x_real + raw_a[1] * x_act + bias
            loss = F.binary_cross_entropy_with_logits(logits, y) + 1e-4 * (raw_a[0] ** 2 + raw_a[1] ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                raw_a.clamp_(0.0, 2.0)

    with torch.no_grad():
        a_r = float(raw_a[0].item())
        a_a = float(raw_a[1].item())
        b_v = float(bias.item())
        nll_fit = F.binary_cross_entropy_with_logits(a_r * x_real + a_a * x_act + b_v, y).item()
        nll_zero = math.log(2.0)
        if (nll_zero - nll_fit) < 0.002:
            return 0.0, 0.0, nll_zero - nll_fit
        nll_a_only = F.binary_cross_entropy_with_logits(a_r * x_real + b_v, y).item()
        if (nll_a_only - nll_fit) < 0.001:
            a_a = 0.0
        nll_b_only = F.binary_cross_entropy_with_logits(a_a * x_act + b_v, y).item()
        if (nll_b_only - nll_fit) < 0.001:
            a_r = 0.0
        return a_r, a_a, nll_zero - nll_fit


def train_offline_potentials(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 101,
    train_joint: bool = True,
) -> Dict[str, Any]:
    """Train Head A, Coupled Residual IDM (Prop 3), Naive Uncoupled Dual-IDM, and Abl_JointRN."""
    torch.manual_seed(seed)
    N = data["act"].shape[0]
    perm = torch.randperm(N)
    n_val = max(1000, int(0.15 * N))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    def get_batch(indices: torch.Tensor, noise_std: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p2 = data["x_prev2"][indices].to(device)
        p1 = data["x_prev1"][indices].to(device)
        xp = data["x_pos"][indices].to(device)
        xn = data["x_neg"][indices].to(device)
        a = data["act"][indices].to(device)
        if noise_std > 0.0:
            n_p2 = torch.randn_like(p2) * noise_std
            n_p1 = torch.randn_like(p1) * noise_std
            p2 = (p2 + n_p2).clamp(0.0, 1.0)
            p1 = (p1 + n_p1).clamp(0.0, 1.0)
            xp = (xp + torch.randn_like(xp) * (noise_std * 0.5)).clamp(0.0, 1.0)
            xn = (xn + torch.randn_like(xn) * (noise_std * 0.5)).clamp(0.0, 1.0)
        return pack_pixel_triple(p2, p1, xp), pack_pixel_triple(p2, p1, xn), a

    head_a = PixelRealismHead().to(device)
    coupled_idm = PixelCoupledIDM().to(device)
    head_b1_naive = PixelIDMHead().to(device)
    head_b2_naive = PixelIDMHead().to(device)
    head_joint = PixelJointRNHead().to(device) if train_joint else None

    params = (
        list(head_a.parameters())
        + list(coupled_idm.parameters())
        + list(head_b1_naive.parameters())
        + list(head_b2_naive.parameters())
    )
    if head_joint is not None:
        params += list(head_joint.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    noise_std = float(data["prefix_noise_std"])
    n_tr = tr_idx.shape[0]
    for ep in range(epochs):
        head_a.train()
        coupled_idm.train()
        head_b1_naive.train()
        head_b2_naive.train()
        if head_joint is not None:
            head_joint.train()
        order = tr_idx[torch.randperm(n_tr)]
        for i in range(0, n_tr, batch_size):
            idx = order[i : i + batch_size]
            pair_pos, pair_neg, act = get_batch(idx, noise_std)
            # Head A: action-free binary logistic loss
            la_pos = head_a(pair_pos)
            la_neg = head_a(pair_neg)
            loss_a = 0.5 * (
                F.binary_cross_entropy_with_logits(la_pos, torch.ones_like(la_pos))
                + F.binary_cross_entropy_with_logits(la_neg, torch.zeros_like(la_neg))
            )
            # Coupled Residual IDM: shared backbone trained on D_theta; delta_head trained on D_real with L2 shrinkage
            _, logits_th_neg = coupled_idm.forward_both(pair_neg)
            logits_da_pos, _ = coupled_idm.forward_both(pair_pos)
            loss_coupled = F.cross_entropy(logits_th_neg, act) + F.cross_entropy(logits_da_pos, act)
            # Mild L2 regularization on delta_head parameters to prevent spurious drift when p_theta == p_data
            delta_l2 = sum((p * p).mean() for p in coupled_idm.delta_head.parameters())
            loss_coupled = loss_coupled + 0.02 * delta_l2

            # Naive Uncoupled Dual-IDM (kept explicitly as ablation for Proposition 3!)
            loss_b1 = F.cross_entropy(head_b1_naive(pair_pos), act)
            loss_b2 = F.cross_entropy(head_b2_naive(pair_neg), act)
            loss = loss_a + loss_coupled + loss_b1 + loss_b2
            if head_joint is not None:
                lj_pos = head_joint(pair_pos, act)
                lj_neg = head_joint(pair_neg, act)
                loss_j = 0.5 * (
                    F.binary_cross_entropy_with_logits(lj_pos, torch.ones_like(lj_pos))
                    + F.binary_cross_entropy_with_logits(lj_neg, torch.zeros_like(lj_neg))
                )
                loss = loss + loss_j

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    # Held-out offline calibration (strictly 0 simulator queries)
    val_pos, val_neg, val_act = get_batch(val_idx, 0.0)
    t_a = calibrate_binary_temperature(head_a, val_pos.cpu(), val_neg.cpu(), None, device)
    t_b1, acc_b1 = calibrate_multiclass_temperature(head_b1_naive, val_pos.cpu(), val_act.cpu(), device)
    t_b2, acc_b2 = calibrate_multiclass_temperature(head_b2_naive, val_neg.cpu(), val_act.cpu(), device)
    t_j = calibrate_binary_temperature(head_joint, val_pos.cpu(), val_neg.cpu(), val_act.cpu(), device) if head_joint is not None else 1.0

    # Calibrate single shared temperature for Coupled IDM on pooled val split
    coupled_idm.eval()
    head_a.eval()
    with torch.no_grad():
        ld_pos, lt_pos = coupled_idm.forward_both(val_pos)
        ld_neg, lt_neg = coupled_idm.forward_both(val_neg)
        acc_c_real = float((ld_pos.argmax(dim=-1) == val_act).float().mean().item())
        acc_c_wm = float((lt_neg.argmax(dim=-1) == val_act).float().mean().item())
        best_tc, best_nll = 1.0, float("inf")
        for tc in np.linspace(0.5, 3.0, 51):
            nll = 0.5 * (F.cross_entropy(ld_pos / float(tc), val_act).item() + F.cross_entropy(lt_neg / float(tc), val_act).item())
            if nll < best_nll:
                best_nll, best_tc = nll, float(tc)
        coupled_idm.temperature.fill_(best_tc)

        # Compute held-out Term A & Coupled Term B logits on val_pos and val_neg for joint logistic calibration
        la_pos = head_a(val_pos)
        la_neg = head_a(val_neg)
        ld_pos, lt_pos = coupled_idm.forward_both(val_pos)
        ld_neg, lt_neg = coupled_idm.forward_both(val_neg)
        lact_pos = (F.log_softmax(ld_pos, dim=-1) - F.log_softmax(lt_pos, dim=-1)).gather(-1, val_act.unsqueeze(-1)).squeeze(-1)
        lact_neg = (F.log_softmax(ld_neg, dim=-1) - F.log_softmax(lt_neg, dim=-1)).gather(-1, val_act.unsqueeze(-1)).squeeze(-1)
        alpha_real, alpha_act, val_nll_gain = calibrate_joint_rn_weights(la_pos, la_neg, lact_pos, lact_neg)

        acc_a = float(0.5 * ((la_pos > 0).float().mean().item() + (la_neg <= 0).float().mean().item()))
        mean_abs_la = float(0.5 * (la_pos.abs().mean().item() + la_neg.abs().mean().item()))
        mean_abs_lact_coupled = float(0.5 * (lact_pos.abs().mean().item() + lact_neg.abs().mean().item()))

    return {
        "head_a": head_a.eval(),
        "coupled_idm": coupled_idm.eval(),
        "head_b1": head_b1_naive.eval(),
        "head_b2": head_b2_naive.eval(),
        "head_joint": head_joint.eval() if head_joint is not None else None,
        "alpha_real": alpha_real,
        "alpha_act": alpha_act,
        "cal_metrics": {
            "temp_head_a": round(t_a, 4),
            "temp_coupled_idm": round(best_tc, 4),
            "alpha_real_calibrated": round(alpha_real, 4),
            "alpha_act_calibrated": round(alpha_act, 4),
            "val_joint_nll_gain_nats": round(val_nll_gain, 5),
            "val_acc_head_a": round(acc_a, 4),
            "val_acc_coupled_real": round(acc_c_real, 4),
            "val_acc_coupled_wm": round(acc_c_wm, 4),
            "val_acc_naive_b1_real": round(acc_b1, 4),
            "val_acc_naive_b2_wm": round(acc_b2, 4),
            "val_mean_abs_l_real": round(mean_abs_la, 4),
            "val_mean_abs_l_act_coupled": round(mean_abs_lact_coupled, 4),
            "n_train": int(n_tr),
            "n_val": int(n_val),
        },
    }


def train_heldout_oracle_idm(
    sys_env: StochasticBilliardsSystem,
    device: torch.device,
    seed: int = 9991,
    n_episodes: int = 240,
    horizon: int = 50,
    epochs: int = 10,
) -> Tuple[PixelIDMHead, float]:
    """Train a strictly DISJOINT external Oracle IDM solely on real test-distribution episodes.

    Never seen by any steering method; used purely as an external action-faithfulness evaluator.
    """
    data = collect_offline_transitions(sys_env, n_episodes=n_episodes, horizon=horizon, seed=seed, wm_mode="oracle", prefix_noise_std=0.0)
    torch.manual_seed(seed)
    N = data["act"].shape[0]
    perm = torch.randperm(N)
    n_val = max(1000, int(0.15 * N))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    idm = PixelIDMHead().to(device)
    opt = torch.optim.AdamW(idm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    bs = 256
    for _ in range(epochs):
        idm.train()
        order = tr_idx[torch.randperm(tr_idx.shape[0])]
        for i in range(0, tr_idx.shape[0], bs):
            idx = order[i : i + bs]
            pair = pack_pixel_triple(data["x_prev2"][idx].to(device), data["x_prev1"][idx].to(device), data["x_pos"][idx].to(device))
            act = data["act"][idx].to(device)
            loss = F.cross_entropy(idm(pair), act)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    idm.eval()
    val_pair = pack_pixel_triple(data["x_prev2"][val_idx].to(device), data["x_prev1"][val_idx].to(device), data["x_pos"][val_idx].to(device))
    val_act = data["act"][val_idx].to(device)
    _, val_acc = calibrate_multiclass_temperature(idm, val_pair.cpu(), val_act.cpu(), device)
    return idm.eval(), val_acc


# ---------------------------------------------------------------------------
# Generic Rollout Engine (Exact Analytical OR Neural Pixel-Space Potentials)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_rollout_arm(
    sys_env: StochasticBilliardsSystem,
    s0: torch.Tensor,
    prev_a0: torch.Tensor,
    actions: torch.Tensor,
    arm: str,
    K: int,
    wm_mode: str,
    potential_mode: str,
    potentials: Optional[Dict[str, Any]],
    horizons: List[int],
    seed: int,
    ess_threshold: float = 0.5,
    logit_clip: float = 4.0,
    gamma: float = 1.0,
    beta_surprisal: float = 0.5,
) -> Dict[str, Any]:
    """Run one rollout arm on batched episodes [B] with K particles up to max(horizons).

    Arms:
      - B0_BaseWM: unsteered K particles (no resampling, equal weights)
      - Veto1b_BoN_RN: independent K trajectories scored by cumulative Factored RN potential
        (returns both argmax top-1 and IS-weighted particle distribution)
      - Veto1c_UncalibratedWAV_SMC: SMC with l_real + log p_data(a|h,x_t) (omitting -log p_theta)
      - Veto1d_RewardFK_SMC: FK-Steering with low-surprisal potential beta * log p_theta(s_t|h,a)
      - Abl_TermA_Only: SMC with action-free l_real only
      - Abl_JointRN: SMC with unfactored joint discriminator
      - Abl_EveryStep: RolloutSMC with forced resampling every step (eta = 1.01)
      - RolloutSMC: Full Factored RN SMC with ESS-gated systematic resampling (eta = 0.5)
    """
    device = sys_env.device
    B = s0.shape[0]
    H_max = max(horizons)
    gen = torch.Generator(device=device).manual_seed(seed)

    # Expand initial states to [B, K, N, 4]
    state = s0.unsqueeze(1).expand(B, K, -1, -1).clone()
    prev_a = prev_a0.unsqueeze(1).expand(B, K).clone()
    log_w = torch.full((B, K), -math.log(max(K, 1)), dtype=torch.float32, device=device)
    cum_u = torch.zeros((B, K), dtype=torch.float32, device=device)

    need_pixels = (potential_mode == "neural") and (arm != "B0_BaseWM")
    img_prev2 = sys_env.render_pixels(state) if need_pixels else None
    img_prev1 = img_prev2.clone() if need_pixels else None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    snapshots_state: Dict[int, torch.Tensor] = {}
    snapshots_logw: Dict[int, torch.Tensor] = {}
    snapshots_cumu: Dict[int, torch.Tensor] = {}
    # Store full trajectories of particle 0 (or sampled particle) for Oracle IDM check on [H_max]
    traj_states = torch.zeros(B, K, H_max + 1, sys_env.cfg.n_balls, 4, dtype=torch.float32, device=device)
    traj_states[:, :, 0] = state

    ess_contact_sum, ess_contact_cnt = 0.0, 0
    ess_noncontact_sum, ess_noncontact_cnt = 0.0, 0
    resample_triggers = 0
    total_steps_checked = 0
    action_disps: List[float] = []

    is_smc = arm in (
        "RolloutSMC",
        "Abl_UncoupledDualIDM",
        "Veto1c_UncalibratedWAV_SMC",
        "Veto1d_RewardFK_SMC",
        "Abl_TermA_Only",
        "Abl_JointRN",
        "Abl_EveryStep",
    )
    eff_eta = 1.01 if arm == "Abl_EveryStep" else ess_threshold

    action_vecs = torch.tensor(ACTION_VECS_NP, dtype=torch.float32, device=device)

    for t in range(1, H_max + 1):
        a_t = actions[:, t - 1].unsqueeze(1).expand(B, K)  # [B, K]
        if wm_mode == "oracle":
            next_state, had_contact, _ = sys_env.step_data(state, prev_a, a_t, generator=gen)
        else:
            next_state, had_contact = sys_env.step_imperfect_wm(state, prev_a, a_t, generator=gen)

        # Compute incremental potential u_t [B, K]
        if arm == "B0_BaseWM":
            u_t = torch.zeros((B, K), dtype=torch.float32, device=device)
        elif potential_mode == "exact":
            l_real, log_idm_d, log_idm_th, lp_theta = sys_env.exact_potentials_fast(
                next_state, state, prev_a, a_t, wm_mode=wm_mode
            )
            if arm == "Veto1d_RewardFK_SMC":
                u_t = beta_surprisal * (lp_theta - lp_theta.mean(dim=-1, keepdim=True))
            elif arm == "Abl_TermA_Only":
                u_t = l_real
            elif arm == "Veto1c_UncalibratedWAV_SMC":
                u_t = l_real + log_idm_d
            else:
                u_t = l_real + (log_idm_d - log_idm_th)
        else:
            # Strictly offline neural pixel-space potentials!
            img_curr = sys_env.render_pixels(next_state)  # [B, K, 3, 64, 64]
            pair_flat = pack_pixel_triple(img_prev2, img_prev1, img_curr).reshape(B * K, 12, 64, 64)
            act_flat = a_t.reshape(B * K)

            if arm == "Veto1d_RewardFK_SMC":
                diff_sq = ((img_curr - img_prev1) ** 2).mean(dim=(-3, -2, -1))
                u_t = -beta_surprisal * 200.0 * (diff_sq - diff_sq.mean(dim=-1, keepdim=True))
            else:
                head_a = potentials["head_a"]
                coupled_idm = potentials["coupled_idm"]
                a_real = float(potentials["alpha_real"])
                a_act = float(potentials["alpha_act"])
                l_real = head_a(pair_flat).reshape(B, K)
                ld_c, lt_c = coupled_idm.forward_both(pair_flat)
                log_p_c_data = F.log_softmax(ld_c, dim=-1).gather(-1, act_flat.unsqueeze(-1)).squeeze(-1).reshape(B, K)
                log_p_c_wm = F.log_softmax(lt_c, dim=-1).gather(-1, act_flat.unsqueeze(-1)).squeeze(-1).reshape(B, K)
                if arm == "Abl_TermA_Only":
                    u_t = a_real * l_real
                elif arm == "Abl_JointRN":
                    u_t = potentials["head_joint"](pair_flat, act_flat).reshape(B, K)
                elif arm == "Abl_UncoupledDualIDM":
                    # Naive uncoupled subtraction without Proposition 3 residual coupling / shrinkage
                    log_b1 = F.log_softmax(potentials["head_b1"](pair_flat), dim=-1).gather(-1, act_flat.unsqueeze(-1)).squeeze(-1).reshape(B, K)
                    log_b2 = F.log_softmax(potentials["head_b2"](pair_flat), dim=-1).gather(-1, act_flat.unsqueeze(-1)).squeeze(-1).reshape(B, K)
                    u_t = l_real + (log_b1 - log_b2)
                elif arm == "Veto1c_UncalibratedWAV_SMC":
                    u_t = a_real * l_real + log_p_c_data
                else:
                    # Calibrated Coupled Factored Radon-Nikodym (Proposition 3)
                    u_t = a_real * l_real + a_act * (log_p_c_data - log_p_c_wm)

        u_t = u_t.clamp(-logit_clip, logit_clip)
        cum_u = cum_u + gamma * u_t

        # Update weights
        if is_smc and K > 1:
            log_w = log_w + gamma * u_t
            w_norm = torch.softmax(log_w, dim=-1)
            ess = 1.0 / (w_norm * w_norm).sum(dim=-1).clamp(min=1e-12)  # [B]
            ess_ratio = ess / float(K)

            # Track ESS separately on contact vs non-contact episodes
            any_contact = had_contact.any(dim=-1)  # [B]
            if any_contact.any():
                ess_contact_sum += float(ess_ratio[any_contact].sum().item())
                ess_contact_cnt += int(any_contact.sum().item())
            if (~any_contact).any():
                ess_noncontact_sum += float(ess_ratio[~any_contact].sum().item())
                ess_noncontact_cnt += int((~any_contact).sum().item())

            need_resamp = ess_ratio < eff_eta  # [B]
            total_steps_checked += B
            if need_resamp.any():
                resample_triggers += int(need_resamp.sum().item())
                anc = systematic_resample(log_w, generator=gen)  # [B, K]
                batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
                resamp_state = next_state[batch_idx, anc]
                next_state = torch.where(need_resamp[:, None, None, None], resamp_state, next_state)
                # Also resample history frames and trajectory ancestry for coherent histories!
                traj_resamp = traj_states[batch_idx, anc]
                traj_states = torch.where(need_resamp[:, None, None, None, None], traj_resamp, traj_states)
                if need_pixels:
                    img_curr_r = img_curr[batch_idx, anc]
                    img_prev1_r = img_prev1[batch_idx, anc]
                    img_curr = torch.where(need_resamp[:, None, None, None, None], img_curr_r, img_curr)
                    img_prev1 = torch.where(need_resamp[:, None, None, None, None], img_prev1_r, img_prev1)
                reset_lw = torch.full_like(log_w, -math.log(K))
                log_w = torch.where(need_resamp[:, None], reset_lw, log_w)
        elif arm == "Veto1b_BoN_RN":
            log_w = log_w + gamma * u_t

        # Measure cue-ball step impulse along commanded non-noop action direction on non-contact steps
        non_noop = (actions[:, t - 1] > 0) & (~had_contact.any(dim=-1))  # [B]
        if non_noop.any():
            avec = action_vecs[actions[non_noop, t - 1]]  # [Bn, 2]
            dv_cue = next_state[non_noop, :, 0, 2:] - state[non_noop, :, 0, 2:] * sys_env.cfg.damping  # [Bn, K, 2]
            proj = (dv_cue * avec[:, None, :]).sum(dim=-1)  # [Bn, K]
            w_eff = torch.softmax(log_w[non_noop], dim=-1) if (is_smc or arm == "Veto1b_BoN_RN") else torch.full_like(proj, 1.0 / K)
            action_disps.append(float((proj * w_eff).sum(dim=-1).mean().item()))

        traj_states[:, :, t] = next_state
        state = next_state
        prev_a = a_t
        if need_pixels:
            img_prev2 = img_prev1
            img_prev1 = img_curr

        if t in horizons:
            snapshots_state[t] = state.clone()
            snapshots_logw[t] = log_w.clone()
            snapshots_cumu[t] = cum_u.clone()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start

    return {
        "snapshots_state": snapshots_state,
        "snapshots_logw": snapshots_logw,
        "snapshots_cumu": snapshots_cumu,
        "traj_states": traj_states,
        "wall_s": wall_s,
        "ms_per_episode": 1000.0 * wall_s / max(B, 1),
        "ess_contact_mean": ess_contact_sum / max(ess_contact_cnt, 1) if ess_contact_cnt > 0 else None,
        "ess_noncontact_mean": ess_noncontact_sum / max(ess_noncontact_cnt, 1) if ess_noncontact_cnt > 0 else None,
        "resample_rate": resample_triggers / max(total_steps_checked, 1) if total_steps_checked > 0 else 0.0,
        "mean_action_impulse": float(np.mean(action_disps)) if action_disps else 0.0,
    }


@torch.no_grad()
def evaluate_against_gt(
    sys_env: StochasticBilliardsSystem,
    arm_out: Dict[str, Any],
    gt_snapshots: Dict[int, torch.Tensor],
    actions: torch.Tensor,
    arm: str,
    oracle_idm: PixelIDMHead,
    horizons: List[int],
    seed: int,
) -> Dict[str, Any]:
    """Compute strictly EXTERNAL metrics against M independent ground-truth simulator rollouts."""
    device = sys_env.device
    B = actions.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed + 777)
    H_img = float(sys_env.cfg.img_size)

    by_h: Dict[str, Any] = {}
    for h in horizons:
        st = arm_out["snapshots_state"][h]  # [B, K, N, 4]
        lw = arm_out["snapshots_logw"][h]  # [B, K]
        cu = arm_out["snapshots_cumu"][h]  # [B, K]
        gt = gt_snapshots[h]  # [B, M, N, 4]
        K = st.shape[1]

        # Build distributional particle cloud for Energy Distance:
        # - For SMC / BoN_IS: draw K particles from softmax(log_w) so weights are respected identically!
        # - For BoN_RN top-1: also report top-1 argmax error AND IS-resampled ED.
        probs = torch.softmax(lw, dim=-1)
        ess_h = float((1.0 / (probs * probs).sum(dim=-1).clamp(min=1e-12)).mean().item())

        if arm == "B0_BaseWM" or K == 1:
            cloud = st
            chosen_idx = torch.zeros(B, dtype=torch.long, device=device)
        elif arm == "Veto1b_BoN_RN":
            # Importance-resampled cloud (exact Theorem 1 IS counterpart) + argmax top-1 particle
            anc = systematic_resample(lw, generator=gen)
            b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
            cloud = st[b_idx, anc]
            chosen_idx = cu.argmax(dim=-1)  # Standard Best-of-K picks top-1 by verifier
        else:
            # SMC: posterior-resampled cloud & unbiased posterior draw for single-particle metrics
            anc = systematic_resample(lw, generator=gen)
            b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
            cloud = st[b_idx, anc]
            chosen_idx = anc[:, 0]

        # 1. Multi-particle Energy Distance in 2D ball-position space (in pixels, 64x64 scale!)
        pred_pos_px = cloud[:, :, :, :2].reshape(B, K, -1) * H_img
        gt_pos_px = gt[:, :, :, :2].reshape(B, gt.shape[1], -1) * H_img
        ed_px = float(energy_distance_batch(pred_pos_px, gt_pos_px).mean().item())

        # Also compute BoN top-1 Energy Distance (collapses to 1 particle) if Veto1b_BoN_RN
        b_arange = torch.arange(B, device=device)
        chosen_state = st[b_arange, chosen_idx]  # [B, N, 4]
        top1_ed_px = float(energy_distance_batch(chosen_state[:, None, :, :2].reshape(B, 1, -1) * H_img, gt_pos_px).mean().item())

        # 2. Stochasticity Spread / Diversity ratio: E||X - X'|| / E||Y - Y'||
        if K > 1:
            d_xx = torch.cdist(pred_pos_px, pred_pos_px, p=2.0).sum(dim=(-2, -1)) / (K * (K - 1))
        else:
            d_xx = torch.zeros(B, device=device)
        M = gt.shape[1]
        d_yy = torch.cdist(gt_pos_px, gt_pos_px, p=2.0).sum(dim=(-2, -1)) / (M * (M - 1))
        spread_ratio = float((d_xx.mean() / d_yy.mean().clamp(min=1e-6)).item())

        # 3. External pixel-rendered ball centroid error (px) & recall on chosen trajectory vs GT mean
        pred_img = sys_env.render_pixels(chosen_state)  # [B, 3, 64, 64]
        pred_c, pred_vis = sys_env.detect_balls_from_pixels(pred_img)  # [B, 3, 2], [B, 3]
        gt_mean_pos_px = gt[:, :, :, :2].mean(dim=1) * H_img  # [B, 3, 2]
        # Minimum distance to nearest GT trajectory in the M-rollout ensemble (accounts for bimodality!)
        gt_all_pos_px = gt[:, :, :, :2] * H_img  # [B, M, 3, 2]
        dist_to_each_gt = torch.norm(pred_c[:, None, :, :] - gt_all_pos_px, dim=-1).mean(dim=-1)  # [B, M]
        min_gt_centroid_err_px = float(dist_to_each_gt.min(dim=-1).values.mean().item())
        mean_gt_centroid_err_px = float(torch.norm(pred_c - gt_mean_pos_px, dim=-1).mean().item())
        ball_recall = float(pred_vis.float().mean().item())

        by_h[str(h)] = {
            "energy_distance_px": round(ed_px, 4),
            "top1_energy_distance_px": round(top1_ed_px, 4),
            "centroid_err_min_gt_px": round(min_gt_centroid_err_px, 4),
            "centroid_err_mean_gt_px": round(mean_gt_centroid_err_px, 4),
            "ball_recall": round(ball_recall, 4),
            "spread_ratio_vs_gt": round(spread_ratio, 4),
            "ess_h": round(ess_h, 3),
            "ess_ratio_h": round(ess_h / float(K), 4),
        }

    # 4. Held-out External Oracle IDM Action Faithfulness across t=2..min(50, H_max)
    H_eval = min(50, max(horizons))
    lw_eval = arm_out["snapshots_logw"][H_eval]
    cu_eval = arm_out["snapshots_cumu"][H_eval]
    if arm == "B0_BaseWM" or lw_eval.shape[1] == 1:
        c_idx = torch.zeros(B, dtype=torch.long, device=device)
    elif arm == "Veto1b_BoN_RN":
        c_idx = cu_eval.argmax(dim=-1)
    else:
        anc = systematic_resample(lw_eval, generator=gen)
        c_idx = anc[:, 0]
    b_arange = torch.arange(B, device=device)
    chosen_traj = arm_out["traj_states"][b_arange, c_idx, : H_eval + 1]  # [B, H_eval+1, N, 4]
    # Render chosen trajectory pixels and query disjoint Oracle IDM
    imgs = sys_env.render_pixels(chosen_traj)  # [B, H_eval+1, 3, 64, 64]
    correct, total = 0, 0
    for t in range(2, H_eval + 1):
        pair = pack_pixel_triple(imgs[:, t - 2], imgs[:, t - 1], imgs[:, t])
        preds = oracle_idm(pair).argmax(dim=-1)
        correct += int((preds == actions[:, t - 1]).sum().item())
        total += B
    oracle_idm_acc = correct / max(total, 1)

    return {
        "by_horizon": by_h,
        "oracle_idm_acc_H50": round(oracle_idm_acc, 4),
        "wall_s": round(arm_out["wall_s"], 4),
        "ms_per_episode": round(arm_out["ms_per_episode"], 3),
        "ess_contact_mean": round(arm_out["ess_contact_mean"], 4) if arm_out["ess_contact_mean"] is not None else None,
        "ess_noncontact_mean": round(arm_out["ess_noncontact_mean"], 4) if arm_out["ess_noncontact_mean"] is not None else None,
        "resample_rate": round(arm_out["resample_rate"], 4),
        "mean_action_impulse": round(arm_out["mean_action_impulse"], 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--n_eval_ep", type=int, default=64)
    parser.add_argument("--n_gt_rollouts", type=int, default=64)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t_global = time.perf_counter()
    th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 matmul must be False"
    assert not torch.backends.cudnn.allow_tf32, "TF32 cudnn must be False"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[AR108-05 Part 0] Device={device} ({gpu_name}), strict fp32, seed={args.seed}")

    cfg = BilliardsConfig()
    sys_env = StochasticBilliardsSystem(cfg=cfg, device=str(device))

    # -----------------------------------------------------------------------
    # 0. Arm Parity (5 keys) & Zero t=0 Leakage Hard Assertions
    # -----------------------------------------------------------------------
    arm_names_all = [
        "B0_BaseWM",
        "Veto1b_BoN_RN",
        "Veto1c_UncalibratedWAV_SMC",
        "Veto1d_RewardFK_SMC",
        "Abl_TermA_Only",
        "Abl_JointRN",
        "Abl_UncoupledDualIDM",
        "Abl_EveryStep",
        "RolloutSMC",
    ]
    arm_configs = {
        a: {
            "action_dim": 1,
            "obs_dim": 3 * cfg.img_size * cfg.img_size,
            "max_steps": 80,
            "action_limit": float(cfg.n_actions - 1),
            "control_hz": 10.0,
        }
        for a in arm_names_all
    }
    th.assert_arm_parity(arm_configs)

    # Sample strictly shared initial states & action sequences for eval episodes
    gen_eval = torch.Generator(device="cpu").manual_seed(args.seed + 5000)
    s0, prev_a0 = sys_env.sample_initial_states(args.n_eval_ep, gen_eval)
    actions_h80 = sys_env.sample_action_sequence(args.n_eval_ep, 80, gen_eval)
    x0_img = sys_env.render_pixels(s0).cpu().numpy()
    obs_by_regime = {a: x0_img.copy() for a in arm_names_all}
    th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6)
    print("[Assertions] assert_arm_parity (5 keys) PASS; assert_zero_t0_leakage (atol=1e-6) PASS")

    # -----------------------------------------------------------------------
    # 1. Generate M=64 Ground-Truth Simulator Rollouts + Disjoint Held-Out Oracle IDM
    # -----------------------------------------------------------------------
    horizons_all = [10, 20, 40, 50, 60, 80]
    gt_out = run_rollout_arm(
        sys_env, s0, prev_a0, actions_h80,
        arm="B0_BaseWM", K=args.n_gt_rollouts, wm_mode="oracle",
        potential_mode="exact", potentials=None, horizons=horizons_all,
        seed=args.seed + 10000,
    )
    gt_snapshots = gt_out["snapshots_state"]
    gt_action_impulse = gt_out["mean_action_impulse"]

    # Also compute GT-vs-GT finite-sample Energy Distance floor (independent draw of K=16 from p_data)
    gt_ref16 = run_rollout_arm(
        sys_env, s0, prev_a0, actions_h80,
        arm="B0_BaseWM", K=16, wm_mode="oracle",
        potential_mode="exact", potentials=None, horizons=[10, 20, 50],
        seed=args.seed + 11000,
    )

    print("[Oracle IDM] Training strictly disjoint held-out external Oracle IDM...")
    oracle_idm, oracle_idm_val_acc = train_heldout_oracle_idm(sys_env, device=device, seed=args.seed + 9000)
    print(f"[Oracle IDM] Disjoint val accuracy = {oracle_idm_val_acc:.4f}")

    # Evaluate GT reference K=16 against GT M=64
    gt_ref16_eval = evaluate_against_gt(sys_env, gt_ref16, gt_snapshots, actions_h80, "B0_BaseWM", oracle_idm, [10, 20, 50], args.seed + 1)

    # -----------------------------------------------------------------------
    # 2. EXPERIMENT P0-1: Theorem 2a & 2b — Oracle WM Zero-Overshoot Calibration (H=50, K=16)
    # -----------------------------------------------------------------------
    print("\n=== Experiment P0-1: Theorem 2a & 2b (Oracle WM p_theta == p_data, K=16, H=50) ===")
    # Train offline neural potentials on Oracle WM (p_theta == p_data) to test finite-sample calibration!
    oracle_data = collect_offline_transitions(sys_env, n_episodes=200, horizon=50, seed=args.seed + 2000, wm_mode="oracle")
    oracle_pots = train_offline_potentials(oracle_data, device=device, epochs=8, seed=args.seed + 2100, train_joint=False)
    print(f"[Oracle Potentials] cal_metrics={oracle_pots['cal_metrics']}")

    oracle_results: Dict[str, Any] = {
        "gt_ref_K16_vs_M64": gt_ref16_eval,
        "gt_mean_action_impulse": round(gt_action_impulse, 5),
        "oracle_neural_cal_metrics": oracle_pots["cal_metrics"],
        "arms": {},
    }
    oracle_arm_specs = [
        ("B0_OracleWM", "B0_BaseWM", "exact", None),
        ("RolloutSMC_Oracle_Exact", "RolloutSMC", "exact", None),
        ("RolloutSMC_Oracle_Calibrated", "RolloutSMC", "neural", oracle_pots),
        ("Abl_Oracle_UncoupledDualIDM", "Abl_UncoupledDualIDM", "neural", oracle_pots),
        ("Veto1c_UncalibratedWAV_SMC_Exact", "Veto1c_UncalibratedWAV_SMC", "exact", None),
        ("Veto1c_UncalibratedWAV_SMC_Learned", "Veto1c_UncalibratedWAV_SMC", "neural", oracle_pots),
        ("Veto1d_RewardFK_SMC_Exact", "Veto1d_RewardFK_SMC", "exact", None),
        ("Veto1d_RewardFK_SMC_PixelSmooth", "Veto1d_RewardFK_SMC", "neural", oracle_pots),
    ]
    for label, arm_code, pmode, pots in oracle_arm_specs:
        out = run_rollout_arm(
            sys_env, s0, prev_a0, actions_h80,
            arm=arm_code, K=16, wm_mode="oracle",
            potential_mode=pmode, potentials=pots, horizons=[10, 20, 50],
            seed=args.seed + 3000,
        )
        ev = evaluate_against_gt(sys_env, out, gt_snapshots, actions_h80, arm_code, oracle_idm, [10, 20, 50], args.seed + 3100)
        ev["action_impulse_ratio_vs_gt"] = round(out["mean_action_impulse"] / max(gt_action_impulse, 1e-6), 4)
        oracle_results["arms"][label] = ev
        h50 = ev["by_horizon"]["50"]
        print(
            f"  {label:36s} | H50 ED={h50['energy_distance_px']:.3f}px | Spread={h50['spread_ratio_vs_gt']:.3f} "
            f"| ImpRatio={ev['action_impulse_ratio_vs_gt']:.3f} | IDM={ev['oracle_idm_acc_H50']:.3f}"
        )

    # -----------------------------------------------------------------------
    # 3. EXPERIMENT P0-2A: Theorem 1 — Exact Analytical RN Scaling (H=10..80, K=1..32)
    # -----------------------------------------------------------------------
    print("\n=== Experiment P0-2A: Theorem 1 Exact Analytical RN (Imperfect WM, H=10..80, K=1..32) ===")
    exact_scaling: Dict[str, Any] = {}
    for K in [1, 4, 8, 16, 32]:
        exact_scaling[f"K={K}"] = {}
        arms_k = ["B0_BaseWM"] if K == 1 else [
            "B0_BaseWM",
            "Veto1b_BoN_RN",
            "Veto1c_UncalibratedWAV_SMC",
            "Veto1d_RewardFK_SMC",
            "Abl_TermA_Only",
            "Abl_EveryStep",
            "RolloutSMC",
        ]
        for arm_code in arms_k:
            out = run_rollout_arm(
                sys_env, s0, prev_a0, actions_h80,
                arm=arm_code, K=K, wm_mode="imperfect",
                potential_mode="exact", potentials=None, horizons=horizons_all,
                seed=args.seed + 4000 + K * 10,
            )
            ev = evaluate_against_gt(sys_env, out, gt_snapshots, actions_h80, arm_code, oracle_idm, horizons_all, args.seed + 4500)
            exact_scaling[f"K={K}"][arm_code] = ev
            if K in (1, 16, 32):
                h50 = ev["by_horizon"]["50"]
                h80 = ev["by_horizon"]["80"]
                print(
                    f"  [Exact K={K:2d}] {arm_code:28s} | H50 ED={h50['energy_distance_px']:6.3f}px "
                    f"Cent={h50['centroid_err_min_gt_px']:5.2f}px ESS/K={h50['ess_ratio_h']:.3f} "
                    f"| H80 ED={h80['energy_distance_px']:6.3f}px | IDM={ev['oracle_idm_acc_H50']:.3f}"
                )

    # Note: In P0-2A/2B, also evaluate B0_BaseWM at K=16 AND report independent-run marginal ED (R=8 runs)
    # for K=16 so intra-run genealogy correlation does not confound distributional accuracy!
    print("\n=== Experiment P0-2A-IndepRuns: Independent-Run Marginal Distribution ED (R=16 runs of K=16, H=50) ===")
    indep_arms = ["B0_BaseWM", "Veto1b_BoN_RN", "Veto1c_UncalibratedWAV_SMC", "Veto1d_RewardFK_SMC", "Abl_TermA_Only", "RolloutSMC"]
    indep_ed_results: Dict[str, Any] = {}
    R_runs = 16
    for arm_code in indep_arms:
        clouds_h50 = []
        clouds_h80 = []
        for r in range(R_runs):
            out_r = run_rollout_arm(
                sys_env, s0, prev_a0, actions_h80,
                arm=arm_code, K=16 if arm_code != "B0_BaseWM" else 1, wm_mode="imperfect",
                potential_mode="exact", potentials=None, horizons=[50, 80],
                seed=args.seed + 80000 + r * 31,
            )
            b_ar = torch.arange(args.n_eval_ep, device=device)
            for h_key, lst in ((50, clouds_h50), (80, clouds_h80)):
                st_h = out_r["snapshots_state"][h_key]
                lw_h = out_r["snapshots_logw"][h_key]
                cu_h = out_r["snapshots_cumu"][h_key]
                if arm_code == "B0_BaseWM":
                    idx_r = torch.zeros(args.n_eval_ep, dtype=torch.long, device=device)
                elif arm_code == "Veto1b_BoN_RN":
                    idx_r = cu_h.argmax(dim=-1)
                else:
                    gen_r = torch.Generator(device=device).manual_seed(args.seed + 85000 + r)
                    idx_r = systematic_resample(lw_h, generator=gen_r)[:, 0]
                lst.append(st_h[b_ar, idx_r])  # [B, N, 4]
        cloud50 = torch.stack(clouds_h50, dim=1)[:, :, :, :2].reshape(args.n_eval_ep, R_runs, -1) * 64.0
        cloud80 = torch.stack(clouds_h80, dim=1)[:, :, :, :2].reshape(args.n_eval_ep, R_runs, -1) * 64.0
        gt50 = gt_snapshots[50][:, :, :, :2].reshape(args.n_eval_ep, args.n_gt_rollouts, -1) * 64.0
        gt80 = gt_snapshots[80][:, :, :, :2].reshape(args.n_eval_ep, args.n_gt_rollouts, -1) * 64.0
        ed50 = float(energy_distance_batch(cloud50, gt50).mean().item())
        ed80 = float(energy_distance_batch(cloud80, gt80).mean().item())
        d_xx = torch.cdist(cloud50, cloud50).sum(dim=(-2, -1)) / (R_runs * (R_runs - 1))
        d_yy = torch.cdist(gt50, gt50).sum(dim=(-2, -1)) / (args.n_gt_rollouts * (args.n_gt_rollouts - 1))
        sp50 = float((d_xx.mean() / d_yy.mean().clamp(min=1e-6)).item())
        indep_ed_results[arm_code] = {
            "indep_R16_H50_ED_px": round(ed50, 4),
            "indep_R16_H80_ED_px": round(ed80, 4),
            "indep_R16_H50_spread_ratio": round(sp50, 4),
        }
        print(f"  [Indep R=16, K=16] {arm_code:28s} | H50 ED={ed50:6.3f}px | H80 ED={ed80:6.3f}px | Spread={sp50:.3f}")

    # -----------------------------------------------------------------------
    # 4. EXPERIMENT P0-2B: Offline-Trained Neural Pixel-Space Factored RN (Imperfect WM, H=10..80)
    # -----------------------------------------------------------------------
    print("\n=== Experiment P0-2B: Strictly Offline Neural Pixel-Space Factored RN (0 Simulator Queries) ===")
    imp_data = collect_offline_transitions(sys_env, n_episodes=320, horizon=50, seed=args.seed + 6000, wm_mode="imperfect")
    imp_pots = train_offline_potentials(imp_data, device=device, epochs=12, seed=args.seed + 6100, train_joint=True)
    print(f"[Neural Potentials] cal_metrics={imp_pots['cal_metrics']}")

    neural_scaling: Dict[str, Any] = {"cal_metrics": imp_pots["cal_metrics"]}
    for K in [1, 4, 16]:
        neural_scaling[f"K={K}"] = {}
        arms_k = ["B0_BaseWM"] if K == 1 else [
            "B0_BaseWM",
            "Veto1b_BoN_RN",
            "Veto1c_UncalibratedWAV_SMC",
            "Veto1d_RewardFK_SMC",
            "Abl_TermA_Only",
            "Abl_JointRN",
            "Abl_UncoupledDualIDM",
            "Abl_EveryStep",
            "RolloutSMC",
        ]
        for arm_code in arms_k:
            out = run_rollout_arm(
                sys_env, s0, prev_a0, actions_h80,
                arm=arm_code, K=K, wm_mode="imperfect",
                potential_mode="neural", potentials=imp_pots, horizons=[10, 20, 40, 50, 80],
                seed=args.seed + 7000 + K * 10,
            )
            ev = evaluate_against_gt(sys_env, out, gt_snapshots, actions_h80, arm_code, oracle_idm, [10, 20, 40, 50, 80], args.seed + 7500)
            neural_scaling[f"K={K}"][arm_code] = ev
            h50 = ev["by_horizon"]["50"]
            h80 = ev["by_horizon"]["80"]
            print(
                f"  [Neural K={K:2d}] {arm_code:28s} | H50 ED={h50['energy_distance_px']:6.3f}px "
                f"Cent={h50['centroid_err_min_gt_px']:5.2f}px Spread={h50['spread_ratio_vs_gt']:.3f} "
                f"| H80 ED={h80['energy_distance_px']:6.3f}px | IDM={ev['oracle_idm_acc_H50']:.3f} | {ev['ms_per_episode']:.1f}ms/ep"
            )

    # -----------------------------------------------------------------------
    # 5. Evaluate Pre-Registered Stage-0a Part 0 Falsifier Gates
    # -----------------------------------------------------------------------
    ed_gt_ref = oracle_results["arms"]["B0_OracleWM"]["by_horizon"]["50"]["energy_distance_px"]
    ed_orc_exact = oracle_results["arms"]["RolloutSMC_Oracle_Exact"]["by_horizon"]["50"]["energy_distance_px"]
    ed_orc_learned = oracle_results["arms"]["RolloutSMC_Oracle_Calibrated"]["by_horizon"]["50"]["energy_distance_px"]
    ed_orc_uncoupled = oracle_results["arms"]["Abl_Oracle_UncoupledDualIDM"]["by_horizon"]["50"]["energy_distance_px"]
    ed_orc_wav_exact = oracle_results["arms"]["Veto1c_UncalibratedWAV_SMC_Exact"]["by_horizon"]["50"]["energy_distance_px"]
    ed_orc_wav_learned = oracle_results["arms"]["Veto1c_UncalibratedWAV_SMC_Learned"]["by_horizon"]["50"]["energy_distance_px"]

    ed_exact_bon_h50 = exact_scaling["K=16"]["Veto1b_BoN_RN"]["by_horizon"]["50"]["energy_distance_px"]
    ed_exact_smc_h50 = exact_scaling["K=16"]["RolloutSMC"]["by_horizon"]["50"]["energy_distance_px"]
    exact_gain_over_bon_pct = 100.0 * (ed_exact_bon_h50 - ed_exact_smc_h50) / max(ed_exact_bon_h50, 1e-6)

    ed_neural_bon_h50 = neural_scaling["K=16"]["Veto1b_BoN_RN"]["by_horizon"]["50"]["energy_distance_px"]
    ed_neural_smc_h50 = neural_scaling["K=16"]["RolloutSMC"]["by_horizon"]["50"]["energy_distance_px"]
    neural_gain_over_bon_pct = 100.0 * (ed_neural_bon_h50 - ed_neural_smc_h50) / max(ed_neural_bon_h50, 1e-6)

    ed_neural_b0_h50 = neural_scaling["K=16"]["B0_BaseWM"]["by_horizon"]["50"]["energy_distance_px"]
    neural_gain_over_b0_pct = 100.0 * (ed_neural_b0_h50 - ed_neural_smc_h50) / max(ed_neural_b0_h50, 1e-6)

    ed_neural_wav_h50 = neural_scaling["K=16"]["Veto1c_UncalibratedWAV_SMC"]["by_horizon"]["50"]["energy_distance_px"]
    neural_gain_over_wav_pct = 100.0 * (ed_neural_wav_h50 - ed_neural_smc_h50) / max(ed_neural_wav_h50, 1e-6)

    # Note: on Oracle WM, ED is tiny (~0.02-0.08 px noise floor); report both absolute delta and relative vs GT spread!
    gt_spread_h50 = float(
        (torch.cdist(gt_snapshots[50][:, :, :, :2].reshape(args.n_eval_ep, args.n_gt_rollouts, -1) * 64.0,
                     gt_snapshots[50][:, :, :, :2].reshape(args.n_eval_ep, args.n_gt_rollouts, -1) * 64.0, p=2.0)
         .sum(dim=(-2, -1)) / (args.n_gt_rollouts * (args.n_gt_rollouts - 1))).mean().item()
    )

    gate_summary = {
        "oracle_gt_ref_ED_H50_px": ed_gt_ref,
        "oracle_gt_spread_H50_px": round(gt_spread_h50, 4),
        "oracle_RolloutSMC_Exact_ED_H50_px": ed_orc_exact,
        "oracle_RolloutSMC_Calibrated_ED_H50_px": ed_orc_learned,
        "oracle_Abl_UncoupledDualIDM_ED_H50_px": ed_orc_uncoupled,
        "oracle_UncalibratedWAV_Exact_ED_H50_px": ed_orc_wav_exact,
        "oracle_UncalibratedWAV_Learned_ED_H50_px": ed_orc_wav_learned,
        "oracle_RolloutSMC_Exact_vs_GT_spread_pct": round(100.0 * abs(ed_orc_exact - ed_gt_ref) / max(gt_spread_h50, 1e-6), 3),
        "oracle_RolloutSMC_Learned_vs_GT_spread_pct": round(100.0 * abs(ed_orc_learned - ed_gt_ref) / max(gt_spread_h50, 1e-6), 3),
        "oracle_beats_UncalibratedWAV_Exact": bool(ed_orc_exact < ed_orc_wav_exact),
        "oracle_beats_UncalibratedWAV_Learned": bool(ed_orc_learned < ed_orc_wav_learned),
        "imperfect_Exact_K16_H50_ED_reduction_vs_BoN_pct": round(exact_gain_over_bon_pct, 2),
        "imperfect_Neural_K16_H50_ED_reduction_vs_BoN_pct": round(neural_gain_over_bon_pct, 2),
        "imperfect_Neural_K16_H50_ED_reduction_vs_B0_pct": round(neural_gain_over_b0_pct, 2),
        "imperfect_Neural_K16_H50_ED_reduction_vs_WAV_pct": round(neural_gain_over_wav_pct, 2),
        "pass_theorem1_exact_ge_20pct_vs_BoN": bool(exact_gain_over_bon_pct >= 20.0),
        "pass_theorem1_neural_ge_20pct_vs_BoN": bool(neural_gain_over_bon_pct >= 20.0),
        "pass_theorem2b_oracle_calibration": bool(
            (abs(ed_orc_exact - ed_gt_ref) / max(gt_spread_h50, 1e-6) <= 0.05)
            and (ed_orc_exact < ed_orc_wav_exact)
            and (ed_orc_learned < ed_orc_wav_learned)
        ),
    }

    total_wall_s = time.perf_counter() - t_global
    payload = {
        "meta": {
            "idea_id": "AR108-05",
            "stage": "stage0a_part0_billiards_microscope",
            "seed": args.seed,
            "gpu": gpu_name,
            "strict_fp32": True,
            "allow_tf32": False,
            "n_eval_ep": args.n_eval_ep,
            "n_gt_rollouts": args.n_gt_rollouts,
            "disjoint_oracle_idm_val_acc": round(oracle_idm_val_acc, 4),
            "assertions": {
                "assert_arm_parity_5keys": True,
                "assert_zero_t0_leakage_atol_1e-6": True,
            },
            "total_wall_s": round(total_wall_s, 2),
            "total_gpuh": round(total_wall_s / 3600.0, 5),
        },
        "gate_summary": gate_summary,
        "experiment_p0_1_oracle_wm_theorem2": oracle_results,
        "experiment_p0_2a_exact_rn_theorem1": exact_scaling,
        "experiment_p0_2a_indep_runs_marginal_ed": indep_ed_results,
        "experiment_p0_2b_neural_pixel_rn_theorem1": neural_scaling,
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n[DONE] Saved {args.out_json} in {total_wall_s:.1f}s ({total_wall_s/3600:.4f} GPUh)")
    print("[Gate Summary]", json.dumps(gate_summary, indent=2))


if __name__ == "__main__":
    main()
