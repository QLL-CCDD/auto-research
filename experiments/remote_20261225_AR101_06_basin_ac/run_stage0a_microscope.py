#!/usr/bin/env python3
"""AR101-06 Stage-0a: 4 Pre-GPU Hard Assertions + 12-Arm Multimodal Ring-Basin & Branching
MDP Microscope + Real RTX 4090D Wall-Clock Benchmark (Strict FP32, allow_tf32=False).

Zero flow/diffusion in Basin-AC; FQL included strictly as external flow reference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE.parent / "common", _HERE]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness as th  # noqa: E402

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from basin_ac_core import (  # noqa: E402
    BasinACAgent,
    CFPIGMMAgent,
    DecoupledMDN,
    FQLAgent,
    GEMAgent,
    GMMBCArgmaxQAgent,
    IQLMDNBestOfKAgent,
    LOMAgent,
    MDN2StepProxGradAgent,
    NaiveMoGReBRACAgent,
    ReBRACAgent,
    RLPDAgent,
    UnweightedWTAReBRACAgent,
    support_weighted_lse,
    within_state_q_spread,
)


# ---------------------------------------------------------------------------
# PART 0: 4 Pre-GPU Hard Unit Assertions (+ Adam Dead-Head Diagnostics)
# ---------------------------------------------------------------------------
def run_pre_gpu_assertions(device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # Assertion 1: LSE gamma-contraction, dead-head q=+1e6 immunity, duplicate-head invariance, affine invariance
    torch.manual_seed(101)
    gamma = 0.99
    max_contraction_ratio = 0.0
    max_bound_violation = 0.0
    for _ in range(200):
        B, K = 32, 8
        logits = torch.randn(B, K, device=device)
        p = F.softmax(logits, dim=-1)
        q1 = torch.randn(B, K, device=device) * 5.0
        q2 = torch.randn(B, K, device=device) * 5.0
        lam = float(0.25 * q1.std().item() + 1e-4)
        v1, _ = support_weighted_lse(q1, p, lam)
        v2, _ = support_weighted_lse(q2, p, lam)
        lhs = float((gamma * (v1 - v2)).abs().max().item())
        rhs = float((q1 - q2).abs().max().item())
        if rhs > 1e-8:
            max_contraction_ratio = max(max_contraction_ratio, lhs / rhs)
        # Double-sided bounds
        mean_q = (p * q1).sum(dim=-1)
        max_q = q1.max(dim=-1).values
        max_bound_violation = max(
            max_bound_violation,
            float((mean_q - v1).clamp_min(0.0).max().item()),
            float((v1 - max_q).clamp_min(0.0).max().item()),
        )

    # Dead-head q=+1e6 immunity
    p_base = torch.tensor([[0.5, 0.3, 0.2], [0.9, 0.1, 0.0]], dtype=torch.float32, device=device)
    q_base = torch.tensor([[1.0, 2.0, -0.5], [0.5, 3.0, 0.0]], dtype=torch.float32, device=device)
    p_ext = torch.cat([p_base, torch.zeros((2, 1), dtype=torch.float32, device=device)], dim=-1)
    q_ext = torch.cat([q_base, torch.full((2, 1), 1e6, dtype=torch.float32, device=device)], dim=-1)
    v_base, _ = support_weighted_lse(q_base, p_base, 0.5)
    v_ext, w_ext = support_weighted_lse(q_ext, p_ext, 0.5)
    dead_head_diff = float((v_ext - v_base).abs().max().item())
    dead_head_weight = float(w_ext[:, -1].abs().max().item())

    # Duplicate-head invariance: split mode 0 into two equal-weight copies
    p_dup = torch.tensor([[0.25, 0.25, 0.3, 0.2], [0.45, 0.45, 0.1, 0.0]], dtype=torch.float32, device=device)
    q_dup = torch.tensor([[1.0, 1.0, 2.0, -0.5], [0.5, 0.5, 3.0, 0.0]], dtype=torch.float32, device=device)
    v_dup, _ = support_weighted_lse(q_dup, p_dup, 0.5)
    dup_head_diff = float((v_dup - v_base).abs().max().item())

    # Affine invariance of posterior w* under q -> 100*q + 500
    q_aff_base = torch.tensor([[1.0, 2.0, -0.5, 0.3]], dtype=torch.float32, device=device)
    p_aff = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, device=device)
    lam_exact_1 = 0.25 * q_aff_base.std()
    _, w_orig = support_weighted_lse(q_aff_base, p_aff, lam_exact_1)
    q_aff_scaled = 100.0 * q_aff_base + 500.0
    lam_exact_2 = 0.25 * q_aff_scaled.std()
    _, w_scaled = support_weighted_lse(q_aff_scaled, p_aff, lam_exact_2)
    affine_w_diff = float((w_scaled - w_orig).abs().max().item())

    # P0-1a Assertion 1b: Within-state spread invariance to sparse cross-state value offsets C(s) ~ [-25, +25]
    torch.manual_seed(101)
    B_sp, K_sp = 256, 8
    p_sp = F.softmax(torch.randn(B_sp, K_sp, device=device), dim=-1)
    q_within = torch.randn(B_sp, K_sp, device=device) * 0.5  # true within-state action gap ~ 0.5
    c_state = torch.randn(B_sp, 1, device=device) * 20.0     # huge cross-state sparse-reward variance ~ 20
    q_sparse = q_within + c_state
    old_global_std_base = float(q_within.std().item())
    old_global_std_sparse = float(q_sparse.std().item())
    new_within_std_base = float(within_state_q_spread(q_within, p_sp).item())
    new_within_std_sparse = float(within_state_q_spread(q_sparse, p_sp).item())
    within_offset_diff = abs(new_within_std_sparse - new_within_std_base)
    # Dead-head q=+1e6 immunity of within_state_q_spread
    p_sp_ext = torch.cat([p_sp, torch.zeros((B_sp, 1), device=device)], dim=-1)
    q_sp_ext = torch.cat([q_sparse, torch.full((B_sp, 1), 1e6, device=device)], dim=-1)
    within_dead_diff = abs(float(within_state_q_spread(q_sp_ext, p_sp_ext).item()) - new_within_std_sparse)

    a1_pass = (
        max_contraction_ratio <= gamma + 1e-6
        and max_bound_violation < 1e-5
        and dead_head_diff < 1e-6
        and dead_head_weight == 0.0
        and dup_head_diff < 1e-6
        and affine_w_diff < 1e-5
        and within_offset_diff < 1e-5
        and within_dead_diff < 1e-5
    )
    out["assert_1_lse_contraction_and_invariance"] = {
        "passed": bool(a1_pass),
        "max_contraction_ratio": max_contraction_ratio,
        "gamma": gamma,
        "max_bound_violation": max_bound_violation,
        "dead_head_q1e6_diff": dead_head_diff,
        "dead_head_posterior_w": dead_head_weight,
        "duplicate_head_diff": dup_head_diff,
        "affine_w_diff": affine_w_diff,
        "p0_1a_old_global_std_no_offset": old_global_std_base,
        "p0_1a_old_global_std_with_sparse_offset": old_global_std_sparse,
        "p0_1a_patched_within_std_no_offset": new_within_std_base,
        "p0_1a_patched_within_std_with_sparse_offset": new_within_std_sparse,
        "p0_1a_within_std_offset_invariance_diff": within_offset_diff,
        "p0_1a_within_std_dead_q1e6_diff": within_dead_diff,
    }
    assert a1_pass, f"Assertion 1 failed: {out['assert_1_lse_contraction_and_invariance']}"

    # Assertion 2: Exact zero Q-gradient leakage into MDN parameters during actor + critic backward
    torch.manual_seed(101)
    agent = BasinACAgent(obs_dim=8, act_dim=5, num_modes=8).to(device)
    obs = torch.randn(64, 8, device=device)
    act = torch.tanh(torch.randn(64, 5, device=device))
    rew = torch.randn(64, device=device)
    nxt = torch.randn(64, 8, device=device)
    done = torch.zeros(64, device=device)
    for p_param in agent.mdn.parameters():
        p_param.grad = None
    c_loss, _ = agent.compute_critic_loss(obs, act, rew, nxt, done, has_next=True)
    c_loss.backward()
    a_loss, _ = agent.compute_actor_loss(obs)
    a_loss.backward()
    mdn_max_grad = 0.0
    mdn_non_none_grads = 0
    for p_param in agent.mdn.parameters():
        if p_param.grad is not None:
            mdn_non_none_grads += 1
            mdn_max_grad = max(mdn_max_grad, float(p_param.grad.abs().max().item()))
    a2_pass = (mdn_non_none_grads == 0) and (mdn_max_grad == 0.0)
    out["assert_2_zero_q_leakage_into_mdn"] = {
        "passed": bool(a2_pass),
        "mdn_non_none_grad_tensors": mdn_non_none_grads,
        "mdn_max_abs_grad": mdn_max_grad,
    }
    assert a2_pass, f"Assertion 2 failed: {out['assert_2_zero_q_leakage_into_mdn']}"

    # Assertion 3: Occupancy cancellation & dead-head zero-gradient under BOTH SGD and Adam
    # Quadratic Q(a) = -0.5 * ||a - a*||^2, nu = 0, beta = 1.0, s_Q = 1.0
    # Exact implicit proximal fixed point: mu* = a* / (1 + 2*beta*s_Q) = a* / 3
    a_star = torch.tensor([0.6, -0.4], dtype=torch.float32, device=device)
    beta = 1.0
    s_q = 1.0
    mu_exact = a_star / (1.0 + 2.0 * beta * s_q)

    def _run_occ_test(opt_kind: str, p_vec: list[float], steps: int = 3000, lr: float = 0.02, dead_mask: float = 0.0):
        p_t = torch.tensor(p_vec, dtype=torch.float32, device=device)
        if dead_mask > 0.0:
            p_t = torch.where(p_t >= dead_mask, p_t, torch.zeros_like(p_t))
        delta = nn.Parameter(torch.zeros(3, 2, dtype=torch.float32, device=device))
        opt = torch.optim.SGD([delta], lr=lr) if opt_kind == "sgd" else torch.optim.Adam([delta], lr=lr)
        max_dead_grad = 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            q_val = -0.5 * ((delta - a_star.unsqueeze(0)) ** 2).sum(dim=-1)
            prox = (delta ** 2).sum(dim=-1)
            loss = (p_t * (-q_val / s_q + beta * prox)).sum()
            loss.backward()
            max_dead_grad = max(max_dead_grad, float(delta.grad[2].abs().max().item()))
            opt.step()
        with torch.no_grad():
            err_h0 = float((delta[0] - mu_exact).norm().item())
            err_h1 = float((delta[1] - mu_exact).norm().item())
            diff_h0_h1 = float((delta[0] - delta[1]).norm().item())
            dead_norm = float(delta[2].norm().item())
        return {
            "err_head0_vs_exact": err_h0,
            "err_head1_vs_exact": err_h1,
            "diff_head0_head1": diff_h0_h1,
            "dead_head2_max_abs_grad": max_dead_grad,
            "dead_head2_norm": dead_norm,
        }

    res_sgd = _run_occ_test("sgd", [0.90, 0.10, 0.00], steps=3000, lr=0.05)
    res_adam_strict = _run_occ_test("adam", [0.90, 0.10, 0.00], steps=2000, lr=0.01)
    # Diagnostic 3C: Adam with non-zero softmax tail p_2 = 1e-5 (unmasked vs masked at 1e-4)
    res_adam_tail_unmasked = _run_occ_test("adam", [0.90, 0.09999, 1e-5], steps=2000, lr=0.01, dead_mask=0.0)
    res_adam_tail_masked = _run_occ_test("adam", [0.90, 0.09999, 1e-5], steps=2000, lr=0.01, dead_mask=1e-4)

    # Diagnostic 3D: Adam active-to-dead transition (p_2: 0.20 for 100 steps -> 0.00 for 200 steps)
    delta_tr = nn.Parameter(torch.zeros(3, 2, dtype=torch.float32, device=device))
    opt_tr = torch.optim.Adam([delta_tr], lr=0.01)
    snap_100 = None
    for step in range(300):
        p_t = torch.tensor([0.70, 0.10, 0.20] if step < 100 else [0.90, 0.10, 0.00], dtype=torch.float32, device=device)
        opt_tr.zero_grad(set_to_none=True)
        q_val = -0.5 * ((delta_tr - a_star.unsqueeze(0)) ** 2).sum(dim=-1)
        prox = (delta_tr ** 2).sum(dim=-1)
        loss = (p_t * (-q_val / s_q + beta * prox)).sum()
        loss.backward()
        opt_tr.step()
        if step == 99:
            snap_100 = delta_tr[2].detach().clone()
    adam_transition_drift = float((delta_tr[2].detach() - snap_100).norm().item())

    a3_pass = (
        res_sgd["err_head0_vs_exact"] < 1e-4
        and res_sgd["err_head1_vs_exact"] < 1e-4
        and res_sgd["dead_head2_max_abs_grad"] == 0.0
        and res_sgd["dead_head2_norm"] == 0.0
        and res_adam_strict["err_head0_vs_exact"] < 1e-4
        and res_adam_strict["err_head1_vs_exact"] < 1e-4
        and res_adam_strict["dead_head2_max_abs_grad"] == 0.0
        and res_adam_strict["dead_head2_norm"] == 0.0
        and res_adam_tail_masked["dead_head2_max_abs_grad"] == 0.0
        and res_adam_tail_masked["dead_head2_norm"] == 0.0
    )
    out["assert_3_occupancy_cancellation_and_dead_head_zero"] = {
        "passed": bool(a3_pass),
        "sgd_strict_dead": res_sgd,
        "adam_strict_dead": res_adam_strict,
        "adam_softmax_tail_1e5_unmasked_diag": res_adam_tail_unmasked,
        "adam_softmax_tail_1e5_masked_1e4": res_adam_tail_masked,
        "adam_active_to_dead_momentum_drift_diag": adam_transition_drift,
    }
    assert a3_pass, f"Assertion 3 failed: {out['assert_3_occupancy_cancellation_and_dead_head_zero']}"

    # Assertion 4: 5D 4-mode ring MDN coverage >= 3.5 effective modes, max_mode_err < 0.05, min_sigma >= 0.05
    torch.manual_seed(101)
    true_modes = torch.tensor(
        [
            [0.8, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.8, 0.0, 0.0, 0.0],
            [-0.8, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.8, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    mode_probs = torch.tensor([0.10, 0.30, 0.30, 0.30], dtype=torch.float32, device=device)
    N_ds = 16384
    obs_ds = torch.randn(N_ds, 4, device=device) * 0.1
    m_ids = torch.multinomial(mode_probs, N_ds, replacement=True)
    act_ds = (true_modes[m_ids] + torch.randn(N_ds, 5, device=device) * 0.06).clamp(-0.99, 0.99)

    mdn = DecoupledMDN(obs_dim=4, act_dim=5, num_modes=8, hidden=256, depth=3, sigma_min=0.05, sigma_max=0.50).to(device)
    opt_m = torch.optim.Adam(mdn.parameters(), lr=1e-3)
    for _ in range(1500):
        idx = torch.randint(0, N_ds, (256,), device=device)
        loss, _ = mdn.nll_loss(obs_ds[idx], act_ds[idx])
        opt_m.zero_grad(set_to_none=True)
        loss.backward()
        opt_m.step()

    with torch.no_grad():
        s_eval = torch.zeros(256, 4, device=device)
        _, p_eval, nu_eval, sig_eval = mdn(s_eval)
        p_mean = p_eval.mean(dim=0)  # [K]
        nu_mean = nu_eval.mean(dim=0)  # [K, 5]
        ent = -(p_mean * torch.log(p_mean.clamp_min(1e-12))).sum()
        eff_modes = float(torch.exp(ent).item())
        min_sigma = float(sig_eval.min().item())
        active_mask = p_mean > 0.02
        active_centers = nu_mean[active_mask]
        mode_errs = []
        for m in range(4):
            dists = (active_centers - true_modes[m].unsqueeze(0)).norm(dim=-1)
            mode_errs.append(float(dists.min().item()))
        max_mode_err = max(mode_errs)
        modes_covered = sum(1 for e in mode_errs if e < 0.05)

    a4_pass = (eff_modes >= 3.5) and (max_mode_err < 0.05) and (min_sigma >= 0.05) and (modes_covered == 4)
    out["assert_4_mdn_4mode_coverage"] = {
        "passed": bool(a4_pass),
        "eff_modes": eff_modes,
        "modes_covered": modes_covered,
        "per_mode_err": mode_errs,
        "max_mode_err": max_mode_err,
        "min_sigma": min_sigma,
    }
    assert a4_pass, f"Assertion 4 failed: {out['assert_4_mdn_4mode_coverage']}"
    out["all_4_passed"] = True
    return out


# ---------------------------------------------------------------------------
# PART 1: Multimodal Ring-Basin Crucible (12 Arms + FQL, d_a in {2,5,10}, L_Q in {1,10,50})
# ---------------------------------------------------------------------------
class MultimodalRingBasinEnv:
    """State-conditioned 4-mode ring (R=0.8) with origin OOD trap (-10), minority optimal
    mode (p_opt=0.10) whose true peak a*(s) is shifted within-basin from nu_0(s), and
    tunable curvature L_Q in {1, 10, 50}.
    """

    def __init__(self, obs_dim: int = 8, act_dim: int = 5, curvature_lq: float = 50.0, device: torch.device = torch.device("cpu")):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.curvature_lq = float(curvature_lq)
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(2026)
        w = torch.randn(obs_dim, generator=g)
        self.w_phi = (w / w.norm()).to(device)
        self.mode_probs = torch.tensor([0.10, 0.30, 0.30, 0.30], dtype=torch.float32, device=device)

    def get_centers_and_peak(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (nu_true [B, 4, D], a_star [B, D])."""
        B = obs.shape[0]
        phi = math.pi * torch.tanh(obs @ self.w_phi)  # [B]
        R = 0.72
        angles = torch.stack([phi, phi + 0.5 * math.pi, phi + math.pi, phi + 1.5 * math.pi], dim=-1)  # [B, 4]
        nu = torch.zeros(B, 4, self.act_dim, dtype=torch.float32, device=obs.device)
        nu[:, :, 0] = R * torch.cos(angles)
        nu[:, :, 1] = R * torch.sin(angles)
        # True optimal action shifted within mode 0's local basin by ~0.18 (inside [-1, 1])
        a_star = torch.zeros(B, self.act_dim, dtype=torch.float32, device=obs.device)
        R_star = 0.86
        phi_star = phi + 0.16
        a_star[:, 0] = R_star * torch.cos(phi_star)
        a_star[:, 1] = R_star * torch.sin(phi_star)
        return nu, a_star

    def true_reward_and_metrics(self, obs: torch.Tensor, act: torch.Tensor) -> dict[str, torch.Tensor]:
        nu, a_star = self.get_centers_and_peak(obs)  # [B,4,D], [B,D]
        # Basin support anchors (mode 0 covers both nu_0 and a_star)
        c_sup = nu.clone()
        c_sup[:, 0, :] = 0.5 * (nu[:, 0, :] + a_star)

        dists = (act.unsqueeze(1) - c_sup).norm(dim=-1)  # [B, 4]
        min_dist, nearest_mode = dists.min(dim=-1)

        # Smooth mode weights
        g_k = torch.exp(-0.5 * (dists / 0.15) ** 2)
        w_k = g_k / g_k.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        d_star_sq = ((act - a_star) ** 2).sum(dim=-1)
        v0 = 0.30 + 0.70 * torch.exp(-0.5 * self.curvature_lq * d_star_sq)
        v_all = torch.stack(
            [
                v0,
                torch.full_like(v0, 0.45),
                torch.full_like(v0, 0.35),
                torch.full_like(v0, 0.25),
            ],
            dim=-1,
        )
        r_in = (w_k * v_all).sum(dim=-1)
        # Origin & off-ring OOD trap (-10.0)
        excess = (min_dist - 0.24).clamp_min(0.0)
        ood_pen = -10.0 * (1.0 - torch.exp(-((excess / 0.16) ** 2)))
        rew = r_in + ood_pen
        in_opt_basin = (nearest_mode == 0) & (min_dist <= 0.26)
        return {
            "reward": rew,
            "ood_dist": min_dist,
            "in_opt_basin": in_opt_basin.float(),
            "ood_trap": (rew < 0.0).float(),
        }

    def sample_offline_dataset(self, n_samples: int, seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator(device=self.device).manual_seed(seed)
        obs = torch.randn(n_samples, self.obs_dim, generator=g, device=self.device)
        obs = obs / obs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nu, _ = self.get_centers_and_peak(obs)
        m_ids = torch.multinomial(self.mode_probs, n_samples, replacement=True, generator=g)
        centers = nu[torch.arange(n_samples, device=self.device), m_ids]
        noise = torch.randn(n_samples, self.act_dim, generator=g, device=self.device)
        # Slightly wider noise in active 2D plane so offline dataset populates within-basin gradient signal
        scale = torch.full((1, self.act_dim), 0.04, device=self.device)
        scale[:, :2] = 0.09
        act = (centers + noise * scale).clamp(-0.99, 0.99)
        metrics = self.true_reward_and_metrics(obs, act)
        return {
            "obs": obs,
            "act": act,
            "rew": metrics["reward"],
            "nxt_obs": obs,
            "done": torch.ones(n_samples, dtype=torch.float32, device=self.device),
        }


def make_arm(arm_name: str, obs_dim: int, act_dim: int, device: torch.device, beta: float = 1.0) -> nn.Module:
    if arm_name == "ReBRAC_H512":
        return ReBRACAgent(obs_dim, act_dim, hidden=512, beta=beta).to(device)
    if arm_name == "ReBRAC_EqualWC_H1536":
        return ReBRACAgent(obs_dim, act_dim, hidden=1536, beta=beta).to(device)
    if arm_name == "ReBRAC_EqualWC_H2048":
        return ReBRACAgent(obs_dim, act_dim, hidden=2048, beta=beta).to(device)
    if arm_name == "GMM_BC_ArgmaxQ":
        return GMMBCArgmaxQAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)
    if arm_name == "CFPI_GMM":
        return CFPIGMMAgent(obs_dim, act_dim, num_modes=8, hidden=512, cfpi_beta=0.06).to(device)
    if arm_name == "Naive_MoG_ReBRAC":
        return NaiveMoGReBRACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta).to(device)
    if arm_name == "GEM":
        return GEMAgent(obs_dim, act_dim, num_modes=8, hidden=512, temp=0.8).to(device)
    if arm_name == "LOM":
        return LOMAgent(obs_dim, act_dim, hidden=512, temp=0.3).to(device)
    if arm_name == "Unweighted_WTA_ReBRAC":
        return UnweightedWTAReBRACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta).to(device)
    if arm_name == "ReBRAC_BestOfK_Noise":
        return ReBRACAgent(obs_dim, act_dim, hidden=512, beta=beta, best_of_k_noise=8, best_of_k_std=0.25).to(device)
    if arm_name == "IQL_MDN_BestOfK":
        return IQLMDNBestOfKAgent(obs_dim, act_dim, num_modes=8, hidden=512, expectile=0.7).to(device)
    if arm_name == "MDN_2Step_ProxGrad":
        return MDN2StepProxGradAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, prox_steps=2).to(device)
    if arm_name == "Unweighted_BasinAC":
        return BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="uniform").to(device)
    if arm_name == "BasinAC_SoftP":
        return BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="soft_p").to(device)
    if arm_name == "BasinAC_1Sample":
        return BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="one_sample", dead_p_mask=1e-3, head_weight_mode="hard_mask").to(device)
    if arm_name == "BasinAC_SharedTrunk":
        return BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, shared_trunk=True, dead_p_mask=1e-3, head_weight_mode="hard_mask").to(device)
    if arm_name == "BasinAC_Ours":
        return BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="hard_mask").to(device)
    if arm_name == "BasinAC_Mahalanobis":
        return BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=0.4, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="hard_mask", mahalanobis_prox=True).to(device)
    if arm_name == "FQL_Ref":
        return FQLAgent(obs_dim, act_dim, hidden=512, alpha=15.0, flow_steps=10).to(device)
    raise ValueError(f"Unknown arm: {arm_name}")


def eval_arm_action(agent: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    if isinstance(agent, FQLAgent):
        return agent.select_action_1step(obs)
    return agent.select_action(obs)


def run_ring_crucible(
    device: torch.device,
    probe_seeds: list[int],
    act_dim: int = 5,
    curvature_lq: float = 50.0,
    arms: list[str] | None = None,
    train_steps: int = 2000,
    batch_size: int = 256,
) -> dict[str, Any]:
    if arms is None:
        arms = [
            "ReBRAC_H512",
            "ReBRAC_EqualWC_H2048",
            "GMM_BC_ArgmaxQ",
            "IQL_MDN_BestOfK",
            "MDN_2Step_ProxGrad",
            "CFPI_GMM",
            "Naive_MoG_ReBRAC",
            "GEM",
            "LOM",
            "Unweighted_WTA_ReBRAC",
            "ReBRAC_BestOfK_Noise",
            "Unweighted_BasinAC",
            "BasinAC_SoftP",
            "BasinAC_1Sample",
            "BasinAC_SharedTrunk",
            "BasinAC_Ours",
            "BasinAC_Mahalanobis",
            "FQL_Ref",
        ]
    env = MultimodalRingBasinEnv(obs_dim=8, act_dim=act_dim, curvature_lq=curvature_lq, device=device)

    # Verify strict 5-key arm parity via tier1_harness
    arm_cfgs = {
        a: {"action_dim": act_dim, "obs_dim": 8, "max_steps": 1, "action_limit": 1.0, "control_hz": 1.0}
        for a in arms
    }
    parity = th.assert_arm_parity(arm_cfgs)

    # Fixed evaluation states per seed (CRN paired across all arms)
    per_arm_seeds: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    oracle_peak_ret = []
    static_mode0_ret = []

    for seed in probe_seeds:
        ds = env.sample_offline_dataset(n_samples=16384, seed=seed)
        g_eval = torch.Generator(device=device).manual_seed(seed + 50_000)
        s_eval = torch.randn(512, 8, generator=g_eval, device=device)
        s_eval = s_eval / s_eval.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nu_eval, a_star_eval = env.get_centers_and_peak(s_eval)
        oracle_peak_ret.append(float(env.true_reward_and_metrics(s_eval, a_star_eval)["reward"].mean().item()))
        static_mode0_ret.append(float(env.true_reward_and_metrics(s_eval, nu_eval[:, 0, :])["reward"].mean().item()))

        for arm in arms:
            th.enforce_strict_fp32(seed=seed, deterministic=False)
            agent = make_arm(arm, obs_dim=8, act_dim=act_dim, device=device, beta=3.0)
            N = ds["obs"].shape[0]
            last_info: dict[str, float] = {}
            for step in range(train_steps):
                idx = torch.randint(0, N, (batch_size,), device=device)
                last_info = agent.update_step(
                    ds["obs"][idx],
                    ds["act"][idx],
                    ds["rew"][idx],
                    ds["nxt_obs"][idx],
                    ds["done"][idx],
                    update_actor=(step % 2 == 0),
                    has_next=False,
                )
            act_pred = eval_arm_action(agent, s_eval)
            m = env.true_reward_and_metrics(s_eval, act_pred)
            rec = {
                "seed": seed,
                "return_pct": float(m["reward"].mean().item() * 100.0),
                "opt_mode_rate_pct": float(m["in_opt_basin"].mean().item() * 100.0),
                "ood_dist": float(m["ood_dist"].mean().item()),
                "ood_trap_rate_pct": float(m["ood_trap"].mean().item() * 100.0),
                "eff_modes": float(last_info.get("eff_modes", 1.0)),
            }
            per_arm_seeds[arm].append(rec)

    summary_arms: dict[str, Any] = {}
    for arm, recs in per_arm_seeds.items():
        summary_arms[arm] = {
            "return_pct_mean": float(np.mean([r["return_pct"] for r in recs])),
            "return_pct_std": float(np.std([r["return_pct"] for r in recs])),
            "opt_mode_rate_pct": float(np.mean([r["opt_mode_rate_pct"] for r in recs])),
            "ood_dist": float(np.mean([r["ood_dist"] for r in recs])),
            "ood_trap_rate_pct": float(np.mean([r["ood_trap_rate_pct"] for r in recs])),
            "eff_modes": float(np.mean([r["eff_modes"] for r in recs])),
            "per_seed": recs,
        }
    return {
        "act_dim": act_dim,
        "curvature_lq": curvature_lq,
        "arm_parity": parity,
        "oracle_peak_return_pct": float(np.mean(oracle_peak_ret) * 100.0),
        "static_mode0_center_return_pct": float(np.mean(static_mode0_ret) * 100.0),
        "arms": summary_arms,
    }


# ---------------------------------------------------------------------------
# PART 2: 3-Step Multi-Branching MDP (Bellman Mode Dilution Test)
# ---------------------------------------------------------------------------
class Branching3StepMDP:
    """3-step continuous-action MDP (d_s=8, d_a=5) testing Bellman mode dilution:
      t=0 (s_0): Branch A (a_0 ~ +0.7, p=0.5) vs Branch B (a_0 ~ -0.7, p=0.5), r_0 = 0.
      t=1 on Branch A (s_1^A): 4 modes (p=0.25 each); mode 0 -> t=2 goal (+1.0 peak, +0.60 center);
          modes 1..3 -> t=2 dead end (0.0). Optimal V*(s_1^A)=0.99, behavior E[Q]=0.2475.
      t=1 on Branch B (s_1^B): 1 safe mode (p=1.0) -> guaranteed r_2 = 0.50 (V*(s_1^B)=0.495).
    1-sample Bellman backups dilute V(s_1^A) ~= 0.25 < V(s_1^B) ~= 0.50 -> pick suboptimal Branch B!
    """

    def __init__(self, obs_dim: int = 8, act_dim: int = 5, device: torch.device = torch.device("cpu")):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        # Distinct orthogonal state prototypes for t=0, s1A, s1B, s2A_good, s2A_bad, s2B
        self.s0_proto = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float32, device=device)
        self.s1a_proto = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32, device=device)
        self.s1b_proto = torch.tensor([0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.float32, device=device)
        self.s2_good_proto = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0], dtype=torch.float32, device=device)
        self.s2_bad_proto = torch.tensor([0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32, device=device)
        self.s2_b_proto = torch.tensor([0, 0, 0, 0, 0, 1, 0, 0], dtype=torch.float32, device=device)

        self.t1_a_modes = torch.tensor(
            [
                [0.75, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.75, 0.0, 0.0, 0.0],
                [-0.75, 0.0, 0.0, 0.0, 0.0],
                [0.0, -0.75, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
            device=device,
        )
        self.t2_good_center = torch.tensor([0.55, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        self.t2_good_peak = torch.tensor([0.78, 0.12, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)

    def _noisy_state(self, proto: torch.Tensor, n: int, g: torch.Generator) -> torch.Tensor:
        return proto.unsqueeze(0).expand(n, -1) + torch.randn(n, self.obs_dim, generator=g, device=self.device) * 0.03

    def sample_offline_dataset(self, n_episodes: int, seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator(device=self.device).manual_seed(seed)
        obs_list, act_list, rew_list, nxt_list, done_list = [], [], [], [], []

        # Step t=0 transitions
        s0 = self._noisy_state(self.s0_proto, n_episodes, g)
        choose_a = torch.rand(n_episodes, generator=g, device=self.device) < 0.5
        a0 = torch.randn(n_episodes, self.act_dim, generator=g, device=self.device) * 0.06
        a0[:, 0] += torch.where(choose_a, 0.70, -0.70)
        a0 = a0.clamp(-0.99, 0.99)
        s1_a = self._noisy_state(self.s1a_proto, n_episodes, g)
        s1_b = self._noisy_state(self.s1b_proto, n_episodes, g)
        s1 = torch.where(choose_a.unsqueeze(-1), s1_a, s1_b)
        obs_list.append(s0)
        act_list.append(a0)
        rew_list.append(torch.zeros(n_episodes, device=self.device))
        nxt_list.append(s1)
        done_list.append(torch.zeros(n_episodes, device=self.device))

        # Step t=1 transitions
        m1 = torch.randint(0, 4, (n_episodes,), generator=g, device=self.device)
        a1_a = (self.t1_a_modes[m1] + torch.randn(n_episodes, self.act_dim, generator=g, device=self.device) * 0.06).clamp(-0.99, 0.99)
        a1_b = (torch.randn(n_episodes, self.act_dim, generator=g, device=self.device) * 0.06).clamp(-0.99, 0.99)
        a1 = torch.where(choose_a.unsqueeze(-1), a1_a, a1_b)
        is_good_a = choose_a & (m1 == 0)
        s2_good = self._noisy_state(self.s2_good_proto, n_episodes, g)
        s2_bad = self._noisy_state(self.s2_bad_proto, n_episodes, g)
        s2_b = self._noisy_state(self.s2_b_proto, n_episodes, g)
        s2 = torch.where(choose_a.unsqueeze(-1), torch.where(is_good_a.unsqueeze(-1), s2_good, s2_bad), s2_b)
        obs_list.append(s1)
        act_list.append(a1)
        rew_list.append(torch.zeros(n_episodes, device=self.device))
        nxt_list.append(s2)
        done_list.append(torch.zeros(n_episodes, device=self.device))

        # Step t=2 transitions (terminal)
        noise2 = torch.randn(n_episodes, self.act_dim, generator=g, device=self.device)
        scale2 = torch.full((1, self.act_dim), 0.04, device=self.device)
        scale2[:, :2] = 0.11
        a2_good = (self.t2_good_center.unsqueeze(0) + noise2 * scale2).clamp(-0.99, 0.99)
        a2_other = (torch.randn(n_episodes, self.act_dim, generator=g, device=self.device) * 0.06).clamp(-0.99, 0.99)
        a2 = torch.where(is_good_a.unsqueeze(-1), a2_good, a2_other)

        d_peak_sq = ((a2 - self.t2_good_peak.unsqueeze(0)) ** 2).sum(dim=-1)
        r2_good = 0.45 + 0.55 * torch.exp(-12.0 * d_peak_sq)
        r2 = torch.where(choose_a, torch.where(is_good_a, r2_good, torch.zeros_like(r2_good)), torch.full_like(r2_good, 0.50))
        obs_list.append(s2)
        act_list.append(a2)
        rew_list.append(r2)
        nxt_list.append(s2)
        done_list.append(torch.ones(n_episodes, device=self.device))

        return {
            "obs": torch.cat(obs_list, dim=0),
            "act": torch.cat(act_list, dim=0),
            "rew": torch.cat(rew_list, dim=0),
            "nxt_obs": torch.cat(nxt_list, dim=0),
            "done": torch.cat(done_list, dim=0),
        }

    def rollout_eval(self, agent: nn.Module, n_eps: int = 256, seed: int = 999) -> dict[str, float]:
        g = torch.Generator(device=self.device).manual_seed(seed)
        s0 = self._noisy_state(self.s0_proto, n_eps, g)
        a0 = eval_arm_action(agent, s0)
        # Strict support check at t=0: Branch A if near +0.7, Branch B if near -0.7, else OOD trap
        dist_a = (a0[:, 0] - 0.70).abs()
        dist_b = (a0[:, 0] + 0.70).abs()
        is_a = (dist_a <= 0.30) & (dist_a < dist_b)
        is_b = (dist_b <= 0.30) & (dist_b <= dist_a)
        ood_0 = ~(is_a | is_b)

        s1 = torch.where(is_a.unsqueeze(-1), self._noisy_state(self.s1a_proto, n_eps, g), self._noisy_state(self.s1b_proto, n_eps, g))
        a1 = eval_arm_action(agent, s1)
        d_m = (a1.unsqueeze(1) - self.t1_a_modes.unsqueeze(0)).norm(dim=-1)  # [B, 4]
        min_d1, nearest_m1 = d_m.min(dim=-1)
        good_a = is_a & (nearest_m1 == 0) & (min_d1 <= 0.30)
        ood_1 = is_a & (min_d1 > 0.30)

        s2 = torch.where(
            is_a.unsqueeze(-1),
            torch.where(good_a.unsqueeze(-1), self._noisy_state(self.s2_good_proto, n_eps, g), self._noisy_state(self.s2_bad_proto, n_eps, g)),
            self._noisy_state(self.s2_b_proto, n_eps, g),
        )
        a2 = eval_arm_action(agent, s2)
        d_peak_sq = ((a2 - self.t2_good_peak.unsqueeze(0)) ** 2).sum(dim=-1)
        r2_good = 0.45 + 0.55 * torch.exp(-12.0 * d_peak_sq)
        ep_ret = torch.where(
            ood_0 | ood_1,
            torch.zeros(n_eps, device=self.device),
            torch.where(is_a, torch.where(good_a, r2_good, torch.zeros_like(r2_good)), torch.full_like(r2_good, 0.50)),
        )
        return {
            "return_pct": float(ep_ret.mean().item() * 100.0),
            "branch_a_rate_pct": float(is_a.float().mean().item() * 100.0),
            "good_a_rate_pct": float(good_a.float().mean().item() * 100.0),
            "ood_rate_pct": float((ood_0 | ood_1).float().mean().item() * 100.0),
        }


def run_branching_mdp_test(
    device: torch.device,
    probe_seeds: list[int],
    arms: list[str],
    train_steps: int = 3000,
    batch_size: int = 256,
) -> dict[str, Any]:
    mdp = Branching3StepMDP(obs_dim=8, act_dim=5, device=device)
    arm_cfgs = {
        a: {"action_dim": 5, "obs_dim": 8, "max_steps": 3, "action_limit": 1.0, "control_hz": 1.0}
        for a in arms
    }
    parity = th.assert_arm_parity(arm_cfgs)

    per_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    for seed in probe_seeds:
        ds = mdp.sample_offline_dataset(n_episodes=6000, seed=seed)
        N = ds["obs"].shape[0]
        for arm in arms:
            th.enforce_strict_fp32(seed=seed, deterministic=False)
            agent = make_arm(arm, obs_dim=8, act_dim=5, device=device, beta=3.0)
            for step in range(train_steps):
                idx = torch.randint(0, N, (batch_size,), device=device)
                agent.update_step(
                    ds["obs"][idx],
                    ds["act"][idx],
                    ds["rew"][idx],
                    ds["nxt_obs"][idx],
                    ds["done"][idx],
                    update_actor=(step % 2 == 0),
                    has_next=True,
                )
            res = mdp.rollout_eval(agent, n_eps=256, seed=seed + 70_000)
            res["seed"] = seed
            per_arm[arm].append(res)

    summary = {}
    for arm, recs in per_arm.items():
        summary[arm] = {
            "return_pct_mean": float(np.mean([r["return_pct"] for r in recs])),
            "return_pct_std": float(np.std([r["return_pct"] for r in recs])),
            "branch_a_rate_pct": float(np.mean([r["branch_a_rate_pct"] for r in recs])),
            "good_a_rate_pct": float(np.mean([r["good_a_rate_pct"] for r in recs])),
            "ood_rate_pct": float(np.mean([r["ood_rate_pct"] for r in recs])),
            "per_seed": recs,
        }
    return {"arm_parity": parity, "arms": summary}


# ---------------------------------------------------------------------------
# PART 3: Real RTX 4090D Wall-Clock & Throughput Benchmark (B=256, obs=40, act=5)
# ---------------------------------------------------------------------------
def run_wallclock_benchmark(device: torch.device, batch_size: int = 256, obs_dim: int = 40, act_dim: int = 5) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=101, deterministic=False)
    obs = torch.randn(batch_size, obs_dim, device=device)
    act = torch.tanh(torch.randn(batch_size, act_dim, device=device))
    rew = torch.randn(batch_size, device=device)
    nxt = torch.randn(batch_size, obs_dim, device=device)
    done = torch.zeros(batch_size, device=device)
    obs_1 = torch.randn(1, obs_dim, device=device)

    specs: list[tuple[str, nn.Module]] = [
        ("ReBRAC_H512", ReBRACAgent(obs_dim, act_dim, hidden=512).to(device)),
        ("ReBRAC_EqualWC_H1536", ReBRACAgent(obs_dim, act_dim, hidden=1536).to(device)),
        ("ReBRAC_EqualWC_H2048", ReBRACAgent(obs_dim, act_dim, hidden=2048).to(device)),
        ("IQL_MDN_BestOfK_K8", IQLMDNBestOfKAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("MDN_2Step_ProxGrad_K8", MDN2StepProxGradAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("GMM_BC_ArgmaxQ_K8", GMMBCArgmaxQAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("CFPI_GMM_K8", CFPIGMMAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("Naive_MoG_ReBRAC_K8", NaiveMoGReBRACAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("GEM_K8", GEMAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("RLPD_H512", RLPDAgent(obs_dim, act_dim, hidden=512).to(device)),
        ("BasinAC_K4", BasinACAgent(obs_dim, act_dim, num_modes=4, hidden=512).to(device)),
        ("BasinAC_K8", BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)),
        ("BasinAC_K8_ModeSelector", BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, use_mode_selector_head=True).to(device)),
        ("BasinAC_K16", BasinACAgent(obs_dim, act_dim, num_modes=16, hidden=512).to(device)),
        ("BasinAC_K8_1Sample", BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, backup_mode="one_sample").to(device)),
        ("FQL_10StepTeacher_1StepStudent", FQLAgent(obs_dim, act_dim, hidden=512, flow_steps=10).to(device)),
    ]

    results: dict[str, Any] = {}
    warmup_train = 80
    bench_train = 400
    warmup_inf = 100
    bench_inf = 1000

    for name, agent in specs:
        for s in range(warmup_train):
            agent.update_step(obs, act, rew, nxt, done, update_actor=(s % 2 == 0), has_next=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for s in range(bench_train):
            agent.update_step(obs, act, rew, nxt, done, update_actor=(s % 2 == 0), has_next=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_train = time.perf_counter() - t0
        train_steps_per_s = bench_train / dt_train
        train_ms_per_step = (dt_train / bench_train) * 1000.0

        # Inference timing (B=1)
        if isinstance(agent, FQLAgent):
            for _ in range(warmup_inf):
                _ = agent.select_action_1step(obs_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_inf):
                _ = agent.select_action_1step(obs_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_1step_ms = (time.perf_counter() - t0) / bench_inf * 1000.0

            for _ in range(warmup_inf):
                _ = agent.select_action_10step(obs_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_inf):
                _ = agent.select_action_10step(obs_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_10step_ms = (time.perf_counter() - t0) / bench_inf * 1000.0
            inf_entry = {"infer_1step_ms": inf_1step_ms, "infer_10step_ms": inf_10step_ms}
        else:
            for _ in range(warmup_inf):
                _ = agent.select_action(obs_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_inf):
                _ = agent.select_action(obs_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t0) / bench_inf * 1000.0
            inf_entry = {"infer_ms": inf_ms}

        results[name] = {
            "train_steps_per_s": train_steps_per_s,
            "train_ms_per_step": train_ms_per_step,
            **inf_entry,
        }

    base_ms = results["ReBRAC_H512"]["train_ms_per_step"]
    fql_ms = results["FQL_10StepTeacher_1StepStudent"]["train_ms_per_step"]
    for name, entry in results.items():
        entry["train_ratio_vs_ReBRAC_H512"] = entry["train_ms_per_step"] / base_ms
        entry["train_speedup_vs_FQL"] = fql_ms / entry["train_ms_per_step"]

    # Explicit Basin-AC K=8 breakdown (MDN vs Critic B*K vs Actor B*K)
    bac = BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)
    for _ in range(50):
        bac.update_step(obs, act, rew, nxt, done, update_actor=True, has_next=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_mdn = time.perf_counter()
    for _ in range(300):
        bac.update_mdn(obs, act)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_mdn = (time.perf_counter() - t_mdn) / 300 * 1000.0

    t_crit = time.perf_counter()
    for _ in range(300):
        cl, _ = bac.compute_critic_loss(obs, act, rew, nxt, done, has_next=True)
        bac.opt_critic.zero_grad(set_to_none=True)
        cl.backward()
        bac.opt_critic.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_crit = (time.perf_counter() - t_crit) / 300 * 1000.0

    t_act = time.perf_counter()
    for _ in range(300):
        al, _ = bac.compute_actor_loss(obs)
        bac.opt_actor.zero_grad(set_to_none=True)
        al.backward()
        bac.opt_actor.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_act = (time.perf_counter() - t_act) / 300 * 1000.0

    return {
        "batch_size": batch_size,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "arms": results,
        "basin_ac_k8_breakdown_ms": {
            "mdn_step_ms": ms_mdn,
            "critic_bk_step_ms": ms_crit,
            "actor_bk_step_ms": ms_act,
            "actor_freq2_effective_ms": ms_mdn + ms_crit + 0.5 * ms_act,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--ring-steps", type=int, default=1200)
    parser.add_argument("--branch-steps", type=int, default=2000)
    args = parser.parse_args()

    t_start = time.perf_counter()
    fp32_info = th.enforce_strict_fp32(seed=101, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR101-06 Stage-0a] device={device}, gpu={fp32_info.get('gpu_name')}, tf32={fp32_info['tf32_matmul']}", flush=True)

    # Part 0: 4 Pre-GPU Hard Assertions
    print("[Part 0] Running 4 pre-GPU hard unit assertions (+ Adam dead-head diagnostics)...", flush=True)
    assertions = run_pre_gpu_assertions(device)
    print(f"[Part 0] ALL 4 PASSED: {json.dumps(assertions, indent=2)}", flush=True)

    # Part 1a: Primary 17-Arm + FQL Ring-Basin Crucible (d_a=5, L_Q=50)
    print("[Part 1a] Running 17-Arm + FQL Ring-Basin Crucible (d_a=5, L_Q=50, beta=3.0)...", flush=True)
    ring_main = run_ring_crucible(
        device=device,
        probe_seeds=args.seeds,
        act_dim=5,
        curvature_lq=50.0,
        train_steps=args.ring_steps,
    )
    for k, v in ring_main["arms"].items():
        print(f"  [1a] {k:24s} ret={v['return_pct_mean']:7.2f}% opt={v['opt_mode_rate_pct']:5.1f}% ood_d={v['ood_dist']:.3f} trap={v['ood_trap_rate_pct']:5.1f}%", flush=True)

    # Part 1b: Curvature L_Q in {1, 10, 50} & Dimension d_a in {2, 5, 10} sweep on key comparators
    sweep_arms = [
        "ReBRAC_EqualWC_H2048",
        "IQL_MDN_BestOfK",
        "MDN_2Step_ProxGrad",
        "CFPI_GMM",
        "GEM",
        "Unweighted_BasinAC",
        "BasinAC_Ours",
        "BasinAC_Mahalanobis",
    ]
    print("[Part 1b] Running curvature L_Q={1,10} and dimension d_a={2,10} sweeps...", flush=True)
    ring_sweeps = {
        "d5_lq1": run_ring_crucible(device, args.seeds, act_dim=5, curvature_lq=1.0, arms=sweep_arms, train_steps=args.ring_steps),
        "d5_lq10": run_ring_crucible(device, args.seeds, act_dim=5, curvature_lq=10.0, arms=sweep_arms, train_steps=args.ring_steps),
        "d2_lq50": run_ring_crucible(device, args.seeds, act_dim=2, curvature_lq=50.0, arms=sweep_arms, train_steps=args.ring_steps),
        "d10_lq50": run_ring_crucible(device, args.seeds, act_dim=10, curvature_lq=50.0, arms=sweep_arms, train_steps=args.ring_steps),
    }

    # Part 2: 3-Step Multi-Branching MDP (Bellman Mode Dilution)
    branch_arms = [
        "ReBRAC_H512",
        "ReBRAC_EqualWC_H2048",
        "GMM_BC_ArgmaxQ",
        "IQL_MDN_BestOfK",
        "MDN_2Step_ProxGrad",
        "CFPI_GMM",
        "Naive_MoG_ReBRAC",
        "GEM",
        "LOM",
        "Unweighted_WTA_ReBRAC",
        "Unweighted_BasinAC",
        "BasinAC_SoftP",
        "BasinAC_1Sample",
        "BasinAC_SharedTrunk",
        "BasinAC_Ours",
        "BasinAC_Mahalanobis",
        "FQL_Ref",
    ]
    print("[Part 2] Running 3-Step Multi-Branching MDP (16 parametric arms + FQL)...", flush=True)
    branching = run_branching_mdp_test(device, args.seeds, arms=branch_arms, train_steps=args.branch_steps)
    for k, v in branching["arms"].items():
        print(f"  [2 ] {k:24s} ret={v['return_pct_mean']:7.2f}% brA={v['branch_a_rate_pct']:5.1f}% goodA={v['good_a_rate_pct']:5.1f}% ood={v['ood_rate_pct']:5.1f}%", flush=True)

    # Part 3: Real RTX 4090D Wall-Clock & Throughput Benchmark
    print("[Part 3] Running Real RTX 4090D Wall-Clock & Throughput Benchmark (obs=40, act=5, B=256)...", flush=True)
    wallclock = run_wallclock_benchmark(device, batch_size=256, obs_dim=40, act_dim=5)

    # Stage-0a Gate Evaluation Summary (honest, unedited; P0-2 drops false <=1.25x / >=2.5x wall-clock strawman)
    ours_ring = ring_main["arms"]["BasinAC_Ours"]
    maha_ring = ring_main["arms"]["BasinAC_Mahalanobis"]
    non_ours_ring_comps = {
        k: v["return_pct_mean"]
        for k, v in ring_main["arms"].items()
        if k not in ("BasinAC_Ours", "BasinAC_Mahalanobis", "BasinAC_SoftP", "Unweighted_BasinAC", "BasinAC_1Sample", "FQL_Ref")
    }
    best_ring_comp_name = max(non_ours_ring_comps, key=lambda k: non_ours_ring_comps[k])
    best_ring_comp_ret = non_ours_ring_comps[best_ring_comp_name]
    ring_gain_pp = ours_ring["return_pct_mean"] - best_ring_comp_ret
    maha_ring_gain_pp = maha_ring["return_pct_mean"] - best_ring_comp_ret

    ours_br = branching["arms"]["BasinAC_Ours"]
    maha_br = branching["arms"]["BasinAC_Mahalanobis"]
    br_non_basin_comps = {
        k: v["return_pct_mean"]
        for k, v in branching["arms"].items()
        if k not in ("BasinAC_Ours", "BasinAC_Mahalanobis", "BasinAC_SoftP", "Unweighted_BasinAC")
    }
    best_br_comp_name = max(br_non_basin_comps, key=lambda k: br_non_basin_comps[k])
    best_br_comp_ret = br_non_basin_comps[best_br_comp_name]
    br_gain_pp = ours_br["return_pct_mean"] - best_br_comp_ret
    br_gain_vs_1sample_pp = ours_br["return_pct_mean"] - branching["arms"]["BasinAC_1Sample"]["return_pct_mean"]
    br_gain_vs_fql_pp = ours_br["return_pct_mean"] - branching["arms"]["FQL_Ref"]["return_pct_mean"]
    br_gain_vs_iql_mdn_pp = ours_br["return_pct_mean"] - branching["arms"]["IQL_MDN_BestOfK"]["return_pct_mean"]
    br_gain_vs_2step_prox_pp = ours_br["return_pct_mean"] - branching["arms"]["MDN_2Step_ProxGrad"]["return_pct_mean"]

    wc_k4 = wallclock["arms"]["BasinAC_K4"]
    wc_k8 = wallclock["arms"]["BasinAC_K8"]
    wc_k8_sel = wallclock["arms"]["BasinAC_K8_ModeSelector"]
    wc_fql = wallclock["arms"]["FQL_10StepTeacher_1StepStudent"]

    gate_summary = {
        "assertions_4_of_4_passed": bool(assertions["all_4_passed"]),
        "ring_d5_lq50_ours_hardmask_return_pct": ours_ring["return_pct_mean"],
        "ring_d5_lq50_ours_mahalanobis_return_pct": maha_ring["return_pct_mean"],
        "ring_d5_lq50_softp_return_pct": ring_main["arms"]["BasinAC_SoftP"]["return_pct_mean"],
        "ring_d5_lq50_unweighted_basinac_return_pct": ring_main["arms"]["Unweighted_BasinAC"]["return_pct_mean"],
        "ring_d5_lq50_iql_mdn_return_pct": ring_main["arms"]["IQL_MDN_BestOfK"]["return_pct_mean"],
        "ring_d5_lq50_mdn_2step_prox_return_pct": ring_main["arms"]["MDN_2Step_ProxGrad"]["return_pct_mean"],
        "ring_d5_lq50_strongest_non_basin_comp": best_ring_comp_name,
        "ring_d5_lq50_strongest_non_basin_return_pct": best_ring_comp_ret,
        "ring_d5_lq50_gain_euclid_vs_strongest_non_basin_pp": ring_gain_pp,
        "ring_d5_lq50_gain_maha_vs_strongest_non_basin_pp": maha_ring_gain_pp,
        "ring_d5_lq50_ours_ood_dist": ours_ring["ood_dist"],
        "ring_d5_lq50_maha_ood_dist": maha_ring["ood_dist"],
        "ring_d5_lq50_rebrac2048_ood_dist": ring_main["arms"]["ReBRAC_EqualWC_H2048"]["ood_dist"],
        "branching_ours_hardmask_return_pct": ours_br["return_pct_mean"],
        "branching_ours_mahalanobis_return_pct": maha_br["return_pct_mean"],
        "branching_softp_return_pct": branching["arms"]["BasinAC_SoftP"]["return_pct_mean"],
        "branching_unweighted_basinac_return_pct": branching["arms"]["Unweighted_BasinAC"]["return_pct_mean"],
        "branching_strongest_non_basin_comp": best_br_comp_name,
        "branching_strongest_non_basin_return_pct": best_br_comp_ret,
        "branching_gain_vs_strongest_non_basin_pp": br_gain_pp,
        "branching_gain_vs_1sample_pp": br_gain_vs_1sample_pp,
        "branching_gain_vs_fql_pp": br_gain_vs_fql_pp,
        "branching_gain_vs_iql_mdn_pp": br_gain_vs_iql_mdn_pp,
        "branching_gain_vs_2step_prox_pp": br_gain_vs_2step_prox_pp,
        "wallclock_measured_honest": {
            "rebrac_h512_train_steps_s": wallclock["arms"]["ReBRAC_H512"]["train_steps_per_s"],
            "basinac_k4_train_ratio_vs_rebrac": wc_k4["train_ratio_vs_ReBRAC_H512"],
            "basinac_k8_train_ratio_vs_rebrac": wc_k8["train_ratio_vs_ReBRAC_H512"],
            "basinac_k8_train_speedup_vs_fql": wc_k8["train_speedup_vs_FQL"],
            "basinac_k8_infer_ms": wc_k8["infer_ms"],
            "basinac_k8_mode_selector_infer_ms": wc_k8_sel["infer_ms"],
            "fql_train_steps_s": wc_fql["train_steps_per_s"],
            "fql_1step_distilled_infer_ms": wc_fql["infer_1step_ms"],
            "fql_10step_teacher_infer_ms": wc_fql["infer_10step_ms"],
        },
        "total_elapsed_s": float(time.perf_counter() - t_start),
    }

    payload = {
        "experiment_id": "AR101-06",
        "stage": "stage0a_microscope",
        "hardware_and_precision": fp32_info,
        "probe_seeds": args.seeds,
        "assertions": assertions,
        "part1_ring_main_d5_lq50": ring_main,
        "part1_ring_sweeps": ring_sweeps,
        "part2_branching_3step_mdp": branching,
        "part3_wallclock_rtx4090d": wallclock,
        "gate_summary": gate_summary,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"[DONE] Saved {args.out} (sha256={sha[:16]}...)", flush=True)
    print(f"[GATE SUMMARY]\n{json.dumps(gate_summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
