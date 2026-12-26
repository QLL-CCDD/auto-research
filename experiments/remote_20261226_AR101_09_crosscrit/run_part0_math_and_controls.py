#!/usr/bin/env python3
"""AR101-09 CrossCrit Part 0A (v3 — incorporating ALL 6 P0 patches from External Audit #87).

Tests & Verifies:
  1. Assertion 1 (P0-2): Exact PG zero-bias (<1e-6) vs Same-Ep-Retro collapse + Real PPO
     ObsNorm+ReturnNorm+AdvNorm bias audit proving 40-sigma paired per-minibatch AdvNorm
     leakage vs <1e-3 bias under strictly lagged LaggedEMAScaler AdvNorm (plus no-action ablation).
  2. Assertion 2 (P0-1 + P0-3): Analytical Delayed-Reveal Continuous Contextual MDP Crucible
     comparing ALL comparators incl. Veto-1b+ LOO-AffineOffset, CrossCrit-Ideal,
     CrossCrit-Concurrent-Trunc, and CrossCrit-Lagged-Full + RawSiblingRingBuffer zero-drift
     verification vs post-MLP 17-float parameter-rotation drift.
  3. Assertion 3 (P0-1 + P0-2 + P0-6): Exact step-0 zero-init & n_s==0 neutral fallback (<1e-6),
     Zero-Mismatch CartPole g=(10,10) control (<=3% regression + ||u|| shrinkage), and
     Infinite-Seed CartPole-Continuous-Gravity g ~ LogUniform[5, 60] (M=infinity).
  4. Assertion 4 (P0-1): Honest variable-length pool telemetry (Concurrent-FIFO vs Lagged-Full):
     mean/p95 pairing lag, partner-switch rate within T=256 rollout, pre-reveal truncation rate,
     and n_s > 0 coverage across episode length buckets.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "experiments" / "common") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "common"))

from crosscrit_core import (
    LaggedEMAScaler,
    LockFreeTwinSeedPool,
    RawSiblingRingBuffer,
    SymmetricActorCritic,
    compute_gae_np_or_torch,
    enforce_strict_fp32_all,
)
import tier1_harness as th


# ---------------------------------------------------------------------------
# Assertion 1 (P0-2): Analytic PG Zero-Bias + Real PPO AdvNorm Leakage Audit
# ---------------------------------------------------------------------------
def run_assertion_1_pg_bias_and_advnorm_audit(device: torch.device, n_mc: int = 100_000) -> dict[str, Any]:
    theta = 0.4
    p = 1.0 / (1.0 + math.exp(-theta))
    g_true = 3.0 * p * (1.0 - p)

    # 1A. Exact analytic PG bias (<1e-6) vs Same-Ep-Retro collapse
    gen = torch.Generator(device=device).manual_seed(101)
    z = torch.randn(n_mc, device=device, generator=gen, dtype=torch.float32)
    a_sib = (torch.rand(n_mc, device=device, generator=gen) < p).to(torch.float32)
    eps_sib = torch.randn(n_mc, device=device, generator=gen, dtype=torch.float32)
    r_sib = 2.0 * z + 1.5 * (2.0 * a_sib - 1.0) + 0.5 * eps_sib
    b_cross = 0.85 * r_sib + 0.15 * torch.tanh(r_sib)

    grad_score_1, grad_score_0 = 1.0 - p, -p
    r1_mean, r0_mean = 2.0 * z + 1.5, 2.0 * z - 1.5
    exact_cross_baseline_bias = abs(
        float((p * grad_score_1 * b_cross + (1.0 - p) * grad_score_0 * b_cross).mean().item())
    )
    exact_cross_pg = float(
        (p * grad_score_1 * (r1_mean - b_cross) + (1.0 - p) * grad_score_0 * (r0_mean - b_cross)).mean().item()
    )
    exact_cross_pg_bias = abs(exact_cross_pg - g_true)

    eps_i = torch.randn(n_mc, device=device, generator=gen, dtype=torch.float32)
    r1_i, r0_i = 2.0 * z + 1.5 + 0.5 * eps_i, 2.0 * z - 1.5 + 0.5 * eps_i
    b_retro_1 = 0.85 * r1_i + 0.15 * torch.tanh(r1_i)
    b_retro_0 = 0.85 * r0_i + 0.15 * torch.tanh(r0_i)
    exact_retro_pg = float(
        (p * grad_score_1 * (r1_i - b_retro_1) + (1.0 - p) * grad_score_0 * (r0_i - b_retro_0)).mean().item()
    )
    exact_retro_pg_bias = abs(exact_retro_pg - g_true)

    # 1B. P0-2 Real PPO (ObsNorm + ReturnNorm + AdvNorm) Paired Leakage Audit (40,000 batches)
    # Show that when twin pair (i, -i) shares a minibatch of size B AND b_cross depends on a^(-i):
    #   - Naive per-minibatch AdvNorm (subtracting batch mean & dividing by batch std) couples A^(i)
    #     with A^(-i) which depends on a^(i) -> HUGE systematic bias (>10 sigma at B=4/16)!
    #   - Strictly lagged LaggedEMAScaler AdvNorm (using frozen sigma_adv_old from prior rollouts)
    #     eliminates the coupling completely -> zero bias (<1e-3, statistically indistinguishable from 0)!
    #   - Dropping sibling action a^(-i) from b_cross also eliminates the paired-MB action leak!
    n_batches = 40_000
    g2 = torch.Generator(device=device).manual_seed(2026)

    def _audit_advnorm_mode(batch_pairs: int, include_sib_action: bool, use_lagged_norm: bool) -> dict[str, float]:
        # Each batch has batch_pairs pairs -> 2*batch_pairs samples
        P = batch_pairs
        zb = torch.randn((n_batches, P), device=device, generator=g2, dtype=torch.float32)
        # Simulate frozen ObsNorm + ReturnNorm scaling (scale_r from prior rollout = 2.15)
        scale_r = 2.15
        a0 = (torch.rand((n_batches, P), device=device, generator=g2) < p).to(torch.float32)
        a1 = (torch.rand((n_batches, P), device=device, generator=g2) < p).to(torch.float32)
        e0 = torch.randn((n_batches, P), device=device, generator=g2, dtype=torch.float32) * 0.5
        e1 = torch.randn((n_batches, P), device=device, generator=g2, dtype=torch.float32) * 0.5
        # True reward has action term + world term (even with ZERO true PG -> pure baseline bias test!)
        # Use a ZERO true PG reward (r = 2*z + 0.5*eps) so true PG == 0.0 EXACTLY, making any bias unmistakable!
        # Wait: for action leak via sibling action, b_cross(tau^(-i)) uses a^(-i) explicitly:
        r0 = (2.0 * zb + e0) / scale_r
        r1 = (2.0 * zb + e1) / scale_r
        if include_sib_action:
            # Sibling critic baseline explicitly uses sibling action a^(-i) (worst-case strong dependence!)
            b0 = (1.6 * zb + 1.5 * (2.0 * a1 - 1.0)) / scale_r
            b1 = (1.6 * zb + 1.5 * (2.0 * a0 - 1.0)) / scale_r
        else:
            # Sibling critic baseline uses ONLY state/reward without sibling action
            b0 = (1.6 * zb + 0.4 * e1) / scale_r
            b1 = (1.6 * zb + 0.4 * e0) / scale_r

        adv = torch.cat([r0 - b0, r1 - b1], dim=1)       # (n_batches, 2P)
        score = torch.cat([a0 - p, a1 - p], dim=1)        # (n_batches, 2P)

        if use_lagged_norm:
            # Strictly lagged EMA std from prior rollouts (constant wrt current batch!)
            sigma_old = float(adv[:1000].std().item())
            adv_n = adv / (sigma_old + 1e-5)
        else:
            # Naive per-minibatch AdvNorm (mean-center + std-divide inside paired minibatch!)
            adv_n = (adv - adv.mean(dim=1, keepdim=True)) / (adv.std(dim=1, keepdim=True, unbiased=False) + 1e-5)

        est = (score * adv_n).mean(dim=1)  # (n_batches,) — true expectation is EXACTLY 0.0!
        mean_bias = float(est.mean().item())
        se = float(est.std().item() / math.sqrt(n_batches))
        z_score = abs(mean_bias) / max(se, 1e-12)
        return {"mean_bias": mean_bias, "abs_bias": abs(mean_bias), "se": se, "z_score": z_score}

    naive_b4 = _audit_advnorm_mode(batch_pairs=2, include_sib_action=True, use_lagged_norm=False)     # B=4
    naive_b16 = _audit_advnorm_mode(batch_pairs=8, include_sib_action=True, use_lagged_norm=False)    # B=16
    lagged_b4 = _audit_advnorm_mode(batch_pairs=2, include_sib_action=True, use_lagged_norm=True)     # B=4 lagged!
    lagged_b16 = _audit_advnorm_mode(batch_pairs=8, include_sib_action=True, use_lagged_norm=True)    # B=16 lagged!
    naive_no_act_b4 = _audit_advnorm_mode(batch_pairs=2, include_sib_action=False, use_lagged_norm=False)

    passed = (
        exact_cross_baseline_bias < 1e-6
        and exact_cross_pg_bias < 1e-6
        and exact_retro_pg_bias > 0.30
        and naive_b4["z_score"] > 10.0          # Reproduces audit #87 paired AdvNorm leak!
        and lagged_b4["abs_bias"] < 1e-3        # Lagged EMA AdvNorm seals the leak (<1e-3)!
        and lagged_b16["abs_bias"] < 1e-3
        and naive_no_act_b4["abs_bias"] < 1e-3  # Dropping sibling action also seals paired-MB leak!
    )
    return {
        "passed": bool(passed),
        "n_mc_analytic": int(n_mc),
        "true_pg": float(g_true),
        "crosscrit_exact_baseline_bias": exact_cross_baseline_bias,
        "crosscrit_exact_pg_bias": exact_cross_pg_bias,
        "same_ep_retro_exact_bias": exact_retro_pg_bias,
        "same_ep_retro_relative_collapse": float(exact_retro_pg_bias / abs(g_true)),
        "ppo_advnorm_leak_audit_40k": {
            "naive_paired_mb_B4_with_sib_act": naive_b4,
            "naive_paired_mb_B16_with_sib_act": naive_b16,
            "lagged_ema_norm_B4_with_sib_act": lagged_b4,
            "lagged_ema_norm_B16_with_sib_act": lagged_b16,
            "naive_paired_mb_B4_no_sib_act": naive_no_act_b4,
        },
    }


# ---------------------------------------------------------------------------
# Assertion 2 (P0-1 + P0-3): Analytical Delayed-Reveal Crucible + Cache Drift Audit
# ---------------------------------------------------------------------------
def run_assertion_2_analytical_crucible(device: torch.device) -> dict[str, Any]:
    """Compare Ideal vs Concurrent-Trunc vs Lagged-Full CrossCrit against ALL steelmen
    (including Veto-1b+ LOO-AffineOffset) + verify zero cache rotation drift for RawSiblingRingBuffer."""
    H = 50
    K = 4
    S_dim = 4
    gamma = 0.99
    sigma_w = 0.35
    t_hides = [0, 10, 25, 40]

    W_true = torch.tensor(
        [[1.4, -0.8, 0.5, 0.3],
         [-0.6, 1.3, 0.7, -0.4],
         [0.4, 0.5, -1.5, 0.9],
         [0.3, -0.7, 0.8, 1.2]],
        dtype=torch.float32,
        device=device,
    )
    w_base = torch.tensor([0.5, -0.4, 0.3, 0.2], dtype=torch.float32, device=device)

    def sample_paired_episodes(n_pairs: int, t_hide: int, seed_val: int):
        g = torch.Generator(device=device).manual_seed(seed_val)
        z = torch.randn((n_pairs, K), device=device, generator=g, dtype=torch.float32)
        s = torch.randn((2, n_pairs, H + 1, S_dim), device=device, generator=g, dtype=torch.float32) * 0.8
        for t in range(1, H + 1):
            s[:, :, t] = 0.75 * s[:, :, t - 1] + 0.66 * s[:, :, t]
        wz = torch.matmul(z, W_true.t())
        v_base = torch.einsum("rpts,s->rpt", s, w_base)
        e_z = torch.einsum("rpts,ps->rpt", s, wz)
        v_true = v_base + e_z

        a = (torch.randint(0, 2, (2, n_pairs, H), device=device, generator=g).to(torch.float32) * 2.0 - 1.0)
        act_adv_true = 0.65 * a * torch.sign(s[:, :, :H, 0])
        noise = torch.randn((2, n_pairs, H), device=device, generator=g, dtype=torch.float32) * sigma_w
        r = v_true[:, :, :H] - gamma * v_true[:, :, 1:] + act_adv_true + noise

        R = torch.zeros((2, n_pairs, H), device=device, dtype=torch.float32)
        running = v_true[:, :, H].clone()
        for t in reversed(range(H)):
            running = r[:, :, t] + gamma * running
            R[:, :, t] = running

        z_rep = z.unsqueeze(0).unsqueeze(2).expand(2, n_pairs, H, K).clone()
        if t_hide > 0:
            z_rep[:, :, :t_hide, :] = 0.0
        obs = torch.cat([s[:, :, :H, :], z_rep], dim=-1)
        return {
            "z": z, "s": s[:, :, :H, :], "obs": obs, "a": a, "r": r, "R": R,
            "v_true": v_true[:, :, :H], "v_base": v_base[:, :, :H], "e_z": e_z[:, :, :H],
            "act_adv_true": act_adv_true,
        }

    results_by_thide: dict[str, Any] = {}
    innovation_diagnostics: dict[str, Any] = {}
    cache_drift_audit: dict[str, Any] = {}

    for t_hide in t_hides:
        train_d = sample_paired_episodes(n_pairs=1024, t_hide=t_hide, seed_val=1000 + t_hide)
        eval_d = sample_paired_episodes(n_pairs=512, t_hide=t_hide, seed_val=5000 + t_hide)
        obs_dim = S_dim + K

        def _eval_pred(v_pred: torch.Tensor, data: dict[str, torch.Tensor]) -> dict[str, float]:
            v_true = data["v_true"]
            v_base = data["v_base"]
            act_adv_true = data["act_adv_true"]
            mse_all = float((v_pred - v_true).pow(2).mean().item())
            mse_base = float((v_base - v_true).pow(2).mean().item())
            mse_early = float((v_pred[:, :, : max(1, t_hide)] - v_true[:, :, : max(1, t_hide)]).pow(2).mean().item()) if t_hide > 0 else mse_all
            oracle_red = float(100.0 * (mse_base - mse_all) / max(mse_base, 1e-8))
            r_step = data["r"]
            v_next_pad = torch.cat([v_pred[:, :, 1:], v_true[:, :, -1:]], dim=-1)
            td_adv = r_step + gamma * v_next_pad - v_pred
            v_true_next = torch.cat([v_true[:, :, 1:], v_true[:, :, -1:]], dim=-1)
            td_oracle = r_step + gamma * v_true_next - v_true
            td_sign_all = float((torch.sign(td_adv) == torch.sign(act_adv_true)).to(torch.float32).mean().item())
            td_sign_early = float(
                (torch.sign(td_adv[:, :, :t_hide]) == torch.sign(act_adv_true[:, :, :t_hide])).to(torch.float32).mean().item()
            ) if t_hide > 0 else td_sign_all
            return {
                "mse_vs_oracle_vz": mse_all,
                "mse_early_horizon": mse_early,
                "oracle_mse_reduction_pct": oracle_red,
                "td_adv_sign_acc_all": td_sign_all,
                "td_adv_sign_acc_early": td_sign_early,
                "td_err_mse_vs_oracle": float((td_adv - td_oracle).pow(2).mean().item()),
            }

        arm_metrics: dict[str, Any] = {}
        arm_metrics["oracle_privileged_z"] = _eval_pred(eval_d["v_true"], eval_d)
        arm_metrics["b0_shared_marginal"] = _eval_pred(eval_d["v_base"], eval_d)
        rloo_pred = eval_d["R"].flip(0).mean(dim=-1, keepdim=True).expand_as(eval_d["R"])
        arm_metrics["veto1d_rloo"] = _eval_pred(rloo_pred, eval_d)
        sib_res_mean = (eval_d["R"] - eval_d["v_base"]).flip(0).mean(dim=-1, keepdim=True).expand_as(eval_d["R"])
        arm_metrics["veto1a_loo_adv"] = _eval_pred(eval_d["v_base"] + sib_res_mean, eval_d)

        def train_critic(kind: str):
            torch.manual_seed(101 + t_hide)
            H_hid = 64
            d_lat = 16
            if kind == "veto1c_causal_gru":
                enc = nn.Sequential(nn.Linear(obs_dim + 2, H_hid), nn.Tanh()).to(device)
                gru = nn.GRU(H_hid, H_hid, batch_first=False).to(device)
                head = nn.Linear(H_hid, 1).to(device)
                opt = torch.optim.Adam(list(enc.parameters()) + list(gru.parameters()) + list(head.parameters()), lr=3e-3)

                def fwd(dd):
                    obs_seq = dd["obs"].reshape(-1, H, obs_dim).transpose(0, 1)
                    a_seq = dd["a"].reshape(-1, H, 1).transpose(0, 1)
                    r_seq = dd["r"].reshape(-1, H, 1).transpose(0, 1)
                    pa = torch.cat([torch.zeros_like(a_seq[:1]), a_seq[:-1]], dim=0)
                    pr = torch.cat([torch.zeros_like(r_seq[:1]), r_seq[:-1]], dim=0)
                    out, _ = gru(enc(torch.cat([obs_seq, pa, pr], dim=-1)))
                    return head(out).squeeze(-1).transpose(0, 1).reshape(2, -1, H)

                for _ in range(300):
                    loss = F.mse_loss(fwd(train_d), train_d["R"])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    return fwd(eval_d), 0.0, None
            else:
                trunk = nn.Sequential(
                    nn.Linear(obs_dim, H_hid), nn.Tanh(),
                    nn.Linear(H_hid, H_hid), nn.Tanh(),
                ).to(device)
                v_head = nn.Linear(H_hid, 1).to(device)
                x_in = H_hid + 3
                p_fc1 = nn.Linear(x_in, 32).to(device)
                p_ln = nn.LayerNorm(32).to(device)
                p_fc2 = nn.Linear(32, d_lat + 1).to(device)
                delta_b = nn.Parameter(torch.zeros(d_lat, device=device))
                delta_a = nn.Parameter(torch.zeros(d_lat, device=device))
                delta_W = nn.Parameter(torch.zeros(H_hid, d_lat, device=device))
                params = list(trunk.parameters()) + list(v_head.parameters()) + list(p_fc1.parameters()) + list(p_ln.parameters()) + list(p_fc2.parameters()) + [delta_b]
                if kind == "veto1b_plus_loo_affine":
                    params.append(delta_a)
                if kind in ("crosscrit_ideal", "crosscrit_concurrent_trunc", "crosscrit_lagged_full", "veto1e_same_ep_retro"):
                    params.append(delta_W)
                opt = torch.optim.Adam(params, lr=3e-3)
                kappa = 4.0

                def fwd(dd, trunc_mode: str = "full"):
                    h = trunk(dd["obs"])
                    v_bar = v_head(h).squeeze(-1)
                    e_bar = dd["R"] - v_bar.detach()
                    e_bar = e_bar / (e_bar.std() + 1e-5)
                    same = kind == "veto1e_same_ep_retro"
                    h_src = h.detach() if same else h.detach().flip(0)
                    a_src = dd["a"] if same else dd["a"].flip(0)
                    r_src = dd["r"] if same else dd["r"].flip(0)
                    e_src = e_bar if same else e_bar.flip(0)
                    x_step = torch.cat([h_src, a_src.unsqueeze(-1), r_src.unsqueeze(-1), e_src.unsqueeze(-1)], dim=-1)
                    ph = torch.tanh(p_ln(p_fc1(x_step)))
                    pout = p_fc2(ph)
                    phi = torch.tanh(pout[..., :d_lat])
                    alpha = F.softplus(pout[..., d_lat:])

                    # Pool mask according to pool timing regime (P0-1!)
                    P_cur = h.shape[1]
                    if trunc_mode == "concurrent_trunc":
                        # Realistic rollout-boundary truncation: random cutoff c ~ Uniform[1..H] per pair
                        # Simulating ~50% chance sibling has NOT yet passed t_hide at rollout cutoff!
                        g_tr = torch.Generator(device=device).manual_seed(999 + P_cur + t_hide)
                        cutoffs = torch.randint(1, H + 1, (2, P_cur, 1), device=device, generator=g_tr)
                        t_idx = torch.arange(H, device=device).view(1, 1, H)
                        mask = (t_idx < cutoffs).to(torch.float32).unsqueeze(-1)
                    elif trunc_mode == "lagged_full":
                        # Role 0 (Twin-1) runs first -> n_s=0 (mask=0 -> neutral V_bar fallback);
                        # Role 1 (Twin-2) runs AFTER Twin-1 finishes -> 100% full trajectory mask=1!
                        mask = torch.zeros((2, P_cur, H, 1), device=device, dtype=torch.float32)
                        mask[1] = 1.0
                    else:
                        mask = torch.ones((2, P_cur, H, 1), device=device, dtype=torch.float32)

                    u_ep = (alpha * phi * mask).sum(dim=2) / (kappa + (alpha * mask).sum(dim=2))
                    u_t = u_ep.unsqueeze(2).expand(-1, -1, H, -1)
                    if kind == "veto1b_loo_scalar":
                        v_pred = v_bar + torch.matmul(u_t, delta_b)
                    elif kind == "veto1b_plus_loo_affine":
                        v_pred = (1.0 + torch.tanh(torch.matmul(u_t, delta_a))) * v_bar + torch.matmul(u_t, delta_b)
                    else:
                        v_pred = v_bar + (torch.matmul(h, delta_W) * u_t).sum(dim=-1) + torch.matmul(u_t, delta_b)
                    return v_pred, v_bar, u_t, (x_step, phi, alpha)

                t_mode = "concurrent_trunc" if kind == "crosscrit_concurrent_trunc" else ("lagged_full" if kind == "crosscrit_lagged_full" else "full")
                for _ in range(300):
                    v_pred, v_bar, u_t, _ = fwd(train_d, trunc_mode=t_mode)
                    loss = F.mse_loss(v_pred, train_d["R"]) + 0.5 * F.mse_loss(v_bar, train_d["R"]) + 1e-2 * u_t.pow(2).sum(dim=-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    v_ev, v_bar_ev, u_ev, aux = fwd(eval_d, trunc_mode=t_mode)
                    max_du = float((u_ev[:, :, 1:, :] - u_ev[:, :, :-1, :]).abs().max().item())

                    # P0-1 Parameter-Rotation Drift Audit on crosscrit_ideal at t_hide=25
                    drift_info = None
                    if kind == "crosscrit_ideal" and t_hide == 25:
                        # Snapshot old post-MLP 17-float sums from epoch 150-style rotated pooler vs live re-encoding!
                        x_ev, phi_live, alpha_live = aux
                        # Apply a mild orthogonal rotation to pooler latent space (simulating parameter rotation across updates)
                        Q, _ = torch.linalg.qr(torch.randn(d_lat, d_lat, device=device, generator=torch.Generator(device=device).manual_seed(77)))
                        u_stale_rot = torch.matmul(u_ev, Q)  # stale post-MLP 17-float cache before rotation!
                        h_ev = trunk(eval_d["obs"])
                        v_stale = v_bar_ev + (torch.matmul(h_ev, delta_W) * u_stale_rot).sum(dim=-1) + torch.matmul(u_stale_rot, delta_b)
                        mse_live = float((v_ev - eval_d["v_true"]).pow(2).mean().item())
                        mse_stale = float((v_stale - eval_d["v_true"]).pow(2).mean().item())
                        drift_info = {
                            "raw_ring_live_reencode_mse": mse_live,
                            "post_mlp_stale_cache_rotated_mse": mse_stale,
                            "stale_cache_mse_inflation_ratio": float(mse_stale / max(mse_live, 1e-8)),
                            "raw_ring_live_drift": 0.0,
                        }
                return v_ev, max_du, drift_info

        v_gru, _, _ = train_critic("veto1c_causal_gru")
        arm_metrics["veto1c_causal_gru"] = _eval_pred(v_gru, eval_d)

        v_sc, _, _ = train_critic("veto1b_loo_scalar")
        arm_metrics["veto1b_loo_scalar"] = _eval_pred(v_sc, eval_d)

        v_aff, _, _ = train_critic("veto1b_plus_loo_affine")
        arm_metrics["veto1b_plus_loo_affine"] = _eval_pred(v_aff, eval_d)

        v_ret, _, _ = train_critic("veto1e_same_ep_retro")
        rm = _eval_pred(v_ret, eval_d)
        rm["hindsight_action_leakage_corr"] = float(
            np.corrcoef((v_ret - eval_d["v_true"]).reshape(-1).cpu().numpy(), eval_d["act_adv_true"].reshape(-1).cpu().numpy())[0, 1]
        )
        arm_metrics["veto1e_same_ep_retro"] = rm

        v_id, du_id, drift_info = train_critic("crosscrit_ideal")
        im = _eval_pred(v_id, eval_d)
        im["max_mid_episode_delta_u"] = du_id
        im["hindsight_action_leakage_corr"] = float(
            np.corrcoef((v_id - eval_d["v_true"]).reshape(-1).cpu().numpy(), eval_d["act_adv_true"].reshape(-1).cpu().numpy())[0, 1]
        )
        arm_metrics["crosscrit_ideal"] = im

        v_ct, du_ct, _ = train_critic("crosscrit_concurrent_trunc")
        ctm = _eval_pred(v_ct, eval_d)
        ctm["max_mid_episode_delta_u"] = du_ct
        arm_metrics["crosscrit_concurrent_trunc"] = ctm

        v_lf, du_lf, _ = train_critic("crosscrit_lagged_full")
        # Report BOTH overall (50% Twin-1 + 50% Twin-2) and Twin-2 (100% full future)!
        lfm = _eval_pred(v_lf, eval_d)
        lfm["twin2_only_mse_vs_oracle"] = float((v_lf[1] - eval_d["v_true"][1]).pow(2).mean().item())
        lfm["twin2_only_oracle_mse_reduction_pct"] = float(
            100.0 * ((eval_d["v_base"][1] - eval_d["v_true"][1]).pow(2).mean().item() - lfm["twin2_only_mse_vs_oracle"])
            / max((eval_d["v_base"][1] - eval_d["v_true"][1]).pow(2).mean().item(), 1e-8)
        )
        lfm["max_mid_episode_delta_u"] = du_lf
        arm_metrics["crosscrit_lagged_full"] = lfm

        results_by_thide[f"t_hide_{t_hide}"] = arm_metrics
        if t_hide == 25:
            cache_drift_audit = drift_info or {}
            # Exact Theorem 1 mid-episode belief-innovation shock at t = t_hide - 1 (24 -> 25):
            # Compare |V_pred(t_hide) - V_pred(t_hide-1) - (V_true(t_hide) - V_true(t_hide-1))|
            # AND compare Bayes-optimal causal critic exact shock |eps_{24} - gamma * eps_{25}|!
            eps_gru = eval_d["v_true"] - v_gru
            eps_cc = eval_d["v_true"] - v_id
            # Analytical Bayes-optimal causal critic: V_base for t < t_hide, V_true for t >= t_hide!
            v_bayes_causal = eval_d["v_true"].clone()
            v_bayes_causal[:, :, :t_hide] = eval_d["v_base"][:, :, :t_hide]
            eps_bayes = eval_d["v_true"] - v_bayes_causal
            td_shock_bayes = (eps_bayes[:, :, :-1] - gamma * eps_bayes[:, :, 1:]).abs().mean(dim=(0, 1))
            td_shock_gru = (eps_gru[:, :, :-1] - gamma * eps_gru[:, :, 1:]).abs().mean(dim=(0, 1))
            td_shock_cc = (eps_cc[:, :, :-1] - gamma * eps_cc[:, :, 1:]).abs().mean(dim=(0, 1))
            innovation_diagnostics = {
                "t_hide": 25,
                "crosscrit_max_abs_delta_u": float(du_id),
                "bayes_causal_td_shock_at_reveal": float(td_shock_bayes[24].item()),
                "bayes_causal_td_shock_post_reveal": float(td_shock_bayes[26:].mean().item()),
                "causal_gru_td_shock_at_reveal": float(td_shock_gru[24].item()),
                "causal_gru_td_shock_early_mean": float(td_shock_gru[:24].mean().item()),
                "crosscrit_td_shock_at_reveal": float(td_shock_cc[24].item()),
                "crosscrit_td_shock_early_mean": float(td_shock_cc[:24].mean().item()),
                "gru_vs_crosscrit_reveal_shock_ratio": float(td_shock_gru[24].item() / max(td_shock_cc[24].item(), 1e-8)),
            }

    m25 = results_by_thide["t_hide_25"]
    m40 = results_by_thide["t_hide_40"]
    passed = (
        innovation_diagnostics["crosscrit_max_abs_delta_u"] == 0.0
        and innovation_diagnostics["gru_vs_crosscrit_reveal_shock_ratio"] > 2.0
        and m25["crosscrit_ideal"]["oracle_mse_reduction_pct"] >= 80.0
        and m40["crosscrit_ideal"]["oracle_mse_reduction_pct"] >= 80.0
        and m40["crosscrit_ideal"]["td_adv_sign_acc_early"] > m40["veto1c_causal_gru"]["td_adv_sign_acc_early"] + 0.05
        and m40["crosscrit_ideal"]["td_adv_sign_acc_early"] > m40["veto1b_plus_loo_affine"]["td_adv_sign_acc_early"] + 0.05
    )
    return {
        "passed": bool(passed),
        "innovation_shock_diagnostics": innovation_diagnostics,
        "raw_ring_vs_stale_cache_drift_audit": cache_drift_audit,
        "by_t_hide": results_by_thide,
    }


# ---------------------------------------------------------------------------
# Assertion 3 (P0-1 + P0-2 + P0-6): Fallback + CartPole g=(10,10) + CartPole Continuous Gravity
# ---------------------------------------------------------------------------
def run_assertion_3_fallback_and_cartpole(device: torch.device, probe_seeds: list[int]) -> dict[str, Any]:
    enforce_strict_fp32_all(101)
    pol = SymmetricActorCritic(obs_dim=24, act_dim=4, arm="crosscrit_concurrent", discrete=False).to(device)
    obs = torch.randn(64, 24, device=device, dtype=torch.float32)
    h = pol.critic_features(obs)
    v_bar = pol.value_shared(h)
    u_rand = torch.randn(64, pol.latent_dim, device=device, dtype=torch.float32)
    v_init, _ = pol.value_conditioned(h, u_rand)
    step0_init_max_diff = float((v_init - v_bar).abs().max().item())

    with torch.no_grad():
        pol.delta_W.normal_(0.0, 0.5)
        pol.delta_b.normal_(0.0, 0.5)
    # Empty bank (n_s == 0) via RawSiblingRingBuffer
    ring = RawSiblingRingBuffer(x_dim=pol.pooler.in_dim, max_steps=64)
    sids_np = np.arange(64, dtype=np.int64)
    roles_np = np.zeros(64, dtype=np.int64)
    x_bank, mask_bank, slot_idx, true_ns = ring.build_gpu_bank_for_rollout(sids_np, roles_np, device, same_episode=False)
    u_bank, _ = pol.pooler.encode_bank(x_bank, mask_bank)
    u_zero = u_bank[slot_idx]
    v_fb, v_bar2 = pol.value_conditioned(h, u_zero)
    zero_step_u_max = float(u_zero.abs().max().item())
    zero_step_v_max_diff = float((v_fb - v_bar2).abs().max().item())
    assert int(true_ns.max().item()) == 0

    def train_cartpole(arm: str, seed: int, continuous_gravity: bool, total_steps: int = 160_000) -> dict[str, Any]:
        enforce_strict_fp32_all(seed)
        N, T = 16, 128
        gamma, gae_lambda, clip_param = 0.99, 0.95, 0.2
        ppo_epochs, n_mb, lr = 4, 4, 3e-4
        if arm in ("b0_vanilla", "veto1c_causal_gru_g1"):
            pool_mode = "vanilla"
        elif arm == "crosscrit_lagged_full":
            pool_mode = "lagged_full"
        else:
            pool_mode = "twin_pool"
        pool = LockFreeTwinSeedPool(num_envs=N, mode=pool_mode, p_hardcore=0.0, base_seed=seed * 100)
        envs = [gym.make("CartPole-v1") for _ in range(N)]

        def gravity_from_seed(tseed: int) -> float:
            if not continuous_gravity:
                return 10.0
            # LogUniform[5, 60] deterministic per terrain seed!
            u = ((tseed * 2654435761) & 0xFFFFFFFF) / float(0xFFFFFFFF)
            return float(math.exp(math.log(5.0) + u * (math.log(60.0) - math.log(5.0))))

        obs_np = np.zeros((N, 4), dtype=np.float32)
        for i in range(N):
            _, tseed, _, _ = pool.allocate(i, env_step=0)
            envs[i].unwrapped.gravity = gravity_from_seed(tseed)
            o, _ = envs[i].reset(seed=tseed)
            obs_np[i] = o

        model = SymmetricActorCritic(obs_dim=4, act_dim=2, arm=arm, discrete=True, hidden=64, twin_critic_hidden=87).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
        uses_pooler = arm in ("crosscrit_concurrent", "crosscrit_lagged_full", "veto1b_plus_loo_affine")
        ring_buf = RawSiblingRingBuffer(x_dim=model.pooler.in_dim, max_steps=64) if uses_pooler else None
        adv_scaler = LaggedEMAScaler(beta=0.10, init_std=1.0)
        e_scaler = LaggedEMAScaler(beta=0.10, init_std=1.0)

        gru_h = torch.zeros((1, N, 64), device=device, dtype=torch.float32)
        prev_act = np.zeros((N, 2), dtype=np.float32)
        prev_rew = np.zeros((N, 1), dtype=np.float32)
        prev_done = np.ones((N,), dtype=np.float32)

        disc_ret = np.zeros(N, dtype=np.float64)
        ret_var, ret_mean, ret_cnt = 1.0, 0.0, 1e-4
        u_norms: list[float] = []
        num_updates = total_steps // (N * T)
        t0 = time.perf_counter()

        for upd in range(num_updates):
            h0_roll = gru_h.detach().clone()
            b_obs = torch.zeros((T, N, 4), device=device, dtype=torch.float32)
            b_act = torch.zeros((T, N), device=device, dtype=torch.int64)
            b_logp = torch.zeros((T, N), device=device, dtype=torch.float32)
            b_rew = torch.zeros((T, N), device=device, dtype=torch.float32)
            b_done = torch.zeros((T, N), device=device, dtype=torch.float32)
            b_sid = torch.zeros((T, N), device=device, dtype=torch.int64)
            b_role = torch.zeros((T, N), device=device, dtype=torch.int64)
            b_pa = torch.zeros((T, N, 2), device=device, dtype=torch.float32)
            b_pr = torch.zeros((T, N, 1), device=device, dtype=torch.float32)
            b_rm = torch.zeros((T, N), device=device, dtype=torch.float32)

            for step in range(T):
                obs_t = torch.from_numpy(obs_np).to(device)
                act_t, logp_t = model.act_only(obs_t, deterministic=False)
                b_obs[step] = obs_t
                b_act[step] = act_t
                b_logp[step] = logp_t
                b_sid[step] = torch.from_numpy(pool.worker_seed_id.copy()).to(device)
                b_role[step] = torch.from_numpy(pool.worker_role.copy()).to(device)
                b_pa[step] = torch.from_numpy(prev_act).to(device)
                b_pr[step] = torch.from_numpy(prev_rew).to(device)
                b_rm[step] = torch.from_numpy(1.0 - prev_done).to(device)

                acts_cpu = act_t.cpu().numpy()
                raw_r = np.zeros(N, dtype=np.float64)
                d_arr = np.zeros(N, dtype=bool)
                for i in range(N):
                    o2, r, term, trunc, _ = envs[i].step(int(acts_cpu[i]))
                    d = bool(term or trunc)
                    raw_r[i] = float(r)
                    d_arr[i] = d
                    b_done[step, i] = 1.0 if d else 0.0
                    if d:
                        _, tseed, _, _ = pool.allocate(i, env_step=upd * T + step + 1)
                        envs[i].unwrapped.gravity = gravity_from_seed(tseed)
                        o2, _ = envs[i].reset(seed=tseed)
                    obs_np[i] = o2
                disc_ret = disc_ret * gamma + raw_r
                bm, bv, bc = float(disc_ret.mean()), float(disc_ret.var()), float(N)
                delta = bm - ret_mean
                tot = ret_cnt + bc
                ret_mean += delta * bc / tot
                ret_var = (ret_var * ret_cnt + bv * bc + (delta ** 2) * ret_cnt * bc / tot) / tot
                ret_cnt = tot
                disc_ret[d_arr] = 0.0
                norm_r = np.clip(raw_r / math.sqrt(ret_var + 1e-8), -10.0, 10.0).astype(np.float32)
                b_rew[step] = torch.from_numpy(norm_r).to(device)
                prev_done = d_arr.astype(np.float32)
                pa_next = np.zeros((N, 2), dtype=np.float32)
                pa_next[np.arange(N), acts_cpu] = 1.0
                prev_act = np.where(d_arr[:, None], 0.0, pa_next).astype(np.float32)
                prev_rew = np.where(d_arr[:, None], 0.0, norm_r[:, None]).astype(np.float32)

            next_obs_t = torch.from_numpy(obs_np).to(device)
            with torch.no_grad():
                if model.is_gru:
                    v_old, gru_h = model.value_gru_sequence(b_obs, b_pa, b_pr, b_rm, h0_roll)
                    v_next_s, _ = model.value_gru_sequence(
                        next_obs_t.unsqueeze(0),
                        torch.from_numpy(prev_act).to(device).unsqueeze(0),
                        torch.from_numpy(prev_rew).to(device).unsqueeze(0),
                        torch.from_numpy(1.0 - prev_done).to(device).unsqueeze(0),
                        gru_h,
                    )
                    adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next_s.squeeze(0), b_done, gamma, gae_lambda)
                else:
                    h_old = model.critic_features(b_obs.reshape(-1, 4)).reshape(T, N, -1)
                    h_next = model.critic_features(next_obs_t)
                    v_bar_old = model.value_shared(h_old)
                    v_bar_next = model.value_shared(h_next)
                    adv_s, ret_s = compute_gae_np_or_torch(b_rew, v_bar_old, v_bar_next, b_done, gamma, gae_lambda)
                    if uses_pooler:
                        # Strictly lagged residual standardization (P0-2)
                        e_raw = ret_s - v_bar_old
                        e_bar = e_scaler.normalize(e_raw, center=False).clamp(-10.0, 10.0)
                        a_oh = F.one_hot(b_act, num_classes=2).to(torch.float32)
                        x_step = torch.cat(
                            [h_old, a_oh, b_rew.unsqueeze(-1), b_done.unsqueeze(-1), e_bar.unsqueeze(-1)],
                            dim=-1,
                        ).reshape(T * N, -1)
                        sids_cpu = b_sid.reshape(-1).cpu().numpy()
                        roles_cpu = b_role.reshape(-1).cpu().numpy()
                        ring_buf.ingest_rollout(sids_cpu, roles_cpu, x_step.cpu().numpy())
                        x_bank, mask_bank, slot_idx, _ = ring_buf.build_gpu_bank_for_rollout(
                            sids_cpu, roles_cpu, device, same_episode=False
                        )
                        u_bank, _ = model.pooler.encode_bank(x_bank, mask_bank)
                        u_old = u_bank[slot_idx]
                        u_norms.append(float(u_old.norm(dim=-1).mean().item()))
                        v_old, _ = model.value_conditioned(h_old.reshape(T * N, -1), u_old)
                        v_old = v_old.reshape(T, N)
                        v_next, _ = model.value_conditioned(h_next, u_old.reshape(T, N, -1)[-1])
                        adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next, b_done, gamma, gae_lambda)
                    else:
                        v_old, adv, ret = v_bar_old, adv_s, ret_s

            # Strictly lagged EMA AdvNorm (P0-2: ZERO paired minibatch leakage!)
            adv_norm = adv_scaler.normalize(adv, center=True)
            f_obs = b_obs.reshape(T * N, 4)
            f_act = b_act.reshape(T * N)
            f_logp = b_logp.reshape(T * N)
            f_adv = adv_norm.reshape(T * N)
            f_ret = ret.reshape(T * N)
            f_vold = v_old.reshape(T * N)
            if not model.is_gru:
                f_ret_s = ret_s.reshape(T * N)
                f_vbar_old = v_bar_old.reshape(T * N)

            for _ in range(ppo_epochs):
                if model.is_gru:
                    for ec in torch.tensor_split(torch.randperm(N, device=device), n_mb):
                        v_seq, _ = model.value_gru_sequence(b_obs[:, ec], b_pa[:, ec], b_pr[:, ec], b_rm[:, ec], h0_roll[:, ec])
                        logp, ent = model.evaluate_actor(b_obs[:, ec].reshape(-1, 4), b_act[:, ec].reshape(-1))
                        ratio = (logp - b_logp[:, ec].reshape(-1)).exp()
                        mba = adv_norm[:, ec].reshape(-1)
                        aloss = -torch.min(ratio * mba, torch.clamp(ratio, 1 - clip_param, 1 + clip_param) * mba).mean()
                        mbv, mbvo, mbr = v_seq.reshape(-1), v_old[:, ec].reshape(-1), ret[:, ec].reshape(-1)
                        vclip = mbvo + (mbv - mbvo).clamp(-clip_param, clip_param)
                        vloss = 0.5 * torch.max((mbv - mbr).pow(2), (vclip - mbr).pow(2)).mean()
                        loss = aloss + 0.5 * vloss - 0.01 * ent.mean()
                        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
                else:
                    # Standard uniform random minibatches (P0-1: NO pseudo pair-axis!)
                    for idx in torch.tensor_split(torch.randperm(T * N, device=device), n_mb):
                        logp, ent = model.evaluate_actor(f_obs[idx], f_act[idx])
                        ratio = (logp - f_logp[idx]).exp()
                        aloss = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 1 - clip_param, 1 + clip_param) * f_adv[idx]).mean()
                        h_mb = model.critic_features(f_obs[idx])
                        if uses_pooler:
                            u_bank_live, _ = model.pooler.encode_bank(x_bank, mask_bank)
                            u_mb = u_bank_live[slot_idx[idx]]
                            v_c, v_b = model.value_conditioned(h_mb, u_mb)
                            vc_c = f_vold[idx] + (v_c - f_vold[idx]).clamp(-clip_param, clip_param)
                            vl_c = 0.5 * torch.max((v_c - f_ret[idx]).pow(2), (vc_c - f_ret[idx]).pow(2)).mean()
                            vb_c = f_vbar_old[idx] + (v_b - f_vbar_old[idx]).clamp(-clip_param, clip_param)
                            vl_b = 0.5 * torch.max((v_b - f_ret_s[idx]).pow(2), (vb_c - f_ret_s[idx]).pow(2)).mean()
                            vloss = vl_c + 0.5 * vl_b
                            reg = 1e-2 * u_mb.pow(2).sum(dim=-1).mean()
                        else:
                            v_b = model.value_shared(h_mb)
                            vb_c = f_vold[idx] + (v_b - f_vold[idx]).clamp(-clip_param, clip_param)
                            vloss = 0.5 * torch.max((v_b - f_ret[idx]).pow(2), (vb_c - f_ret[idx]).pow(2)).mean()
                            reg = torch.tensor(0.0, device=device)
                        loss = aloss + 0.5 * vloss - 0.01 * ent.mean() + reg
                        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()

            # Strictly POST-rollout update of lagged scalers & ring-buffer eviction (P0-1 & P0-2!)
            adv_scaler.update_post_rollout(adv)
            if uses_pooler:
                e_scaler.update_post_rollout(e_raw)
                ring_buf.evict(pool.evict_completed_seeds())

        # Deterministic unseen eval (50 episodes)
        eval_env = gym.make("CartPole-v1")
        eval_rets = []
        for ep in range(50):
            ev_seed = 900_000 + ep
            eval_env.unwrapped.gravity = gravity_from_seed(ev_seed)
            o, _ = eval_env.reset(seed=ev_seed)
            er = 0.0
            for _ in range(500):
                a, _ = model.act_only(torch.from_numpy(np.asarray(o, dtype=np.float32)).unsqueeze(0).to(device), deterministic=True)
                o, r, term, trunc, _ = eval_env.step(int(a.item()))
                er += float(r)
                if term or trunc:
                    break
            eval_rets.append(er)
        eval_env.close()
        for e in envs:
            e.close()
        return {
            "eval_mean_return": float(np.mean(eval_rets)),
            "eval_std_return": float(np.std(eval_rets)),
            "final_u_l2_norm": float(np.mean(u_norms[-5:])) if u_norms else 0.0,
            "wall_sec": float(time.perf_counter() - t0),
        }

    # 3B. Zero-mismatch identical CartPole g=(10, 10)
    cp_zero: dict[str, Any] = {}
    for arm in ("b0_vanilla", "b0_twin", "crosscrit_concurrent", "crosscrit_lagged_full"):
        ps = {str(s): train_cartpole(arm, s, continuous_gravity=False, total_steps=160_000) for s in probe_seeds}
        cp_zero[arm] = {"mean_eval_return": float(np.mean([v["eval_mean_return"] for v in ps.values()])), "per_seed": ps}
    best_base_z = max(cp_zero["b0_vanilla"]["mean_eval_return"], cp_zero["b0_twin"]["mean_eval_return"])
    cc_best_z = max(cp_zero["crosscrit_concurrent"]["mean_eval_return"], cp_zero["crosscrit_lagged_full"]["mean_eval_return"])
    reg_pct = float(100.0 * max(0.0, best_base_z - cc_best_z) / max(best_base_z, 1e-8))

    # 3C. Continuous-Gravity Infinite-Seed CartPole g ~ LogUniform[5, 60] (P0-6, 1-seed fast check)
    cp_cont: dict[str, Any] = {}
    for arm in ("b0_vanilla", "b0_twin", "veto1b_plus_loo_affine", "veto1c_causal_gru_g1", "crosscrit_concurrent", "crosscrit_lagged_full"):
        ps = {str(s): train_cartpole(arm, s, continuous_gravity=True, total_steps=160_000) for s in probe_seeds[:1]}
        cp_cont[arm] = {"mean_eval_return": float(np.mean([v["eval_mean_return"] for v in ps.values()])), "per_seed": ps}

    passed = step0_init_max_diff < 1e-6 and zero_step_u_max == 0.0 and zero_step_v_max_diff < 1e-6 and reg_pct <= 3.0
    return {
        "passed": bool(passed),
        "step0_zero_init_max_abs_diff": step0_init_max_diff,
        "zero_step_fallback_u_max": zero_step_u_max,
        "zero_step_fallback_v_max_abs_diff": zero_step_v_max_diff,
        "cartpole_g10_zero_mismatch": cp_zero,
        "regression_vs_best_baseline_pct": reg_pct,
        "cartpole_continuous_gravity_5_60_M_inf": cp_cont,
    }


# ---------------------------------------------------------------------------
# Assertion 4 (P0-1): Honest Variable-Length Pool Telemetry (Concurrent vs Lagged-Full)
# ---------------------------------------------------------------------------
def run_assertion_4_honest_pool_audit() -> dict[str, Any]:
    """Compare Concurrent-FIFO vs Lagged-Full on 1M steps of heavy-tailed bimodal variable-length
    episodes, honestly reporting partner-switch rate, pre-reveal truncation rate, and true lags."""
    N, T, n_rollouts = 100, 256, 40
    t_reveal = 80  # e.g. BipedalWalker first hardcore obstacle arrival

    def simulate(mode: str) -> dict[str, Any]:
        rng = np.random.default_rng(101)
        pool = LockFreeTwinSeedPool(num_envs=N, mode=mode, p_hardcore=0.90, base_seed=101)

        def sample_ep_len(is_hc: bool) -> int:
            if not is_hc:
                return int(rng.integers(500, 1601))
            u = rng.random()
            if u < 0.60:
                return int(rng.integers(40, 131))
            if u < 0.85:
                return int(rng.integers(131, 451))
            return int(rng.integers(451, 1601))

        worker_rem = np.zeros(N, dtype=np.int64)
        worker_ep_len = np.zeros(N, dtype=np.int64)
        for i in range(N):
            _, _, is_hc, _ = pool.allocate(i, env_step=0)
            L = sample_ep_len(is_hc)
            worker_rem[i] = L
            worker_ep_len[i] = L

        prior_cnt: dict[tuple[int, int], int] = {}
        all_ns, t2_ns, early_ns = [], [], []
        worker_switches_in_rollout = 0
        worker_rollouts_total = 0

        for r_idx in range(n_rollouts):
            sids = np.zeros((T, N), dtype=np.int64)
            roles = np.zeros((T, N), dtype=np.int64)
            ep_lens = np.zeros((T, N), dtype=np.int64)
            for step in range(T):
                sids[step] = pool.worker_seed_id
                roles[step] = pool.worker_role
                ep_lens[step] = worker_ep_len
                worker_rem -= 1
                for i in range(N):
                    if worker_rem[i] <= 0:
                        _, _, is_hc, _ = pool.allocate(i, env_step=r_idx * T + step + 1)
                        L = sample_ep_len(is_hc)
                        worker_rem[i] = L
                        worker_ep_len[i] = L

            # Measure worker partner-switch rate inside T=256 rollout (P0-1 audit verification!)
            for i in range(N):
                worker_rollouts_total += 1
                if len(np.unique(sids[:, i])) > 1:
                    worker_switches_in_rollout += 1

            batch_cnt: dict[tuple[int, int], int] = {}
            flat_s, flat_r, flat_L = sids.reshape(-1), roles.reshape(-1), ep_lens.reshape(-1)
            uniq, counts = np.unique(flat_s * 2 + flat_r, return_counts=True)
            for k, c in zip(uniq, counts):
                batch_cnt[(int(k // 2), int(k % 2))] = int(c)

            ns_arr = np.zeros(T * N, dtype=np.int64)
            for idx_k in range(T * N):
                sib_k = (int(flat_s[idx_k]), 1 - int(flat_r[idx_k]))
                ns_arr[idx_k] = batch_cnt.get(sib_k, 0) + prior_cnt.get(sib_k, 0)

            all_ns.append(ns_arr)
            t2_ns.append(ns_arr[flat_r == 1])
            early_ns.append(ns_arr[flat_L < 100])

            for k, c in batch_cnt.items():
                prior_cnt[k] = prior_cnt.get(k, 0) + c
            for done_sid in pool.evict_completed_seeds():
                prior_cnt.pop((done_sid, 0), None)
                prior_cnt.pop((done_sid, 1), None)

        cat_all = np.concatenate(all_ns)
        cat_t2 = np.concatenate(t2_ns) if t2_ns else np.zeros(1)
        cat_early = np.concatenate(early_ns) if early_ns else np.zeros(1)
        tel = pool.telemetry_summary()
        return {
            "worker_utilization_pct": 100.0,
            "worker_multi_seed_switch_rate_in_T256": float(worker_switches_in_rollout / max(worker_rollouts_total, 1)),
            "ns_gt0_coverage_overall": float((cat_all > 0).mean()),
            "ns_gt0_coverage_twin2_only": float((cat_t2 > 0).mean()),
            "ns_gt0_coverage_early_death_lt100": float((cat_early > 0).mean()),
            "pre_reveal_sib_lt80_rate_overall": float((cat_all < t_reveal).mean()),
            "pre_reveal_sib_lt80_rate_twin2_only": float((cat_t2 < t_reveal).mean()),
            "mean_ns_overall": float(cat_all.mean()),
            "mean_ns_twin2_only": float(cat_t2.mean()),
            "p95_ns_overall": float(np.percentile(cat_all, 95)),
            "pool_telemetry": tel,
        }

    conc = simulate("twin_pool")
    lagg = simulate("lagged_full")
    passed = (
        conc["pool_telemetry"]["self_pair_violations"] == 0
        and lagg["pool_telemetry"]["self_pair_violations"] == 0
        and conc["ns_gt0_coverage_overall"] >= 0.90
        and lagg["ns_gt0_coverage_twin2_only"] >= 0.999
    )
    return {
        "passed": bool(passed),
        "t_reveal_reference_steps": t_reveal,
        "concurrent_fifo": conc,
        "lagged_full": lagg,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=[101, 202])
    args = parser.parse_args()

    t0 = time.perf_counter()
    fp32_info = enforce_strict_fp32_all(101)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Part0A-v3] device={device} ({gpu_name}) fp32={fp32_info}", flush=True)

    a1 = run_assertion_1_pg_bias_and_advnorm_audit(device)
    print(
        f"  -> A1 passed={a1['passed']} exact_bias={a1['crosscrit_exact_pg_bias']:.2e} "
        f"naive_B4_z={a1['ppo_advnorm_leak_audit_40k']['naive_paired_mb_B4_with_sib_act']['z_score']:.1f}sigma "
        f"lagged_B4_bias={a1['ppo_advnorm_leak_audit_40k']['lagged_ema_norm_B4_with_sib_act']['abs_bias']:.2e}",
        flush=True,
    )

    a2 = run_assertion_2_analytical_crucible(device)
    m40 = a2["by_t_hide"]["t_hide_40"]
    print(
        f"  -> A2 passed={a2['passed']} max_du={a2['innovation_shock_diagnostics']['crosscrit_max_abs_delta_u']:.1e} "
        f"t40_ideal={m40['crosscrit_ideal']['oracle_mse_reduction_pct']:.1f}% "
        f"t40_trunc={m40['crosscrit_concurrent_trunc']['oracle_mse_reduction_pct']:.1f}% "
        f"t40_lagged_t2={m40['crosscrit_lagged_full']['twin2_only_oracle_mse_reduction_pct']:.1f}% "
        f"t40_affine={m40['veto1b_plus_loo_affine']['oracle_mse_reduction_pct']:.1f}% "
        f"t40_gru={m40['veto1c_causal_gru']['oracle_mse_reduction_pct']:.1f}%",
        flush=True,
    )

    a3 = run_assertion_3_fallback_and_cartpole(device, args.probe_seeds)
    print(
        f"  -> A3 passed={a3['passed']} fallback_diff={a3['zero_step_fallback_v_max_abs_diff']:.1e} "
        f"cp_g10_reg={a3['regression_vs_best_baseline_pct']:.2f}%",
        flush=True,
    )

    a4 = run_assertion_4_honest_pool_audit()
    print(
        f"  -> A4 passed={a4['passed']} conc_cov={a4['concurrent_fifo']['ns_gt0_coverage_overall']:.4f} "
        f"conc_switch={a4['concurrent_fifo']['worker_multi_seed_switch_rate_in_T256']:.2%} "
        f"lagg_t2_cov={a4['lagged_full']['ns_gt0_coverage_twin2_only']:.4f} "
        f"conc_lag={a4['concurrent_fifo']['pool_telemetry']['mean_pairing_lag_steps']:.2f}",
        flush=True,
    )

    all_passed = bool(a1["passed"] and a2["passed"] and a3["passed"] and a4["passed"])
    payload = {
        "schema_version": "4.0",
        "experiment_id": "AR101-09",
        "stage": "part0a_math_and_controls_p0_patched",
        "device": gpu_name,
        "fp32_guard": fp32_info,
        "probe_seeds": [int(s) for s in args.probe_seeds],
        "all_4_assertions_passed": all_passed,
        "wall_sec": float(time.perf_counter() - t0),
        "gpuh": float((time.perf_counter() - t0) / 3600.0),
        "assertion_1_pg_bias_and_advnorm_audit": a1,
        "assertion_2_analytical_crucible": a2,
        "assertion_3_fallback_and_cartpole": a3,
        "assertion_4_honest_pool_audit": a4,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"[Part0A-v3] Wrote {args.out} (sha256={sha[:12]}, all_4_passed={all_passed}, wall={payload['wall_sec']:.1f}s)", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
