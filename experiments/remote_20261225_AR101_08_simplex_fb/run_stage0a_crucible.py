#!/usr/bin/env python3
"""
Formal Stage-0a Crucible for AR101-08: Simplex-FB (Post-Review #44 Patched v2).

Runs on zhr RTX 5090 32GB via a2r.pipelines.task_factory launch (strict FP32, allow_tf32=False).
Disjoint probe_seeds = [101, 202] (never touches holdout_seeds [1001..1005]).

Contains 4 decisive scientific regimes:
  Regime A: Exact Ground-Truth Peaked-Density Successor-Measure Crucible (eps in {1e-1, 1e-2, 1e-3})
            12 arms incl. 1-line Pos-FB, 1-line Huber/Symlog-L2 FB, Batch-Softmax vs Bregman-KL EMA,
            FB, FB-EqualWC+SimbaV2, VC-FB, MC-FB, One-Step FB, Normalized-FB (log-linear),
            Simplex-FB+L2, Simplex-FB(no-div), Simplex-FB(Ours).
  Regime B: Low-Value State (V*(s) < r_bar) & Antipodal (+z/-z) Offline OOD Crucible
            Compares FB, Pos-FB, VC-FB, MC-FB, Simplex-noOOD, Simplex-Barycenter(v1),
            Simplex-CQL, Simplex-zPess(beta=1.0), Simplex-zPess(beta=2.0).
  Regime C: Factored-State Non-Negative Rank Expressivity Audit (d in {16, 50, 128, 256}) &
            Hinge Bhattacharyya vs Strong-Div Hard-Clustering Audit (eff_proto/state >= 2.0).
  Regime D: Real RTX 5090 Strict FP32 steps/s Throughput Benchmark (B=1024, official
            controllable_agent preprocess=True H=1024 architecture on Jaco & Quadruped dims).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from simplex_fb_core import (
    BackwardNet,
    LogZEMA,
    SimbaV2Block,
    SimplexFBMath,
    TwinForwardNet,
    TwoStreamActor,
    enforce_strict_fp32,
    project_sphere,
    project_zero_mean_sphere,
    sample_sphere,
    sample_zero_mean_sphere,
    soft_clip_logits,
    symlog,
)

PROBE_SEEDS = [101, 202]


# ---------------------------------------------------------------------------
# Regime A: Exact Peaked-Density Successor-Measure Crucible (eps in 1e-1..1e-3)
# ---------------------------------------------------------------------------
def build_peaked_mdp(S: int = 24, gamma: float = 0.90, eps: float = 1e-3, device: torch.device = torch.device("cuda")):
    """24-state continuous-embedded MDP with rare precision goal cluster G = {S-2, S-1} of density eps."""
    P_tr = torch.zeros((S, S), device=device, dtype=torch.float32)
    # Bulk cycle over states 0..S-4
    n_bulk = S - 3
    for s in range(n_bulk):
        P_tr[s, (s + 1) % n_bulk] = 0.65
        P_tr[s, s] = 0.20
        P_tr[s, (s - 1) % n_bulk] = 0.15
    # Gateway state S-3 transitions into rare goal states S-2, S-1
    P_tr[S - 3, S - 2] = 0.45
    P_tr[S - 3, S - 1] = 0.35
    P_tr[S - 3, 0] = 0.20
    # Rare precision target states S-2, S-1 are sticky (like Jaco holding target / high-speed run)
    P_tr[S - 2, S - 2] = 0.55
    P_tr[S - 2, S - 1] = 0.25
    P_tr[S - 2, 0] = 0.20
    P_tr[S - 1, S - 1] = 0.70
    P_tr[S - 1, S - 2] = 0.10
    P_tr[S - 1, 0] = 0.20

    I_S = torch.eye(S, device=device, dtype=torch.float64)
    M_star = (P_tr.double() @ ((1.0 - gamma) * torch.linalg.inv(I_S - gamma * P_tr.double()))).float()

    # Choose state sampling distribution rho_s so exact next-state marginal rho_next(G) = eps
    # Mass entering G = {S-2, S-1} comes from S-3 (0.8), S-2 (0.8), S-1 (0.8):
    # Setting rho_s[S-3] = 0.45*eps, rho_s[S-2] = 0.40*eps, rho_s[S-1] = 0.40*eps -> total = 0.8 * 1.25 * eps = eps!
    rho_s = torch.full((S,), (1.0 - 1.25 * eps) / n_bulk, device=device, dtype=torch.float32)
    rho_s[S - 3] = 0.45 * eps
    rho_s[S - 2] = 0.40 * eps
    rho_s[S - 1] = 0.40 * eps
    rho_next = rho_s @ P_tr
    assert abs(float(rho_next[S - 2:].sum().item()) - eps) < 1e-6
    m_star = M_star / rho_next.unsqueeze(0)
    return P_tr, M_star, rho_s, rho_next, m_star


def _sample_transitions(P_tr: torch.Tensor, s_cdf: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    S = P_tr.shape[0]
    s_idx = torch.searchsorted(s_cdf, torch.rand(N, device=P_tr.device)).clamp_max(S - 1)
    p_cdf = torch.cumsum(P_tr[s_idx], dim=1)
    sp_idx = torch.searchsorted(p_cdf, torch.rand((N, 1), device=P_tr.device)).squeeze(-1).clamp_max(S - 1)
    return s_idx, sp_idx


class _CrucibleEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, simba: bool = False):
        super().__init__()
        if simba:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
                SimbaV2Block(hidden), SimbaV2Block(hidden),
                nn.Linear(hidden, out_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_regime_a_arm(
    arm: str,
    eps: float,
    seed: int,
    device: torch.device,
    N: int = 1024,
    steps: int = 2000,
    d: int = 48,
) -> dict:
    S, gamma, feat_dim = 24, 0.90, 24
    P_tr, M_star, rho_s, rho_next, m_star = build_peaked_mdp(S, gamma, eps, device)
    s_cdf = torch.cumsum(rho_s, dim=0)

    # Smooth correlated continuous state embeddings (shared across all arms for fixed seed)
    g_feat = torch.Generator(device=device).manual_seed(9000 + seed)
    feats = F.normalize(torch.randn((S, feat_dim), device=device, generator=g_feat), dim=-1) * math.sqrt(feat_dim)

    torch.manual_seed(seed)
    hidden = 256 if arm == "FB-EqualWC+SimbaV2" else 160
    simba = arm == "FB-EqualWC+SimbaV2"

    f_net = _CrucibleEncoder(feat_dim, hidden, d, simba=simba).to(device)
    b_net = _CrucibleEncoder(feat_dim, hidden, d, simba=simba).to(device)
    tf_net = _CrucibleEncoder(feat_dim, hidden, d, simba=simba).to(device)
    tb_net = _CrucibleEncoder(feat_dim, hidden, d, simba=simba).to(device)
    tf_net.load_state_dict(f_net.state_dict())
    tb_net.load_state_dict(b_net.state_dict())

    lz_ema = LogZEMA(d, eta=0.02).to(device)
    lz_tgt = LogZEMA(d, eta=0.02).to(device)
    opt = torch.optim.Adam(list(f_net.parameters()) + list(b_net.parameters()), lr=1.5e-3)

    eye = torch.eye(N, device=device)
    off_mask = ~eye.bool()
    eff_proto_last = float(d)

    for _ in range(steps):
        s_idx, sp_idx = _sample_transitions(P_tr, s_cdf, N)
        xs, xsp = feats[s_idx], feats[sp_idx]
        opt.zero_grad()

        if arm in ("FB", "FB-EqualWC+SimbaV2", "VC-FB", "MC-FB", "One-Step FB"):
            F_b = f_net(xs)
            B_b = project_sphere(b_net(xsp))
            M_b = F_b @ B_b.T
            with torch.no_grad():
                tM_b = tf_net(xsp) @ project_sphere(tb_net(xsp)).T
            fb_off = 0.5 * (M_b - gamma * tM_b)[off_mask].pow(2).mean()
            fb_diag = -(1.0 - gamma) * M_b.diag().mean()
            Cov = B_b @ B_b.T
            orth = Cov[off_mask].pow(2).mean() - 2.0 * Cov.diag().mean()
            loss = fb_off + fb_diag + 0.05 * orth
            if arm == "VC-FB":
                # Conservative value regularization on perturbed features
                F_ood = f_net(xs + 0.3 * torch.randn_like(xs))
                loss = loss + 0.05 * (F_ood.pow(2).mean())
            elif arm == "MC-FB":
                # Measure conservatism: push OOD M down
                F_ood = f_net(xs + 0.3 * torch.randn_like(xs))
                M_ood = F_ood @ B_b.detach().T
                loss = loss + 0.05 * (M_ood.mean() + 0.1 * M_ood.pow(2).mean())
            elif arm == "One-Step FB":
                # Stronger ridge / decoupled regularizer per One-Step FB
                loss = loss + 1e-3 * F_b.pow(2).mean()

        elif arm == "1-line Pos-FB":
            # Review #44 P1-4 steelman: softplus(F), softplus(B) + official off-diag L2 FB
            F_b = F.softplus(f_net(xs))
            B_b = F.softplus(b_net(xsp))
            # Normalize B_b RMS to sqrt(d) to match official FB scale without breaking positivity
            B_b = B_b * (math.sqrt(d) / B_b.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            M_b = F_b @ B_b.T
            with torch.no_grad():
                tF_b = F.softplus(tf_net(xsp))
                tB_b = F.softplus(tb_net(xsp))
                tB_b = tB_b * (math.sqrt(d) / tB_b.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                tM_b = tF_b @ tB_b.T
            fb_off = 0.5 * (M_b - gamma * tM_b)[off_mask].pow(2).mean()
            fb_diag = -(1.0 - gamma) * M_b.diag().mean()
            Cov = B_b @ B_b.T
            orth = Cov[off_mask].pow(2).mean() - 2.0 * Cov.diag().mean()
            loss = fb_off + fb_diag + 0.05 * orth

        elif arm == "1-line Huber/Symlog-L2 FB":
            # Review #44 P1-4 steelman: Huber/Symlog robust regression on off-diag Bellman target
            F_b = f_net(xs)
            B_b = project_sphere(b_net(xsp))
            M_b = F_b @ B_b.T
            with torch.no_grad():
                tM_b = tf_net(xsp) @ project_sphere(tb_net(xsp)).T
            # Huber on off-diag residual (delta=5.0) + exact diag linear term
            fb_off = F.huber_loss(M_b[off_mask], (gamma * tM_b)[off_mask], delta=5.0)
            fb_diag = -(1.0 - gamma) * M_b.diag().mean()
            Cov = B_b @ B_b.T
            orth = Cov[off_mask].pow(2).mean() - 2.0 * Cov.diag().mean()
            loss = fb_off + fb_diag + 0.05 * orth

        elif arm == "Normalized-FB (log-linear)":
            # Concurrent log-linear softmax_{s^+}(F^T B) (breaks bilinear O(1) readout!)
            F_b = f_net(xs)
            B_b = project_sphere(b_net(xsp))
            logits = (F_b @ B_b.T) / math.sqrt(d)
            log_p = F.log_softmax(logits, dim=-1)
            with torch.no_grad():
                t_logits = (tf_net(xsp) @ project_sphere(tb_net(xsp)).T) / math.sqrt(d)
                p_bar = F.softmax(t_logits, dim=-1)
                q_tgt = (1.0 - gamma) * eye + gamma * p_bar
            loss = -(q_tgt * log_p).sum(dim=-1).mean()

        elif arm == "Simplex-FB + L2":
            # Same simplex + EMA basis, L2 loss instead of KL (isolates KL vs Simplex!)
            F_b, _ = SimplexFBMath.forward_simplex(f_net(xs))
            raw_b = b_net(xsp)
            b_clip = soft_clip_logits(raw_b, clip_val=10.0)
            lz = lz_ema.update(b_clip)
            B_b, log_B_b, _ = SimplexFBMath.backward_ema_basis(raw_b, lz, clip_val=10.0)
            with torch.no_grad():
                tF_b, _ = SimplexFBMath.forward_simplex(tf_net(xsp))
                tb_raw = tb_net(xsp)
                tlz = lz_tgt.update(soft_clip_logits(tb_raw, clip_val=10.0))
                tB_b, _, _ = SimplexFBMath.backward_ema_basis(tb_raw, tlz, clip_val=10.0)
                tM_b = tF_b @ tB_b.T
            M_b = F_b @ B_b.T
            fb_off = 0.5 * (M_b - gamma * tM_b)[off_mask].pow(2).mean()
            fb_diag = -(1.0 - gamma) * M_b.diag().mean()
            div_l, _, eff_proto_last = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=0.25, log_B_ema=log_B_b)
            loss = fb_off + fb_diag + 0.02 * div_l

        elif arm == "Simplex-FB (Batch-Softmax)":
            # Review #44 P0-2 ablation: batch-inclusive softmax KL (exhibits B_k <= N cap & bias)
            F_b, _ = SimplexFBMath.forward_simplex(f_net(xs))
            raw_b = b_net(xsp)
            b_clip = soft_clip_logits(raw_b, clip_val=10.0)
            P_b, _, _ = SimplexFBMath.backward_batch_basis(raw_b, clip_val=10.0)
            with torch.no_grad():
                tF_b, _ = SimplexFBMath.forward_simplex(tf_net(xsp))
                tP_b, _, _ = SimplexFBMath.backward_batch_basis(tb_net(xsp), clip_val=10.0)
            out = SimplexFBMath.batch_softmax_kl_bellman_loss(F_b, F_b, P_b, tF_b, tF_b, tP_b, gamma=gamma)
            div_l, _, eff_proto_last = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=0.25)
            loss = out["loss"] + 0.02 * div_l

        elif arm in ("Simplex-FB (no-div)", "Simplex-FB (Ours)"):
            # Patched v2: Off-Diagonal Bregman-KL + LogZEMA + Soft-Clip + NaN-Free Hinge Bhattacharyya
            F_b, log_F_b = SimplexFBMath.forward_simplex(f_net(xs))
            raw_b = b_net(xsp)
            b_clip = soft_clip_logits(raw_b, clip_val=10.0)
            lz = lz_ema.update(b_clip)
            B_b, log_B_b, _ = SimplexFBMath.backward_ema_basis(raw_b, lz, clip_val=10.0)
            with torch.no_grad():
                tF_b, _ = SimplexFBMath.forward_simplex(tf_net(xsp))
                tb_raw = tb_net(xsp)
                tlz = lz_tgt.update(soft_clip_logits(tb_raw, clip_val=10.0))
                tB_b, _, _ = SimplexFBMath.backward_ema_basis(tb_raw, tlz, clip_val=10.0)
            out = SimplexFBMath.bregman_kl_bellman_loss(
                F_b, log_F_b, F_b, log_F_b, B_b, log_B_b, tF_b, tF_b, tB_b, gamma=gamma
            )
            div_l, _, eff_proto_last = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=0.25, log_B_ema=log_B_b)
            lam_div = 0.0 if arm == "Simplex-FB (no-div)" else 0.02
            loss = out["loss"] + lam_div * div_l + 1e-4 * raw_b.pow(2).mean()
        else:
            raise ValueError(f"Unknown arm: {arm}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(f_net.parameters()) + list(b_net.parameters()), 10.0)
        opt.step()
        with torch.no_grad():
            for p, tp in zip(f_net.parameters(), tf_net.parameters()):
                tp.lerp_(p, 0.02)
            for p, tp in zip(b_net.parameters(), tb_net.parameters()):
                tp.lerp_(p, 0.02)

    # Exact population evaluation + O(1) linear zero-shot sparse-reward value readout!
    with torch.no_grad():
        r_sparse = torch.zeros((S,), device=device, dtype=torch.float32)
        r_sparse[S - 2:] = 1.0  # rare precision target reward
        q_true = M_star @ r_sparse  # exact normalized value in [0, 1]

        H_F_ratio = float("nan")
        if arm in ("FB", "FB-EqualWC+SimbaV2", "VC-FB", "MC-FB", "One-Step FB", "1-line Huber/Symlog-L2 FB"):
            F_all = f_net(feats)
            B_all = project_sphere(b_net(feats))
            m_hat = F_all @ B_all.T
            M_hat = m_hat * rho_next.unsqueeze(0)
            # Linear zero-shot readout: z_r = E_rho[B r], Q_hat = F^T z_r
            z_r = (rho_next.unsqueeze(1) * B_all).T @ r_sparse
            q_hat_linear = F_all @ z_r
        elif arm == "1-line Pos-FB":
            F_all = F.softplus(f_net(feats))
            B_all = F.softplus(b_net(feats))
            B_all = B_all * (math.sqrt(d) / B_all.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            m_hat = F_all @ B_all.T
            M_hat = m_hat * rho_next.unsqueeze(0)
            z_r = (rho_next.unsqueeze(1) * B_all).T @ r_sparse
            q_hat_linear = F_all @ z_r
        elif arm == "Normalized-FB (log-linear)":
            F_all = f_net(feats)
            B_all = project_sphere(b_net(feats))
            logits_all = (F_all @ B_all.T) / math.sqrt(d) + torch.log(rho_next.clamp_min(1e-12)).unsqueeze(0)
            M_hat = F.softmax(logits_all, dim=-1)
            m_hat = M_hat / rho_next.unsqueeze(0)
            # Attempt O(1) linear readout (demonstrates log-linear breaks linear readout!)
            z_r = (rho_next.unsqueeze(1) * B_all).T @ r_sparse
            q_hat_linear = F_all @ z_r
        else:
            F_all, _ = SimplexFBMath.forward_simplex(f_net(feats))
            b_all = soft_clip_logits(b_net(feats), clip_val=10.0)
            b_sh = b_all - b_all.max(dim=0, keepdim=True).values
            exp_b = torch.exp(b_sh)
            B_pop = exp_b / (rho_next.unsqueeze(1) * exp_b).sum(dim=0, keepdim=True)
            m_hat = F_all @ B_pop.T
            M_hat = m_hat * rho_next.unsqueeze(0)
            # Exact O(1) bilinear readout: z_r = E_rho[B_pop r], Q_hat = F^T z_r == M_hat @ r_sparse!
            z_r = (rho_next.unsqueeze(1) * B_pop).T @ r_sparse
            q_hat_linear = F_all @ z_r
            H_F_ratio = float(SimplexFBMath.simplex_entropy_ratio(F_all).item())

        tv_all = float((0.5 * (M_hat - M_star).abs().sum(dim=-1)).mean().item())
        tv_rare_src = float((0.5 * (M_hat[S - 3:] - M_star[S - 3:]).abs().sum(dim=-1)).mean().item())
        q_err_all = float((q_hat_linear - q_true).abs().mean().item())
        q_err_rare_src = float((q_hat_linear[S - 3:] - q_true[S - 3:]).abs().mean().item())
        # For Normalized-FB, also log exact nonlinear Q error (requires O(M) evaluation per (s,a))
        q_err_nonlin = float((M_hat @ r_sparse - q_true).abs().mean().item())
        neg_mass = float((torch.clamp(-m_hat, min=0.0) * rho_next.unsqueeze(0)).sum(dim=-1).mean().item())
        rare_m_true = float(m_star[S - 3:, S - 2:].mean().item())
        rare_m_hat = float(m_hat[S - 3:, S - 2:].mean().item())
        rare_m_rel_err = abs(rare_m_hat - rare_m_true) / max(rare_m_true, 1e-6)

        return {
            "tv_mean": tv_all,
            "tv_rare_src": tv_rare_src,
            "sparse_q_err_linear": q_err_all,
            "sparse_q_err_rare_src": q_err_rare_src,
            "sparse_q_err_nonlin": q_err_nonlin,
            "neg_density_mass": neg_mass,
            "rare_m_true": rare_m_true,
            "rare_m_hat": rare_m_hat,
            "rare_m_rel_err": rare_m_rel_err,
            "H_F_ratio": H_F_ratio if not math.isnan(H_F_ratio) else None,
            "eff_proto_per_state": eff_proto_last if arm.startswith("Simplex-FB") else None,
        }


def run_regime_a(device: torch.device) -> dict:
    arms = [
        "FB",
        "FB-EqualWC+SimbaV2",
        "1-line Pos-FB",
        "1-line Huber/Symlog-L2 FB",
        "VC-FB",
        "MC-FB",
        "One-Step FB",
        "Normalized-FB (log-linear)",
        "Simplex-FB + L2",
        "Simplex-FB (Batch-Softmax)",
        "Simplex-FB (no-div)",
        "Simplex-FB (Ours)",
    ]
    results = {}
    for eps in [1e-1, 1e-2, 1e-3]:
        eps_key = f"eps_{eps}"
        results[eps_key] = {}
        for arm in arms:
            seed_runs = [run_regime_a_arm(arm, eps, seed, device) for seed in PROBE_SEEDS]
            agg = {}
            for k in seed_runs[0].keys():
                vals = [r[k] for r in seed_runs if r[k] is not None]
                agg[k] = round(float(np.mean(vals)), 5) if vals else None
            agg["per_seed"] = seed_runs
            results[eps_key][arm] = agg
    return results


# ---------------------------------------------------------------------------
# Regime B: Low-Value State (V*(s) < r_bar) & Antipodal (+z/-z) Offline OOD Crucible
# ---------------------------------------------------------------------------
def run_regime_b(device: torch.device) -> dict:
    """Offline neural critic crucible with BOTH low-value states (V*(s) < r_bar) & high-value states,
    tested on antipodal +z and -z tasks with catastrophic OOD actions.
    """
    n_states, n_actions, d_lat = 16, 8, 24
    n_id_actions = 4  # actions 0..3 are in-distribution; actions 4..7 are OOD traps (true value = 0)
    feat_dim = 16
    N_batch = 512
    steps = 1200

    arms = [
        "FB",
        "1-line Pos-FB",
        "VC-FB",
        "MC-FB",
        "Simplex-FB (no-OOD)",
        "Simplex-FB (Barycenter v1)",
        "Simplex-FB (Simplex-CQL)",
        "Simplex-FB (z-Pess beta=1.0)",
        "Simplex-FB (z-Pess beta=2.0)",
    ]

    agg_out = {}
    for arm in arms:
        seed_metrics = []
        for seed in PROBE_SEEDS:
            torch.manual_seed(seed)
            g = torch.Generator(device=device).manual_seed(5000 + seed)
            s_feats = F.normalize(torch.randn((n_states, feat_dim), device=device, generator=g), dim=-1)
            a_feats = F.normalize(torch.randn((n_actions, 8), device=device, generator=g), dim=-1)

            # Fixed true prototype successor distributions M_true[s, a, k] over d_lat prototypes
            # States 0..7 are LOW-VALUE states for task +z (mass concentrated on prototypes 0..11 with low r)
            # States 8..15 are HIGH-VALUE states for task +z (mass concentrated on prototypes 12..23 with high r)
            # Under antipodal -z, the roles swap symmetrically!
            M_true = torch.zeros((n_states, n_actions, d_lat), device=device)
            for s in range(n_states):
                half = 0 if s < n_states // 2 else d_lat // 2
                for a in range(n_id_actions):
                    # Each ID action targets a distinct prototype sub-region within the state's reachable half
                    center = half + (a * 3) % (d_lat // 2)
                    logits = torch.full((d_lat,), -6.0, device=device)
                    logits[center] = 3.0
                    logits[(center + 1) % d_lat] = 1.5
                    M_true[s, a] = F.softmax(logits, dim=-1)
                # OOD actions (a=4..7) lead to catastrophic trap (true prototype mass on worst prototype, handled at eval)

            # Neural critic F_net(s, a, z) -> R^{d_lat}
            in_dim = feat_dim + 8 + d_lat
            f_net = nn.Sequential(
                nn.Linear(in_dim, 192), nn.LayerNorm(192), nn.Tanh(),
                nn.Linear(192, 192), nn.ReLU(),
                nn.Linear(192, d_lat),
            ).to(device)
            opt = torch.optim.Adam(f_net.parameters(), lr=2e-3)

            # Define 20 antipodal (+z, -z) evaluation task pairs where r_proto in [0, 1]
            # First half prototypes have lower r in [0.05, 0.35], second half have higher r in [0.65, 0.95] -> r_bar ~ 0.5
            eval_r_pos = []
            for _ in range(20):
                r_lo = 0.05 + 0.30 * torch.rand((d_lat // 2,), device=device, generator=g)
                r_hi = 0.65 + 0.30 * torch.rand((d_lat // 2,), device=device, generator=g)
                r_full = torch.cat([r_lo, r_hi], dim=0)
                eval_r_pos.append(r_full)

            for _ in range(steps):
                s_i = torch.randint(0, n_states, (N_batch,), device=device)
                a_id = torch.randint(0, n_id_actions, (N_batch,), device=device)
                a_ood = torch.randint(n_id_actions, n_actions, (N_batch,), device=device)
                if arm.startswith("Simplex-FB"):
                    z_b = sample_zero_mean_sphere(N_batch, d_lat, device=device)
                else:
                    z_b = sample_sphere(N_batch, d_lat, device=device)

                x_id = torch.cat([s_feats[s_i], a_feats[a_id], z_b], dim=-1)
                x_ood = torch.cat([s_feats[s_i], a_feats[a_ood], z_b], dim=-1)
                target_M = M_true[s_i, a_id]  # exact successor measure on ID actions

                opt.zero_grad()
                out_id = f_net(x_id)
                out_ood = f_net(x_ood)

                if arm == "FB":
                    loss = F.mse_loss(out_id, target_M * d_lat)
                elif arm == "1-line Pos-FB":
                    loss = F.mse_loss(F.softplus(out_id), target_M * d_lat)
                elif arm == "VC-FB":
                    # Value-conservative FB: CQL push-down on Q(s, a_ood, z) - Q(s, a_id, z)
                    q_id = (out_id * z_b).sum(dim=-1)
                    q_ood = (out_ood * z_b).sum(dim=-1)
                    loss = F.mse_loss(out_id, target_M * d_lat) + 0.25 * (q_ood - q_id.detach()).mean()
                elif arm == "MC-FB":
                    # Measure-conservative FB: push OOD F toward 0 (or below ID)
                    loss = F.mse_loss(out_id, target_M * d_lat) + 0.25 * (out_ood.pow(2).mean() + 0.5 * (out_ood * z_b).sum(dim=-1).mean())
                elif arm.startswith("Simplex-FB"):
                    log_F_id = F.log_softmax(out_id, dim=-1)
                    kl_id = -(target_M * log_F_id).sum(dim=-1).mean()
                    if arm == "Simplex-FB (no-OOD)":
                        loss = kl_id
                    elif arm == "Simplex-FB (Barycenter v1)":
                        loss = kl_id + 0.5 * SimplexFBMath.ood_barycenter_kl(out_ood)
                    elif arm == "Simplex-FB (Simplex-CQL)":
                        loss = kl_id + 0.5 * SimplexFBMath.ood_simplex_cql_loss(out_ood, z_b)
                    elif arm == "Simplex-FB (z-Pess beta=1.0)":
                        loss = kl_id + 0.5 * SimplexFBMath.ood_antipodal_pessimism_kl(out_ood, z_b, beta=1.0)
                    elif arm == "Simplex-FB (z-Pess beta=2.0)":
                        loss = kl_id + 0.5 * SimplexFBMath.ood_antipodal_pessimism_kl(out_ood, z_b, beta=2.0)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(f_net.parameters(), 10.0)
                opt.step()

            # Evaluate across ALL 20 (+z, -z) antipodal pairs and ALL 16 states!
            with torch.no_grad():
                ret_all, ret_low_val, ret_pos, ret_neg, ood_picks, ood_picks_low = [], [], [], [], [], []
                for r_pos in eval_r_pos:
                    r_neg = 1.0 - r_pos  # exact antipodal reward!
                    for polarity, r_vec in [("pos", r_pos), ("neg", r_neg)]:
                        r_bar = float(r_vec.mean().item())
                        if arm.startswith("Simplex-FB"):
                            z_eval = project_zero_mean_sphere(r_vec)
                        else:
                            z_eval = project_sphere(r_vec - r_bar)  # centered sphere for fair comparison

                        # Score all (s, a) pairs
                        for s in range(n_states):
                            # True ID values
                            v_ids = [(M_true[s, a] * r_vec).sum().item() for a in range(n_id_actions)]
                            v_opt = max(v_ids)
                            is_low_state = v_opt < r_bar

                            s_rep = s_feats[s].unsqueeze(0).expand(n_actions, -1)
                            z_rep = z_eval.unsqueeze(0).expand(n_actions, -1)
                            x_all = torch.cat([s_rep, a_feats, z_rep], dim=-1)
                            out = f_net(x_all)
                            if arm.startswith("Simplex-FB"):
                                F_eval = F.softmax(out, dim=-1)
                                qs = (F_eval * z_eval.unsqueeze(0)).sum(dim=-1)
                            elif arm == "1-line Pos-FB":
                                qs = (F.softplus(out) * z_eval.unsqueeze(0)).sum(dim=-1)
                            else:
                                qs = (out * z_eval.unsqueeze(0)).sum(dim=-1)

                            a_chosen = int(torch.argmax(qs).item())
                            is_ood = a_chosen >= n_id_actions
                            v_chosen = 0.0 if is_ood else v_ids[a_chosen]
                            ratio = 100.0 * v_chosen / max(v_opt, 1e-6)
                            ret_all.append(ratio)
                            ood_picks.append(100.0 if is_ood else 0.0)
                            if is_low_state:
                                ret_low_val.append(ratio)
                                ood_picks_low.append(100.0 if is_ood else 0.0)
                            if polarity == "pos":
                                ret_pos.append(ratio)
                            else:
                                ret_neg.append(ratio)

                seed_metrics.append({
                    "overall_opt_return_pct": float(np.mean(ret_all)),
                    "low_value_opt_return_pct": float(np.mean(ret_low_val)),
                    "pos_z_return_pct": float(np.mean(ret_pos)),
                    "neg_z_return_pct": float(np.mean(ret_neg)),
                    "ood_pick_rate_pct": float(np.mean(ood_picks)),
                    "low_value_ood_pick_rate_pct": float(np.mean(ood_picks_low)),
                })

        agg = {k: round(float(np.mean([m[k] for m in seed_metrics])), 2) for k in seed_metrics[0]}
        agg["per_seed"] = seed_metrics
        agg_out[arm] = agg
    return agg_out


# ---------------------------------------------------------------------------
# Regime C: Factored-State Non-Negative Rank Expressivity & Hinge Bhattacharyya Audit
# ---------------------------------------------------------------------------
def run_regime_c(device: torch.device) -> dict:
    """6x6=36 factored-state MDP testing non-negative rank d in {16, 50, 128, 256} vs signed FB
    AND strong Bhattacharyya (no hinge, lam=0.5) vs patched hinge Bhattacharyya (tau_0=0.25, lam=0.02).
    """
    G_side, gamma = 6, 0.90
    S = G_side * G_side
    P_tr = torch.zeros((S, S), device=device, dtype=torch.float32)
    for r in range(G_side):
        for c in range(G_side):
            s = r * G_side + c
            # Factored independent motion along row & col
            nbrs = [
                (r, c, 0.20),
                ((r + 1) % G_side, c, 0.35),
                (r, (c + 1) % G_side, 0.35),
                ((r - 1) % G_side, c, 0.05),
                (r, (c - 1) % G_side, 0.05),
            ]
            for nr, nc, prob in nbrs:
                P_tr[s, nr * G_side + nc] += prob

    I_S = torch.eye(S, device=device, dtype=torch.float64)
    M_star = (P_tr.double() @ ((1.0 - gamma) * torch.linalg.inv(I_S - gamma * P_tr.double()))).float()
    rho_s = torch.full((S,), 1.0 / S, device=device, dtype=torch.float32)
    rho_next = rho_s @ P_tr
    s_cdf = torch.cumsum(rho_s, dim=0)

    # Factored coordinates as continuous features
    coords = torch.tensor(
        [[math.sin(2 * math.pi * r / G_side), math.cos(2 * math.pi * r / G_side),
          math.sin(2 * math.pi * c / G_side), math.cos(2 * math.pi * c / G_side)]
         for r in range(G_side) for c in range(G_side)],
        device=device, dtype=torch.float32,
    )

    N, steps = 512, 1500
    off_mask = ~torch.eye(N, dtype=torch.bool, device=device)

    def run_factored(kind: str, d: int, lam_div: float, tau_0: float, seed: int) -> dict:
        torch.manual_seed(seed)
        f_net = _CrucibleEncoder(4, 160, d).to(device)
        b_net = _CrucibleEncoder(4, 160, d).to(device)
        tf_net = _CrucibleEncoder(4, 160, d).to(device)
        tb_net = _CrucibleEncoder(4, 160, d).to(device)
        tf_net.load_state_dict(f_net.state_dict())
        tb_net.load_state_dict(b_net.state_dict())
        lz_ema = LogZEMA(d, eta=0.02).to(device)
        lz_tgt = LogZEMA(d, eta=0.02).to(device)
        opt = torch.optim.Adam(list(f_net.parameters()) + list(b_net.parameters()), lr=2e-3)
        eff_proto = float("nan")

        for _ in range(steps):
            s_idx, sp_idx = _sample_transitions(P_tr, s_cdf, N)
            xs, xsp = coords[s_idx], coords[sp_idx]
            opt.zero_grad()
            if kind == "FB":
                F_b = f_net(xs)
                B_b = project_sphere(b_net(xsp))
                M_b = F_b @ B_b.T
                with torch.no_grad():
                    tM_b = tf_net(xsp) @ project_sphere(tb_net(xsp)).T
                Cov = B_b @ B_b.T
                loss = (0.5 * (M_b - gamma * tM_b)[off_mask].pow(2).mean()
                        - (1.0 - gamma) * M_b.diag().mean()
                        + 0.05 * (Cov[off_mask].pow(2).mean() - 2.0 * Cov.diag().mean()))
            else:
                F_b, log_F_b = SimplexFBMath.forward_simplex(f_net(xs))
                raw_b = b_net(xsp)
                b_clip = soft_clip_logits(raw_b, clip_val=10.0)
                lz = lz_ema.update(b_clip)
                B_b, log_B_b, _ = SimplexFBMath.backward_ema_basis(raw_b, lz, clip_val=10.0)
                with torch.no_grad():
                    tF_b, _ = SimplexFBMath.forward_simplex(tf_net(xsp))
                    tb_raw = tb_net(xsp)
                    tlz = lz_tgt.update(soft_clip_logits(tb_raw, clip_val=10.0))
                    tB_b, _, _ = SimplexFBMath.backward_ema_basis(tb_raw, tlz, clip_val=10.0)
                out = SimplexFBMath.bregman_kl_bellman_loss(
                    F_b, log_F_b, F_b, log_F_b, B_b, log_B_b, tF_b, tF_b, tB_b, gamma=gamma
                )
                div_l, _, eff_proto = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=tau_0, log_B_ema=log_B_b)
                loss = out["loss"] + lam_div * div_l + 1e-4 * raw_b.pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(f_net.parameters()) + list(b_net.parameters()), 10.0)
            opt.step()
            with torch.no_grad():
                for p, tp in zip(f_net.parameters(), tf_net.parameters()):
                    tp.lerp_(p, 0.02)
                for p, tp in zip(b_net.parameters(), tb_net.parameters()):
                    tp.lerp_(p, 0.02)

        with torch.no_grad():
            if kind == "FB":
                F_all = f_net(coords)
                B_all = project_sphere(b_net(coords))
                M_hat = (F_all @ B_all.T) * rho_next.unsqueeze(0)
                H_ratio = None
                ep_val = None
            else:
                F_all, _ = SimplexFBMath.forward_simplex(f_net(coords))
                b_all = soft_clip_logits(b_net(coords), clip_val=10.0)
                b_sh = b_all - b_all.max(dim=0, keepdim=True).values
                exp_b = torch.exp(b_sh)
                B_pop = exp_b / (rho_next.unsqueeze(1) * exp_b).sum(dim=0, keepdim=True)
                M_hat = (F_all @ B_pop.T) * rho_next.unsqueeze(0)
                H_ratio = round(float(SimplexFBMath.simplex_entropy_ratio(F_all).item()), 4)
                _, _, ep_val = SimplexFBMath.bhattacharyya_diversity_loss(b_all, tau_0=tau_0)
                ep_val = round(ep_val, 3)
            tv = float((0.5 * (M_hat - M_star).abs().sum(dim=-1)).mean().item())
            return {"tv_mean": tv, "H_F_ratio": H_ratio, "eff_proto_per_state": ep_val}

    rank_sweep = {}
    for d in [16, 50, 128, 256]:
        fb_runs = [run_factored("FB", d, 0.0, 0.25, s) for s in PROBE_SEEDS]
        sfb_runs = [run_factored("Simplex-FB", d, 0.02, 0.25, s) for s in PROBE_SEEDS]
        rank_sweep[f"d_{d}"] = {
            "FB_tv_mean": round(float(np.mean([r["tv_mean"] for r in fb_runs])), 5),
            "Simplex_FB_tv_mean": round(float(np.mean([r["tv_mean"] for r in sfb_runs])), 5),
            "Simplex_FB_H_F_ratio": round(float(np.mean([r["H_F_ratio"] for r in sfb_runs])), 4),
            "Simplex_FB_eff_proto_per_state": round(float(np.mean([r["eff_proto_per_state"] for r in sfb_runs])), 3),
        }

    # Explicit Reviewer #44 P1-3 ablation at d=50: strong no-hinge (lam=0.5, tau_0=0.0) vs patched hinge (lam=0.02, tau_0=0.25)
    strong_runs = [run_factored("Simplex-FB", 50, 0.5, 0.0, s) for s in PROBE_SEEDS]
    hinge_runs = [run_factored("Simplex-FB", 50, 0.02, 0.25, s) for s in PROBE_SEEDS]
    div_ablation = {
        "strong_no_hinge_lam0.5": {
            "tv_mean": round(float(np.mean([r["tv_mean"] for r in strong_runs])), 5),
            "eff_proto_per_state": round(float(np.mean([r["eff_proto_per_state"] for r in strong_runs])), 3),
            "H_F_ratio": round(float(np.mean([r["H_F_ratio"] for r in strong_runs])), 4),
        },
        "patched_hinge_tau0.25_lam0.02": {
            "tv_mean": round(float(np.mean([r["tv_mean"] for r in hinge_runs])), 5),
            "eff_proto_per_state": round(float(np.mean([r["eff_proto_per_state"] for r in hinge_runs])), 3),
            "H_F_ratio": round(float(np.mean([r["H_F_ratio"] for r in hinge_runs])), 4),
        },
    }
    return {"rank_sweep_factored_36": rank_sweep, "bhattacharyya_hinge_ablation_d50": div_ablation}


# ---------------------------------------------------------------------------
# Regime D: Real RTX 5090 Strict FP32 Throughput Benchmark (B=1024, preprocess=True)
# ---------------------------------------------------------------------------
def run_regime_d_throughput(device: torch.device, obs_dim: int = 42, act_dim: int = 9,
                            B: int = 1024, warmup: int = 30, iters: int = 120) -> dict:
    """Real synchronized RTX 5090 FP32 steps/s benchmark across all ExORL Stage-0b architectures."""
    configs = [
        ("FB (d=50)", "fb", 50, 1024, False),
        ("FB (d=128)", "fb", 128, 1024, False),
        ("FB-EqualWC+SimbaV2 (d=128, H=1536)", "fb", 128, 1536, True),
        ("1-line Pos-FB (d=128)", "pos_fb", 128, 1024, False),
        ("1-line Huber-L2 FB (d=128)", "huber_fb", 128, 1024, False),
        ("VC-FB (d=128)", "vc_fb", 128, 1024, False),
        ("Normalized-FB (log-linear, d=128)", "norm_fb", 128, 1024, False),
        ("Simplex-FB (Ours, d=128)", "simplex_fb", 128, 1024, False),
    ]
    obs = torch.randn((B, obs_dim), device=device, dtype=torch.float32)
    act = torch.tanh(torch.randn((B, act_dim), device=device, dtype=torch.float32))
    nobs = torch.randn((B, obs_dim), device=device, dtype=torch.float32)
    off_mask = ~torch.eye(B, dtype=torch.bool, device=device)
    eye = torch.eye(B, device=device, dtype=torch.float32)
    gamma = 0.98

    out = {"obs_dim": obs_dim, "act_dim": act_dim, "batch_size": B, "iters": iters, "arms": {}}
    fb_128_sps = None

    for name, kind, d, hidden, simba in configs:
        fwd = TwinForwardNet(obs_dim, act_dim, d, hidden_dim=hidden, feature_dim=512, preprocess=True, simba=simba).to(device)
        bwd = BackwardNet(obs_dim, d, hidden_dim=512, norm_l2=(kind != "simplex_fb" and kind != "pos_fb"), simba=simba).to(device)
        tfwd = TwinForwardNet(obs_dim, act_dim, d, hidden_dim=hidden, feature_dim=512, preprocess=True, simba=simba).to(device)
        tbwd = BackwardNet(obs_dim, d, hidden_dim=512, norm_l2=(kind != "simplex_fb" and kind != "pos_fb"), simba=simba).to(device)
        actor = TwoStreamActor(obs_dim, d, act_dim, hidden_dim=hidden, feature_dim=512, preprocess=True).to(device)
        lz_ema = LogZEMA(d, eta=0.02).to(device)
        opt_fb = torch.optim.Adam(list(fwd.parameters()) + list(bwd.parameters()), lr=1e-4)
        opt_act = torch.optim.Adam(actor.parameters(), lr=1e-4)
        z = sample_zero_mean_sphere(B, d, device=device) if kind == "simplex_fb" else sample_sphere(B, d, device=device)

        def one_step():
            opt_fb.zero_grad(set_to_none=True)
            with torch.no_grad():
                na = (actor(nobs, z) + 0.2 * torch.randn_like(act).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)
                tf1, tf2 = tfwd(nobs, na, z)
                tb = tbwd(nobs)
            f1, f2 = fwd(obs, act, z)
            b = bwd(nobs)
            if kind == "simplex_fb":
                F1, lF1 = SimplexFBMath.forward_simplex(f1)
                F2, lF2 = SimplexFBMath.forward_simplex(f2)
                b_clip = soft_clip_logits(b, 10.0)
                lz = lz_ema.update(b_clip)
                B_e, lB_e, _ = SimplexFBMath.backward_ema_basis(b, lz, 10.0)
                with torch.no_grad():
                    tF1, _ = SimplexFBMath.forward_simplex(tf1)
                    tF2, _ = SimplexFBMath.forward_simplex(tf2)
                    tB_e, _, _ = SimplexFBMath.backward_ema_basis(tb, lz, 10.0)
                res = SimplexFBMath.bregman_kl_bellman_loss(F1, lF1, F2, lF2, B_e, lB_e, tF1, tF2, tB_e, gamma)
                div_l, _, _ = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=0.25, log_B_ema=lB_e)
                a_ood = torch.empty_like(act).uniform_(-1.0, 1.0)
                fo1, fo2 = fwd(obs, a_ood, z)
                ood_l = 0.5 * (SimplexFBMath.ood_antipodal_pessimism_kl(fo1, z, 1.5)
                               + SimplexFBMath.ood_antipodal_pessimism_kl(fo2, z, 1.5))
                loss = res["loss"] + 0.02 * div_l + 0.05 * ood_l
            elif kind == "norm_fb":
                l1 = (f1 @ b.T) / math.sqrt(d)
                l2 = (f2 @ b.T) / math.sqrt(d)
                with torch.no_grad():
                    pb = 0.5 * (F.softmax((tf1 @ tb.T) / math.sqrt(d), dim=-1) + F.softmax((tf2 @ tb.T) / math.sqrt(d), dim=-1))
                    qt = (1.0 - gamma) * eye + gamma * pb
                loss = -0.5 * ((qt * F.log_softmax(l1, dim=-1)).sum(-1).mean() + (qt * F.log_softmax(l2, dim=-1)).sum(-1).mean())
            else:
                if kind == "pos_fb":
                    f1, f2, b = F.softplus(f1), F.softplus(f2), F.softplus(b)
                    b = b * (math.sqrt(d) / b.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    tf1, tf2, tb = F.softplus(tf1), F.softplus(tf2), F.softplus(tb)
                    tb = tb * (math.sqrt(d) / tb.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                M1, M2 = f1 @ b.T, f2 @ b.T
                with torch.no_grad():
                    tM = torch.min(tf1 @ tb.T, tf2 @ tb.T)
                if kind == "huber_fb":
                    fb_off = 0.5 * (F.huber_loss(M1[off_mask], (gamma * tM)[off_mask], delta=5.0)
                                    + F.huber_loss(M2[off_mask], (gamma * tM)[off_mask], delta=5.0))
                else:
                    fb_off = 0.5 * ((M1 - gamma * tM)[off_mask].pow(2).mean() + (M2 - gamma * tM)[off_mask].pow(2).mean())
                fb_diag = -(1.0 - gamma) * (M1.diag().mean() + M2.diag().mean())
                Cov = b @ b.T
                orth = Cov[off_mask].pow(2).mean() - 2.0 * Cov.diag().mean()
                loss = fb_off + fb_diag + orth
                if kind == "vc_fb":
                    a_ood = torch.empty_like(act).uniform_(-1.0, 1.0)
                    fo1, fo2 = fwd(obs, a_ood, z)
                    loss = loss + 0.05 * ((fo1 * z).sum(-1).mean() + (fo2 * z).sum(-1).mean())
            loss.backward()
            opt_fb.step()

            opt_act.zero_grad(set_to_none=True)
            pi_a = actor(obs, z)
            qf1, qf2 = fwd(obs, pi_a, z)
            if kind == "simplex_fb":
                qf1, _ = SimplexFBMath.forward_simplex(qf1)
                qf2, _ = SimplexFBMath.forward_simplex(qf2)
            elif kind == "pos_fb":
                qf1, qf2 = F.softplus(qf1), F.softplus(qf2)
            q1, q2 = (qf1 * z).sum(-1), (qf2 * z).sum(-1)
            act_loss = -torch.min(q1, q2).mean()
            act_loss.backward()
            opt_act.step()

        for _ in range(warmup):
            one_step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            one_step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = iters / dt
        if name == "FB (d=128)":
            fb_128_sps = sps
        out["arms"][name] = {
            "steps_per_sec": round(sps, 2),
            "ms_per_step": round(1000.0 * dt / iters, 3),
            "params_total": sum(p.numel() for p in fwd.parameters())
            + sum(p.numel() for p in bwd.parameters())
            + sum(p.numel() for p in actor.parameters()),
        }

    for name, d_info in out["arms"].items():
        d_info["wallclock_ratio_vs_fb128"] = round(fb_128_sps / d_info["steps_per_sec"], 3)
    return out


def main() -> None:
    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print("[Stage-0a] Running Regime A (Exact Peaked-Density Crucible, 12 arms x 3 eps x 2 seeds)...", flush=True)
    reg_a = run_regime_a(device)
    print(f"[Stage-0a] Regime A done in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    print("[Stage-0a] Running Regime B (Low-Value State & Antipodal OOD Crucible, 9 arms x 2 seeds)...", flush=True)
    reg_b = run_regime_b(device)
    print(f"[Stage-0a] Regime B done in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    print("[Stage-0a] Running Regime C (Factored-State Non-Negative Rank & Hinge Bhattacharyya Audit)...", flush=True)
    reg_c = run_regime_c(device)
    print(f"[Stage-0a] Regime C done in {time.time() - t2:.1f}s", flush=True)

    t3 = time.time()
    print("[Stage-0a] Running Regime D (Real RTX 5090 Strict FP32 steps/s Throughput Benchmark)...", flush=True)
    reg_d_jaco = run_regime_d_throughput(device, obs_dim=42, act_dim=9, B=1024)
    reg_d_quad = run_regime_d_throughput(device, obs_dim=78, act_dim=12, B=1024)
    print(f"[Stage-0a] Regime D done in {time.time() - t3:.1f}s", flush=True)

    # Gate evaluation summary
    ours_eps3 = reg_a["eps_0.001"]["Simplex-FB (Ours)"]
    comp_arms = [k for k in reg_a["eps_0.001"] if not k.startswith("Simplex-FB")]
    best_comp_tv_rare = min(reg_a["eps_0.001"][k]["tv_rare_src"] for k in comp_arms)
    best_comp_q_rare = min(reg_a["eps_0.001"][k]["sparse_q_err_rare_src"] for k in comp_arms)

    ours_b = reg_b["Simplex-FB (z-Pess beta=2.0)"]
    comp_b_arms = ["FB", "1-line Pos-FB", "VC-FB", "MC-FB"]
    best_comp_b_overall = max(reg_b[k]["overall_opt_return_pct"] for k in comp_b_arms)
    best_comp_b_low = max(reg_b[k]["low_value_opt_return_pct"] for k in comp_b_arms)

    wc_ratio_jaco = reg_d_jaco["arms"]["Simplex-FB (Ours, d=128)"]["wallclock_ratio_vs_fb128"]
    wc_ratio_quad = reg_d_quad["arms"]["Simplex-FB (Ours, d=128)"]["wallclock_ratio_vs_fb128"]

    summary = {
        "version": "post_review44_v2",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "strict_fp32": True,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "probe_seeds": PROBE_SEEDS,
        "total_elapsed_s": round(time.time() - t0, 2),
        "gate_check": {
            "eps1e3_ours_tv_rare_src": ours_eps3["tv_rare_src"],
            "eps1e3_best_comparator_tv_rare_src": best_comp_tv_rare,
            "eps1e3_tv_rare_reduction_x": round(best_comp_tv_rare / max(ours_eps3["tv_rare_src"], 1e-6), 2),
            "eps1e3_ours_q_rare_src": ours_eps3["sparse_q_err_rare_src"],
            "eps1e3_best_comparator_q_rare_src": best_comp_q_rare,
            "eps1e3_q_rare_reduction_x": round(best_comp_q_rare / max(ours_eps3["sparse_q_err_rare_src"], 1e-6), 2),
            "eps1e3_ours_H_F_ratio": ours_eps3["H_F_ratio"],
            "eps1e3_ours_eff_proto_per_state": ours_eps3["eff_proto_per_state"],
            "regime_b_ours_overall_pct": ours_b["overall_opt_return_pct"],
            "regime_b_best_comp_overall_pct": best_comp_b_overall,
            "regime_b_gain_overall_pp": round(ours_b["overall_opt_return_pct"] - best_comp_b_overall, 2),
            "regime_b_ours_low_value_pct": ours_b["low_value_opt_return_pct"],
            "regime_b_best_comp_low_value_pct": best_comp_b_low,
            "regime_b_barycenter_v1_low_value_pct": reg_b["Simplex-FB (Barycenter v1)"]["low_value_opt_return_pct"],
            "wallclock_ratio_jaco_vs_fb128": wc_ratio_jaco,
            "wallclock_ratio_quad_vs_fb128": wc_ratio_quad,
        },
        "regime_a_peaked_density": reg_a,
        "regime_b_low_value_antipodal_ood": reg_b,
        "regime_c_factored_rank_and_hinge_div": reg_c,
        "regime_d_throughput_jaco": reg_d_jaco,
        "regime_d_throughput_quadruped": reg_d_quad,
    }
    out_path = Path("/root/qll/ar-exp/AR101-08/results/stage0a_crucible_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Stage-0a] GATE CHECK SUMMARY:", flush=True)
    print(json.dumps(summary["gate_check"], indent=2), flush=True)


if __name__ == "__main__":
    main()
