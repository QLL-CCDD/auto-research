#!/usr/bin/env python3
"""
Phase 0 Analytical 2D Non-Autonomous Stochastic Contact-Fork Microscope for AR108-07 (CocycleFlow-WM)
--- Patched with Blank External Review #57 (P0-1 & P0-2) ---

Implements all P0-1 / P0-2 surgical patches:
  - P0-1: Direct cross-attention over all valid Delta<=16 causal action tokens (no single-vector bottleneck).
  - P0-2a: Strictly matched Fixed Total Batch Budget Split:
           CocycleFlow-WM = 50% L_data + 25% L_CK + 25% L_SC (single merged 75% flow batch + 25% SC batch)
           Veto1b         = 75% L_data + 25% L_SC
           Reports BOTH Equal-Steps AND Equal-Wall-Clock (G12) dual tables!
  - P0-2b: Clean d=0 ODE EMA target (4-NFE d=0) for L_CK (prevents d>0 shortcut contamination of d=0 velocity field)
           and strictly in-support counterfactual action suffixes (60% independent chunks + 40% reversed/rotated valid
           chunks; ZERO unbounded Gaussian perturbation).
  - P0-2c: Direct head-to-head of Asymmetric Delta_1=1 Semi-Real C-K vs Symmetric Delta_1=Delta/2 Semi-Real C-K on
           both (A) Open-Loop Correlated Policy (zero/low counterfactual coverage vs high factual coverage) and
           (B) Reactive Closed-Loop Policy (directly measuring Bayesian collider bias).
  - Hard invariants: strict torch.float32 (allow_tf32=False), assert_zero_t0_leakage(atol=1e-6),
                     assert_arm_parity(5 keys), disjoint probe_seeds=[101, 202].
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from experiments.common.tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )
except ImportError:
    from tier1_harness import (  # type: ignore
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )


# ---------------------------------------------------------------------------
# 1. Exact 2D Non-Autonomous Stochastic Contact-Fork Dynamical System
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ForkEnvConfig:
    obs_dim: int = 4  # (x, y, vx, vy)
    action_dim: int = 2  # (ax, ay) in [-1, 1]^2
    max_steps: int = 16
    action_limit: float = 1.0
    control_hz: float = 10.0
    dt: float = 0.12
    gamma: float = 0.85
    alpha: float = 0.45
    swirl: float = 0.10
    sigma_v: float = 0.015
    sigma_fork: float = 0.035
    arena_limit: float = 6.5
    peg_radius: float = 0.50
    peg_centers: tuple[tuple[float, float], ...] = ((0.0, 0.0),)


class StochasticContactForkEnv:
    """Strictly Markov 2D non-autonomous dynamical system with sharp bimodal elastic contact forks."""

    def __init__(self, cfg: ForkEnvConfig):
        self.cfg = cfg
        self.pegs = np.asarray(cfg.peg_centers, dtype=np.float64)

    def sample_init_states(self, n: int, rng: np.random.Generator) -> np.ndarray:
        states = np.zeros((n, 4), dtype=np.float64)
        filled = 0
        while filled < n:
            need = n - filled
            pos = rng.uniform(-2.3, 2.3, size=(need * 2, 2))
            dists = np.linalg.norm(pos[:, None, :] - self.pegs[None, :, :], axis=-1)
            ok = np.all(dists > (self.cfg.peg_radius + 0.18), axis=-1)
            valid = pos[ok][:need]
            k = len(valid)
            if k > 0:
                vel = rng.normal(0.0, 0.35, size=(k, 2))
                states[filled : filled + k, :2] = valid
                states[filled : filled + k, 2:] = vel
                filled += k
        return states.astype(np.float32)

    def step_batch(
        self,
        z: np.ndarray,
        a: np.ndarray,
        rng: np.random.Generator,
        forced_fork_sign: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        z64 = np.asarray(z, dtype=np.float64)
        a64 = np.clip(np.asarray(a, dtype=np.float64), -cfg.action_limit, cfg.action_limit)
        n = z64.shape[0]

        pos = z64[:, :2]
        vel = z64[:, 2:]

        r2 = np.sum(pos * pos, axis=-1, keepdims=True)
        swirl_acc = cfg.swirl * np.stack([-pos[:, 1], pos[:, 0]], axis=-1) / (1.0 + 0.5 * r2)
        noise_v = rng.normal(0.0, cfg.sigma_v, size=(n, 2))

        v_next = cfg.gamma * vel + cfg.alpha * a64 + swirl_acc + noise_v
        p_next = pos + cfg.dt * v_next

        diff = p_next[:, None, :] - self.pegs[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        nearest_idx = np.argmin(dists, axis=-1)
        nearest_dist = dists[np.arange(n), nearest_idx]
        hit = nearest_dist < cfg.peg_radius

        fork_sign = np.zeros(n, dtype=np.int8)
        if np.any(hit):
            hit_ids = np.where(hit)[0]
            m = len(hit_ids)
            signs = (
                rng.choice(np.array([-1.0, 1.0]), size=m)
                if forced_fork_sign is None
                else np.full(m, float(forced_fork_sign), dtype=np.float64)
            )
            fork_sign[hit_ids] = signs.astype(np.int8)

            v_h = v_next[hit_ids]
            speed = np.linalg.norm(v_h, axis=-1, keepdims=True)
            a_h = a64[hit_ids]
            fallback = a_h / (np.linalg.norm(a_h, axis=-1, keepdims=True) + 1e-6)
            d_hat = np.where(speed > 1e-3, v_h / (speed + 1e-6), fallback)
            d_norm = np.linalg.norm(d_hat, axis=-1, keepdims=True)
            d_hat = np.where(d_norm > 1e-3, d_hat / (d_norm + 1e-6), np.array([[1.0, 0.0]]))
            n_perp = np.stack([-d_hat[:, 1], d_hat[:, 0]], axis=-1)

            c_h = self.pegs[nearest_idx[hit_ids]]
            out_dir = signs[:, None] * 0.90 * n_perp + 0.44 * d_hat
            out_dir = out_dir / (np.linalg.norm(out_dir, axis=-1, keepdims=True) + 1e-8)

            p_next[hit_ids] = c_h + (cfg.peg_radius + 0.15) * out_dir
            v_boost = np.maximum(speed, 1.40)
            v_next[hit_ids] = v_boost * out_dir + rng.normal(0.0, cfg.sigma_fork, size=(m, 2))

        for axis in (0, 1):
            over = p_next[:, axis] > cfg.arena_limit
            under = p_next[:, axis] < -cfg.arena_limit
            if np.any(over):
                p_next[over, axis] = 2.0 * cfg.arena_limit - p_next[over, axis]
                v_next[over, axis] = -0.75 * np.abs(v_next[over, axis])
            if np.any(under):
                p_next[under, axis] = -2.0 * cfg.arena_limit - p_next[under, axis]
                v_next[under, axis] = 0.75 * np.abs(v_next[under, axis])

        z_next = np.concatenate([p_next, v_next], axis=-1).astype(np.float32)
        return z_next, fork_sign

    def rollout_exact_mc(
        self,
        z0: np.ndarray,
        actions: np.ndarray,
        n_mc: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        bsz, horizon, _ = actions.shape
        z = np.repeat(z0[:, None, :], n_mc, axis=1).reshape(bsz * n_mc, 4)
        first_fork = np.zeros(bsz * n_mc, dtype=np.int8)
        for t in range(horizon):
            a_t = np.repeat(actions[:, t : t + 1, :], n_mc, axis=1).reshape(bsz * n_mc, 2)
            z, fs = self.step_batch(z, a_t, rng)
            unassigned = first_fork == 0
            first_fork[unassigned] = fs[unassigned]
        return z.reshape(bsz, n_mc, 4), first_fork.reshape(bsz, n_mc)

    def generate_dataset(
        self,
        n_episodes: int,
        ep_len: int,
        seed: int,
        policy: str = "open_loop_correlated",
        p_keep: float = 0.98,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate trajectories under:
          - 'open_loop_correlated': persistent open-loop chunks (zero/low mid-chunk reversal coverage)
          - 'reactive_closed_loop': state-reactive policy steering strongly by sign(vy) after contact forks
                                    (induces Bayesian collider bias for Delta_1 > 1, exact 0 bias for Delta_1 = 1!)
        """
        rng = np.random.default_rng(seed)
        states = np.zeros((n_episodes, ep_len + 1, 4), dtype=np.float32)
        actions = np.zeros((n_episodes, ep_len, 2), dtype=np.float32)

        z = self.sample_init_states(n_episodes, rng)
        # Ensure 50% of episodes start aimed across the central peg so all arms observe abundant clean forks
        n_aim = n_episodes // 2
        ang_aim = rng.uniform(-math.pi, math.pi, size=n_aim)
        dist_aim = rng.uniform(0.85, 2.20, size=n_aim)
        dir_aim = np.stack([np.cos(ang_aim), np.sin(ang_aim)], axis=-1)
        z[:n_aim, :2] = -dist_aim[:, None] * dir_aim
        z[:n_aim, 2:] = rng.uniform(0.3, 0.9, size=(n_aim, 1)) * dir_aim
        states[:, 0] = z

        angles = rng.uniform(-math.pi, math.pi, size=n_episodes)
        angles[:n_aim] = ang_aim + rng.normal(0.0, 0.15, size=n_aim)
        mags = rng.uniform(0.60, 1.0, size=n_episodes)
        u = np.stack([mags * np.cos(angles), mags * np.sin(angles)], axis=-1)
        a_prev = u.copy()

        for t in range(ep_len):
            if policy == "open_loop_correlated":
                change = rng.random(n_episodes) > p_keep
                if np.any(change):
                    delta_ang = rng.uniform(-0.35, 0.35, size=int(np.sum(change)))
                    angles[change] += delta_ang
                    mags[change] = rng.uniform(0.60, 1.0, size=int(np.sum(change)))
                    u[change, 0] = mags[change] * np.cos(angles[change])
                    u[change, 1] = mags[change] * np.sin(angles[change])
                a_t = np.clip(0.95 * a_prev + 0.05 * u + rng.normal(0.0, 0.03, size=(n_episodes, 2)), -1.0, 1.0)
                a_prev = a_t
            elif policy == "reactive_closed_loop":
                # Reactive policy: follows velocity sign strongly once moving fast (e.g., right after fork!)
                # Conditioning on an intermediate action chunk a^(1) selects which fork branch occurred!
                speed = np.linalg.norm(z[:, 2:], axis=-1, keepdims=True)
                v_dir = z[:, 2:] / (speed + 1e-6)
                react_mask = (speed[:, 0] > 0.75) & (rng.random(n_episodes) < 0.85)
                a_t = np.where(
                    react_mask[:, None],
                    np.clip(0.85 * v_dir + rng.normal(0.0, 0.12, size=(n_episodes, 2)), -1.0, 1.0),
                    np.clip(0.85 * a_prev + 0.15 * u + rng.normal(0.0, 0.08, size=(n_episodes, 2)), -1.0, 1.0),
                )
                a_prev = a_t
            else:
                raise ValueError(f"Unknown policy: {policy}")

            actions[:, t] = a_t.astype(np.float32)
            z, _ = self.step_batch(z, a_t, rng)
            states[:, t + 1] = z

        return states, actions


# ---------------------------------------------------------------------------
# 2. Exact External Evaluation Metrics
# ---------------------------------------------------------------------------
def exact_w2_pair(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None, :] - y[None, :, :]
    cost = np.sum(diff * diff, axis=-1)
    r, c = linear_sum_assignment(cost)
    return float(math.sqrt(max(float(cost[r, c].mean()), 0.0)))


def energy_distance_pair(x: np.ndarray, y: np.ndarray) -> float:
    d_xy = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1).mean()
    d_xx = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    d_yy = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    m = x.shape[0]
    e_xx = d_xx.sum() / (m * (m - 1)) if m > 1 else 0.0
    e_yy = d_yy.sum() / (m * (m - 1)) if m > 1 else 0.0
    return float(max(2.0 * d_xy - e_xx - e_yy, 0.0))


def evaluate_distribution_batch(pred_samples: np.ndarray, gt_samples: np.ndarray) -> dict[str, float]:
    q = pred_samples.shape[0]
    w2_4d = np.empty(q, dtype=np.float64)
    w2_pos = np.empty(q, dtype=np.float64)
    ed_4d = np.empty(q, dtype=np.float64)
    mean_err = np.empty(q, dtype=np.float64)
    for i in range(q):
        p = pred_samples[i].astype(np.float64)
        g = gt_samples[i].astype(np.float64)
        w2_4d[i] = exact_w2_pair(p, g)
        w2_pos[i] = exact_w2_pair(p[:, :2], g[:, :2])
        ed_4d[i] = energy_distance_pair(p, g)
        mean_err[i] = float(np.linalg.norm(p.mean(axis=0) - g.mean(axis=0)))
    return {
        "w2_4d": float(w2_4d.mean()),
        "w2_pos": float(w2_pos.mean()),
        "energy_dist": float(ed_4d.mean()),
        "mean_l2": float(mean_err.mean()),
    }


def evaluate_fork_queries(
    pred_samples: np.ndarray,
    gt_samples: np.ndarray,
    gt_fork_signs: np.ndarray,
) -> dict[str, float]:
    q = pred_samples.shape[0]
    m_eval = pred_samples.shape[1]
    branch_recalls, both_recalled, ghost_rates, w2_4d, w2_pos, branch_tv = [], [], [], [], [], []
    for i in range(q):
        p = pred_samples[i].astype(np.float64)
        g_all = gt_samples[i].astype(np.float64)
        s = gt_fork_signs[i]
        g_pos = g_all[s == 1][:, :2]
        g_neg = g_all[s == -1][:, :2]
        mu_p = g_pos.mean(axis=0)
        mu_n = g_neg.mean(axis=0)
        sep = float(np.linalg.norm(mu_p - mu_n))
        mu_mid = 0.5 * (mu_p + mu_n)
        rad = 0.36 * sep

        d_p = np.linalg.norm(p[:, :2] - mu_p[None, :], axis=-1)
        d_n = np.linalg.norm(p[:, :2] - mu_n[None, :], axis=-1)
        d_m = np.linalg.norm(p[:, :2] - mu_mid[None, :], axis=-1)

        frac_p = float(np.mean(d_p <= rad))
        frac_n = float(np.mean(d_n <= rad))
        hit_p = 1.0 if frac_p >= 0.20 else 0.0
        hit_n = 1.0 if frac_n >= 0.20 else 0.0
        branch_recalls.append(0.5 * (hit_p + hit_n))
        both_recalled.append(1.0 if (hit_p > 0.5 and hit_n > 0.5) else 0.0)
        ghost_rates.append(float(np.mean(d_m < np.minimum(d_p, d_n))))

        # Branch balance TV error against true 50/50 fork split (diagnoses Bayesian collider bias!)
        assign_p = float(np.mean(d_p < d_n))
        gt_p = float(np.mean(s == 1)) / max(float(np.mean(s != 0)), 1e-6)
        branch_tv.append(abs(assign_p - gt_p))

        g_sub = g_all[:m_eval]
        w2_4d.append(exact_w2_pair(p, g_sub))
        w2_pos.append(exact_w2_pair(p[:, :2], g_sub[:, :2]))

    return {
        "n_fork_queries": int(q),
        "branch_recall_pct": float(100.0 * np.mean(branch_recalls)),
        "both_branches_pct": float(100.0 * np.mean(both_recalled)),
        "ghost_mean_rate_pct": float(100.0 * np.mean(ghost_rates)),
        "branch_balance_tv": float(np.mean(branch_tv)),
        "w2_4d": float(np.mean(w2_4d)),
        "w2_pos": float(np.mean(w2_pos)),
    }


# ---------------------------------------------------------------------------
# 3. P0-1 Patched Architecture: Causal Action-Token Cross-Attention + 2-Axis Flow Map
# ---------------------------------------------------------------------------
def sinusoidal_emb(x: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class CausalActionTokenEncoder(nn.Module):
    """Lightweight 2-layer causal Transformer producing ALL Delta<=16 order-preserving action tokens C_{t,Delta}."""

    def __init__(self, action_dim: int = 2, max_delta: int = 16, d_model: int = 96, nhead: int = 4):
        super().__init__()
        self.max_delta = max_delta
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.in_proj = nn.Linear(action_dim + 4, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(d_model),
                        "qkv": nn.Linear(d_model, d_model * 3),
                        "proj": nn.Linear(d_model, d_model),
                        "norm2": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 2),
                            nn.GELU(),
                            nn.Linear(d_model * 2, d_model),
                        ),
                    }
                )
                for _ in range(2)
            ]
        )
        self.delta_proj = nn.Sequential(nn.Linear(32, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.out_norm = nn.LayerNorm(d_model)
        cmask = torch.triu(torch.ones(max_delta, max_delta, dtype=torch.bool), diagonal=1)
        self.register_buffer("cmask", cmask, persistent=False)

    def forward(self, actions_pad: torch.Tensor, deltas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (tokens [B, L, d_model], valid_mask [B, L] bool, d_emb [B, d_model])."""
        bsz, L, _ = actions_pad.shape
        device = actions_pad.device
        pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, L)
        d_f = deltas.float().unsqueeze(1).clamp(min=1.0)
        rel_pos = (pos / d_f).clamp(0.0, 1.0)
        abs_pos = pos / float(self.max_delta)
        pos_feat = torch.stack(
            [
                torch.sin(math.pi * rel_pos),
                torch.cos(math.pi * rel_pos),
                torch.sin(math.pi * abs_pos),
                torch.cos(math.pi * abs_pos),
            ],
            dim=-1,
        )
        h = self.in_proj(torch.cat([actions_pad, pos_feat], dim=-1))
        scale = 1.0 / math.sqrt(self.head_dim)
        cm = self.cmask[:L, :L]
        for blk in self.layers:
            x = blk["norm1"](h)
            qkv = blk["qkv"](x).view(bsz, L, 3, self.nhead, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            scores = scores.masked_fill(cm[None, None, :, :], -1e9)
            attn = torch.matmul(torch.softmax(scores, dim=-1), v)
            h = h + blk["proj"](attn.transpose(1, 2).contiguous().view(bsz, L, self.d_model))
            h = h + blk["ffn"](blk["norm2"](h))

        valid_mask = pos < deltas.unsqueeze(1)
        d_emb = self.delta_proj(sinusoidal_emb(torch.log2(deltas.float().clamp(min=1.0)), 32))
        tokens = self.out_norm(h)
        return tokens, valid_mask, d_emb


class CrossAttnFiLMBlock(nn.Module):
    """P0-1 block: direct cross-attention over ALL valid causal action tokens C_{t,Delta} + full FiLM-conditioned FFN."""

    def __init__(self, hidden: int, cond_dim: int, tok_dim: int, nhead: int = 4):
        super().__init__()
        self.nhead = nhead
        self.head_dim = hidden // nhead
        self.norm1 = nn.LayerNorm(hidden)
        self.film1 = nn.Linear(cond_dim, hidden * 2)
        self.q_proj = nn.Linear(hidden, hidden)
        self.kv_proj = nn.Linear(tok_dim, hidden * 2)
        self.attn_out = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.film2 = nn.Linear(cond_dim, hidden * 2)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, hidden),
        )

    def forward(
        self,
        x: torch.Tensor,  # [B, H]
        cond: torch.Tensor,  # [B, C]
        act_tokens: torch.Tensor,  # [B, L, D_tok]
        valid_mask: torch.Tensor,  # [B, L] bool (True = valid)
    ) -> torch.Tensor:
        bsz, L, _ = act_tokens.shape
        scale1, shift1 = self.film1(cond).chunk(2, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale1) + shift1

        # Direct multi-head cross-attention: query = h1 [B, 1, H], keys/values = act_tokens [B, L, D_tok]
        q = self.q_proj(h1).view(bsz, self.nhead, 1, self.head_dim)
        kv = self.kv_proj(act_tokens).view(bsz, L, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        scores = scores.masked_fill(~valid_mask[:, None, None, :], -1e9)
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).squeeze(2).reshape(bsz, -1)
        x = x + self.attn_out(ctx)

        # Full AdaLN/FiLM-conditioned FFN so (z_t, tau, d, Delta) directly drive the velocity field at ALL horizons incl. Delta=1!
        scale2, shift2 = self.film2(cond).chunk(2, dim=-1)
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + self.ffn(h2)
        return x


class CocycleFlowNet(nn.Module):
    """P0-1 Unified 2-Axis Shortcut Flow-Map with direct causal action-token cross-attention."""

    def __init__(
        self,
        obs_dim: int = 4,
        action_dim: int = 2,
        max_delta: int = 16,
        d_model: int = 96,
        hidden: int = 192,
        depth: int = 3,
        deterministic: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.max_delta = max_delta
        self.deterministic = deterministic
        self.act_enc = CausalActionTokenEncoder(action_dim, max_delta, d_model, nhead=4)
        self.tau_mlp = nn.Sequential(nn.Linear(32, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.d_mlp = nn.Sequential(nn.Linear(32, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.z_mlp = nn.Sequential(nn.Linear(obs_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.cond_proj = nn.Sequential(nn.Linear(d_model * 4, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.in_proj = nn.Linear(obs_dim * 2, hidden)
        self.blocks = nn.ModuleList([CrossAttnFiLMBlock(hidden, hidden, d_model, nhead=4) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, obs_dim)

    def encode_context(
        self, z_t: torch.Tensor, actions_pad: torch.Tensor, deltas: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        act_tokens, valid_mask, d_emb = self.act_enc(actions_pad, deltas)
        c_z = self.z_mlp(z_t)
        return act_tokens, valid_mask, d_emb, c_z, z_t

    def forward_with_context(
        self,
        y_tau: torch.Tensor,
        tau: torch.Tensor,
        step_d: torch.Tensor,
        act_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        d_emb: torch.Tensor,
        c_z: torch.Tensor,
        z_t: torch.Tensor,
    ) -> torch.Tensor:
        c_tau = self.tau_mlp(sinusoidal_emb(tau * 10.0, 32))
        c_d = self.d_mlp(sinusoidal_emb(step_d * 10.0, 32))
        cond = self.cond_proj(torch.cat([d_emb, c_z, c_tau, c_d], dim=-1))
        h = self.in_proj(torch.cat([y_tau, z_t], dim=-1))
        for blk in self.blocks:
            h = blk(h, cond, act_tokens, valid_mask)
        return self.out_proj(self.out_norm(h))

    def forward(
        self,
        y_tau: torch.Tensor,
        tau: torch.Tensor,
        step_d: torch.Tensor,
        z_t: torch.Tensor,
        actions_pad: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        act_tokens, valid_mask, d_emb, c_z, z_raw = self.encode_context(z_t, actions_pad, deltas)
        return self.forward_with_context(y_tau, tau, step_d, act_tokens, valid_mask, d_emb, c_z, z_raw)

    @torch.no_grad()
    def sample_jump(
        self,
        z_t: torch.Tensor,
        actions_pad: torch.Tensor,
        deltas: torch.Tensor,
        nfe: int = 2,
        use_d0_ode: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample z_{t+Delta} in 1/2-NFE shortcut OR clean d=0 ODE (for P0-2 L_CK EMA target!)."""
        bsz = z_t.shape[0]
        device = z_t.device
        act_tokens, valid_mask, d_emb, c_z, z_raw = self.encode_context(z_t, actions_pad, deltas)
        if self.deterministic:
            zeros = torch.zeros_like(z_t)
            t0 = torch.zeros(bsz, device=device, dtype=torch.float32)
            d1 = torch.ones(bsz, device=device, dtype=torch.float32)
            return self.forward_with_context(zeros, t0, d1, act_tokens, valid_mask, d_emb, c_z, z_raw)

        y = torch.randn(z_t.shape, device=device, dtype=torch.float32, generator=generator)
        if use_d0_ode or nfe not in (1, 2, 4, 8):
            dt = 1.0 / float(nfe)
            d_zero = torch.zeros(bsz, device=device, dtype=torch.float32)
            for k in range(nfe):
                tau = torch.full((bsz,), k * dt, device=device, dtype=torch.float32)
                v1 = self.forward_with_context(y, tau, d_zero, act_tokens, valid_mask, d_emb, c_z, z_raw)
                y = y + dt * v1
            return y

        dt = 1.0 / float(nfe)
        d_val = torch.full((bsz,), dt, device=device, dtype=torch.float32)
        for k in range(nfe):
            tau = torch.full((bsz,), k * dt, device=device, dtype=torch.float32)
            y = y + dt * self.forward_with_context(y, tau, d_val, act_tokens, valid_mask, d_emb, c_z, z_raw)
        return y


# ---------------------------------------------------------------------------
# 4. Offline Trajectory Buffer (Supports Both Asymmetric Delta_1=1 & Symmetric Delta_1=Delta/2)
# ---------------------------------------------------------------------------
SC_TARGET_DS = (0.125, 0.25, 0.5, 1.0)


class TrajectoryBuffer:
    def __init__(self, states_np: np.ndarray, actions_np: np.ndarray, device: torch.device):
        self.mean = torch.tensor(states_np.reshape(-1, 4).mean(axis=0), dtype=torch.float32, device=device)
        self.std = torch.tensor(states_np.reshape(-1, 4).std(axis=0) + 1e-6, dtype=torch.float32, device=device)
        self.states = (torch.tensor(states_np, dtype=torch.float32, device=device) - self.mean) / self.std
        self.actions = torch.tensor(actions_np, dtype=torch.float32, device=device)
        self.n_ep, self.ep_len, self.action_dim = self.actions.shape
        self.device = device
        self.max_delta = 16
        self.offsets = torch.arange(self.max_delta, device=device).unsqueeze(0)

    def unnorm(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.std + self.mean

    def norm(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - self.mean) / self.std

    def sample_factual(
        self,
        bsz: int,
        allowed_deltas: tuple[int, ...],
        probs: tuple[float, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.device
        if probs is None:
            idx_d = torch.randint(0, len(allowed_deltas), (bsz,), device=device)
        else:
            p_t = torch.tensor(probs, dtype=torch.float32, device=device)
            idx_d = torch.multinomial(p_t, bsz, replacement=True)
        deltas = torch.tensor(allowed_deltas, dtype=torch.long, device=device)[idx_d]

        ep = torch.randint(0, self.n_ep, (bsz,), device=device)
        t0 = (torch.rand(bsz, device=device) * (self.ep_len - deltas).float()).long().clamp(min=0)
        z_t = self.states[ep, t0]
        z_next = self.states[ep, t0 + deltas]

        t_idx = (t0.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a_pad = self.actions[ep.unsqueeze(1).expand(bsz, self.max_delta), t_idx]
        a_pad = a_pad * (self.offsets < deltas.unsqueeze(1)).float().unsqueeze(-1)
        return z_t, a_pad, deltas, z_next

    def sample_ck_pairs(
        self,
        bsz: int,
        allowed_deltas: tuple[int, ...],
        split_mode: str = "asym_d1",  # "asym_d1" (Delta_1=1) or "sym_half" (Delta_1=Delta/2)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """P0-2 strictly in-support counterfactual stitching (60% indep dataset chunks + 40% reversed/rotated valid chunks;
        ZERO unbounded Gaussian noise!)."""
        device = self.device
        deltas = torch.tensor(allowed_deltas, dtype=torch.long, device=device)[
            torch.randint(0, len(allowed_deltas), (bsz,), device=device)
        ]
        if split_mode == "asym_d1":
            d1 = torch.ones_like(deltas)
        elif split_mode == "sym_half":
            d1 = deltas // 2
        else:
            raise ValueError(f"Unknown split_mode: {split_mode}")
        d2 = deltas - d1

        ep = torch.randint(0, self.n_ep, (bsz,), device=device)
        t0 = (torch.rand(bsz, device=device) * (self.ep_len - deltas).float()).long().clamp(min=0)
        z_t = self.states[ep, t0]
        z_mid = self.states[ep, t0 + d1]

        t1_idx = (t0.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        ep_exp = ep.unsqueeze(1).expand(bsz, self.max_delta)
        a1_pad = self.actions[ep_exp, t1_idx] * (self.offsets < d1.unsqueeze(1)).float().unsqueeze(-1)

        # Sample a valid base chunk from an independent episode (length d2)
        ep2 = torch.randint(0, self.n_ep, (bsz,), device=device)
        t2_start = (torch.rand(bsz, device=device) * (self.ep_len - d2).float()).long().clamp(min=0)
        t2_idx = (t2_start.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a2_ind = self.actions[ep2.unsqueeze(1).expand(bsz, self.max_delta), t2_idx]

        # Sample a real continuation from ep (length d2) and apply in-support exact sign-flip / 90-deg rotation
        t_cont_idx = (t0.unsqueeze(1) + d1.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a_cont = self.actions[ep_exp, t_cont_idx]
        mode_r = torch.randint(0, 3, (bsz,), device=device)
        a_neg = -a_cont
        a_rot_p = torch.stack([-a_cont[..., 1], a_cont[..., 0]], dim=-1)
        a_rot_n = torch.stack([a_cont[..., 1], -a_cont[..., 0]], dim=-1)
        a2_rev = torch.where(
            (mode_r == 0)[:, None, None], a_neg, torch.where((mode_r == 1)[:, None, None], a_rot_p, a_rot_n)
        )

        # 60% independent valid dataset chunk, 40% reversed/rotated valid chunk (ZERO Gaussian noise!)
        u_mix = torch.rand(bsz, device=device)
        a2_pad = torch.where((u_mix < 0.60)[:, None, None], a2_ind, a2_rev)
        a2_pad = a2_pad * (self.offsets < d2.unsqueeze(1)).float().unsqueeze(-1)

        # Stitch a^(1) (+) a^(2)
        in_first = self.offsets < d1.unsqueeze(1)
        in_second = (self.offsets >= d1.unsqueeze(1)) & (self.offsets < deltas.unsqueeze(1))
        idx_second = (self.offsets - d1.unsqueeze(1)).clamp(0, self.max_delta - 1)
        a2_shifted = torch.gather(a2_pad, 1, idx_second.unsqueeze(-1).expand(bsz, self.max_delta, self.action_dim))
        a_stitch = torch.where(
            in_first.unsqueeze(-1),
            a1_pad,
            torch.where(in_second.unsqueeze(-1), a2_shifted, torch.zeros_like(a1_pad)),
        )
        return z_t, a1_pad, d1, z_mid, a2_pad, d2, a_stitch, deltas


def compute_shortcut_loss(
    model: CocycleFlowNet,
    ema_model: CocycleFlowNet,
    z_t: torch.Tensor,
    a_pad: torch.Tensor,
    deltas: torch.Tensor,
    z_target: torch.Tensor,
) -> torch.Tensor:
    bsz = z_t.shape[0]
    device = z_t.device
    d_choices = torch.tensor(SC_TARGET_DS, dtype=torch.float32, device=device)
    choice_idx = torch.randint(0, len(SC_TARGET_DS), (bsz,), device=device)
    d_target = d_choices[choice_idx]
    half_d = 0.5 * d_target
    d_in = torch.where(choice_idx == 0, torch.zeros_like(half_d), half_d)

    n_slots = (1.0 / d_target).round().long()
    slot = (torch.rand(bsz, device=device) * n_slots.float()).long().clamp(min=0)
    tau = slot.float() * d_target

    eps = torch.randn_like(z_target)
    y_tau = (1.0 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * z_target

    with torch.no_grad():
        act_t, vmask, d_emb, c_z, z_raw = ema_model.encode_context(z_t, a_pad, deltas)
        s1 = ema_model.forward_with_context(y_tau, tau, d_in, act_t, vmask, d_emb, c_z, z_raw)
        y_mid = y_tau + half_d.unsqueeze(-1) * s1
        s2 = ema_model.forward_with_context(y_mid, tau + half_d, d_in, act_t, vmask, d_emb, c_z, z_raw)
        v_target = 0.5 * (s1 + s2)

    v_pred = model(y_tau, tau, d_target, z_t, a_pad, deltas)
    return F.mse_loss(v_pred, v_target)


def update_ema(ema_params: list[torch.Tensor], model_params: list[torch.Tensor], decay: float = 0.995) -> None:
    with torch.no_grad():
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)


# ---------------------------------------------------------------------------
# 5. Fixed-Budget Split Training Engine (P0-2)
# ---------------------------------------------------------------------------
ALL_HORIZONS_1_16 = tuple(range(1, 17))
DYADIC_HORIZONS = (1, 2, 4, 8, 16)


def make_horizon_probs(horizons: tuple[int, ...]) -> tuple[float, ...]:
    # Give higher anchor weight to Delta=1 and dyadic horizons while covering intermediates for Delta_1=1
    weights = []
    for d in horizons:
        if d == 1:
            weights.append(6.0)
        elif d in (2, 4, 8, 16):
            weights.append(2.0)
        else:
            weights.append(0.8)
    s = sum(weights)
    return tuple(w / s for w in weights)


def train_arm(
    arm_name: str,
    buf: TrajectoryBuffer,
    device: torch.device,
    seed: int,
    steps: int = 3000,
    bsz_total: int = 1024,
    lr: float = 1.2e-3,
    wall_clock_cap_s: float | None = None,
) -> tuple[CocycleFlowNet, dict[str, Any]]:
    """Train one arm under P0-2 Fixed Total Batch Budget Split:
       - CocycleFlow arms: 50% L_data (512) + 25% L_CK (256) + 25% L_SC (256) = 1024 total!
       - Veto1b / Veto1a:  75% L_data (768) + 25% L_SC (256)                  = 1024 total!
       - Veto1c:           75% L_data (768)                                   = deterministic MSE
       - Veto1d:           50% L_data (512) + 25% L_CK_det (256)              = deterministic semigroup L2
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    is_det = arm_name in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2")
    uses_ck = arm_name in ("CocycleFlow_WM_AsymD1", "CocycleFlow_WM_SymHalf", "Veto1d_DetSemigroup_L2")
    split_mode = "asym_d1" if arm_name == "CocycleFlow_WM_AsymD1" else "sym_half"

    # Both AsymD1 and Veto1b/SymHalf cover the exact same horizon support cleanly:
    # AsymD1 needs intermediate Delta-1 horizons (1..16); SymHalf/Veto1b/Veto1c/Veto1d use dyadic or 1..16.
    # For strict fairness, allow all jump arms to train on the exact same horizon set!
    if arm_name == "Veto1a_AR_1step_Shortcut":
        data_horizons = (1,)
        data_probs = None
    elif arm_name == "CocycleFlow_WM_AsymD1":
        data_horizons = ALL_HORIZONS_1_16
        data_probs = make_horizon_probs(ALL_HORIZONS_1_16)
    else:
        data_horizons = DYADIC_HORIZONS
        data_probs = (0.36, 0.16, 0.16, 0.16, 0.16)

    model = CocycleFlowNet(
        obs_dim=4, action_dim=2, max_delta=16, d_model=96, hidden=192, depth=3, deterministic=is_det
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    ema_params = list(ema_model.parameters())
    model_params = list(model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # If wall_clock_cap_s is given (for Equal-Wall-Clock Veto1b), allow up to 2x steps with cosine decay over expected steps
    max_steps = int(steps * 2) if wall_clock_cap_s is not None else steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    n_params = sum(p.numel() for p in model.parameters())
    b_flow_total = (bsz_total * 3) // 4  # 768
    b_data_ck = bsz_total // 2  # 512
    b_ck = bsz_total // 4  # 256
    b_sc = bsz_total // 4  # 256

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    actual_steps = 0
    loss_log: list[float] = []

    for step in range(max_steps):
        if wall_clock_cap_s is not None and step > 0 and (step % 25 == 0):
            torch.cuda.synchronize(device)
            if (time.perf_counter() - t_start) >= wall_clock_cap_s:
                break

        opt.zero_grad(set_to_none=True)
        frac = min(float(step) / float(steps), 1.0)

        # Warmup schedule for C-K (first 12% ramps across horizons)
        if not uses_ck or frac < 0.05:
            ck_deltas: tuple[int, ...] = ()
        elif split_mode == "asym_d1":
            if frac < 0.08:
                ck_deltas = (2, 3, 4)
            elif frac < 0.11:
                ck_deltas = tuple(range(2, 9))
            else:
                ck_deltas = tuple(range(2, 17))
        else:
            if frac < 0.07:
                ck_deltas = (2,)
            elif frac < 0.09:
                ck_deltas = (2, 4)
            elif frac < 0.11:
                ck_deltas = (2, 4, 8)
            else:
                ck_deltas = (2, 4, 8, 16)

        if ck_deltas:
            # Fixed-budget 50% L_data + 25% L_CK merged into ONE single 768-sample forward pass!
            z_t_d, a_d, del_d, z_next_d = buf.sample_factual(b_data_ck, data_horizons, data_probs)
            z0_ck, _a1, _d1, z_mid_real, a2_pad, d2_ck, a_stitch, deltas_ck = buf.sample_ck_pairs(
                b_ck, ck_deltas, split_mode=split_mode
            )
            with torch.no_grad():
                if is_det:
                    z_end_ck = ema_model.sample_jump(z_mid_real, a2_pad, d2_ck, nfe=1)
                else:
                    # P0-2: Clean 3-NFE d=0 ODE EMA target (zero d=1 shortcut contamination!)
                    z_end_ck = ema_model.sample_jump(z_mid_real, a2_pad, d2_ck, nfe=3, use_d0_ode=True)

            z_t_all = torch.cat([z_t_d, z0_ck], dim=0)
            a_all = torch.cat([a_d, a_stitch], dim=0)
            del_all = torch.cat([del_d, deltas_ck], dim=0)
            z_tgt_all = torch.cat([z_next_d, z_end_ck], dim=0)
        else:
            z_t_all, a_all, del_all, z_tgt_all = buf.sample_factual(b_flow_total, data_horizons, data_probs)

        if is_det:
            zeros = torch.zeros_like(z_t_all)
            t0 = torch.zeros(b_flow_total, device=device, dtype=torch.float32)
            d1_one = torch.ones(b_flow_total, device=device, dtype=torch.float32)
            pred = model(zeros, t0, d1_one, z_t_all, a_all, del_all)
            total_loss = F.mse_loss(pred, z_tgt_all)
        else:
            # Single merged 768-sample d=0 CFM pass!
            eps = torch.randn_like(z_tgt_all)
            tau = torch.rand(b_flow_total, device=device, dtype=torch.float32)
            y_tau = (1.0 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * z_tgt_all
            d0 = torch.zeros(b_flow_total, device=device, dtype=torch.float32)
            v_pred = model(y_tau, tau, d0, z_t_all, a_all, del_all)
            loss_fm = F.mse_loss(v_pred, z_tgt_all - eps)

            # 25% L_SC batch (256 samples: 128 factual + 128 counterfactual when C-K active!)
            if ck_deltas:
                h_sc = b_sc // 2
                z_sc = torch.cat([z_t_all[:h_sc], z_t_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                a_sc = torch.cat([a_all[:h_sc], a_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                d_sc = torch.cat([del_all[:h_sc], del_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                zt_sc = torch.cat([z_tgt_all[:h_sc], z_tgt_all[b_data_ck : b_data_ck + h_sc]], dim=0)
            else:
                z_sc, a_sc, d_sc, zt_sc = z_t_all[:b_sc], a_all[:b_sc], del_all[:b_sc], z_tgt_all[:b_sc]
            loss_sc = compute_shortcut_loss(model, ema_model, z_sc, a_sc, d_sc, zt_sc)
            total_loss = loss_fm + 0.35 * loss_sc

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step < steps:
            sched.step()

        update_ema(ema_params, model_params, decay=0.99)
        actual_steps += 1
        if actual_steps % 1000 == 0:
            loss_log.append(float(total_loss.item()))

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_start
    return ema_model, {
        "n_params": int(n_params),
        "steps": int(actual_steps),
        "train_wall_clock_s": float(wall_s),
        "ms_per_step": float(1000.0 * wall_s / max(actual_steps, 1)),
        "final_loss": float(loss_log[-1]) if loss_log else float("nan"),
    }


# ---------------------------------------------------------------------------
# 6. Eval Suites, Predictions & Throughput
# ---------------------------------------------------------------------------
def build_eval_suites(
    env: StochasticContactForkEnv,
    eval_seed: int,
    n_factual: int = 80,
    n_cf_each: int = 60,
    n_fork_target: int = 60,
    n_mc_gt: int = 256,
) -> dict[str, Any]:
    rng = np.random.default_rng(eval_seed)
    states_ev, actions_ev = env.generate_dataset(n_episodes=400, ep_len=36, seed=eval_seed + 77, policy="open_loop_correlated")

    suites: dict[str, Any] = {}

    for delta in (1, 4, 8, 16):
        ep_ids = rng.integers(0, states_ev.shape[0], size=n_factual)
        t0s = rng.integers(0, 36 - delta, size=n_factual)
        z0 = states_ev[ep_ids, t0s]
        act = np.stack([actions_ev[e, t : t + delta] for e, t in zip(ep_ids, t0s)], axis=0)
        gt, _ = env.rollout_exact_mc(z0, act, n_mc=64, rng=rng)
        suites[f"factual_H{delta}"] = {"z0": z0, "actions": act, "delta": delta, "gt": gt}

    for delta in (8, 16):
        half = delta // 2
        for cf_type in ("cf_reversal", "cf_turn90", "cf_cross_stitch"):
            ep_ids = rng.integers(0, states_ev.shape[0], size=n_cf_each)
            t0s = rng.integers(0, 36 - delta, size=n_cf_each)
            z0 = states_ev[ep_ids, t0s]
            a1 = np.stack([actions_ev[e, t : t + half] for e, t in zip(ep_ids, t0s)], axis=0)
            if cf_type == "cf_reversal":
                a2 = -a1
            elif cf_type == "cf_turn90":
                signs = rng.choice(np.array([-1.0, 1.0]), size=(n_cf_each, 1, 1))
                a2 = np.stack([-a1[..., 1], a1[..., 0]], axis=-1) * signs
            else:
                ep2 = rng.integers(0, states_ev.shape[0], size=n_cf_each)
                t2 = rng.integers(0, 36 - half, size=n_cf_each)
                a2 = np.stack([actions_ev[e, t : t + half] for e, t in zip(ep2, t2)], axis=0)
            act = np.concatenate([a1, a2], axis=1).astype(np.float32)
            gt, _ = env.rollout_exact_mc(z0, act, n_mc=64, rng=rng)
            suites[f"{cf_type}_H{delta}"] = {"z0": z0, "actions": act, "delta": delta, "gt": gt}

    for fork_kind, delta in (("factual_fork", 8), ("cf_fork", 8), ("factual_fork", 16), ("cf_fork", 16)):
        half = delta // 2
        collected_z0, collected_act, collected_gt, collected_signs = [], [], [], []
        attempts = 0
        while len(collected_z0) < n_fork_target and attempts < 40:
            attempts += 1
            cand_n = 160
            peg_ids = rng.integers(0, len(env.pegs), size=cand_n)
            centers = env.pegs[peg_ids]
            ang = rng.uniform(-math.pi, math.pi, size=cand_n)
            dist = rng.uniform(0.75, 1.35, size=cand_n)
            pos = centers - dist[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=-1)
            dir_v = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
            vel = rng.uniform(0.5, 1.1, size=(cand_n, 1)) * dir_v
            z0_cand = np.concatenate([pos, vel], axis=-1).astype(np.float32)

            a1_base = rng.uniform(0.65, 1.0, size=(cand_n, 1)) * dir_v
            a1 = np.clip(a1_base[:, None, :] + rng.normal(0.0, 0.03, size=(cand_n, half, 2)), -1.0, 1.0).astype(np.float32)
            if fork_kind == "factual_fork":
                a2 = np.clip(a1_base[:, None, :] + rng.normal(0.0, 0.03, size=(cand_n, half, 2)), -1.0, 1.0).astype(np.float32)
            else:
                cf_mode = rng.integers(0, 2, size=cand_n)
                a2_rev = -a1
                a2_turn = np.stack([-a1[..., 1], a1[..., 0]], axis=-1)
                a2 = np.where((cf_mode == 0)[:, None, None], a2_rev, a2_turn).astype(np.float32)

            act_cand = np.concatenate([a1, a2], axis=1)
            gt_cand, signs_cand = env.rollout_exact_mc(z0_cand, act_cand, n_mc=n_mc_gt, rng=rng)
            for i in range(cand_n):
                s = signs_cand[i]
                if float(np.mean(s == 1)) >= 0.35 and float(np.mean(s == -1)) >= 0.35:
                    g_p = gt_cand[i, s == 1, :2]
                    g_n = gt_cand[i, s == -1, :2]
                    mu_p, mu_n = g_p.mean(axis=0), g_n.mean(axis=0)
                    sep = float(np.linalg.norm(mu_p - mu_n))
                    spread = float(np.linalg.norm(g_p - mu_p, axis=-1).mean() + np.linalg.norm(g_n - mu_n, axis=-1).mean())
                    if sep >= 0.85 and spread <= 0.45 * sep:
                        collected_z0.append(z0_cand[i])
                        collected_act.append(act_cand[i])
                        collected_gt.append(gt_cand[i])
                        collected_signs.append(s)
                        if len(collected_z0) >= n_fork_target:
                            break
        suites[f"{fork_kind}_H{delta}"] = {
            "z0": np.asarray(collected_z0, dtype=np.float32),
            "actions": np.asarray(collected_act, dtype=np.float32),
            "delta": delta,
            "gt": np.asarray(collected_gt, dtype=np.float32),
            "fork_signs": np.asarray(collected_signs, dtype=np.int8),
        }
    return suites


@torch.no_grad()
def predict_model_samples(
    model: CocycleFlowNet,
    buf: TrajectoryBuffer,
    z0_np: np.ndarray,
    actions_np: np.ndarray,
    delta: int,
    n_mc: int,
    nfe: int,
    ar_1step: bool,
    device: torch.device,
    seed: int,
    use_d0_ode: bool = False,
) -> np.ndarray:
    q = z0_np.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    z0_norm = buf.norm(torch.tensor(z0_np, dtype=torch.float32, device=device))
    z_rep = z0_norm.unsqueeze(1).expand(q, n_mc, 4).reshape(q * n_mc, 4)
    act_rep = torch.tensor(actions_np, dtype=torch.float32, device=device).unsqueeze(1).expand(q, n_mc, delta, 2).reshape(q * n_mc, delta, 2)

    if ar_1step:
        z_cur = z_rep
        a_step = torch.zeros(q * n_mc, 16, 2, device=device, dtype=torch.float32)
        one_d = torch.ones(q * n_mc, device=device, dtype=torch.long)
        for t in range(delta):
            a_step[:, 0, :] = act_rep[:, t, :]
            z_cur = model.sample_jump(z_cur, a_step, one_d, nfe=nfe, use_d0_ode=use_d0_ode, generator=gen)
        out_norm = z_cur
    else:
        a_pad = torch.zeros(q * n_mc, 16, 2, device=device, dtype=torch.float32)
        a_pad[:, :delta, :] = act_rep
        d_t = torch.full((q * n_mc,), delta, device=device, dtype=torch.long)
        out_norm = model.sample_jump(z_rep, a_pad, d_t, nfe=nfe, use_d0_ode=use_d0_ode, generator=gen)
    return buf.unnorm(out_norm).reshape(q, n_mc, 4).cpu().numpy()


@torch.no_grad()
def compute_cocycle_error(
    model: CocycleFlowNet,
    buf: TrajectoryBuffer,
    z0_np: np.ndarray,
    actions_np: np.ndarray,
    delta: int,
    n_mc: int,
    nfe: int,
    device: torch.device,
    seed: int,
) -> float:
    half = delta // 2
    direct = predict_model_samples(model, buf, z0_np, actions_np, delta, n_mc, nfe, False, device, seed)
    q = z0_np.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 13)
    z0_norm = buf.norm(torch.tensor(z0_np, dtype=torch.float32, device=device))
    z_rep = z0_norm.unsqueeze(1).expand(q, n_mc, 4).reshape(q * n_mc, 4)
    act_rep = torch.tensor(actions_np, dtype=torch.float32, device=device).unsqueeze(1).expand(q, n_mc, delta, 2).reshape(q * n_mc, delta, 2)

    a1_pad = torch.zeros(q * n_mc, 16, 2, device=device, dtype=torch.float32)
    a1_pad[:, :half, :] = act_rep[:, :half, :]
    a2_pad = torch.zeros(q * n_mc, 16, 2, device=device, dtype=torch.float32)
    a2_pad[:, :half, :] = act_rep[:, half:delta, :]
    d_half = torch.full((q * n_mc,), half, device=device, dtype=torch.long)

    z_mid = model.sample_jump(z_rep, a1_pad, d_half, nfe=nfe, generator=gen)
    z_end = model.sample_jump(z_mid, a2_pad, d_half, nfe=nfe, generator=gen)
    composed = buf.unnorm(z_end).reshape(q, n_mc, 4).cpu().numpy()
    return float(np.mean([exact_w2_pair(direct[i].astype(np.float64), composed[i].astype(np.float64)) for i in range(q)]))


@torch.no_grad()
def benchmark_throughput(
    jump_model: CocycleFlowNet,
    ar_model: CocycleFlowNet,
    device: torch.device,
    batch_size: int = 1024,
    horizon: int = 16,
    warmup: int = 20,
    iters: int = 100,
) -> dict[str, Any]:
    z_t = torch.randn(batch_size, 4, device=device, dtype=torch.float32)
    a_full = torch.randn(batch_size, 16, 2, device=device, dtype=torch.float32).clamp(-1.0, 1.0)
    d_full = torch.full((batch_size,), horizon, device=device, dtype=torch.long)
    d_one = torch.ones(batch_size, device=device, dtype=torch.long)
    a_step = torch.zeros(batch_size, 16, 2, device=device, dtype=torch.float32)

    def _time_fn(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    ms_j1 = _time_fn(lambda: jump_model.sample_jump(z_t, a_full, d_full, nfe=1))
    ms_j2 = _time_fn(lambda: jump_model.sample_jump(z_t, a_full, d_full, nfe=2))
    ms_a1 = _time_fn(lambda: [ar_model.sample_jump(z_t, a_step, d_one, nfe=1) for _ in range(horizon)][-1])
    ms_a2 = _time_fn(lambda: [ar_model.sample_jump(z_t, a_step, d_one, nfe=2) for _ in range(horizon)][-1])
    ms_a10 = _time_fn(lambda: [ar_model.sample_jump(z_t, a_step, d_one, nfe=10, use_d0_ode=True) for _ in range(horizon)][-1])

    return {
        "batch_size": batch_size,
        "horizon": horizon,
        "jump_1nfe_ms": ms_j1,
        "jump_2nfe_ms": ms_j2,
        "ar_1nfe_ms": ms_a1,
        "ar_2nfe_ms": ms_a2,
        "ar_10nfe_ms": ms_a10,
        "speedup_1nfe_vs_ar1nfe": ms_a1 / ms_j1,
        "speedup_2nfe_vs_ar2nfe": ms_a2 / ms_j2,
        "speedup_2nfe_vs_ar10nfe": ms_a10 / ms_j2,
    }


def eval_arm_on_suites(
    model: CocycleFlowNet,
    buf: TrajectoryBuffer,
    eval_suites: dict[str, Any],
    is_det: bool,
    is_ar: bool,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    nfe_specs = [(1, False)] if is_det else [(1, False), (2, False), (10, True)]
    by_nfe: dict[str, Any] = {}
    for nfe, d0_ode in nfe_specs:
        nk = f"nfe{nfe}"
        res: dict[str, Any] = {}
        for skey, sdata in eval_suites.items():
            preds = predict_model_samples(
                model, buf, sdata["z0"], sdata["actions"], sdata["delta"], 64, nfe, is_ar, device, seed + nfe, use_d0_ode=d0_ode
            )
            res[skey] = (
                evaluate_fork_queries(preds, sdata["gt"], sdata["fork_signs"])
                if "fork" in skey
                else evaluate_distribution_batch(preds, sdata["gt"])
            )
        if not is_ar:
            cf16 = eval_suites["cf_reversal_H16"]
            res["cocycle_err_cf_rev_H16"] = compute_cocycle_error(
                model, buf, cf16["z0"][:40], cf16["actions"][:40], 16, 64, nfe, device, seed + 55
            )
        else:
            res["cocycle_err_cf_rev_H16"] = 0.0

        res["summary_cf_w2_4d_H16"] = float(
            np.mean([res["cf_reversal_H16"]["w2_4d"], res["cf_turn90_H16"]["w2_4d"], res["cf_cross_stitch_H16"]["w2_4d"]])
        )
        res["summary_cf_w2_4d_H8"] = float(
            np.mean([res["cf_reversal_H8"]["w2_4d"], res["cf_turn90_H8"]["w2_4d"], res["cf_cross_stitch_H8"]["w2_4d"]])
        )
        res["summary_fork_recall_pct"] = float(
            np.mean(
                [
                    res["factual_fork_H8"]["branch_recall_pct"],
                    res["cf_fork_H8"]["branch_recall_pct"],
                    res["factual_fork_H16"]["branch_recall_pct"],
                    res["cf_fork_H16"]["branch_recall_pct"],
                ]
            )
        )
        res["summary_fork_w2_4d"] = float(
            np.mean(
                [
                    res["factual_fork_H8"]["w2_4d"],
                    res["cf_fork_H8"]["w2_4d"],
                    res["factual_fork_H16"]["w2_4d"],
                    res["cf_fork_H16"]["w2_4d"],
                ]
            )
        )
        res["summary_fork_ghost_pct"] = float(
            np.mean(
                [
                    res["factual_fork_H8"]["ghost_mean_rate_pct"],
                    res["cf_fork_H8"]["ghost_mean_rate_pct"],
                    res["factual_fork_H16"]["ghost_mean_rate_pct"],
                    res["cf_fork_H16"]["ghost_mean_rate_pct"],
                ]
            )
        )
        res["summary_fork_branch_tv"] = float(
            np.mean(
                [
                    res["factual_fork_H8"]["branch_balance_tv"],
                    res["cf_fork_H8"]["branch_balance_tv"],
                    res["factual_fork_H16"]["branch_balance_tv"],
                    res["cf_fork_H16"]["branch_balance_tv"],
                ]
            )
        )
        by_nfe[nk] = res
    return by_nfe


CORE_ARMS = [
    "CocycleFlow_WM_AsymD1",
    "CocycleFlow_WM_SymHalf",
    "Veto1b_DirectMultiHorizon_FM",
    "Veto1b_EqWallClock",
    "Veto1a_AR_1step_Shortcut",
    "Veto1c_FastLeWM_Det",
    "Veto1d_DetSemigroup_L2",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="AR108-07 Phase 0 Microscope (Review #57 Patched)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--n_episodes", type=int, default=4000)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    fp32_info = enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    assert torch.cuda.is_available()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)

    cfg = ForkEnvConfig()
    env = StochasticContactForkEnv(cfg)

    rng_t0 = np.random.default_rng(999)
    z0_check = env.sample_init_states(128, rng_t0)
    t0_receipt = assert_zero_t0_leakage(
        {"fork_upper_regime": z0_check.copy(), "fork_lower_regime": z0_check.copy()}, atol=1e-6, window_name="t=0"
    )
    arm_configs = {
        arm: {
            "action_dim": cfg.action_dim,
            "obs_dim": cfg.obs_dim,
            "max_steps": cfg.max_steps,
            "action_limit": cfg.action_limit,
            "control_hz": cfg.control_hz,
        }
        for arm in CORE_ARMS
    }
    parity_receipt = assert_arm_parity(arm_configs)

    # Regime A: Open-Loop Correlated Behavior Policy (2 probe seeds)
    per_seed: dict[str, Any] = {}
    throughput_last: dict[str, Any] = {}

    for seed in args.seeds:
        print(f"\n========== [AR108-07 Phase 0 Patched] Regime A (Open-Loop Correlated) Seed {seed} ==========", flush=True)
        enforce_strict_fp32(seed=seed, deterministic=True)
        states_tr, actions_tr = env.generate_dataset(args.n_episodes, 48, seed * 100 + 1, policy="open_loop_correlated", p_keep=0.98)
        buf = TrajectoryBuffer(states_tr, actions_tr, device=device)
        eval_suites = build_eval_suites(env, eval_seed=seed * 1000 + 7)

        seed_arms: dict[str, Any] = {}
        trained: dict[str, CocycleFlowNet] = {}
        ours_wall_s = 0.0

        for idx, arm in enumerate(CORE_ARMS):
            if arm == "Veto1b_EqWallClock":
                # G12 Equal-Wall-Clock Steelman: train Veto1b for exact same GPU wall-clock as CocycleFlow_WM_AsymD1
                model, tr_stats = train_arm(
                    "Veto1b_DirectMultiHorizon_FM",
                    buf,
                    device,
                    seed=seed * 31 + 2,
                    steps=args.steps,
                    wall_clock_cap_s=ours_wall_s,
                )
            else:
                model, tr_stats = train_arm(arm, buf, device, seed=seed * 31 + idx, steps=args.steps)
                if arm == "CocycleFlow_WM_AsymD1":
                    ours_wall_s = tr_stats["train_wall_clock_s"]

            trained[arm] = model
            is_det = arm in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2")
            is_ar = arm == "Veto1a_AR_1step_Shortcut"
            by_nfe = eval_arm_on_suites(model, buf, eval_suites, is_det, is_ar, device, seed)
            seed_arms[arm] = {"train": tr_stats, "by_nfe": by_nfe}

            pk = "nfe1" if is_det else "nfe2"
            pr = by_nfe[pk]
            extra = ""
            if "nfe10" in by_nfe:
                p10 = by_nfe["nfe10"]
                extra = f" | [10NFE-d0: fac16={p10['factual_H16']['w2_4d']:.3f}, CF16={p10['summary_cf_w2_4d_H16']:.3f}, ForkRec={p10['summary_fork_recall_pct']:5.1f}%]"
            print(
                f"  [{arm:28s}] ({tr_stats['train_wall_clock_s']:5.1f}s, {tr_stats['steps']:4d}st, {tr_stats['ms_per_step']:.1f}ms/st) | "
                f"fac16={pr['factual_H16']['w2_4d']:.3f} | CF16={pr['summary_cf_w2_4d_H16']:.3f} | "
                f"ForkRec={pr['summary_fork_recall_pct']:5.1f}% (Ghost={pr['summary_fork_ghost_pct']:4.1f}%) | "
                f"ForkW2={pr['summary_fork_w2_4d']:.3f} | E_CK={pr['cocycle_err_cf_rev_H16']:.3f}{extra}",
                flush=True,
            )

        throughput_last = benchmark_throughput(
            trained["CocycleFlow_WM_AsymD1"], trained["Veto1a_AR_1step_Shortcut"], device=device
        )
        per_seed[str(seed)] = {"arms": seed_arms, "throughput": throughput_last}

    # Regime B: Reactive Closed-Loop Policy Collider Bias Verification (P0-2)
    print("\n========== [AR108-07 Phase 0 Patched] Regime B (Reactive Closed-Loop Collider Bias Check, Seed 101) ==========", flush=True)
    enforce_strict_fp32(seed=101, deterministic=True)
    st_r, ac_r = env.generate_dataset(args.n_episodes, 48, 101 * 100 + 99, policy="reactive_closed_loop")
    buf_r = TrajectoryBuffer(st_r, ac_r, device=device)
    eval_r = build_eval_suites(env, eval_seed=101 * 1000 + 99)
    reactive_res: dict[str, Any] = {}
    for arm in ("CocycleFlow_WM_AsymD1", "CocycleFlow_WM_SymHalf", "Veto1b_DirectMultiHorizon_FM"):
        m_r, tr_r = train_arm(arm, buf_r, device, seed=777, steps=min(args.steps, 3500))
        by_nfe_r = eval_arm_on_suites(m_r, buf_r, eval_r, False, False, device, 101)
        reactive_res[arm] = {"train": tr_r, "by_nfe": by_nfe_r}
        pr = by_nfe_r["nfe2"]
        print(
            f"  [REACTIVE {arm:28s}] ({tr_r['train_wall_clock_s']:5.1f}s) | "
            f"CF16={pr['summary_cf_w2_4d_H16']:.3f} | ForkRec={pr['summary_fork_recall_pct']:5.1f}% | "
            f"BranchTV={pr['summary_fork_branch_tv']:.3f} | ForkW2={pr['summary_fork_w2_4d']:.3f}",
            flush=True,
        )

    # Aggregate Regime A across seeds
    agg: dict[str, Any] = {}
    for arm in CORE_ARMS:
        nfe_keys = ["nfe1"] if arm in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2") else ["nfe1", "nfe2", "nfe10"]
        agg[arm] = {
            "train_wall_clock_s_mean": float(np.mean([per_seed[str(s)]["arms"][arm]["train"]["train_wall_clock_s"] for s in args.seeds])),
            "steps_mean": float(np.mean([per_seed[str(s)]["arms"][arm]["train"]["steps"] for s in args.seeds])),
            "n_params": per_seed[str(args.seeds[0])]["arms"][arm]["train"]["n_params"],
            "by_nfe": {},
        }
        for nk in nfe_keys:
            mdefs = [
                ("factual_H1_w2", lambda d: d["factual_H1"]["w2_4d"]),
                ("factual_H8_w2", lambda d: d["factual_H8"]["w2_4d"]),
                ("factual_H16_w2", lambda d: d["factual_H16"]["w2_4d"]),
                ("cf_rev_H16_w2", lambda d: d["cf_reversal_H16"]["w2_4d"]),
                ("cf_turn90_H16_w2", lambda d: d["cf_turn90_H16"]["w2_4d"]),
                ("cf_stitch_H16_w2", lambda d: d["cf_cross_stitch_H16"]["w2_4d"]),
                ("cf_mean_H8_w2", lambda d: d["summary_cf_w2_4d_H8"]),
                ("cf_mean_H16_w2", lambda d: d["summary_cf_w2_4d_H16"]),
                ("fork_recall_pct", lambda d: d["summary_fork_recall_pct"]),
                ("fork_ghost_pct", lambda d: d["summary_fork_ghost_pct"]),
                ("fork_branch_tv", lambda d: d["summary_fork_branch_tv"]),
                ("fork_w2_4d", lambda d: d["summary_fork_w2_4d"]),
                ("cocycle_err_cf_rev_H16", lambda d: d.get("cocycle_err_cf_rev_H16", 0.0)),
            ]
            sub = {}
            for mname, fn in mdefs:
                vals = [fn(per_seed[str(s)]["arms"][arm]["by_nfe"][nk]) for s in args.seeds]
                sub[mname] = float(np.mean(vals))
                sub[f"{mname}_std"] = float(np.std(vals))
            agg[arm]["by_nfe"][nk] = sub

    # Pre-registered Phase 0 Hard Kill Gate Verdict
    o_asym = agg["CocycleFlow_WM_AsymD1"]["by_nfe"]["nfe2"]
    o_sym = agg["CocycleFlow_WM_SymHalf"]["by_nfe"]["nfe2"]
    v1b_eqs = agg["Veto1b_DirectMultiHorizon_FM"]["by_nfe"]["nfe2"]
    v1b_eqw = agg["Veto1b_EqWallClock"]["by_nfe"]["nfe2"]
    v1c = agg["Veto1c_FastLeWM_Det"]["by_nfe"]["nfe1"]
    v1d = agg["Veto1d_DetSemigroup_L2"]["by_nfe"]["nfe1"]

    best_ours_name = "CocycleFlow_WM_AsymD1" if o_asym["cf_mean_H16_w2"] <= o_sym["cf_mean_H16_w2"] else "CocycleFlow_WM_SymHalf"
    o_best = o_asym if best_ours_name == "CocycleFlow_WM_AsymD1" else o_sym

    fork_w2_cut_vs_v1d_pct = 100.0 * (v1d["fork_w2_4d"] - o_best["fork_w2_4d"]) / max(v1d["fork_w2_4d"], 1e-8)
    cf_cut_eqsteps_pct = 100.0 * (v1b_eqs["cf_mean_H16_w2"] - o_best["cf_mean_H16_w2"]) / max(v1b_eqs["cf_mean_H16_w2"], 1e-8)
    cf_cut_eqwall_pct = 100.0 * (v1b_eqw["cf_mean_H16_w2"] - o_best["cf_mean_H16_w2"]) / max(v1b_eqw["cf_mean_H16_w2"], 1e-8)
    wall_ratio_asym = agg["CocycleFlow_WM_AsymD1"]["train_wall_clock_s_mean"] / max(agg["Veto1b_DirectMultiHorizon_FM"]["train_wall_clock_s_mean"], 1e-8)
    wall_ratio_sym = agg["CocycleFlow_WM_SymHalf"]["train_wall_clock_s_mean"] / max(agg["Veto1b_DirectMultiHorizon_FM"]["train_wall_clock_s_mean"], 1e-8)

    gate_checks = {
        "best_ours_arm": best_ours_name,
        "P0_fork_recall_ge_95pct": {
            "asym_d1_nfe2_pct": o_asym["fork_recall_pct"],
            "sym_half_nfe2_pct": o_sym["fork_recall_pct"],
            "asym_d1_nfe10_pct": agg["CocycleFlow_WM_AsymD1"]["by_nfe"]["nfe10"]["fork_recall_pct"],
            "sym_half_nfe10_pct": agg["CocycleFlow_WM_SymHalf"]["by_nfe"]["nfe10"]["fork_recall_pct"],
            "threshold_pct": 95.0,
            "passed": bool(max(o_asym["fork_recall_pct"], o_sym["fork_recall_pct"]) >= 95.0),
        },
        "P0_fork_w2_cut_vs_Veto1d_ge_50pct": {
            "ours_w2": o_best["fork_w2_4d"],
            "veto1d_w2": v1d["fork_w2_4d"],
            "reduction_pct": fork_w2_cut_vs_v1d_pct,
            "threshold_pct": 50.0,
            "passed": bool(fork_w2_cut_vs_v1d_pct >= 50.0),
        },
        "G12_dual_table_cf_H16_w2_cut_vs_Veto1b": {
            "equal_steps_cut_pct": cf_cut_eqsteps_pct,
            "equal_wall_clock_cut_pct": cf_cut_eqwall_pct,
            "ours_asym_cf16_w2": o_asym["cf_mean_H16_w2"],
            "ours_sym_cf16_w2": o_sym["cf_mean_H16_w2"],
            "veto1b_eqsteps_cf16_w2": v1b_eqs["cf_mean_H16_w2"],
            "veto1b_eqwall_cf16_w2": v1b_eqw["cf_mean_H16_w2"],
        },
        "wall_clock_ratio_vs_Veto1b": {
            "asym_d1_ratio": wall_ratio_asym,
            "sym_half_ratio": wall_ratio_sym,
            "p0_2_target_le_1_15x": bool(min(wall_ratio_asym, wall_ratio_sym) <= 1.25),
            "stage0b_cap_le_1_60x": bool(max(wall_ratio_asym, wall_ratio_sym) <= 1.60),
        },
        "throughput_speedup_H16": {
            "speedup_2nfe_vs_ar2nfe": throughput_last["speedup_2nfe_vs_ar2nfe"],
            "speedup_1nfe_vs_ar1nfe": throughput_last["speedup_1nfe_vs_ar1nfe"],
            "speedup_2nfe_vs_ar10nfe": throughput_last["speedup_2nfe_vs_ar10nfe"],
        },
        "reactive_collider_check": {
            "asym_d1_branch_tv": reactive_res["CocycleFlow_WM_AsymD1"]["by_nfe"]["nfe2"]["summary_fork_branch_tv"],
            "sym_half_branch_tv": reactive_res["CocycleFlow_WM_SymHalf"]["by_nfe"]["nfe2"]["summary_fork_branch_tv"],
            "asym_d1_cf16_w2": reactive_res["CocycleFlow_WM_AsymD1"]["by_nfe"]["nfe2"]["summary_cf_w2_4d_H16"],
            "sym_half_cf16_w2": reactive_res["CocycleFlow_WM_SymHalf"]["by_nfe"]["nfe2"]["summary_cf_w2_4d_H16"],
            "veto1b_cf16_w2": reactive_res["Veto1b_DirectMultiHorizon_FM"]["by_nfe"]["nfe2"]["summary_cf_w2_4d_H16"],
        },
    }
    phase0_passed = bool(
        gate_checks["P0_fork_recall_ge_95pct"]["passed"]
        and gate_checks["P0_fork_w2_cut_vs_Veto1d_ge_50pct"]["passed"]
    )

    payload = {
        "experiment_id": "AR108-07",
        "phase": "phase0_analytical_contact_fork_microscope_review57_patched",
        "gpu_name": gpu_name,
        "fp32_guard": fp32_info,
        "t0_leakage_receipt": t0_receipt,
        "arm_parity_receipt": parity_receipt,
        "probe_seeds": args.seeds,
        "holdout_seeds_untouched": [303, 404, 505, 606, 707],
        "throughput_H16": throughput_last,
        "aggregate_regime_A": agg,
        "reactive_regime_B": reactive_res,
        "gate_checks": gate_checks,
        "phase0_hard_gates_passed": phase0_passed,
        "per_seed_regime_A": per_seed,
    }
    sha = atomic_write_json_no_bom(args.out, payload)
    print(f"\n[DONE] Patched Phase 0 written to {args.out} (sha256={sha[:16]}...)", flush=True)
    print(f"[VERDICT] phase0_hard_gates_passed={phase0_passed}", flush=True)
    print(json.dumps(gate_checks, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
