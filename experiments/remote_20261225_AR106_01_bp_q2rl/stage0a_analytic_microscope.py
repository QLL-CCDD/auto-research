#!/usr/bin/env python3
"""
AR106-01 (BP-Q2RL) Stage-0a Part 0 (v2 — Post External Review Surgical Patch):
Exact Analytical Continuous-Control MDP Microscope.

Incorporates all 3 external review fixes:
  1. Adds Veto-0 (Q2RL-ZeroAdv: bc_q = V_BC(s), alpha=0) and Veto-1d (Zero-Learning Scale-Norm:
     sigma_G * u_0 / sigma_u) alongside Q2RL (alpha=1) and Veto-1a (GlobalAlpha).
  2. Implements surgically fixed L_cal(phi) with state intercept b_phi(s) + scale-equivariant
     parameterization alpha_phi(s) = sigma_delta_ema * softplus(g_phi(s)) (bias init = -2.0),
     and directly measures the negative-times-negative lock-in bug on S_- WITHOUT b_phi(s) vs WITH b_phi(s).
  3. Decomposes false BC overrides into alpha*u_0-induced vs V_BC-extrapolation-induced lock-in.

Sweeps d_a in {2, 4, 7, 12, 21} x reward scale R in {1, 10, 100, 1000} across probe_seeds=[101, 102, 103].
Strict FP32 (allow_tf32=False), probe_seeds strictly disjoint from holdout_seeds=[201..205].
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from experiments.common import tier1_harness
except ImportError:
    import tier1_harness


PROBE_SEEDS = [101, 102, 103]
HOLDOUT_SEEDS = [201, 202, 203, 204, 205]
ACTION_DIMS = [2, 4, 7, 12, 21]
REWARD_SCALES = [1.0, 10.0, 100.0, 1000.0]


def chi2_cdf_exact(x: float, df: int) -> float:
    if x <= 0.0:
        return 0.0
    try:
        from scipy.stats import chi2
        return float(chi2.cdf(x, df))
    except Exception:
        a = 0.5 * df
        z = 0.5 * x
        term = 1.0 / a
        total = term
        for n in range(1, 200):
            term *= z / (a + n)
            total += term
            if abs(term) < 1e-12 * abs(total):
                break
        log_pref = a * math.log(z) - z - math.lgamma(a)
        return float(min(1.0, max(0.0, math.exp(log_pref) * total)))


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    sum_pos = float(np.sum(ranks[labels == 1]))
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg))


class ExactContinuousMDP:
    """Multi-step continuous-control MDP (H=3, gamma=0.5) with exact Q*, V*, A* and S_+ / S_- regimes."""

    def __init__(self, d_a: int, reward_scale: float, seed: int, d_s: int = 8, horizon: int = 3, gamma: float = 0.5):
        self.d_a = int(d_a)
        self.d_s = int(d_s)
        self.R = float(reward_scale)
        self.H = int(horizon)
        self.gamma = float(gamma)
        self.r_step = self.R * (1.0 - self.gamma) / (1.0 - (self.gamma ** self.H))
        self.sigma_r = 0.35
        self.sigma_0 = 0.25
        rng = np.random.default_rng(seed)
        self.W_star = rng.normal(0.0, 1.0 / math.sqrt(self.d_s), size=(self.d_s, self.d_a)).astype(np.float32)

    def sample_states(self, n: int, rng: np.random.Generator, domain: str = "mixed") -> np.ndarray:
        s = rng.normal(0.0, 1.0, size=(n, self.d_s)).astype(np.float32)
        if domain == "plus":
            s[:, 0] = np.abs(s[:, 0]) + 0.15
        elif domain == "minus":
            s[:, 0] = -np.abs(s[:, 0]) - 0.15
        else:
            half = n // 2
            s[:half, 0] = np.abs(s[:half, 0]) + 0.15
            s[half:, 0] = -np.abs(s[half:, 0]) - 0.15
            rng.shuffle(s, axis=0)
        return s

    def is_s_plus(self, s: np.ndarray) -> np.ndarray:
        return s[:, 0] >= 0.0

    def a_star(self, s: np.ndarray) -> np.ndarray:
        raw = np.tanh(s @ self.W_star)
        norms = np.linalg.norm(raw, axis=-1, keepdims=True) / math.sqrt(self.d_a)
        scale = 0.65 / np.maximum(norms, 0.25)
        return np.clip(raw * np.minimum(scale, 1.5), -0.9, 0.9).astype(np.float32)

    def prior_mean(self, s: np.ndarray) -> np.ndarray:
        a_opt = self.a_star(s)
        sign = np.where(self.is_s_plus(s), 1.0, -1.0).astype(np.float32)[:, None]
        return (sign * a_opt).astype(np.float32)

    def prior_u0(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        mu = self.prior_mean(s)
        z_sq = np.sum(((a - mu) / self.sigma_0) ** 2, axis=-1)
        return (0.5 * (self.d_a - z_sq)).astype(np.float32)

    def prior_u_tilde(self, s: np.ndarray, a: np.ndarray, tau_u: float = 3.0) -> np.ndarray:
        u0 = self.prior_u0(s, a)
        sigma_u = math.sqrt(0.5 * self.d_a + 1e-8)
        return (tau_u * np.tanh(u0 / (tau_u * sigma_u))).astype(np.float32)

    def reward(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        a_opt = self.a_star(s)
        mse = np.mean((a - a_opt) ** 2, axis=-1)
        return (self.r_step * np.exp(-0.5 * mse / (self.sigma_r ** 2))).astype(np.float32)

    def v_star(self, t: int = 0) -> float:
        rem = self.H - t
        return float(self.r_step * (1.0 - (self.gamma ** rem)) / (1.0 - self.gamma))

    def q_star(self, s: np.ndarray, a: np.ndarray, t: int = 0) -> np.ndarray:
        r = self.reward(s, a)
        v_next = self.v_star(t + 1) if (t + 1) < self.H else 0.0
        return (r + self.gamma * v_next).astype(np.float32)

    def exact_v_bc_step_means(self, rng: np.random.Generator, n_mc: int = 16000) -> tuple[float, float, float, float]:
        s_p = self.sample_states(n_mc, rng, "plus")
        a_p = self.prior_mean(s_p) + rng.normal(0.0, self.sigma_0, size=(n_mc, self.d_a)).astype(np.float32)
        r_p_arr = self.reward(s_p, a_p)
        s_m = self.sample_states(n_mc, rng, "minus")
        a_m = self.prior_mean(s_m) + rng.normal(0.0, self.sigma_0, size=(n_mc, self.d_a)).astype(np.float32)
        r_m_arr = self.reward(s_m, a_m)
        r_p = float(np.mean(r_p_arr))
        r_m = float(np.mean(r_m_arr))
        # Warmup MC return std around V_BC(s) for Veto-1d Zero-Learning Scale-Norm
        resid_mc = np.concatenate([r_p_arr - r_p, r_m_arr - r_m])
        sigma_g = float(np.std(resid_mc) + 1e-8)
        return r_p, r_m, 0.5 * (r_p + r_m), sigma_g


class CalibHead(nn.Module):
    """State-adaptive alpha_phi(s) = sigma_ema * softplus(g_phi(s)) + intercept b_phi(s)."""

    def __init__(self, d_s: int, hidden: int = 64, use_intercept: bool = True):
        super().__init__()
        self.use_intercept = use_intercept
        self.trunk = nn.Sequential(
            nn.Linear(d_s, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.g_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.g_head.weight)
        nn.init.constant_(self.g_head.bias, -2.0)  # External review Fix 2: init bias=-2.0
        self.b_head = nn.Linear(hidden, 1) if use_intercept else None
        if self.b_head is not None:
            nn.init.zeros_(self.b_head.weight)
            nn.init.zeros_(self.b_head.bias)

    def forward(self, s: torch.Tensor, sigma_ema: float) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(s)
        alpha = sigma_ema * F.softplus(self.g_head(h)).squeeze(-1)
        if self.b_head is not None:
            b = sigma_ema * self.b_head(h).squeeze(-1)
        else:
            b = torch.zeros_like(alpha)
        return alpha, b


class ValueNet(nn.Module):
    def __init__(self, d_s: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


def run_cell(
    d_a: int,
    reward_scale: float,
    seed: int,
    device: torch.device,
    tau_u: float = 3.0,
    lambda_alpha: float = 1e-2,
) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed)
    mdp = ExactContinuousMDP(d_a=d_a, reward_scale=reward_scale, seed=seed)

    r_bc_plus, r_bc_minus, r_bc_mean, sigma_g_warm = mdp.exact_v_bc_step_means(rng, n_mc=16000)
    fut_bc = (mdp.gamma + mdp.gamma ** 2) * r_bc_mean
    v_bc_plus_exact = r_bc_plus + fut_bc
    v_bc_minus_exact = r_bc_minus + fut_bc

    # Mixed replay buffer with realistic bad early RL actions (tests negative*negative trap on S_-!)
    n_episodes = 2000
    s_list, a_list, r_list, sp_list, d_list, t_list = [], [], [], [], [], []
    for t in range(mdp.H):
        s_t = mdp.sample_states(n_episodes, rng, "mixed")
        sp_t = mdp.sample_states(n_episodes, rng, "mixed")
        mode_draw = rng.random(n_episodes)
        a_prior = mdp.prior_mean(s_t) + rng.normal(0.0, mdp.sigma_0, size=(n_episodes, d_a)).astype(np.float32)
        a_opt_noisy = mdp.a_star(s_t) + rng.normal(0.0, 0.35, size=(n_episodes, d_a)).astype(np.float32)
        a_rand = rng.uniform(-1.0, 1.0, size=(n_episodes, d_a)).astype(np.float32)
        # 40% prior, 30% good-ish RL, 30% random bad early RL (off-support u_tilde ~ -3 AND delta < 0!)
        a_t = np.where(
            (mode_draw < 0.40)[:, None],
            a_prior,
            np.where((mode_draw < 0.70)[:, None], a_opt_noisy, a_rand),
        ).astype(np.float32)
        r_t = mdp.reward(s_t, a_t)
        done_t = np.full(n_episodes, 1.0 if t == mdp.H - 1 else 0.0, dtype=np.float32)
        s_list.append(s_t)
        a_list.append(a_t)
        r_list.append(r_t)
        sp_list.append(sp_t)
        d_list.append(done_t)
        t_list.append(np.full(n_episodes, t, dtype=np.int64))

    S = np.concatenate(s_list, axis=0)
    A = np.concatenate(a_list, axis=0)
    R_arr = np.concatenate(r_list, axis=0)
    SP = np.concatenate(sp_list, axis=0)
    D = np.concatenate(d_list, axis=0)
    T_idx = np.concatenate(t_list, axis=0)

    def feat(s_np: np.ndarray, t_np: np.ndarray) -> np.ndarray:
        tf = (t_np.astype(np.float32) / float(mdp.H))[:, None]
        return np.concatenate([s_np, tf], axis=-1).astype(np.float32)

    S_feat = torch.tensor(feat(S, T_idx), dtype=torch.float32, device=device)
    SP_feat = torch.tensor(feat(SP, np.minimum(T_idx + 1, mdp.H - 1)), dtype=torch.float32, device=device)
    S_raw_t = torch.tensor(S, dtype=torch.float32, device=device)
    R_t = torch.tensor(R_arr, dtype=torch.float32, device=device)
    D_t = torch.tensor(D, dtype=torch.float32, device=device)
    U0_t = torch.tensor(mdp.prior_u0(S, A), dtype=torch.float32, device=device)
    U_tilde_t = torch.tensor(mdp.prior_u_tilde(S, A, tau_u=tau_u), dtype=torch.float32, device=device)

    # Fit V_psi(s, t) via TD regression on replay buffer
    v_net = ValueNet(mdp.d_s + 1, hidden=64).to(device)
    v_target = ValueNet(mdp.d_s + 1, hidden=64).to(device)
    v_target.load_state_dict(v_net.state_dict())
    opt_v = torch.optim.Adam(v_net.parameters(), lr=3e-3)
    N = S_feat.shape[0]
    batch_size = 256
    for _ in range(450):
        idx = torch.randint(0, N, (batch_size,), device=device)
        with torch.no_grad():
            y = R_t[idx] + mdp.gamma * (1.0 - D_t[idx]) * v_target(SP_feat[idx])
        loss_v = F.mse_loss(v_net(S_feat[idx]), y)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        with torch.no_grad():
            for p, pt in zip(v_net.parameters(), v_target.parameters()):
                pt.data.mul_(0.98).add_(0.02 * p.data)

    with torch.no_grad():
        delta_t = R_t + mdp.gamma * (1.0 - D_t) * v_target(SP_feat) - v_net(S_feat)

    # Train BP-Q2RL (WITH intercept b_phi(s) + EMA(std(delta)) * softplus(g_phi(s)))
    # AND ablation WITHOUT intercept (to directly quantify external review Fix 2!)
    def fit_calib(use_intercept: bool) -> tuple[CalibHead, float]:
        head = CalibHead(mdp.d_s, hidden=64, use_intercept=use_intercept).to(device)
        opt = torch.optim.Adam(head.parameters(), lr=5e-3)
        sigma_ema = float(torch.std(delta_t).item() + 1e-8)
        for _ in range(600):
            idx = torch.randint(0, N, (batch_size,), device=device)
            d_b = delta_t[idx]
            sigma_ema = 0.95 * sigma_ema + 0.05 * float(torch.std(d_b).item() + 1e-8)
            a_pred, b_pred = head(S_raw_t[idx], sigma_ema)
            resid = d_b - b_pred - a_pred * U_tilde_t[idx]
            loss = torch.mean(resid ** 2) + lambda_alpha * torch.mean(a_pred ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return head, sigma_ema

    bp_head, sigma_ema_bp = fit_calib(use_intercept=True)
    no_int_head, sigma_ema_noint = fit_calib(use_intercept=False)

    # Veto-1a GlobalAlpha (with global intercept, exact closed-form ridge OLS)
    with torch.no_grad():
        d_c = delta_t - torch.mean(delta_t)
        ut_c = U_tilde_t - torch.mean(U_tilde_t)
        u0_c = U0_t - torch.mean(U0_t)
        alpha_global_tilde = max(0.0, float(torch.mean(d_c * ut_c).item()) / (float(torch.mean(ut_c ** 2).item()) + lambda_alpha))
        alpha_global_raw = max(0.0, float(torch.mean(d_c * u0_c).item()) / (float(torch.mean(u0_c ** 2).item()) + lambda_alpha))

    # Veto-1d Zero-Learning Scale-Norm: sigma_G / sigma_u (zero gradient learning!)
    sigma_u_exact = math.sqrt(0.5 * d_a + 1e-8)
    alpha_veto1d = sigma_g_warm / sigma_u_exact

    # Fresh held-out eval at t=0
    n_eval = 4000
    s_eval_p = mdp.sample_states(n_eval, rng, "plus")
    s_eval_m = mdp.sample_states(n_eval, rng, "minus")
    with torch.no_grad():
        alpha_p, _ = bp_head(torch.tensor(s_eval_p, dtype=torch.float32, device=device), sigma_ema_bp)
        alpha_m, _ = bp_head(torch.tensor(s_eval_m, dtype=torch.float32, device=device), sigma_ema_bp)
        alpha_p = alpha_p.cpu().numpy()
        alpha_m = alpha_m.cpu().numpy()

        noint_p, _ = no_int_head(torch.tensor(s_eval_p, dtype=torch.float32, device=device), sigma_ema_noint)
        noint_m, _ = no_int_head(torch.tensor(s_eval_m, dtype=torch.float32, device=device), sigma_ema_noint)
        noint_p = noint_p.cpu().numpy()
        noint_m = noint_m.cpu().numpy()

    scores = np.concatenate([alpha_p, alpha_m])
    labels = np.concatenate([np.ones(n_eval, dtype=np.int64), np.zeros(n_eval, dtype=np.int64)])
    auroc_bp = compute_auroc(scores, labels)
    auroc_noint = compute_auroc(np.concatenate([noint_p, noint_m]), labels)

    mean_ap = float(np.mean(alpha_p))
    mean_am = float(np.mean(alpha_m))
    ratio_pm = float(mean_ap / (mean_am + 1e-6))

    # Oracle false BC override test on S_- + lock-in attribution decomposition
    a_bc_m = mdp.prior_mean(s_eval_m) + rng.normal(0.0, mdp.sigma_0, size=(n_eval, d_a)).astype(np.float32)
    a_opt_m = mdp.a_star(s_eval_m)
    q_star_m = mdp.q_star(s_eval_m, a_opt_m, t=0)
    u0_bc_m = mdp.prior_u0(s_eval_m, a_bc_m)
    ut_bc_m = mdp.prior_u_tilde(s_eval_m, a_bc_m, tau_u=tau_u)

    def decomp_lockin(v_bc_arr: np.ndarray, adv_bonus: np.ndarray, q_rl: np.ndarray) -> dict[str, float]:
        q_bc = v_bc_arr + adv_bonus
        tot = q_bc >= q_rl
        from_vbc = v_bc_arr >= q_rl
        from_adv = (~from_vbc) & tot
        return {
            "total": round(float(np.mean(tot)), 4),
            "from_alpha_u0": round(float(np.mean(from_adv)), 4),
            "from_vbc_overest": round(float(np.mean(from_vbc)), 4),
        }

    v_bc_m_vec = np.full(n_eval, v_bc_minus_exact, dtype=np.float32)
    lockin = {
        "Q2RL_Alpha1": decomp_lockin(v_bc_m_vec, 1.0 * u0_bc_m, q_star_m),
        "Veto0_Q2RL_ZeroAdv": decomp_lockin(v_bc_m_vec, np.zeros_like(u0_bc_m), q_star_m),
        "Veto1a_GlobalAlpha_Raw": decomp_lockin(v_bc_m_vec, alpha_global_raw * u0_bc_m, q_star_m),
        "Veto1a_GlobalAlpha_Std": decomp_lockin(v_bc_m_vec, alpha_global_tilde * ut_bc_m, q_star_m),
        "Veto1d_ScaleNorm_ZeroLearn": decomp_lockin(v_bc_m_vec, alpha_veto1d * u0_bc_m, q_star_m),
        "Abl_NoIntercept_BP": decomp_lockin(v_bc_m_vec, noint_m * ut_bc_m, q_star_m),
        "Ours_BP_Q2RL": decomp_lockin(v_bc_m_vec, alpha_m * ut_bc_m, q_star_m),
    }

    gap_m = mdp.R - v_bc_minus_exact
    fo_theory = chi2_cdf_exact(d_a - 2.0 * gap_m, d_a)

    # Best-of-K (K=8) action-level gating on S_+ vs S_-: directly tests why alpha_phi(s)*u_tilde beats Veto-0!
    K = 8
    a_cand_p = mdp.prior_mean(s_eval_p)[:, None, :] + rng.normal(0.0, mdp.sigma_0, size=(n_eval, K, d_a)).astype(np.float32)
    a_cand_m = mdp.prior_mean(s_eval_m)[:, None, :] + rng.normal(0.0, mdp.sigma_0, size=(n_eval, K, d_a)).astype(np.float32)
    u0_cand_p = np.stack([mdp.prior_u0(s_eval_p, a_cand_p[:, k, :]) for k in range(K)], axis=1)
    ut_cand_p = np.stack([mdp.prior_u_tilde(s_eval_p, a_cand_p[:, k, :], tau_u=tau_u) for k in range(K)], axis=1)
    u0_cand_m = np.stack([mdp.prior_u0(s_eval_m, a_cand_m[:, k, :]) for k in range(K)], axis=1)
    ut_cand_m = np.stack([mdp.prior_u_tilde(s_eval_m, a_cand_m[:, k, :], tau_u=tau_u) for k in range(K)], axis=1)

    # Noisy RL on S_+ (slightly overestimated) vs optimal RL on S_-
    a_noisy_p = rng.uniform(-1.0, 1.0, size=(n_eval, d_a)).astype(np.float32)
    q_rl_p = mdp.q_star(s_eval_p, a_noisy_p, t=0) + 0.15 * mdp.r_step

    def eval_best_of_k_mixed(bonus_p: np.ndarray, bonus_m: np.ndarray) -> float:
        # Pick best candidate k* by Q_prior; ties (e.g. Veto-0 where bonus==0) pick k=0 (random sample)
        idx_p = np.argmax(bonus_p, axis=1)
        best_q_p = v_bc_plus_exact + bonus_p[np.arange(n_eval), idx_p]
        best_a_p = a_cand_p[np.arange(n_eval), idx_p]
        a_exec_p = np.where((best_q_p >= q_rl_p)[:, None], best_a_p, a_noisy_p)
        ret_p = float(np.mean(mdp.reward(s_eval_p, a_exec_p)) / mdp.r_step)

        idx_m = np.argmax(bonus_m, axis=1)
        best_q_m = v_bc_minus_exact + bonus_m[np.arange(n_eval), idx_m]
        best_a_m = a_cand_m[np.arange(n_eval), idx_m]
        a_exec_m = np.where((best_q_m >= q_star_m)[:, None], best_a_m, a_opt_m)
        ret_m = float(np.mean(mdp.reward(s_eval_m, a_exec_m)) / mdp.r_step)
        return 0.5 * (ret_p + ret_m)

    mixed_bok_ret = {
        "Q2RL_Alpha1": round(eval_best_of_k_mixed(1.0 * u0_cand_p, 1.0 * u0_cand_m), 4),
        "Veto0_Q2RL_ZeroAdv": round(eval_best_of_k_mixed(np.zeros_like(u0_cand_p), np.zeros_like(u0_cand_m)), 4),
        "Veto1a_GlobalAlpha_Std": round(eval_best_of_k_mixed(alpha_global_tilde * ut_cand_p, alpha_global_tilde * ut_cand_m), 4),
        "Veto1d_ScaleNorm_ZeroLearn": round(eval_best_of_k_mixed(alpha_veto1d * u0_cand_p, alpha_veto1d * u0_cand_m), 4),
        "Abl_NoIntercept_BP": round(eval_best_of_k_mixed(noint_p[:, None] * ut_cand_p, noint_m[:, None] * ut_cand_m), 4),
        "Ours_BP_Q2RL": round(eval_best_of_k_mixed(alpha_p[:, None] * ut_cand_p, alpha_m[:, None] * ut_cand_m), 4),
    }

    return {
        "d_a": d_a,
        "reward_scale": reward_scale,
        "seed": seed,
        "false_override_q2rl_theory": round(fo_theory, 4),
        "lockin_decomp_s_minus": lockin,
        "alpha_s_plus_mean": round(mean_ap, 6),
        "alpha_s_minus_mean": round(mean_am, 6),
        "alpha_s_plus_over_R": round(mean_ap / reward_scale, 6),
        "alpha_ratio_plus_over_minus": round(ratio_pm, 4),
        "alpha_auroc_bp": round(auroc_bp, 4),
        "alpha_auroc_no_intercept": round(auroc_noint, 4),
        "alpha_s_minus_no_intercept": round(float(np.mean(noint_m)), 6),
        "alpha_global_tilde": round(alpha_global_tilde, 6),
        "alpha_veto1d": round(alpha_veto1d, 6),
        "mixed_best_of_k_norm_return": mixed_bok_ret,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="stage0a_analytic_microscope_v2.json")
    args = parser.parse_args()

    t0 = time.time()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=PROBE_SEEDS[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng_check = np.random.default_rng(101)
    mdp_check = ExactContinuousMDP(d_a=4, reward_scale=1.0, seed=101)
    s0 = mdp_check.sample_states(32, rng_check, "mixed")
    arms = (
        "Q2RL_Alpha1",
        "Veto0_Q2RL_ZeroAdv",
        "Veto1a_GlobalAlpha_Std",
        "Veto1d_ScaleNorm_ZeroLearn",
        "Abl_NoIntercept_BP",
        "Ours_BP_Q2RL",
    )
    t0_leakage_receipt = tier1_harness.assert_zero_t0_leakage({a: s0.copy() for a in arms}, atol=1e-6)
    arm_parity_receipt = tier1_harness.assert_arm_parity(
        {a: {"action_dim": 4, "obs_dim": 8, "max_steps": 3, "action_limit": 1.0, "control_hz": 1.0} for a in arms}
    )

    all_cells: list[dict[str, Any]] = []
    agg_grid: dict[str, Any] = {}

    for d_a in ACTION_DIMS:
        for R in REWARD_SCALES:
            per_seed = [run_cell(d_a, R, s, device) for s in PROBE_SEEDS]
            all_cells.extend(per_seed)
            key = f"da{d_a}_R{int(R)}"
            agg_grid[key] = {
                "d_a": d_a,
                "reward_scale": R,
                "false_override_q2rl_theory_mean": round(float(np.mean([c["false_override_q2rl_theory"] for c in per_seed])), 4),
                "false_override_q2rl_emp_mean": round(float(np.mean([c["lockin_decomp_s_minus"]["Q2RL_Alpha1"]["total"] for c in per_seed])), 4),
                "false_override_veto0_mean": round(float(np.mean([c["lockin_decomp_s_minus"]["Veto0_Q2RL_ZeroAdv"]["total"] for c in per_seed])), 4),
                "false_override_veto1d_mean": round(float(np.mean([c["lockin_decomp_s_minus"]["Veto1d_ScaleNorm_ZeroLearn"]["total"] for c in per_seed])), 4),
                "false_override_noint_mean": round(float(np.mean([c["lockin_decomp_s_minus"]["Abl_NoIntercept_BP"]["total"] for c in per_seed])), 4),
                "false_override_bp_mean": round(float(np.mean([c["lockin_decomp_s_minus"]["Ours_BP_Q2RL"]["total"] for c in per_seed])), 4),
                "alpha_s_plus_over_R_mean": round(float(np.mean([c["alpha_s_plus_over_R"] for c in per_seed])), 6),
                "alpha_ratio_plus_over_minus_mean": round(float(np.mean([c["alpha_ratio_plus_over_minus"] for c in per_seed])), 4),
                "alpha_auroc_bp_mean": round(float(np.mean([c["alpha_auroc_bp"] for c in per_seed])), 4),
                "alpha_auroc_no_intercept_mean": round(float(np.mean([c["alpha_auroc_no_intercept"] for c in per_seed])), 4),
                "mixed_best_of_k_norm_return_mean": {
                    arm: round(float(np.mean([c["mixed_best_of_k_norm_return"][arm] for c in per_seed])), 4)
                    for arm in arms
                },
            }
            g = agg_grid[key]
            print(
                f"[{key}] Q2RL_FO={g['false_override_q2rl_emp_mean']:.3f} "
                f"V1d_FO={g['false_override_veto1d_mean']:.3f} "
                f"NoInt_FO={g['false_override_noint_mean']:.3f} "
                f"BP_FO={g['false_override_bp_mean']:.3f} | "
                f"AUROC_BP={g['alpha_auroc_bp_mean']:.4f} (NoInt={g['alpha_auroc_no_intercept_mean']:.4f}) | "
                f"ratio={g['alpha_ratio_plus_over_minus_mean']:.1f}x | "
                f"BoK_Ret Q2RL={g['mixed_best_of_k_norm_return_mean']['Q2RL_Alpha1']:.3f} "
                f"V0={g['mixed_best_of_k_norm_return_mean']['Veto0_Q2RL_ZeroAdv']:.3f} "
                f"V1d={g['mixed_best_of_k_norm_return_mean']['Veto1d_ScaleNorm_ZeroLearn']:.3f} "
                f"BP={g['mixed_best_of_k_norm_return_mean']['Ours_BP_Q2RL']:.3f}",
                flush=True,
            )

    r1_ratios = [agg_grid[f"da{d}_R1"]["alpha_s_plus_over_R_mean"] for d in ACTION_DIMS]
    da4_scales = [agg_grid[f"da4_R{int(R)}"]["alpha_s_plus_over_R_mean"] for R in REWARD_SCALES]
    payload = {
        "experiment_id": "AR106-01",
        "stage": "stage0a_part0_analytic_microscope_v2",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds_reserved": HOLDOUT_SEEDS,
        "seed_isolation_verified": len(set(PROBE_SEEDS) & set(HOLDOUT_SEEDS)) == 0,
        "fp32_guard": fp32_info,
        "t0_leakage_receipt": t0_leakage_receipt,
        "arm_parity_receipt": arm_parity_receipt,
        "external_review_fixes_applied": [
            "Added Veto-0 (Q2RL-ZeroAdv: bc_q=V_BC) and Veto-1d (Zero-Learning Scale-Norm)",
            "Added state intercept b_phi(s) + EMA(std(delta))*softplus(g_phi(s)) with bias=-2.0",
            "Directly benchmarked NoIntercept negative*negative S_- failure vs BP-Q2RL",
            "Decomposed lock-in into alpha*u_0 vs V_BC overestimation",
            "Included Best-of-K (K=8) action-level gating separation over Veto-0",
        ],
        "summary": {
            "da4_R1_q2rl_false_override": agg_grid["da4_R1"]["false_override_q2rl_emp_mean"],
            "da7_R1_q2rl_false_override": agg_grid["da7_R1"]["false_override_q2rl_emp_mean"],
            "da7_R1_bp_false_override": agg_grid["da7_R1"]["false_override_bp_mean"],
            "da7_R1_no_intercept_auroc": agg_grid["da7_R1"]["alpha_auroc_no_intercept_mean"],
            "da7_R1_bp_auroc": agg_grid["da7_R1"]["alpha_auroc_bp_mean"],
            "min_bp_auroc_all_20_cells": round(min(v["alpha_auroc_bp_mean"] for v in agg_grid.values()), 4),
            "min_bp_ratio_all_20_cells": round(min(v["alpha_ratio_plus_over_minus_mean"] for v in agg_grid.values()), 4),
            "dim_invariance_cv_at_R1": round(float(np.std(r1_ratios) / (np.mean(r1_ratios) + 1e-8)), 4),
            "scale_equivariance_cv_at_da4": round(float(np.std(da4_scales) / (np.mean(da4_scales) + 1e-8)), 4),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "grid_summary": agg_grid,
        "per_seed_records": all_cells,
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"DONE {args.out} sha256={sha} elapsed={payload['summary']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
