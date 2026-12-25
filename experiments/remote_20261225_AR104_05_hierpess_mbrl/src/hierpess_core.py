#!/usr/bin/env python3
"""
AR104-05 (HierPess-MBRL) — Core Implementation (v2: All 5 External Review P0 Patches Applied).

Patch #1:
  - Proposition 1 exact 3-way fixed-Q ANOVA variance decomposition;
  - K_MC = 5 stochastic next-state mean per sub-model (c, b) in Bellman backup (eliminates
    single-sample aleatoric leakage into Std_b);
  - Raw Std_b vs cluster-scale-normalized Std_b / max(EMA_c(IQR(Q_c)), 1.0) (* global mean IQR);
  - Unbiased pure-rollout MVE J_c (zero terminal Q_c / beta_in bias) for Stateless CVaR;
  - Soft responsibility cutoff w_{i,c} < 0.05 -> 0 (renormalized) protecting regime isolation.
Patch #2:
  - Abolish classic NN BIC; replace with capacity-matched 5-Fold Held-Out Trajectory CV-NLL
    (identical total M_tot models for C=1 vs C>1, autocorrelation temperature tau_ac=10.0,
    trajectory-level paired bootstrap 95% CI lower bound > delta_min).
Patch #3:
  - Tuned-beta NaiveBoot MOBILE & Tuned-beta TrajEM MOBILE (beta in {0.1, 0.3, 0.5, 1.0, 1.5});
  - History-K4 Asymmetric MOBILE (4-step history world model + history critic + Markovian actor,
    plus online history-actor evaluation for fair Mode B comparison);
  - TrajEM + Within-RND (0 B-layer nesting: C single world models + per-cluster RND penalty);
  - Context-Cond FiLM MOBILE (strong FiLM-modulated shared-weight dynamics & critic);
  - Shared-Q Within-MOBILE & ZeroPenalty-WC & Indep-MOBILE-Mix (full QMDP Mode B).
Patch #4:
  - Tempered forgetting + info-gated online Bayesian filter:
      log b_t(c) <- rho * log b_{t-1}(c) + 1[Var_c(mu_c) > eps_info] * (1/T_filt) * log P_c
  - Dual test-regime slices reported everywhere: `in_hull` (convex-hull interpolation) and
    `out_hull` (convex-hull extrapolation), plus overall CVaR20 / Worst / Mean.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from env_and_data import ENV_ID_MAP, PerturbedMuJoCoEnv


def termination_fn_torch(env_key: str, next_obs: torch.Tensor) -> torch.Tensor:
    if env_key == "hopper":
        z = next_obs[..., 0]
        angle = next_obs[..., 1]
        state = next_obs[..., 1:]
        finite = torch.isfinite(next_obs).all(dim=-1)
        healthy = finite & (torch.abs(state) < 100.0).all(dim=-1) & (z > 0.7) & (torch.abs(angle) < 0.2)
        return (~healthy).to(torch.float32)
    if env_key == "walker2d":
        z = next_obs[..., 0]
        angle = next_obs[..., 1]
        finite = torch.isfinite(next_obs).all(dim=-1)
        healthy = finite & (z > 0.8) & (z < 2.0) & (angle > -1.0) & (angle < 1.0)
        return (~healthy).to(torch.float32)
    if env_key == "ant":
        z = next_obs[..., 0]
        finite = torch.isfinite(next_obs).all(dim=-1)
        healthy = finite & (z >= 0.2) & (z <= 1.0)
        return (~healthy).to(torch.float32)
    return torch.zeros(next_obs.shape[:-1], dtype=torch.float32, device=next_obs.device)


def kl_project_capped_simplex_np(weights: np.ndarray, alpha: float) -> np.ndarray:
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-300)
    m = w.shape[0]
    u = min(1.0, 1.0 / (alpha * m))
    if u >= 1.0 - 1e-12:
        return w / w.sum()
    order = np.argsort(-w)
    ws = w[order]
    for k in range(m):
        rem = 1.0 - k * u
        if rem <= 1e-15:
            break
        tail = ws[k:].sum()
        if tail <= 0:
            break
        c = rem / tail
        if c * ws[k] <= u + 1e-12 and (k == 0 or c * ws[k - 1] >= u - 1e-12):
            out_s = np.empty(m, dtype=np.float64)
            out_s[:k] = u
            out_s[k:] = np.minimum(u, c * ws[k:])
            out_s /= out_s.sum()
            out = np.empty(m, dtype=np.float64)
            out[order] = out_s
            return out
    lo, hi = 1e-30, 1e30
    for _ in range(120):
        mid = math.sqrt(lo * hi)
        if np.minimum(u, mid * w).sum() < 1.0:
            lo = mid
        else:
            hi = mid
    out = np.minimum(u, hi * w)
    return out / out.sum()


def bounded_scale_norm_np(J: np.ndarray) -> np.ndarray:
    mean_j = float(np.mean(J))
    std_j = float(np.std(J))
    denom = max(std_j, 0.05 * abs(mean_j), 1.0)
    return (J - mean_j) / denom


def stateless_cvar_boltzmann_weights(J: np.ndarray, alpha: float = 0.25, tau: float = 0.30) -> np.ndarray:
    """Stateless Exact-CVaR / Boltzmann Softmin (ZERO stateful Hedge!)."""
    if len(J) == 1:
        return np.array([1.0], dtype=np.float64)
    jn = bounded_scale_norm_np(J)
    logits = -(jn - float(np.min(jn))) / tau
    w = np.exp(np.clip(logits, -50.0, 0.0))
    return kl_project_capped_simplex_np(w, alpha)


def apply_weight_cutoff(w: np.ndarray, cutoff: float = 0.05) -> np.ndarray:
    """Patch #1: Truncate soft responsibilities w_{i,c} < 0.05 to 0 to protect cross-regime isolation."""
    w_cut = np.where(w < cutoff, 0.0, w)
    row_sums = w_cut.sum(axis=1, keepdims=True)
    # Fallback to argmax if a row had all entries below cutoff
    bad = (row_sums[:, 0] <= 1e-12)
    if np.any(bad):
        argm = np.argmax(w[bad], axis=1)
        w_cut[bad] = 0.0
        w_cut[bad, argm] = 1.0
        row_sums = w_cut.sum(axis=1, keepdims=True)
    return w_cut / row_sums


class EnsembleLinear(nn.Module):
    def __init__(self, ensemble_size: int, in_features: int, out_features: int):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_features, dtype=torch.float32))
        bound = 1.0 / math.sqrt(self.in_features)
        for m in range(self.ensemble_size):
            nn.init.kaiming_uniform_(self.weight[m].t(), a=math.sqrt(5))
            nn.init.uniform_(self.bias[m], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class SegregatedWorldEnsemble(nn.Module):
    """Strictly segregated M = C * B probabilistic dynamics-reward MLPs with Osband randomized priors."""

    def __init__(
        self,
        C: int,
        B: int,
        obs_dim: int,
        act_dim: int,
        hidden: int = 200,
        prior_scale: float = 0.25,
        out_obs_dim: int | None = None,
    ):
        super().__init__()
        self.C = int(C)
        self.B = int(B)
        self.M = self.C * self.B
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.out_obs_dim = self.obs_dim if out_obs_dim is None else int(out_obs_dim)
        self.out_dim = self.out_obs_dim + 1
        self.prior_scale = float(prior_scale)

        in_dim = self.obs_dim + self.act_dim
        self.fc1 = EnsembleLinear(self.M, in_dim, hidden)
        self.fc2 = EnsembleLinear(self.M, hidden, hidden)
        self.fc3 = EnsembleLinear(self.M, hidden, hidden)
        self.out_head = EnsembleLinear(self.M, hidden, 2 * self.out_dim)

        self.prior_fc1 = EnsembleLinear(self.M, in_dim, 64)
        self.prior_fc2 = EnsembleLinear(self.M, 64, self.out_dim)
        for p in list(self.prior_fc1.parameters()) + list(self.prior_fc2.parameters()):
            p.requires_grad_(False)

        self.max_logvar = nn.Parameter(torch.full((1, 1, self.out_dim), 0.5, dtype=torch.float32))
        self.min_logvar = nn.Parameter(torch.full((1, 1, self.out_dim), -10.0, dtype=torch.float32))

        self.register_buffer("in_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("out_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("out_std", torch.ones(self.out_dim, dtype=torch.float32))
        self.register_buffer("eps_info", torch.tensor(0.0, dtype=torch.float32))

    def fit_stats(self, obs: torch.Tensor, act: torch.Tensor, delta_obs: torch.Tensor, rew: torch.Tensor) -> None:
        inp = torch.cat([obs, act], dim=-1)
        out = torch.cat([delta_obs, rew.unsqueeze(-1)], dim=-1)
        self.in_mean.copy_(inp.mean(dim=0))
        self.in_std.copy_(inp.std(dim=0).clamp(min=1e-3))
        self.out_mean.copy_(out.mean(dim=0))
        self.out_std.copy_(out.std(dim=0).clamp(min=1e-3))

    def forward_norm(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.M, -1, -1)
            a = a.unsqueeze(0).expand(self.M, -1, -1)
        x = torch.cat([s, a], dim=-1)
        xn = (x - self.in_mean) / self.in_std
        h = F.silu(self.fc1(xn))
        h = F.silu(self.fc2(h))
        h = F.silu(self.fc3(h))
        mean, logvar = self.out_head(h).chunk(2, dim=-1)
        if self.prior_scale > 0.0:
            with torch.no_grad():
                prior = self.prior_fc2(F.silu(self.prior_fc1(xn)))
            mean = mean + self.prior_scale * prior
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    @torch.no_grad()
    def step_cluster_all_b(
        self, s_cb: torch.Tensor, a_cb: torch.Tensor, env_key: str, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C, N, _ = s_cb.shape
        s_exp = s_cb.unsqueeze(1).expand(C, self.B, N, self.obs_dim).reshape(self.M, N, self.obs_dim)
        a_exp = a_cb.unsqueeze(1).expand(C, self.B, N, self.act_dim).reshape(self.M, N, self.act_dim)
        mn, lv = self.forward_norm(s_exp, a_exp)
        pred_n = mn if deterministic else (mn + torch.randn_like(mn) * torch.exp(0.5 * lv))
        pred = pred_n * self.out_std + self.out_mean
        ns = torch.clamp(s_exp + pred[..., : self.obs_dim], -1e4, 1e4)
        r = pred[..., self.obs_dim]
        d = termination_fn_torch(env_key, ns)
        return (
            ns.reshape(C, self.B, N, self.obs_dim),
            r.reshape(C, self.B, N),
            d.reshape(C, self.B, N),
        )

    @torch.no_grad()
    def step_cluster_mc(
        self, s_cb: torch.Tensor, a_cb: torch.Tensor, env_key: str, k_mc: int = 5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Patch #1: K_MC stochastic samples per (c, b) -> shapes (C, B, k_mc, N, ...)."""
        C, N, _ = s_cb.shape
        s_exp = s_cb.unsqueeze(1).expand(C, self.B, N, self.obs_dim).reshape(self.M, N, self.obs_dim)
        a_exp = a_cb.unsqueeze(1).expand(C, self.B, N, self.act_dim).reshape(self.M, N, self.act_dim)
        mn, lv = self.forward_norm(s_exp, a_exp)  # (M, N, out_dim)
        std = torch.exp(0.5 * lv)
        eps = torch.randn((self.M, k_mc, N, self.out_dim), dtype=torch.float32, device=s_cb.device)
        pred_n = mn.unsqueeze(1) + eps * std.unsqueeze(1)
        pred = pred_n * self.out_std + self.out_mean
        ns = torch.clamp(s_exp.unsqueeze(1) + pred[..., : self.obs_dim], -1e4, 1e4)
        r = pred[..., self.obs_dim]
        d = termination_fn_torch(env_key, ns)
        return (
            ns.reshape(C, self.B, k_mc, N, self.obs_dim),
            r.reshape(C, self.B, k_mc, N),
            d.reshape(C, self.B, k_mc, N),
        )

    @torch.no_grad()
    def step_all_models_mc(
        self, s: torch.Tensor, a: torch.Tensor, env_key: str, k_mc: int = 5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """s, a: (N, d) -> shapes (C, B, k_mc, N, ...)."""
        N = s.shape[0]
        mn, lv = self.forward_norm(s, a)  # (M, N, out_dim)
        std = torch.exp(0.5 * lv)
        eps = torch.randn((self.M, k_mc, N, self.out_dim), dtype=torch.float32, device=s.device)
        pred_n = mn.unsqueeze(1) + eps * std.unsqueeze(1)
        pred = pred_n * self.out_std + self.out_mean
        s_exp = s.unsqueeze(0).unsqueeze(0).expand(self.M, k_mc, N, self.obs_dim)
        ns = torch.clamp(s_exp + pred[..., : self.obs_dim], -1e4, 1e4)
        r = pred[..., self.obs_dim]
        d = termination_fn_torch(env_key, ns)
        return (
            ns.reshape(self.C, self.B, k_mc, N, self.obs_dim),
            r.reshape(self.C, self.B, k_mc, N),
            d.reshape(self.C, self.B, k_mc, N),
        )

    @torch.no_grad()
    def calibrate_eps_info(self, obs_t: torch.Tensor, act_t: torch.Tensor, quantile: float = 0.10) -> float:
        """Patch #4: Precompute info-gate threshold eps_info = q10 of cross-cluster mean variance."""
        if self.C <= 1:
            self.eps_info.fill_(0.0)
            return 0.0
        n_eval = min(4096, len(obs_t))
        idx = torch.randperm(len(obs_t), device=obs_t.device)[:n_eval]
        mn, _ = self.forward_norm(obs_t[idx], act_t[idx])  # (C*B, n_eval, out_dim)
        mu_c = mn.reshape(self.C, self.B, n_eval, -1).mean(dim=1)  # (C, n_eval, out_dim)
        var_c = mu_c.var(dim=0, unbiased=False).mean(dim=-1)  # (n_eval,)
        eps_val = float(torch.quantile(var_c, quantile).item())
        self.eps_info.fill_(eps_val)
        return eps_val

    @torch.no_grad()
    def cluster_ll_and_info(
        self, s: torch.Tensor, a: torch.Tensor, next_s: torch.Tensor, r: torch.Tensor, use_b0_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (ll_nc [N, C], info_var [N]) for Patch #4 info-gated Bayesian filtering."""
        N = s.shape[0]
        target = torch.cat([next_s - s, r.unsqueeze(-1)], dim=-1)
        target_n = (target - self.out_mean) / self.out_std
        mn, lv = self.forward_norm(s, a)  # (C*B, N, out_dim)
        inv_v = torch.exp(-lv)
        ll_mb = -0.5 * (((target_n.unsqueeze(0) - mn) ** 2) * inv_v + lv + math.log(2.0 * math.pi)).sum(dim=-1)
        ll_cbn = ll_mb.reshape(self.C, self.B, N)
        if use_b0_only:
            ll_cn = ll_cbn[:, 0, :]
            mu_c = mn.reshape(self.C, self.B, N, -1)[:, 0, :, :]
        else:
            ll_cn = torch.logsumexp(ll_cbn, dim=1) - math.log(self.B)
            mu_c = mn.reshape(self.C, self.B, N, -1).mean(dim=1)
        info_var = mu_c.var(dim=0, unbiased=False).mean(dim=-1)  # (N,)
        return ll_cn.t(), info_var

    @torch.no_grad()
    def checkpoint_sha256(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.state_dict().keys()):
            h.update(k.encode("utf-8"))
            h.update(self.state_dict()[k].detach().cpu().numpy().tobytes())
        return h.hexdigest()


class ContextFiLMWorldEnsemble(nn.Module):
    """
    Patch #3 Strong Theorem-2 Baseline: Shared-weight B-member ensemble where regime context e_c
    modulates EVERY hidden layer via FiLM (gamma(e_c) * h + delta(e_c)), with matched parameter count!
    """

    def __init__(self, C: int, B: int, obs_dim: int, act_dim: int, hidden: int | None = None, prior_scale: float = 0.25):
        super().__init__()
        self.C = int(C)
        self.B = int(B)
        self.M = self.B
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.out_dim = self.obs_dim + 1
        self.prior_scale = float(prior_scale)
        if hidden is None:
            hidden = int(round(200 * math.sqrt(max(1, self.C))))
        self.hidden = hidden

        in_dim = self.obs_dim + self.act_dim + self.C
        self.fc1 = EnsembleLinear(self.B, in_dim, hidden)
        self.fc2 = EnsembleLinear(self.B, hidden, hidden)
        self.fc3 = EnsembleLinear(self.B, hidden, hidden)
        self.film1 = EnsembleLinear(self.B, self.C, 2 * hidden)
        self.film2 = EnsembleLinear(self.B, self.C, 2 * hidden)
        self.film3 = EnsembleLinear(self.B, self.C, 2 * hidden)
        self.out_head = EnsembleLinear(self.B, hidden, 2 * self.out_dim)

        self.prior_fc1 = EnsembleLinear(self.B, in_dim, 64)
        self.prior_fc2 = EnsembleLinear(self.B, 64, self.out_dim)
        for p in list(self.prior_fc1.parameters()) + list(self.prior_fc2.parameters()):
            p.requires_grad_(False)

        self.max_logvar = nn.Parameter(torch.full((1, 1, self.out_dim), 0.5, dtype=torch.float32))
        self.min_logvar = nn.Parameter(torch.full((1, 1, self.out_dim), -10.0, dtype=torch.float32))
        self.register_buffer("in_mean", torch.zeros(self.obs_dim + self.act_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(self.obs_dim + self.act_dim, dtype=torch.float32))
        self.register_buffer("out_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("out_std", torch.ones(self.out_dim, dtype=torch.float32))
        self.register_buffer("eps_info", torch.tensor(0.0, dtype=torch.float32))

    def fit_stats(self, obs: torch.Tensor, act: torch.Tensor, delta_obs: torch.Tensor, rew: torch.Tensor) -> None:
        inp = torch.cat([obs, act], dim=-1)
        out = torch.cat([delta_obs, rew.unsqueeze(-1)], dim=-1)
        self.in_mean.copy_(inp.mean(dim=0))
        self.in_std.copy_(inp.std(dim=0).clamp(min=1e-3))
        self.out_mean.copy_(out.mean(dim=0))
        self.out_std.copy_(out.std(dim=0).clamp(min=1e-3))

    def forward_norm_ctx(self, s: torch.Tensor, a: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.B, -1, -1)
            a = a.unsqueeze(0).expand(self.B, -1, -1)
            ctx = ctx.unsqueeze(0).expand(self.B, -1, -1)
        san = (torch.cat([s, a], dim=-1) - self.in_mean) / self.in_std
        xn = torch.cat([san, ctx], dim=-1)

        g1, b1 = self.film1(ctx).chunk(2, dim=-1)
        h = F.silu((1.0 + 0.5 * torch.tanh(g1)) * self.fc1(xn) + b1)
        g2, b2 = self.film2(ctx).chunk(2, dim=-1)
        h = F.silu((1.0 + 0.5 * torch.tanh(g2)) * self.fc2(h) + b2)
        g3, b3 = self.film3(ctx).chunk(2, dim=-1)
        h = F.silu((1.0 + 0.5 * torch.tanh(g3)) * self.fc3(h) + b3)

        mean, logvar = self.out_head(h).chunk(2, dim=-1)
        if self.prior_scale > 0.0:
            with torch.no_grad():
                prior = self.prior_fc2(F.silu(self.prior_fc1(xn)))
            mean = mean + self.prior_scale * prior
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    @torch.no_grad()
    def step_cluster_all_b(
        self, s_cb: torch.Tensor, a_cb: torch.Tensor, env_key: str, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C, N, _ = s_cb.shape
        eye = torch.eye(C, dtype=torch.float32, device=s_cb.device)
        ctx = eye.unsqueeze(1).expand(C, N, C).reshape(C * N, C)
        s_flat = s_cb.reshape(C * N, self.obs_dim)
        a_flat = a_cb.reshape(C * N, self.act_dim)
        mn, lv = self.forward_norm_ctx(s_flat, a_flat, ctx)  # (B, C*N, out_dim)
        pred_n = mn if deterministic else (mn + torch.randn_like(mn) * torch.exp(0.5 * lv))
        pred = pred_n * self.out_std + self.out_mean
        s_exp = s_flat.unsqueeze(0).expand(self.B, -1, -1)
        ns = torch.clamp(s_exp + pred[..., : self.obs_dim], -1e4, 1e4)
        r = pred[..., self.obs_dim]
        d = termination_fn_torch(env_key, ns)
        return (
            ns.reshape(self.B, C, N, self.obs_dim).transpose(0, 1).contiguous(),
            r.reshape(self.B, C, N).transpose(0, 1).contiguous(),
            d.reshape(self.B, C, N).transpose(0, 1).contiguous(),
        )

    @torch.no_grad()
    def step_cluster_mc(
        self, s_cb: torch.Tensor, a_cb: torch.Tensor, env_key: str, k_mc: int = 5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C, N, _ = s_cb.shape
        eye = torch.eye(C, dtype=torch.float32, device=s_cb.device)
        ctx = eye.unsqueeze(1).expand(C, N, C).reshape(C * N, C)
        s_flat = s_cb.reshape(C * N, self.obs_dim)
        a_flat = a_cb.reshape(C * N, self.act_dim)
        mn, lv = self.forward_norm_ctx(s_flat, a_flat, ctx)  # (B, C*N, out_dim)
        std = torch.exp(0.5 * lv)
        eps = torch.randn((self.B, k_mc, C * N, self.out_dim), dtype=torch.float32, device=s_cb.device)
        pred_n = mn.unsqueeze(1) + eps * std.unsqueeze(1)
        pred = pred_n * self.out_std + self.out_mean
        s_exp = s_flat.unsqueeze(0).unsqueeze(0).expand(self.B, k_mc, C * N, self.obs_dim)
        ns = torch.clamp(s_exp + pred[..., : self.obs_dim], -1e4, 1e4)
        r = pred[..., self.obs_dim]
        d = termination_fn_torch(env_key, ns)
        # (B, k_mc, C, N, ...) -> (C, B, k_mc, N, ...)
        return (
            ns.reshape(self.B, k_mc, C, N, self.obs_dim).permute(2, 0, 1, 3, 4).contiguous(),
            r.reshape(self.B, k_mc, C, N).permute(2, 0, 1, 3).contiguous(),
            d.reshape(self.B, k_mc, C, N).permute(2, 0, 1, 3).contiguous(),
        )

    @torch.no_grad()
    def calibrate_eps_info(self, obs_t: torch.Tensor, act_t: torch.Tensor, quantile: float = 0.10) -> float:
        n_eval = min(4096, len(obs_t))
        idx = torch.randperm(len(obs_t), device=obs_t.device)[:n_eval]
        s_q, a_q = obs_t[idx], act_t[idx]
        eye = torch.eye(self.C, dtype=torch.float32, device=obs_t.device)
        ctx = eye.unsqueeze(1).expand(self.C, n_eval, self.C).reshape(self.C * n_eval, self.C)
        sr = s_q.unsqueeze(0).expand(self.C, -1, -1).reshape(self.C * n_eval, -1)
        ar = a_q.unsqueeze(0).expand(self.C, -1, -1).reshape(self.C * n_eval, -1)
        mn_b, _ = self.forward_norm_ctx(sr, ar, ctx)
        mu_c = mn_b.reshape(self.B, self.C, n_eval, -1).mean(dim=0)
        var_c = mu_c.var(dim=0, unbiased=False).mean(dim=-1)
        eps_val = float(torch.quantile(var_c, quantile).item())
        self.eps_info.fill_(eps_val)
        return eps_val

    @torch.no_grad()
    def cluster_ll_and_info(
        self, s: torch.Tensor, a: torch.Tensor, next_s: torch.Tensor, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = s.shape[0]
        target = torch.cat([next_s - s, r.unsqueeze(-1)], dim=-1)
        target_n = (target - self.out_mean) / self.out_std
        eye = torch.eye(self.C, dtype=torch.float32, device=s.device)
        ctx = eye.unsqueeze(1).expand(self.C, N, self.C).reshape(self.C * N, self.C)
        s_rep = s.unsqueeze(0).expand(self.C, -1, -1).reshape(self.C * N, self.obs_dim)
        a_rep = a.unsqueeze(0).expand(self.C, -1, -1).reshape(self.C * N, self.act_dim)
        t_rep = target_n.unsqueeze(0).expand(self.C, -1, -1).reshape(self.C * N, self.out_dim)
        mn, lv = self.forward_norm_ctx(s_rep, a_rep, ctx)
        inv_v = torch.exp(-lv)
        ll_bcn = -0.5 * (((t_rep.unsqueeze(0) - mn) ** 2) * inv_v + lv + math.log(2.0 * math.pi)).sum(dim=-1)
        ll_bcn = ll_bcn.reshape(self.B, self.C, N)
        ll_cn = torch.logsumexp(ll_bcn, dim=0) - math.log(self.B)
        mu_c = mn.reshape(self.B, self.C, N, -1).mean(dim=0)
        info_var = mu_c.var(dim=0, unbiased=False).mean(dim=-1)
        return ll_cn.t(), info_var

    @torch.no_grad()
    def checkpoint_sha256(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.state_dict().keys()):
            h.update(k.encode("utf-8"))
            h.update(self.state_dict()[k].detach().cpu().numpy().tobytes())
        return h.hexdigest()


class WithinClusterRND(nn.Module):
    """
    Patch #3 Lethal Baseline (0 B-layer nesting):
    Strictly segregated per-cluster Random Network Distillation (RND) novelty estimator
    trained exclusively on D_c, used with B=1 single dynamics model per cluster!
    """

    def __init__(self, C: int, obs_dim: int, act_dim: int, feat_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.C = int(C)
        in_dim = obs_dim + act_dim
        self.tgt1 = EnsembleLinear(self.C, in_dim, hidden)
        self.tgt2 = EnsembleLinear(self.C, hidden, feat_dim)
        for p in list(self.tgt1.parameters()) + list(self.tgt2.parameters()):
            p.requires_grad_(False)

        self.pred1 = EnsembleLinear(self.C, in_dim, hidden)
        self.pred2 = EnsembleLinear(self.C, hidden, hidden)
        self.pred3 = EnsembleLinear(self.C, hidden, feat_dim)

        self.register_buffer("in_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("err_mean", torch.zeros(self.C, dtype=torch.float32))
        self.register_buffer("err_std", torch.ones(self.C, dtype=torch.float32))

    def fit_stats(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        x = torch.cat([obs, act], dim=-1)
        self.in_mean.copy_(x.mean(dim=0))
        self.in_std.copy_(x.std(dim=0).clamp(min=1e-3))

    def raw_error(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """s, a: (C, N, d) or (N, d) -> returns raw RND RMSE of shape (C, N)."""
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.C, -1, -1)
            a = a.unsqueeze(0).expand(self.C, -1, -1)
        xn = torch.clamp((torch.cat([s, a], dim=-1) - self.in_mean) / self.in_std, -10.0, 10.0)
        with torch.no_grad():
            tgt = self.tgt2(F.silu(self.tgt1(xn)))
        pred = self.pred3(F.silu(self.pred2(F.silu(self.pred1(xn)))))
        return torch.sqrt(((pred - tgt) ** 2).mean(dim=-1) + 1e-8)

    @torch.no_grad()
    def normalized_penalty(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Standardized excess RND score >= 0 of shape (C, N)."""
        err = self.raw_error(s, a)
        z = (err - self.err_mean[:, None]) / self.err_std[:, None].clamp(min=1e-4)
        return F.relu(z)


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp(min=1e-3))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        h = self.net(xn)
        return self.mu(h), torch.clamp(self.log_std(h), -5.0, 2.0)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), torch.zeros(obs.shape[:-1], dtype=torch.float32, device=obs.device)
        std = torch.exp(log_std)
        pre_tanh = mu + std * torch.randn_like(mu)
        act = torch.tanh(pre_tanh)
        logp_gauss = -0.5 * (((pre_tanh - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        logp = (logp_gauss - log_det).sum(dim=-1)
        return act, logp


class VectorizedTwinQ(nn.Module):
    def __init__(self, num_heads: int, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.K = int(num_heads)
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        in_dim = obs_dim + act_dim
        self.q1_fc1 = EnsembleLinear(self.K, in_dim, hidden)
        self.q1_fc2 = EnsembleLinear(self.K, hidden, hidden)
        self.q1_out = EnsembleLinear(self.K, hidden, 1)
        self.q2_fc1 = EnsembleLinear(self.K, in_dim, hidden)
        self.q2_fc2 = EnsembleLinear(self.K, hidden, hidden)
        self.q2_out = EnsembleLinear(self.K, hidden, 1)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp(min=1e-3))

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.K, -1, -1)
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.K, -1, -1)
        sn = torch.clamp((s - self.obs_mean) / self.obs_std, -10.0, 10.0)
        x = torch.cat([sn, a], dim=-1)
        q1 = self.q1_out(F.relu(self.q1_fc2(F.relu(self.q1_fc1(x))))).squeeze(-1)
        q2 = self.q2_out(F.relu(self.q2_fc2(F.relu(self.q2_fc1(x))))).squeeze(-1)
        return q1, q2


class ContextFiLMTwinQ(nn.Module):
    """Patch #3 Strong FiLM-modulated shared-weight Twin-Q critic Q(s, a; e_c)."""

    def __init__(self, C: int, obs_dim: int, act_dim: int, hidden: int | None = None):
        super().__init__()
        self.C = int(C)
        self.K = self.C
        if hidden is None:
            hidden = int(round(256 * math.sqrt(max(1, self.C))))
        self.hidden = hidden
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        in_dim = obs_dim + act_dim + self.C
        self.q1_fc1 = nn.Linear(in_dim, hidden)
        self.q1_fc2 = nn.Linear(hidden, hidden)
        self.q1_out = nn.Linear(hidden, 1)
        self.q1_f1 = nn.Linear(self.C, 2 * hidden)
        self.q1_f2 = nn.Linear(self.C, 2 * hidden)

        self.q2_fc1 = nn.Linear(in_dim, hidden)
        self.q2_fc2 = nn.Linear(hidden, hidden)
        self.q2_out = nn.Linear(hidden, 1)
        self.q2_f1 = nn.Linear(self.C, 2 * hidden)
        self.q2_f2 = nn.Linear(self.C, 2 * hidden)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp(min=1e-3))

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.C, -1, -1)
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.C, -1, -1)
        C, N, _ = s.shape
        sn = torch.clamp((s - self.obs_mean) / self.obs_std, -10.0, 10.0)
        eye = torch.eye(C, dtype=torch.float32, device=s.device).unsqueeze(1).expand(C, N, C)
        ctx_f = eye.reshape(C * N, C)
        x = torch.cat([sn, a, eye], dim=-1).reshape(C * N, -1)

        g1, b1 = self.q1_f1(ctx_f).chunk(2, dim=-1)
        h1 = F.relu((1.0 + 0.5 * torch.tanh(g1)) * self.q1_fc1(x) + b1)
        g2, b2 = self.q1_f2(ctx_f).chunk(2, dim=-1)
        h1 = F.relu((1.0 + 0.5 * torch.tanh(g2)) * self.q1_fc2(h1) + b2)
        q1 = self.q1_out(h1).reshape(C, N)

        g3, b3 = self.q2_f1(ctx_f).chunk(2, dim=-1)
        h2 = F.relu((1.0 + 0.5 * torch.tanh(g3)) * self.q2_fc1(x) + b3)
        g4, b4 = self.q2_f2(ctx_f).chunk(2, dim=-1)
        h2 = F.relu((1.0 + 0.5 * torch.tanh(g4)) * self.q2_fc2(h2) + b4)
        q2 = self.q2_out(h2).reshape(C, N)
        return q1, q2


# ---------------------------------------------------------------------------
# Patch #2: Capacity-Matched 5-Fold Held-Out Trajectory CV-NLL Guard + Soft-EM
# ---------------------------------------------------------------------------

def _fit_capacity_matched_fold(
    obs_t: torch.Tensor,
    act_t: torch.Tensor,
    delta_t: torch.Tensor,
    rew_t: torch.Tensor,
    inv_traj_np: np.ndarray,
    K_trajs: int,
    train_traj_mask: np.ndarray,
    C: int,
    M_tot: int,
    device: torch.device,
    seed: int,
    epochs: int = 45,
    batch_size: int = 512,
    tau_ac: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit EXACTLY M_tot models (either C=1 with M_tot pooled bootstrap models, OR C=M_tot EM clusters)
    on train_traj_mask ONLY, and return:
      - val_step_ll [K_val]: step-average held-out trajectory log-likelihood (with tau_ac for C>1)
      - full_traj_w [K_trajs, C]: temperature-normalized soft-EM responsibilities
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 13)

    N_all, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]
    tr_trans_mask = train_traj_mask[inv_traj_np]
    tr_idx_all = np.where(tr_trans_mask)[0]
    N_tr = len(tr_idx_all)

    obs_tr, act_tr, delta_tr, rew_tr = obs_t[tr_idx_all], act_t[tr_idx_all], delta_t[tr_idx_all], rew_t[tr_idx_all]
    uniq_tr, inv_tr_compact = np.unique(inv_traj_np[tr_idx_all], return_inverse=True)
    K_tr = len(uniq_tr)
    inv_tr_torch = torch.as_tensor(inv_tr_compact, dtype=torch.long, device=device)

    B_per_c = M_tot // C
    assert C * B_per_c == M_tot
    proto = SegregatedWorldEnsemble(C=C, B=B_per_c, obs_dim=obs_dim, act_dim=act_dim, hidden=160, prior_scale=0.0).to(device)
    proto.fit_stats(obs_tr, act_tr, delta_tr, rew_tr)
    targets_tr_n = (torch.cat([delta_tr, rew_tr.unsqueeze(-1)], dim=-1) - proto.out_mean) / proto.out_std

    opt = torch.optim.AdamW([p for p in proto.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    steps_per_epoch = max(45, min(180, N_tr // batch_size))

    if C == 1:
        # Pooled bootstrap across all M_tot models
        pool_idx = torch.as_tensor(rng.randint(0, N_tr, size=(M_tot, steps_per_epoch * batch_size)), dtype=torch.long, device=device)
        traj_w = np.ones((K_tr, 1), dtype=np.float64)
        em_steps = set()
    else:
        perm_k = rng.permutation(K_tr)
        traj_w = np.full((K_tr, C), 0.04 / C, dtype=np.float64)
        for pos, k_id in enumerate(perm_k):
            traj_w[k_id, pos % C] += 0.96
        traj_w /= traj_w.sum(axis=1, keepdims=True)
        em_steps = {14, 28}

        def make_em_pool(tw: np.ndarray) -> torch.Tensor:
            trans_w = tw[inv_tr_compact]
            idx_mat = np.empty((M_tot, steps_per_epoch * batch_size), dtype=np.int64)
            for c_i in range(C):
                p = trans_w[:, c_i]
                p = p / max(p.sum(), 1e-12)
                for b_i in range(B_per_c):
                    idx_mat[c_i * B_per_c + b_i] = rng.choice(N_tr, size=steps_per_epoch * batch_size, replace=True, p=p)
            return torch.as_tensor(idx_mat, dtype=torch.long, device=device)

        pool_idx = make_em_pool(traj_w)

    for ep in range(epochs):
        if C > 1 and ep in em_steps:
            proto.eval()
            ll_sum = torch.zeros((K_tr, C), dtype=torch.float64, device=device)
            ll_cnt = torch.zeros((K_tr, 1), dtype=torch.float64, device=device)
            with torch.no_grad():
                for st in range(0, N_tr, 4096):
                    en = min(N_tr, st + 4096)
                    mn, lv = proto.forward_norm(obs_tr[st:en], act_tr[st:en])
                    inv_v = torch.exp(-lv)
                    ll_step = -0.5 * (((targets_tr_n[st:en].unsqueeze(0) - mn) ** 2) * inv_v + lv).sum(dim=-1)
                    ll_c = ll_step.reshape(C, B_per_c, en - st).mean(dim=1)
                    ll_sum.index_add_(0, inv_tr_torch[st:en], ll_c.t().to(torch.float64))
                    ll_cnt.index_add_(0, inv_tr_torch[st:en], torch.ones((en - st, 1), dtype=torch.float64, device=device))
            mean_ll = (ll_sum / ll_cnt.clamp(min=1.0)).cpu().numpy()
            logits = (mean_ll - mean_ll.max(axis=1, keepdims=True)) / 0.35
            w_new = np.exp(np.clip(logits, -50.0, 0.0))
            w_new = w_new / w_new.sum(axis=1, keepdims=True)
            w_new = 0.97 * w_new + 0.03 / C
            mass = w_new.mean(axis=0)
            for c_i in range(C):
                if mass[c_i] < 0.04:
                    worst_k = np.argsort(mean_ll.max(axis=1))[: max(4, K_tr // (2 * C))]
                    w_new[worst_k, :] *= 0.2
                    w_new[worst_k, c_i] += 0.8
            traj_w = w_new / w_new.sum(axis=1, keepdims=True)
            pool_idx = make_em_pool(traj_w)
            proto.train()

        proto.train()
        for step in range(steps_per_epoch):
            idx = pool_idx[:, step * batch_size : (step + 1) * batch_size]
            mn, lv = proto.forward_norm(obs_tr[idx], act_tr[idx])
            inv_v = torch.exp(-lv)
            loss = ((mn - targets_tr_n[idx]) ** 2 * inv_v + lv).mean() + 0.01 * (
                proto.max_logvar.sum() - proto.min_logvar.sum()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proto.parameters(), 5.0)
            opt.step()
        sched.step()

    # Evaluate held-out trajectory step-average log-likelihood on ALL trajectories
    proto.eval()
    targets_all_n = (torch.cat([delta_t, rew_t.unsqueeze(-1)], dim=-1) - proto.out_mean) / proto.out_std
    inv_all_torch = torch.as_tensor(inv_traj_np, dtype=torch.long, device=device)
    ll_sum_all = torch.zeros((K_trajs, C), dtype=torch.float64, device=device)
    ll_cnt_all = torch.zeros((K_trajs, 1), dtype=torch.float64, device=device)
    with torch.no_grad():
        for st in range(0, N_all, 4096):
            en = min(N_all, st + 4096)
            mn, lv = proto.forward_norm(obs_t[st:en], act_t[st:en])
            inv_v = torch.exp(-lv)
            ll_m = -0.5 * (
                ((targets_all_n[st:en].unsqueeze(0) - mn) ** 2) * inv_v + lv + math.log(2.0 * math.pi)
            ).sum(dim=-1)  # (M_tot, chunk)
            # Inside each cluster c, exact mixture over B_per_c members!
            ll_cb = ll_m.reshape(C, B_per_c, en - st)
            ll_c = torch.logsumexp(ll_cb, dim=1) - math.log(B_per_c)  # (C, chunk)
            ll_sum_all.index_add_(0, inv_all_torch[st:en], ll_c.t().to(torch.float64))
            ll_cnt_all.index_add_(0, inv_all_torch[st:en], torch.ones((en - st, 1), dtype=torch.float64, device=device))

    ll_sum_np = ll_sum_all.cpu().numpy()
    ll_cnt_np = np.maximum(ll_cnt_all.cpu().numpy()[:, 0], 1.0)
    mean_ll_all = ll_sum_np / ll_cnt_np[:, None]

    if C == 1:
        full_traj_w = np.ones((K_trajs, 1), dtype=np.float64)
        traj_step_ll = mean_ll_all[:, 0]  # (K_trajs,)
    else:
        logits_all = (mean_ll_all - mean_ll_all.max(axis=1, keepdims=True)) / 0.35
        full_traj_w = np.exp(np.clip(logits_all, -50.0, 0.0))
        full_traj_w /= full_traj_w.sum(axis=1, keepdims=True)
        pi_c = np.maximum(full_traj_w[train_traj_mask].mean(axis=0), 1e-6)
        pi_c /= pi_c.sum()
        # Tempered trajectory-level mixture step-average log-likelihood (Patch #2: tau_ac)
        scaled = np.log(pi_c[None, :]) + ll_sum_np / tau_ac
        m_max = np.max(scaled, axis=1, keepdims=True)
        traj_step_ll = (tau_ac / ll_cnt_np) * (m_max[:, 0] + np.log(np.sum(np.exp(scaled - m_max), axis=1)))

    val_mask = ~train_traj_mask
    return traj_step_ll[val_mask], full_traj_w


def run_cv_nll_homogeneity_guard_and_em(
    data: dict[str, np.ndarray],
    C_target: int,
    device: torch.device,
    seed: int,
    n_folds: int = 5,
    delta_min: float = 0.15,
    tau_ac: float = 10.0,
    fold_epochs: int = 45,
    final_em_epochs: int = 65,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """
    Patch #2: Capacity-Matched 5-Fold Held-Out Trajectory CV-NLL Homogeneity Guard.
    Compares C=1 (M_tot=C_target pooled models) vs C=C_target (C_target EM models) with
    EXACT same total capacity M_tot, paired trajectory-level bootstrap 95% CI, and Patch #1
    soft-weight cutoff w_{i,c} < 0.05 -> 0!
    """
    t0 = time.time()
    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_t = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    delta_t = nobs_t - obs_t

    uniq_t, inv_t = np.unique(data["traj_id"], return_inverse=True)
    K_trajs = len(uniq_t)
    rng = np.random.RandomState(seed + 777)
    perm = rng.permutation(K_trajs)
    fold_ids = np.zeros(K_trajs, dtype=np.int64)
    for pos, k_id in enumerate(perm):
        fold_ids[k_id] = pos % n_folds

    oof_ll_c1 = np.zeros(K_trajs, dtype=np.float64)
    oof_ll_ck = np.zeros(K_trajs, dtype=np.float64)

    for f in range(n_folds):
        val_mask = fold_ids == f
        tr_mask = ~val_mask
        val_ll_1, _ = _fit_capacity_matched_fold(
            obs_t, act_t, delta_t, rew_t, inv_t, K_trajs, tr_mask,
            C=1, M_tot=C_target, device=device, seed=seed + f * 31 + 1,
            epochs=fold_epochs, tau_ac=tau_ac,
        )
        val_ll_k, _ = _fit_capacity_matched_fold(
            obs_t, act_t, delta_t, rew_t, inv_t, K_trajs, tr_mask,
            C=C_target, M_tot=C_target, device=device, seed=seed + f * 31 + 7,
            epochs=fold_epochs, tau_ac=tau_ac,
        )
        oof_ll_c1[val_mask] = val_ll_1
        oof_ll_ck[val_mask] = val_ll_k

    # Trajectory-level paired bootstrap 95% CI on delta_ll = oof_ll(C_target) - oof_ll(C=1)
    diffs = oof_ll_ck - oof_ll_c1
    boot_rng = np.random.RandomState(seed + 999)
    boot_means = np.array([float(np.mean(diffs[boot_rng.randint(0, K_trajs, size=K_trajs)])) for _ in range(2000)])
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    mean_gain = float(np.mean(diffs))
    selected_C = C_target if ci_low > delta_min else 1

    # Fit final soft-EM on full dataset for C_target (so downstream clustering & post-hoc R^2 use 100% trajectories)
    full_mask = np.ones(K_trajs, dtype=bool)
    full_mask[perm[: max(1, K_trajs // 10)]] = True  # all True
    _, full_traj_w_raw = _fit_capacity_matched_fold(
        obs_t, act_t, delta_t, rew_t, inv_t, K_trajs, full_mask,
        C=C_target, M_tot=C_target, device=device, seed=seed + 555,
        epochs=final_em_epochs, tau_ac=tau_ac,
    )
    # Patch #1: Soft weight cutoff w_{i,c} < 0.05 -> 0!
    full_traj_w_cut = apply_weight_cutoff(full_traj_w_raw, cutoff=0.05)

    # Post-hoc hidden physics R^2 (strictly read-only diagnostic!)
    r2_m, r2_g = None, None
    if "true_mass_posthoc_only" in data:
        traj_mass = np.array([float(data["true_mass_posthoc_only"][np.argmax(inv_t == k)]) for k in range(K_trajs)])
        traj_gain = np.array([float(data["true_gain_posthoc_only"][np.argmax(inv_t == k)]) for k in range(K_trajs)])
        X = np.hstack([full_traj_w_cut, np.ones((K_trajs, 1))])
        if np.std(traj_mass) > 1e-6:
            coef, *_ = np.linalg.lstsq(X, traj_mass, rcond=None)
            r2_m = round(1.0 - float(np.sum((traj_mass - X @ coef) ** 2)) / max(float(np.sum((traj_mass - traj_mass.mean()) ** 2)), 1e-12), 4)
        if np.std(traj_gain) > 1e-6:
            coef, *_ = np.linalg.lstsq(X, traj_gain, rcond=None)
            r2_g = round(1.0 - float(np.sum((traj_gain - X @ coef) ** 2)) / max(float(np.sum((traj_gain - traj_gain.mean()) ** 2)), 1e-12), 4)

    trans_weights_ck = full_traj_w_cut[inv_t].astype(np.float64)
    trans_weights_sel = np.ones((len(data["obs"]), 1), dtype=np.float64) if selected_C == 1 else trans_weights_ck
    guard_diag = {
        "method": "capacity_matched_5fold_cv_nll",
        "M_tot_capacity_matched": C_target,
        "n_folds": n_folds,
        "tau_ac": tau_ac,
        "delta_min": delta_min,
        "oof_ll_C1_mean": round(float(np.mean(oof_ll_c1)), 5),
        "oof_ll_Ctarget_mean": round(float(np.mean(oof_ll_ck)), 5),
        "delta_cv_ll_mean": round(mean_gain, 5),
        "delta_cv_ll_ci95": [round(ci_low, 5), round(ci_high, 5)],
        "selected_C": selected_C,
        "homogeneity_collapsed_to_C1": bool(selected_C == 1),
        "soft_weight_cutoff": 0.05,
        "frac_entries_zeroed_by_cutoff": round(float(np.mean(full_traj_w_raw < 0.05)), 4),
        "posthoc_mass_r2": r2_m,
        "posthoc_gain_r2": r2_g,
        "cluster_shares": [round(float(x), 4) for x in full_traj_w_cut.mean(axis=0)],
        "wall_s": round(time.time() - t0, 2),
        "_trans_weights_ck": trans_weights_ck,
    }
    return selected_C, trans_weights_sel, guard_diag


# ---------------------------------------------------------------------------
# World Model & Within-RND Trainers
# ---------------------------------------------------------------------------

def train_segregated_nested_ensemble(
    data: dict[str, np.ndarray],
    C: int,
    B: int,
    trans_weights: np.ndarray,
    device: torch.device,
    seed: int,
    mode: str = "segregated_cb",
    prior_scale: float = 0.25,
    epochs: int = 80,
    batch_size: int = 512,
    hidden: int = 200,
) -> tuple[SegregatedWorldEnsemble, dict[str, Any]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 31)

    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_t = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    delta_t = nobs_t - obs_t
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]
    M = C * B

    model = SegregatedWorldEnsemble(C=C, B=B, obs_dim=obs_dim, act_dim=act_dim, hidden=hidden, prior_scale=prior_scale).to(device)
    model.fit_stats(obs_t, act_t, delta_t, rew_t)
    targets_n = (torch.cat([delta_t, rew_t.unsqueeze(-1)], dim=-1) - model.out_mean) / model.out_std

    uniq_t, inv_t = np.unique(data["traj_id"], return_inverse=True)
    K_trajs = len(uniq_t)
    traj_to_indices = [np.where(inv_t == k)[0] for k in range(K_trajs)]

    pool_len = min(max(N, 40000), 100000)
    boot_pools = np.empty((M, pool_len), dtype=np.int64)

    if mode == "naive_bootstrap":
        for m_i in range(M):
            chosen_ks = rng.choice(K_trajs, size=K_trajs, replace=True)
            chosen_trans = np.concatenate([traj_to_indices[k] for k in chosen_ks])
            boot_pools[m_i] = rng.choice(chosen_trans, size=pool_len, replace=True)
    elif mode == "segregated_cb":
        traj_w = np.array([trans_weights[traj_to_indices[k][0]] for k in range(K_trajs)], dtype=np.float64)
        for c_i in range(C):
            p_traj = traj_w[:, c_i]
            p_traj = p_traj / max(p_traj.sum(), 1e-12)
            n_eff_k = max(5, int(round(1.0 / np.sum(p_traj ** 2))))
            for b_i in range(B):
                m_i = c_i * B + b_i
                chosen_ks = rng.choice(K_trajs, size=n_eff_k, replace=True, p=p_traj)
                chosen_trans = np.concatenate([traj_to_indices[k] for k in chosen_ks])
                boot_pools[m_i] = rng.choice(chosen_trans, size=pool_len, replace=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    boot_pools_t = torch.as_tensor(boot_pools, dtype=torch.long, device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    steps_per_epoch = max(70, min(220, N // batch_size))

    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_epoch):
            ridx = torch.randint(0, pool_len, (M, batch_size), device=device)
            idx = torch.gather(boot_pools_t, 1, ridx)
            mn, lv = model.forward_norm(obs_t[idx], act_t[idx])
            inv_v = torch.exp(-lv)
            loss = ((mn - targets_n[idx]) ** 2 * inv_v + lv).mean() + 0.01 * (
                model.max_logvar.sum() - model.min_logvar.sum()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    eps_info = model.calibrate_eps_info(obs_t, act_t)
    diag = {
        "mode": mode,
        "C": C,
        "B": B,
        "M_total": M,
        "param_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "eps_info_q10": round(eps_info, 5),
        "train_wall_s": round(time.time() - t0, 2),
        "ckpt_sha": model.checkpoint_sha256()[:16],
    }
    return model, diag


def train_context_film_ensemble(
    data: dict[str, np.ndarray],
    C: int,
    B: int,
    trans_weights: np.ndarray,
    device: torch.device,
    seed: int,
    prior_scale: float = 0.25,
    epochs: int = 80,
    batch_size: int = 512,
) -> tuple[ContextFiLMWorldEnsemble, dict[str, Any]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 41)

    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_t = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    delta_t = nobs_t - obs_t
    hard_c = np.argmax(trans_weights, axis=1)
    ctx_t = torch.as_tensor(np.eye(C, dtype=np.float32)[hard_c], dtype=torch.float32, device=device)
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]

    model = ContextFiLMWorldEnsemble(C=C, B=B, obs_dim=obs_dim, act_dim=act_dim, hidden=None, prior_scale=prior_scale).to(device)
    model.fit_stats(obs_t, act_t, delta_t, rew_t)
    targets_n = (torch.cat([delta_t, rew_t.unsqueeze(-1)], dim=-1) - model.out_mean) / model.out_std

    uniq_t, inv_t = np.unique(data["traj_id"], return_inverse=True)
    K_trajs = len(uniq_t)
    traj_to_indices = [np.where(inv_t == k)[0] for k in range(K_trajs)]
    pool_len = min(max(N, 40000), 100000)
    boot_pools = np.empty((B, pool_len), dtype=np.int64)
    for b_i in range(B):
        chosen_ks = rng.choice(K_trajs, size=K_trajs, replace=True)
        chosen_trans = np.concatenate([traj_to_indices[k] for k in chosen_ks])
        boot_pools[b_i] = rng.choice(chosen_trans, size=pool_len, replace=True)
    boot_pools_t = torch.as_tensor(boot_pools, dtype=torch.long, device=device)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    steps_per_epoch = max(70, min(220, N // batch_size))

    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_epoch):
            ridx = torch.randint(0, pool_len, (B, batch_size), device=device)
            idx = torch.gather(boot_pools_t, 1, ridx)
            mn, lv = model.forward_norm_ctx(obs_t[idx], act_t[idx], ctx_t[idx])
            inv_v = torch.exp(-lv)
            loss = ((mn - targets_n[idx]) ** 2 * inv_v + lv).mean() + 0.01 * (
                model.max_logvar.sum() - model.min_logvar.sum()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    eps_info = model.calibrate_eps_info(obs_t, act_t)
    diag = {
        "mode": "context_film",
        "C": C,
        "B": B,
        "hidden": model.hidden,
        "param_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "eps_info_q10": round(eps_info, 5),
        "train_wall_s": round(time.time() - t0, 2),
        "ckpt_sha": model.checkpoint_sha256()[:16],
    }
    return model, diag


def train_within_cluster_rnd(
    data: dict[str, np.ndarray],
    C: int,
    trans_weights: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 3500,
    batch_size: int = 512,
) -> tuple[WithinClusterRND, dict[str, Any]]:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 83)
    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]

    rnd = WithinClusterRND(C, obs_dim, act_dim).to(device)
    rnd.fit_stats(obs_t, act_t)

    pool_sz = min(max(N, 40000), 100000)
    idx_mat = np.empty((C, pool_sz), dtype=np.int64)
    for c_i in range(C):
        p = trans_weights[:, c_i]
        p = p / max(p.sum(), 1e-12)
        idx_mat[c_i] = rng.choice(N, size=pool_sz, replace=True, p=p)
    pool_t = torch.as_tensor(idx_mat, dtype=torch.long, device=device)

    opt = torch.optim.AdamW([p for p in rnd.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    rnd.train()
    for _ in range(steps):
        rpick = torch.randint(0, pool_sz, (C, batch_size), device=device)
        idx = torch.gather(pool_t, 1, rpick)
        err = rnd.raw_error(obs_t[idx], act_t[idx])
        loss = (err ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    rnd.eval()
    with torch.no_grad():
        rpick = torch.randint(0, pool_sz, (C, 4096), device=device)
        idx = torch.gather(pool_t, 1, rpick)
        errs = rnd.raw_error(obs_t[idx], act_t[idx])  # (C, 4096)
        rnd.err_mean.copy_(errs.mean(dim=1))
        rnd.err_std.copy_(errs.std(dim=1).clamp(min=1e-4))

    return rnd, {"C": C, "train_wall_s": round(time.time() - t0, 2)}


# ---------------------------------------------------------------------------
# 3-Way Nested ANOVA + Within-Regime OOD AUROC Microscope (incl. FiLM & RND)
# ---------------------------------------------------------------------------

@torch.no_grad()
def audit_three_way_anova_and_ood(
    data: dict[str, np.ndarray],
    trans_weights: np.ndarray,
    seg_model: SegregatedWorldEnsemble,
    ctx_model: ContextFiLMWorldEnsemble,
    naive_model: SegregatedWorldEnsemble,
    rnd_model: WithinClusterRND | None,
    device: torch.device,
    seed: int = 101,
) -> dict[str, Any]:
    rng = np.random.RandomState(seed + 505)
    C, B = seg_model.C, seg_model.B
    obs_np, act_np = data["obs"], data["act"]
    hard_c = np.argmax(trans_weights, axis=1)
    N = len(obs_np)

    eval_n = min(2048, N)
    idx_in = rng.choice(N, size=eval_n, replace=False)
    s_in = torch.as_tensor(obs_np[idx_in], dtype=torch.float32, device=device)
    a_in = torch.as_tensor(act_np[idx_in], dtype=torch.float32, device=device)
    a_ood = torch.as_tensor(rng.uniform(-1.0, 1.0, size=act_np[idx_in].shape), dtype=torch.float32, device=device)

    def compute_anova(mdl, s_q: torch.Tensor, a_q: torch.Tensor) -> dict[str, float]:
        N_q = s_q.shape[0]
        if isinstance(mdl, SegregatedWorldEnsemble):
            mn, lv = mdl.forward_norm(s_q, a_q)
            mn = mn.reshape(C, B, N_q, -1)
            lv = lv.reshape(C, B, N_q, -1)
        else:
            eye = torch.eye(C, dtype=torch.float32, device=device)
            ctx = eye.unsqueeze(1).expand(C, N_q, C).reshape(C * N_q, C)
            sr = s_q.unsqueeze(0).expand(C, -1, -1).reshape(C * N_q, -1)
            ar = a_q.unsqueeze(0).expand(C, -1, -1).reshape(C * N_q, -1)
            mn_b, lv_b = mdl.forward_norm_ctx(sr, ar, ctx)
            mn = mn_b.reshape(B, C, N_q, -1).transpose(0, 1).contiguous()
            lv = lv_b.reshape(B, C, N_q, -1).transpose(0, 1).contiguous()

        var_aleat = torch.exp(lv).mean(dim=(0, 1))
        mu_c = mn.mean(dim=1)
        var_in = ((mn - mu_c.unsqueeze(1)) ** 2).mean(dim=(0, 1))
        mu_all = mu_c.mean(dim=0)
        var_between = ((mu_c - mu_all.unsqueeze(0)) ** 2).mean(dim=0)
        var_total = (torch.exp(lv) + (mn - mu_all.unsqueeze(0).unsqueeze(0)) ** 2).mean(dim=(0, 1))
        ident_err = float((var_total - (var_aleat + var_in + var_between)).abs().max().item())
        va, vi, vb, vt = float(var_aleat.mean()), float(var_in.mean()), float(var_between.mean()), float(var_total.mean())
        return {
            "sigma2_aleat": round(va, 6),
            "sigma2_in": round(vi, 6),
            "sigma2_between": round(vb, 6),
            "sigma2_total": round(vt, 6),
            "anova_identity_max_err": round(ident_err, 8),
            "between_to_in_ratio": round(vb / max(vi, 1e-8), 3),
        }

    anova_results = {
        "segregated_cb_insupport": compute_anova(seg_model, s_in, a_in),
        "segregated_cb_action_ood": compute_anova(seg_model, s_in, a_ood),
        "context_film_insupport": compute_anova(ctx_model, s_in, a_in),
        "context_film_action_ood": compute_anova(ctx_model, s_in, a_ood),
        "naive_boot_insupport": compute_anova(naive_model, s_in, a_in),
    }

    def per_cluster_stds(mdl, s_q: torch.Tensor, a_q: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        N_q = s_q.shape[0]
        if isinstance(mdl, SegregatedWorldEnsemble):
            mn, _ = mdl.forward_norm(s_q, a_q)
            mn = mn.reshape(C, B, N_q, -1)
        else:
            eye = torch.eye(C, dtype=torch.float32, device=device)
            ctx = eye.unsqueeze(1).expand(C, N_q, C).reshape(C * N_q, C)
            sr = s_q.unsqueeze(0).expand(C, -1, -1).reshape(C * N_q, -1)
            ar = a_q.unsqueeze(0).expand(C, -1, -1).reshape(C * N_q, -1)
            mn_b, _ = mdl.forward_norm_ctx(sr, ar, ctx)
            mn = mn_b.reshape(B, C, N_q, -1).transpose(0, 1).contiguous()
        sig_in = mn.std(dim=1, unbiased=False).norm(dim=-1).cpu().numpy()
        sig_tot = mn.reshape(C * B, N_q, -1).std(dim=0, unbiased=False).norm(dim=-1).cpu().numpy()
        return sig_in, sig_tot

    keys = ["HierPess_segregated_within", "ContextCond_FiLM_within", "TrajEM_total_std", "NaiveBoot_total_std"]
    if rnd_model is not None:
        keys.append("TrajEM_Within_RND")
    act_aucs = {k: [] for k in keys}
    cross_aucs = {k: [] for k in keys}
    true_grp = data.get("true_group_posthoc_only", None)

    for c_i in range(C):
        idx_c = np.where(hard_c == c_i)[0]
        if len(idx_c) < 100:
            continue
        pick_in = rng.choice(idx_c, size=min(600, len(idx_c)), replace=False)
        s_c = torch.as_tensor(obs_np[pick_in], dtype=torch.float32, device=device)
        a_c = torch.as_tensor(act_np[pick_in], dtype=torch.float32, device=device)
        a_rand = torch.as_tensor(rng.uniform(-1.0, 1.0, size=act_np[pick_in].shape), dtype=torch.float32, device=device)

        if true_grp is not None and len(np.unique(true_grp)) > 1:
            maj_grp = int(np.round(np.mean(true_grp[idx_c])))
            idx_other = np.where(true_grp != maj_grp)[0]
        else:
            idx_other = np.where(hard_c != c_i)[0]
        if len(idx_other) < 100:
            continue
        pick_oth = rng.choice(idx_other, size=min(600, len(idx_other)), replace=False)
        s_oth = torch.as_tensor(obs_np[pick_oth], dtype=torch.float32, device=device)
        a_oth = torch.as_tensor(act_np[pick_oth], dtype=torch.float32, device=device)

        seg_in_c, seg_tot_c = per_cluster_stds(seg_model, s_c, a_c)
        seg_in_a, seg_tot_a = per_cluster_stds(seg_model, s_c, a_rand)
        seg_in_o, seg_tot_o = per_cluster_stds(seg_model, s_oth, a_oth)

        ctx_in_c, _ = per_cluster_stds(ctx_model, s_c, a_c)
        ctx_in_a, _ = per_cluster_stds(ctx_model, s_c, a_rand)
        ctx_in_o, _ = per_cluster_stds(ctx_model, s_oth, a_oth)

        _, nb_tot_c = per_cluster_stds(naive_model, s_c, a_c)
        _, nb_tot_a = per_cluster_stds(naive_model, s_c, a_rand)
        _, nb_tot_o = per_cluster_stds(naive_model, s_oth, a_oth)

        y_a = np.concatenate([np.zeros(len(pick_in)), np.ones(len(pick_in))])
        y_o = np.concatenate([np.zeros(len(pick_in)), np.ones(len(pick_oth))])

        act_aucs["HierPess_segregated_within"].append(float(roc_auc_score(y_a, np.concatenate([seg_in_c[c_i], seg_in_a[c_i]]))))
        act_aucs["ContextCond_FiLM_within"].append(float(roc_auc_score(y_a, np.concatenate([ctx_in_c[c_i], ctx_in_a[c_i]]))))
        act_aucs["TrajEM_total_std"].append(float(roc_auc_score(y_a, np.concatenate([seg_tot_c, seg_tot_a]))))
        act_aucs["NaiveBoot_total_std"].append(float(roc_auc_score(y_a, np.concatenate([nb_tot_c, nb_tot_a]))))

        cross_aucs["HierPess_segregated_within"].append(float(roc_auc_score(y_o, np.concatenate([seg_in_c[c_i], seg_in_o[c_i]]))))
        cross_aucs["ContextCond_FiLM_within"].append(float(roc_auc_score(y_o, np.concatenate([ctx_in_c[c_i], ctx_in_o[c_i]]))))
        cross_aucs["TrajEM_total_std"].append(float(roc_auc_score(y_o, np.concatenate([seg_tot_c, seg_tot_o]))))
        cross_aucs["NaiveBoot_total_std"].append(float(roc_auc_score(y_o, np.concatenate([nb_tot_c, nb_tot_o]))))

        if rnd_model is not None:
            r_in = rnd_model.raw_error(s_c, a_c)[c_i].cpu().numpy()
            r_a = rnd_model.raw_error(s_c, a_rand)[c_i].cpu().numpy()
            r_o = rnd_model.raw_error(s_oth, a_oth)[c_i].cpu().numpy()
            act_aucs["TrajEM_Within_RND"].append(float(roc_auc_score(y_a, np.concatenate([r_in, r_a]))))
            cross_aucs["TrajEM_Within_RND"].append(float(roc_auc_score(y_o, np.concatenate([r_in, r_o]))))

    ood_auroc = {
        k: {
            "action_ood_auroc_mean": round(float(np.mean(act_aucs[k])), 4) if act_aucs[k] else None,
            "cross_regime_ood_auroc_mean": round(float(np.mean(cross_aucs[k])), 4) if cross_aucs[k] else None,
        }
        for k in keys
    }
    return {"three_way_anova": anova_results, "within_regime_ood_auroc": ood_auroc}


# ---------------------------------------------------------------------------
# Patch #3 Lethal Steelman: History-K4 Asymmetric MOBILE (0 EM, 0 BIC!)
# ---------------------------------------------------------------------------

def build_history_k_arrays(data: dict[str, np.ndarray], K_hist: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct exact K-step state-action history vectors H_t = [s_{t-K+1}, a_{t-K+1}, ..., s_t]
    and next history H_{t+1} strictly respecting trajectory boundaries (zero-padded for t < K-1).
    """
    obs = data["obs"]
    act = data["act"]
    nobs = data["next_obs"]
    tids = data["traj_id"]
    N, obs_dim = obs.shape
    act_dim = act.shape[1]
    h_dim = K_hist * obs_dim + (K_hist - 1) * act_dim
    H_cur = np.zeros((N, h_dim), dtype=np.float32)
    H_nxt = np.zeros((N, h_dim), dtype=np.float32)

    # Vectorized construction per lag (strictly checking traj_id match!)
    # Layout: [s_{t-(K-1)}, a_{t-(K-1)}, ..., s_{t-1}, a_{t-1}, s_t]
    step_w = obs_dim + act_dim
    for lag in range(K_hist - 1, 0, -1):
        col0 = (K_hist - 1 - lag) * step_w
        valid = np.zeros(N, dtype=bool)
        valid[lag:] = (tids[lag:] == tids[:-lag])
        H_cur[valid, col0 : col0 + obs_dim] = obs[:-lag][valid[lag:]]
        H_cur[valid, col0 + obs_dim : col0 + step_w] = act[:-lag][valid[lag:]]
    H_cur[:, (K_hist - 1) * step_w :] = obs

    # H_nxt shifts H_cur left by step_w and appends (act_t, nobs_t)
    if K_hist > 1:
        H_nxt[:, : (K_hist - 2) * step_w] = H_cur[:, step_w : (K_hist - 1) * step_w]
        col_last = (K_hist - 2) * step_w
        H_nxt[:, col_last : col_last + obs_dim] = obs
        H_nxt[:, col_last + obs_dim : col_last + step_w] = act
    H_nxt[:, (K_hist - 1) * step_w :] = nobs
    return H_cur, H_nxt


def shift_history_torch(h: torch.Tensor, a: torch.Tensor, next_s: torch.Tensor, obs_dim: int, act_dim: int, K_hist: int) -> torch.Tensor:
    """Pure torch sliding history shift: (..., h_dim) + (..., act_dim) + (..., obs_dim) -> next (..., h_dim)."""
    step_w = obs_dim + act_dim
    if K_hist <= 1:
        return next_s
    # Keep last (K_hist - 2) (s,a) pairs + current s + current a + next_s
    # Since h ends with s_t, h[..., step_w:] already contains [s_{t-K+2}, a_{t-K+2}, ..., s_t]!
    return torch.cat([h[..., step_w:], a, next_s], dim=-1)


def train_history_k4_asymmetric_mobile(
    data: dict[str, np.ndarray],
    M_models: int,
    K_critic_heads: int,
    env_key: str,
    device: torch.device,
    seed: int,
    K_hist: int = 4,
    ens_epochs: int = 80,
    grad_steps: int = 20000,
    batch_size: int = 256,
    rollout_horizon: int = 5,
    rollout_freq: int = 1000,
    rollouts_total: int = 4096,
    real_ratio: float = 0.25,
    gamma: float = 0.99,
    beta: float = 1.0,
    prior_scale: float = 0.25,
    k_mc: int = 5,
) -> tuple[SquashedGaussianActor, SquashedGaussianActor, VectorizedTwinQ, dict[str, Any]]:
    """
    Patch #3 Lethal Steelman: History-K4 Asymmetric MOBILE!
      - 0 EM, 0 BIC, 0 nested clustering!
      - World model P_m(Delta s, r | H_{t,K=4}, a_t) (exact matched M=C*B=20 models!)
      - History-conditioned Twin-Q Critic Q(H_{t,K=4}, a_t) (exact matched 2C heads!)
      - Asymmetric Markovian Actor pi_markov(a_t | s_t) for Zero-Shot Markovian eval
      - PLUS History-conditioned Actor pi_hist(a_t | H_{t,K=4}) for fair Online eval!
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 303)

    H_cur_np, H_nxt_np = build_history_k_arrays(data, K_hist=K_hist)
    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_t = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    term_t = torch.as_tensor(data["term"], dtype=torch.float32, device=device)
    H_cur_t = torch.as_tensor(H_cur_np, dtype=torch.float32, device=device)
    H_nxt_t = torch.as_tensor(H_nxt_np, dtype=torch.float32, device=device)
    delta_t = nobs_t - obs_t
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]
    h_dim = H_cur_t.shape[1]

    # 1. Train M-member History-K4 probabilistic world model ensemble
    w_ens = SegregatedWorldEnsemble(
        C=1, B=M_models, obs_dim=h_dim, act_dim=act_dim, hidden=200,
        prior_scale=prior_scale, out_obs_dim=obs_dim,
    ).to(device)
    w_ens.fit_stats(H_cur_t, act_t, delta_t, rew_t)
    targets_n = (torch.cat([delta_t, rew_t.unsqueeze(-1)], dim=-1) - w_ens.out_mean) / w_ens.out_std

    uniq_t, inv_t = np.unique(data["traj_id"], return_inverse=True)
    K_trajs = len(uniq_t)
    traj_to_idx = [np.where(inv_t == k)[0] for k in range(K_trajs)]
    pool_len = min(max(N, 40000), 100000)
    boot_pools = np.empty((M_models, pool_len), dtype=np.int64)
    for m_i in range(M_models):
        cks = rng.choice(K_trajs, size=K_trajs, replace=True)
        ct = np.concatenate([traj_to_idx[k] for k in cks])
        boot_pools[m_i] = rng.choice(ct, size=pool_len, replace=True)
    boot_pools_t = torch.as_tensor(boot_pools, dtype=torch.long, device=device)

    opt_w = torch.optim.AdamW([p for p in w_ens.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=ens_epochs, eta_min=1e-4)
    wm_steps = max(70, min(220, N // 512))
    for _ in range(ens_epochs):
        w_ens.train()
        for _ in range(wm_steps):
            ridx = torch.randint(0, pool_len, (M_models, 512), device=device)
            idx = torch.gather(boot_pools_t, 1, ridx)
            mn, lv = w_ens.forward_norm(H_cur_t[idx], act_t[idx])
            inv_v = torch.exp(-lv)
            loss = ((mn - targets_n[idx]) ** 2 * inv_v + lv).mean() + 0.01 * (
                w_ens.max_logvar.sum() - w_ens.min_logvar.sum()
            )
            opt_w.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(w_ens.parameters(), 5.0)
            opt_w.step()
        sched_w.step()
    w_ens.eval()
    wm_wall = time.time() - t0

    # 2. Train History-K4 Critic + Asymmetric Markovian Actor (and parallel History Online Actor)
    h_mean, h_std = H_cur_t.mean(dim=0), H_cur_t.std(dim=0).clamp(min=1e-3)
    o_mean, o_std = obs_t.mean(dim=0), obs_t.std(dim=0).clamp(min=1e-3)

    actor_markov = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
    actor_markov.set_obs_stats(o_mean, o_std)
    actor_hist = SquashedGaussianActor(h_dim, act_dim, hidden=256).to(device)
    actor_hist.set_obs_stats(h_mean, h_std)

    critic = VectorizedTwinQ(K_critic_heads, h_dim, act_dim, hidden=256).to(device)
    target_critic = VectorizedTwinQ(K_critic_heads, h_dim, act_dim, hidden=256).to(device)
    critic.set_obs_stats(h_mean, h_std)
    target_critic.load_state_dict(critic.state_dict())

    opt_am = torch.optim.Adam(actor_markov.parameters(), lr=1e-4)
    opt_ah = torch.optim.Adam(actor_hist.parameters(), lr=1e-4)
    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_ent = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_ent = torch.optim.Adam([log_ent], lr=1e-4)
    target_ent = -float(act_dim)

    cap = 160000
    mb_h = torch.zeros((cap, h_dim), dtype=torch.float32, device=device)
    mb_a = torch.zeros((cap, act_dim), dtype=torch.float32, device=device)
    mb_ptr, mb_size, total_synth = 0, 0, 0
    b_real = max(1, int(batch_size * real_ratio))
    b_mod = batch_size - b_real

    @torch.no_grad()
    def do_hist_rollouts() -> None:
        nonlocal mb_ptr, mb_size, total_synth
        ridx = torch.randint(0, N, (rollouts_total,), device=device)
        h = H_cur_t[ridx].clone()
        alive = torch.ones((rollouts_total,), dtype=torch.bool, device=device)
        r_ar = torch.arange(rollouts_total, device=device)
        for _ in range(rollout_horizon):
            s_now = h[:, -obs_dim:]
            a, _ = actor_markov.sample(s_now, deterministic=False)
            mn, lv = w_ens.forward_norm(h, a)  # (M, R, obs_dim+1)
            m_pick = torch.randint(0, M_models, (rollouts_total,), device=device)
            mn_p = mn[m_pick, r_ar]
            lv_p = lv[m_pick, r_ar]
            pred_n = mn_p + torch.randn_like(mn_p) * torch.exp(0.5 * lv_p)
            pred = pred_n * w_ens.out_std + w_ens.out_mean
            ns = torch.clamp(s_now + pred[:, :obs_dim], -1e4, 1e4)
            d = termination_fn_torch(env_key, ns)

            nv = int(alive.sum().item())
            if nv == 0:
                break
            total_synth += nv
            hv, av = h[alive], a[alive]
            end = mb_ptr + nv
            if end <= cap:
                mb_h[mb_ptr:end], mb_a[mb_ptr:end] = hv, av
            else:
                first = cap - mb_ptr
                rem = nv - first
                mb_h[mb_ptr:], mb_a[mb_ptr:] = hv[:first], av[:first]
                mb_h[:rem], mb_a[:rem] = hv[first:], av[first:]
            mb_ptr = end % cap
            mb_size = min(cap, mb_size + nv)

            alive = alive & (d < 0.5)
            h = shift_history_torch(h, a, ns, obs_dim, act_dim, K_hist)
            if not alive.any():
                break

    for step in range(grad_steps):
        if step % rollout_freq == 0:
            do_hist_rollouts()
        ent_coef = log_ent.exp().detach().clamp(min=1e-4, max=1.0)

        r_idx = torch.randint(0, N, (b_real,), device=device)
        h_real, a_real, r_real, nh_real, d_real = H_cur_t[r_idx], act_t[r_idx], rew_t[r_idx], H_nxt_t[r_idx], term_t[r_idx]
        m_idx = torch.randint(0, max(1, mb_size), (b_mod,), device=device)
        h_mod, a_mod = mb_h[m_idx], mb_a[m_idx]

        with torch.no_grad():
            na_r, nlp_r = actor_markov.sample(nh_real[:, -obs_dim:], deterministic=False)
            tq1_r, tq2_r = target_critic(nh_real, na_r)
            y_real = r_real + gamma * (1.0 - d_real) * (torch.minimum(tq1_r, tq2_r).mean(dim=0) - ent_coef * nlp_r)

            # K_MC = 5 Bellman backup over all M_models history-conditioned models!
            mn, lv = w_ens.forward_norm(h_mod, a_mod)  # (M, b_mod, obs_dim+1)
            std = torch.exp(0.5 * lv)
            eps = torch.randn((M_models, k_mc, b_mod, obs_dim + 1), dtype=torch.float32, device=device)
            pred = (mn.unsqueeze(1) + eps * std.unsqueeze(1)) * w_ens.out_std + w_ens.out_mean
            s_cur_exp = h_mod[:, -obs_dim:].unsqueeze(0).unsqueeze(0).expand(M_models, k_mc, b_mod, obs_dim)
            ns_mc = torch.clamp(s_cur_exp + pred[..., :obs_dim], -1e4, 1e4)
            r_mc = pred[..., obs_dim]
            d_mc = termination_fn_torch(env_key, ns_mc)
            h_exp = h_mod.unsqueeze(0).unsqueeze(0).expand(M_models, k_mc, b_mod, h_dim)
            a_exp = a_mod.unsqueeze(0).unsqueeze(0).expand(M_models, k_mc, b_mod, act_dim)
            nh_mc = shift_history_torch(h_exp, a_exp, ns_mc, obs_dim, act_dim, K_hist)

            na_mc, nlp_mc = actor_markov.sample(ns_mc, deterministic=False)
            tq1_m, tq2_m = target_critic(
                nh_mc.reshape(M_models * k_mc * b_mod, h_dim),
                na_mc.reshape(M_models * k_mc * b_mod, act_dim),
            )
            v_mc = torch.minimum(tq1_m, tq2_m).mean(dim=0).reshape(M_models, k_mc, b_mod) - ent_coef * nlp_mc
            T_m = (r_mc + gamma * (1.0 - d_mc) * v_mc).mean(dim=1)  # mean over k_mc -> (M_models, b_mod)
            y_mod = T_m.mean(dim=0) - beta * T_m.std(dim=0, unbiased=True)

            y = torch.cat([y_real, y_mod], dim=0).unsqueeze(0).expand(K_critic_heads, -1)

        h_b = torch.cat([h_real, h_mod], dim=0)
        a_b = torch.cat([a_real, a_mod], dim=0)

        q1, q2 = critic(h_b, a_b)
        opt_q.zero_grad(set_to_none=True)
        (F.mse_loss(q1, y) + F.mse_loss(q2, y)).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt_q.step()

        # Asymmetric Markovian Actor pi(a | s_t) optimized against history-aware critic Q(H_t, a)!
        pa_m, logp_m = actor_markov.sample(h_b[:, -obs_dim:], deterministic=False)
        pq1, pq2 = critic(h_b, pa_m)
        opt_am.zero_grad(set_to_none=True)
        (ent_coef * logp_m - torch.minimum(pq1, pq2).mean(dim=0)).mean().backward()
        torch.nn.utils.clip_grad_norm_(actor_markov.parameters(), 10.0)
        opt_am.step()

        # Online History Actor pi_hist(a | H_t) distilled/trained on same critic Q(H_t, a)!
        pa_h, logp_h = actor_hist.sample(h_b, deterministic=False)
        pq1_h, pq2_h = critic(h_b, pa_h)
        opt_ah.zero_grad(set_to_none=True)
        (ent_coef * logp_h - torch.minimum(pq1_h, pq2_h).mean(dim=0)).mean().backward()
        torch.nn.utils.clip_grad_norm_(actor_hist.parameters(), 10.0)
        opt_ah.step()

        opt_ent.zero_grad(set_to_none=True)
        (-(log_ent * (logp_m.detach() + target_ent))).mean().backward()
        opt_ent.step()

        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target_critic.parameters()):
                tp.mul_(0.995).add_(p, alpha=0.005)

    # Predicted V(s0) diagnostic
    with torch.no_grad():
        init_idx = []
        seen = set()
        for idx_i, tid_i in enumerate(data["traj_id"]):
            if tid_i not in seen:
                seen.add(tid_i)
                init_idx.append(idx_i)
                if len(init_idx) >= 128:
                    break
        h0 = H_cur_t[init_idx]
        a0, _ = actor_markov.sample(h0[:, -obs_dim:], deterministic=True)
        q01, q02 = critic(h0, a0)
        pred_v0 = float(torch.minimum(q01, q02).mean().item())

    meta = {
        "arm": "History-K4-Asym-MOBILE",
        "K_hist": K_hist,
        "M_models": M_models,
        "beta": beta,
        "wm_wall_s": round(wm_wall, 2),
        "train_wall_s": round(time.time() - t0, 2),
        "total_synthetic_transitions": int(total_synth),
        "pred_V_s0": round(pred_v0, 2),
    }
    return actor_markov, actor_hist, critic, meta


# ---------------------------------------------------------------------------
# Unified Trainer for HierPess-MBRL, ScaleNorm, Within-RND, FiLM, SharedQ, MOBILE
# ---------------------------------------------------------------------------

def _build_cluster_real_pools(trans_weights: np.ndarray, C: int, pool_sz: int, rng: np.random.RandomState, device: torch.device) -> torch.Tensor:
    N = trans_weights.shape[0]
    idx_mat = np.empty((C, pool_sz), dtype=np.int64)
    for c_i in range(C):
        p = trans_weights[:, c_i]
        p = p / max(p.sum(), 1e-12)
        idx_mat[c_i] = rng.choice(N, size=pool_sz, replace=True, p=p)
    return torch.as_tensor(idx_mat, dtype=torch.long, device=device)


def train_hierpess_or_baseline_arm(
    arm_name: str,
    model: SegregatedWorldEnsemble | ContextFiLMWorldEnsemble,
    data: dict[str, np.ndarray],
    trans_weights: np.ndarray,
    env_key: str,
    device: torch.device,
    seed: int,
    rnd_model: WithinClusterRND | None = None,
    grad_steps: int = 20000,
    batch_size: int = 256,
    rollout_horizon: int = 5,
    rollout_freq: int = 1000,
    rollouts_per_cluster: int = 1024,
    real_ratio: float = 0.25,
    gamma: float = 0.99,
    beta_in: float = 1.5,
    alpha_cvar: float = 0.25,
    softmin_tau: float = 0.30,
    mve_horizon: int = 35,
    mve_freq: int = 100,
    k_mc: int = 5,
) -> tuple[SquashedGaussianActor, Any, dict[str, Any]]:
    """
    Arms supported:
      - HierPess-MBRL            : Segregated (C x B) + K_MC=5 within-regime -beta*sigma_{in,c} + pure-rollout MVE Stateless CVaR
      - HierPess-ScaleNorm       : Same as HierPess-MBRL with cluster IQR scale normalization on sigma_{in,c} (Patch #1)
      - TrajEM-Within-RND        : B=1 single model per cluster + WithinClusterRND penalty + pure-rollout MVE Stateless CVaR (Patch #3)
      - ContextCond-FiLM-MOBILE  : Strong FiLM shared-weight dynamics & critic + K_MC=5 within-regime Std_b + Stateless CVaR (Patch #3)
      - SharedQ-Within-MOBILE    : Segregated (C x B) + K_MC=5 within-regime -beta*sigma_{in,c} into ONE shared 2C-head Q(s,a)
      - TrajEM-MOBILE            : Segregated (C x B) + ONE shared 2C-head Q + K_MC=5 total Std_{c,b} (with configurable beta_in!)
      - NaiveBoot-MOBILE         : Capacity-matched pooled (C*B) NaiveBoot + ONE shared 2C-head Q + K_MC=5 total Std_{all}
      - ZeroPenalty-WC           : Segregated (C x B) + per-regime Q_c + Stateless CVaR with beta_in=0.0
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 101)

    C = model.C
    B = model.B
    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_t = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    term_t = torch.as_tensor(data["term"], dtype=torch.float32, device=device)
    init_t = torch.as_tensor(data["init_obs"], dtype=torch.float32, device=device)
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]
    obs_mean, obs_std = obs_t.mean(dim=0), obs_t.std(dim=0).clamp(min=1e-3)
    rew_std_scalar = max(float(rew_t.std().item()), 1.0)

    is_per_regime_q = arm_name in (
        "HierPess-MBRL",
        "HierPess-ScaleNorm",
        "TrajEM-Within-RND",
        "ContextCond-FiLM-MOBILE",
        "ZeroPenalty-WC",
    )
    is_scale_norm = arm_name == "HierPess-ScaleNorm"
    is_rnd = arm_name == "TrajEM-Within-RND"
    is_ctx = arm_name == "ContextCond-FiLM-MOBILE"
    eff_beta = 0.0 if arm_name == "ZeroPenalty-WC" else float(beta_in)

    use_dm_pool = is_per_regime_q or (arm_name == "SharedQ-Within-MOBILE")
    dm_pool = _build_cluster_real_pools(trans_weights, C, 100000, rng, device) if use_dm_pool else None

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
    if is_ctx:
        critic = ContextFiLMTwinQ(C, obs_dim, act_dim).to(device)
        target_critic = ContextFiLMTwinQ(C, obs_dim, act_dim).to(device)
    else:
        critic = VectorizedTwinQ(C, obs_dim, act_dim, hidden=256).to(device)
        target_critic = VectorizedTwinQ(C, obs_dim, act_dim, hidden=256).to(device)

    actor.set_obs_stats(obs_mean, obs_std)
    critic.set_obs_stats(obs_mean, obs_std)
    target_critic.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-4)
    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_ent = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_ent = torch.optim.Adam([log_ent], lr=1e-4)
    target_ent = -float(act_dim)

    cap_per_c = 80000
    mb_s = torch.zeros((C, cap_per_c, obs_dim), dtype=torch.float32, device=device)
    mb_a = torch.zeros((C, cap_per_c, act_dim), dtype=torch.float32, device=device)
    mb_ptr = [0 for _ in range(C)]
    mb_size = [0 for _ in range(C)]
    total_synth = 0

    lam_np = np.full(C, 1.0 / C, dtype=np.float64)
    lam_t = torch.as_tensor(lam_np, dtype=torch.float32, device=device)
    ema_iqr_c = torch.ones((C,), dtype=torch.float32, device=device) * 10.0

    b_real = max(1, int(batch_size * real_ratio))
    b_mod = batch_size - b_real

    @torch.no_grad()
    def do_rollouts() -> None:
        nonlocal total_synth
        if dm_pool is not None:
            r_pick = torch.randint(0, dm_pool.shape[1], (C, rollouts_per_cluster), device=device)
            s = obs_t[torch.gather(dm_pool, 1, r_pick)]
        else:
            ridx = torch.randint(0, N, (C, rollouts_per_cluster), device=device)
            s = obs_t[ridx]

        alive = torch.ones((C, rollouts_per_cluster), dtype=torch.bool, device=device)
        c_ar = torch.arange(C, device=device).unsqueeze(1)
        r_ar = torch.arange(rollouts_per_cluster, device=device).unsqueeze(0)

        for _ in range(rollout_horizon):
            a, _ = actor.sample(s, deterministic=False)
            ns_cb, r_cb, d_cb = model.step_cluster_all_b(s, a, env_key, deterministic=False)
            if is_rnd:
                # 0 B-layer nesting: always use single model b=0 per cluster!
                ns, d = ns_cb[:, 0], d_cb[:, 0]
            else:
                b_pick = torch.randint(0, B, (C, rollouts_per_cluster), device=device)
                ns = ns_cb[c_ar, b_pick, r_ar]
                d = d_cb[c_ar, b_pick, r_ar]

            for c_i in range(C):
                valid = alive[c_i]
                nv = int(valid.sum().item())
                if nv == 0:
                    continue
                total_synth += nv
                sv, av = s[c_i, valid], a[c_i, valid]
                p = mb_ptr[c_i]
                end = p + nv
                if end <= cap_per_c:
                    mb_s[c_i, p:end], mb_a[c_i, p:end] = sv, av
                else:
                    first = cap_per_c - p
                    rem = nv - first
                    mb_s[c_i, p:], mb_a[c_i, p:] = sv[:first], av[:first]
                    mb_s[c_i, :rem], mb_a[c_i, :rem] = sv[first:], av[first:]
                mb_ptr[c_i] = end % cap_per_c
                mb_size[c_i] = min(cap_per_c, mb_size[c_i] + nv)

            alive = alive & (d < 0.5)
            s = ns
            if not alive.any():
                break

    @torch.no_grad()
    def estimate_unbiased_pure_rollout_j() -> np.ndarray:
        """
        Patch #1: Actor-side MVE J_c uses UNBIASED pure model rollout return (NO terminal Q_c!),
        preventing beta_in * sigma_{in,c} from distorting CVaR weights across regimes!
        """
        b0 = min(64, len(init_t))
        i0 = torch.randint(0, len(init_t), (b0,), device=device)
        s = init_t[i0].unsqueeze(0).expand(C, -1, -1).clone()
        alive = torch.ones((C, b0), dtype=torch.float32, device=device)
        ret = torch.zeros((C, b0), dtype=torch.float32, device=device)
        disc = 1.0
        for _ in range(mve_horizon):
            a, _ = actor.sample(s, deterministic=True)
            ns_cb, r_cb, d_cb = model.step_cluster_all_b(s, a, env_key, deterministic=True)
            if is_rnd:
                ns, r, d = ns_cb[:, 0], r_cb[:, 0], (d_cb[:, 0] > 0.5).to(torch.float32)
            else:
                ns = ns_cb.mean(dim=1)
                r = r_cb.mean(dim=1)
                d = (d_cb.mean(dim=1) > 0.5).to(torch.float32)
            ret += disc * alive * r
            alive = alive * (1.0 - d)
            s = ns
            disc *= gamma
        return ret.mean(dim=1).cpu().numpy().astype(np.float64)

    for step in range(grad_steps):
        if step % rollout_freq == 0:
            do_rollouts()
        ent_coef = log_ent.exp().detach().clamp(min=1e-4, max=1.0)

        if is_per_regime_q:
            p_pick = torch.randint(0, dm_pool.shape[1], (C, b_real), device=device)
            r_idx = torch.gather(dm_pool, 1, p_pick)
            mb_sz_t = torch.tensor(mb_size, dtype=torch.float32, device=device).clamp(min=1.0)
            m_idx = (torch.rand((C, b_mod), device=device) * mb_sz_t[:, None]).long()
            c_ar = torch.arange(C, device=device).unsqueeze(1)

            s_real, a_real, r_real, ns_real, d_real = obs_t[r_idx], act_t[r_idx], rew_t[r_idx], nobs_t[r_idx], term_t[r_idx]
            s_mod, a_mod = mb_s[c_ar, m_idx], mb_a[c_ar, m_idx]

            with torch.no_grad():
                na_real, nlogp_real = actor.sample(ns_real, deterministic=False)
                tq1_r, tq2_r = target_critic(ns_real, na_real)
                q_real_min = torch.minimum(tq1_r, tq2_r)
                y_real = r_real + gamma * (1.0 - d_real) * (q_real_min - ent_coef * nlogp_real)

                if is_scale_norm:
                    q75 = torch.quantile(q_real_min, 0.75, dim=1)
                    q25 = torch.quantile(q_real_min, 0.25, dim=1)
                    iqr_now = (q75 - q25).clamp(min=1.0)
                    ema_iqr_c.mul_(0.98).add_(iqr_now, alpha=0.02)

                # Patch #1: K_MC = 5 stochastic samples per (c, b) averaged BEFORE Std_b!
                ns_mc, r_mc, d_mc = model.step_cluster_mc(s_mod, a_mod, env_key, k_mc=k_mc)  # (C, B, k_mc, b_mod, ...)
                if is_rnd:
                    # B=1 single model (b=0) + WithinClusterRND novelty penalty!
                    ns_0 = ns_mc[:, 0].reshape(C, k_mc * b_mod, obs_dim)
                    na_0, nlp_0 = actor.sample(ns_0, deterministic=False)
                    tq1_0, tq2_0 = target_critic(ns_0, na_0)
                    v_0 = (torch.minimum(tq1_0, tq2_0) - ent_coef * nlp_0).reshape(C, k_mc, b_mod)
                    t_mean_c = (r_mc[:, 0] + gamma * (1.0 - d_mc[:, 0]) * v_0).mean(dim=1)  # (C, b_mod)
                    assert rnd_model is not None
                    u_rnd = rnd_model.normalized_penalty(s_mod, a_mod)  # (C, b_mod)
                    # Scale RND penalty to comparable reward-step scale
                    y_mod = t_mean_c - eff_beta * rew_std_scalar * u_rnd
                else:
                    ns_flat = ns_mc.reshape(C, B * k_mc * b_mod, obs_dim)
                    na_flat, nlp_flat = actor.sample(ns_flat, deterministic=False)
                    tq1_m, tq2_m = target_critic(ns_flat, na_flat)
                    v_mc = (torch.minimum(tq1_m, tq2_m) - ent_coef * nlp_flat).reshape(C, B, k_mc, b_mod)
                    T_cb = (r_mc + gamma * (1.0 - d_mc) * v_mc).mean(dim=2)  # mean over k_mc -> (C, B, b_mod)
                    t_mean_c = T_cb.mean(dim=1)
                    sigma_in_c = T_cb.std(dim=1, unbiased=True) if B > 1 else torch.zeros_like(t_mean_c)
                    if is_scale_norm:
                        global_iqr = ema_iqr_c.mean().clamp(min=1.0)
                        scale_w = (global_iqr / ema_iqr_c.clamp(min=1.0))[:, None]
                        y_mod = t_mean_c - eff_beta * sigma_in_c * scale_w
                    else:
                        y_mod = t_mean_c - eff_beta * sigma_in_c

            s_b = torch.cat([s_real, s_mod], dim=1)
            a_b = torch.cat([a_real, a_mod], dim=1)
            y = torch.cat([y_real, y_mod], dim=1)

            q1, q2 = critic(s_b, a_b)
            opt_q.zero_grad(set_to_none=True)
            (F.mse_loss(q1, y) + F.mse_loss(q2, y)).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_q.step()

            if step % mve_freq == 0:
                j_hat = estimate_unbiased_pure_rollout_j()
                lam_np = stateless_cvar_boltzmann_weights(j_hat, alpha=alpha_cvar, tau=softmin_tau)
                lam_t = torch.as_tensor(lam_np, dtype=torch.float32, device=device)

            pa, logp = actor.sample(s_b, deterministic=False)
            pq1, pq2 = critic(s_b, pa)
            q_net_cb = torch.minimum(pq1, pq2) - ent_coef * logp
            loss_a = -(lam_t * q_net_cb.mean(dim=1)).sum()

            opt_a.zero_grad(set_to_none=True)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_a.step()

            opt_ent.zero_grad(set_to_none=True)
            (-(log_ent * (logp.detach() + target_ent))).mean().backward()
            opt_ent.step()

        else:
            # Shared-Q baselines: SharedQ-Within-MOBILE, TrajEM-MOBILE, NaiveBoot-MOBILE
            r_idx = torch.randint(0, N, (b_real,), device=device)
            s_real, a_real, r_real, ns_real, d_real = obs_t[r_idx], act_t[r_idx], rew_t[r_idx], nobs_t[r_idx], term_t[r_idx]
            c_pick = torch.randint(0, C, (b_mod,), device=device)
            mb_sz_t = torch.tensor(mb_size, dtype=torch.float32, device=device).clamp(min=1.0)
            m_idx = (torch.rand((b_mod,), device=device) * mb_sz_t[c_pick]).long()
            s_mod, a_mod = mb_s[c_pick, m_idx], mb_a[c_pick, m_idx]

            with torch.no_grad():
                na_real, nlp_real = actor.sample(ns_real, deterministic=False)
                tq1_r, tq2_r = target_critic(ns_real, na_real)
                y_real = r_real + gamma * (1.0 - d_real) * (torch.minimum(tq1_r, tq2_r).mean(dim=0) - ent_coef * nlp_real)

                # Patch #1 parity: exact same K_MC=5 per-model mean!
                ns_mc, r_mc, d_mc = model.step_all_models_mc(s_mod, a_mod, env_key, k_mc=k_mc)  # (C, B, k_mc, b_mod, ...)
                na_mc, nlp_mc = actor.sample(ns_mc, deterministic=False)
                tq1_a, tq2_a = target_critic(
                    ns_mc.reshape(C * B * k_mc * b_mod, obs_dim),
                    na_mc.reshape(C * B * k_mc * b_mod, act_dim),
                )
                v_mc = torch.minimum(tq1_a, tq2_a).mean(dim=0).reshape(C, B, k_mc, b_mod) - ent_coef * nlp_mc
                T_cb = (r_mc + gamma * (1.0 - d_mc) * v_mc).mean(dim=2)  # (C, B, b_mod)

                if arm_name == "SharedQ-Within-MOBILE":
                    b_ar = torch.arange(b_mod, device=device)
                    T_own = T_cb[c_pick, :, b_ar]  # (b_mod, B)
                    sig_in = T_own.std(dim=1, unbiased=True) if B > 1 else torch.zeros_like(T_own.mean(dim=1))
                    y_mod = T_own.mean(dim=1) - eff_beta * sig_in
                elif arm_name in ("TrajEM-MOBILE", "NaiveBoot-MOBILE"):
                    T_flat = T_cb.reshape(C * B, b_mod)
                    y_mod = T_flat.mean(dim=0) - eff_beta * T_flat.std(dim=0, unbiased=True)
                else:
                    raise ValueError(f"Unknown arm: {arm_name}")

                y = torch.cat([y_real, y_mod], dim=0).unsqueeze(0).expand(C, -1)

            s_b = torch.cat([s_real, s_mod], dim=0)
            a_b = torch.cat([a_real, a_mod], dim=0)

            q1, q2 = critic(s_b, a_b)
            opt_q.zero_grad(set_to_none=True)
            (F.mse_loss(q1, y) + F.mse_loss(q2, y)).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_q.step()

            pa, logp = actor.sample(s_b, deterministic=False)
            pq1, pq2 = critic(s_b, pa)
            opt_a.zero_grad(set_to_none=True)
            (ent_coef * logp - torch.minimum(pq1, pq2).mean(dim=0)).mean().backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_a.step()

            opt_ent.zero_grad(set_to_none=True)
            (-(log_ent * (logp.detach() + target_ent))).mean().backward()
            opt_ent.step()

        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target_critic.parameters()):
                tp.mul_(0.995).add_(p, alpha=0.005)

    with torch.no_grad():
        s0_eval = init_t[: min(256, len(init_t))]
        a0_eval, _ = actor.sample(s0_eval, deterministic=True)
        q01, q02 = critic(s0_eval, a0_eval)
        q0_min = torch.minimum(q01, q02)
        if is_per_regime_q:
            q0_pc = q0_min.mean(dim=1).cpu().numpy()
            pred_v0 = float(np.dot(lam_np, q0_pc))
            pred_v0_min, pred_v0_max = float(np.min(q0_pc)), float(np.max(q0_pc))
        else:
            pred_v0 = float(q0_min.mean().item())
            pred_v0_min = pred_v0_max = pred_v0

    meta = {
        "arm": arm_name,
        "C": C,
        "B": 1 if is_rnd else B,
        "beta_in": eff_beta,
        "k_mc": k_mc,
        "critic_param_count": int(sum(p.numel() for p in critic.parameters())),
        "total_synthetic_transitions": int(total_synth),
        "train_wall_s": round(time.time() - t0, 2),
        "pred_V_s0": round(pred_v0, 2),
        "pred_V_s0_min": round(pred_v0_min, 2),
        "pred_V_s0_max": round(pred_v0_max, 2),
        "final_lambda": [round(float(x), 4) for x in lam_np] if is_per_regime_q else None,
        "final_ema_iqr_c": [round(float(x), 2) for x in ema_iqr_c.cpu().numpy()] if is_scale_norm else None,
    }
    return actor, critic, meta


# ---------------------------------------------------------------------------
# Patch #4 Evaluation: In-Hull / Out-Hull Slices + Tempered Info-Gated Bayes
# ---------------------------------------------------------------------------

def _summarize_regime_scores(per_reg: dict[str, float], test_regimes: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [per_reg[r["name"]] for r in test_regimes]
    in_vals = [per_reg[r["name"]] for r in test_regimes if r.get("hull") == "in_hull"]
    out_vals = [per_reg[r["name"]] for r in test_regimes if r.get("hull") == "out_hull"]

    def _agg(arr: list[float]) -> dict[str, float | None]:
        if not arr:
            return {"cvar20": None, "worst": None, "mean": None}
        s = sorted(arr)
        k20 = max(1, int(math.ceil(0.20 * len(s))))
        return {
            "cvar20": round(float(np.mean(s[:k20])), 2),
            "worst": round(float(s[0]), 2),
            "mean": round(float(np.mean(s)), 2),
        }

    all_a = _agg(vals)
    in_a = _agg(in_vals)
    out_a = _agg(out_vals)
    return {
        "cvar20_return": all_a["cvar20"],
        "worst_return": all_a["worst"],
        "mean_return": all_a["mean"],
        "in_hull_cvar20": in_a["cvar20"],
        "in_hull_mean": in_a["mean"],
        "out_hull_cvar20": out_a["cvar20"],
        "out_hull_mean": out_a["mean"],
        "per_regime": per_reg,
    }


@torch.no_grad()
def eval_arm_on_regimes(
    arm_name: str,
    actor: SquashedGaussianActor,
    critic: Any,
    model: SegregatedWorldEnsemble | ContextFiLMWorldEnsemble | None,
    task: str,
    test_regimes: list[dict[str, Any]],
    device: torch.device,
    eval_seeds: list[int],
    gamma: float = 0.99,
    run_online_bayes: bool = True,
    n_bayes_cands: int = 24,
    bayes_rho: float = 0.98,
    actor_hist_online: SquashedGaussianActor | None = None,
    K_hist: int = 4,
) -> dict[str, Any]:
    """
    Patch #4 Evaluator:
      - Mode A: Zero-Shot Markovian (in_hull, out_hull, overall CVaR20/Worst/Mean, true G0)
      - Mode B: Tempered Forgetting + Info-Gated Online Bayesian Filtering
          log b_t(c) <- rho * log b_{t-1}(c) + 1[Var_c(mu_c) > eps_info] * (1/T_filt) * log P_c
        (or History-K4 Online Actor for History-K4-Asym-MOBILE!).
    """
    env_id = ENV_ID_MAP[task]
    actor.eval()
    critic.eval()

    per_reg_zs, zs_disc_vals = {}, []
    for reg in test_regimes:
        e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
        rets, drets = [], []
        for s_seed in eval_seeds:
            o, _ = e.reset(seed=s_seed)
            ep_r, ep_dr, disc = 0.0, 0.0, 1.0
            for _ in range(e.max_steps):
                ot = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                at, _ = actor.sample(ot, deterministic=True)
                o, r, tm, tr, _ = e.step(at.squeeze(0).cpu().numpy())
                ep_r += float(r)
                ep_dr += disc * float(r)
                disc *= gamma
                if tm or tr:
                    break
            rets.append(ep_r)
            drets.append(ep_dr)
        e.close()
        per_reg_zs[reg["name"]] = round(float(np.mean(rets)), 2)
        zs_disc_vals.append(float(np.mean(drets)))

    zs_summary = _summarize_regime_scores(per_reg_zs, test_regimes)
    zs_summary["mean_true_disc_G0"] = round(float(np.mean(zs_disc_vals)), 2)
    out: dict[str, Any] = {"zero_shot": zs_summary}

    # Mode B for History-K4 Online Actor
    if actor_hist_online is not None:
        actor_hist_online.eval()
        per_reg_ob = {}
        for reg in test_regimes:
            e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
            obs_dim = int(e.env.observation_space.shape[0])
            act_dim = int(e.env.action_space.shape[0])
            h_dim = K_hist * obs_dim + (K_hist - 1) * act_dim
            rets = []
            for s_seed in eval_seeds:
                o, _ = e.reset(seed=s_seed)
                h = torch.zeros((1, h_dim), dtype=torch.float32, device=device)
                h[0, -obs_dim:] = torch.as_tensor(o, dtype=torch.float32, device=device)
                ep_r = 0.0
                for _ in range(e.max_steps):
                    at, _ = actor_hist_online.sample(h, deterministic=True)
                    a_np = at.squeeze(0).cpu().numpy()
                    no, r, tm, tr, _ = e.step(a_np)
                    ep_r += float(r)
                    no_t = torch.as_tensor(no, dtype=torch.float32, device=device).unsqueeze(0)
                    h = shift_history_torch(h, at, no_t, obs_dim, act_dim, K_hist)
                    if tm or tr:
                        break
                rets.append(ep_r)
            e.close()
            per_reg_ob[reg["name"]] = round(float(np.mean(rets)), 2)
        out["online_bayes"] = _summarize_regime_scores(per_reg_ob, test_regimes)
        out["online_bayes"]["mode"] = "history_k4_online_actor"
        return out

    # Mode B Tempered Forgetting + Info-Gated Bayes Filter
    supports_bayes = (
        run_online_bayes
        and model is not None
        and model.C > 1
        and arm_name in ("HierPess-MBRL", "HierPess-ScaleNorm", "TrajEM-Within-RND", "ContextCond-FiLM-MOBILE")
    )
    if supports_bayes:
        C = model.C
        T_filt = float(model.out_dim)  # Patch #4: dimensional tempering preventing 3-step collapse!
        eps_info = float(model.eps_info.item())
        per_reg_ob = {}
        ent_at_t = {k: [] for k in (1, 5, 10, 15, 25, 50)}
        info_gate_rates = []

        for reg in test_regimes:
            e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
            rets = []
            for s_seed in eval_seeds:
                o, _ = e.reset(seed=s_seed)
                log_b = torch.full((C,), -math.log(C), dtype=torch.float32, device=device)
                ep_r, gated_on, total_st = 0.0, 0, 0
                for step_i in range(e.max_steps):
                    b = torch.softmax(log_b, dim=0)
                    s_1 = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                    a_det, _ = actor.sample(s_1, deterministic=True)
                    a_sto, _ = actor.sample(s_1.expand(n_bayes_cands, -1), deterministic=False)
                    A = torch.cat([a_det, a_sto], dim=0)
                    S = s_1.expand(A.shape[0], -1)
                    q1, q2 = critic(S, A)  # (C, N_cand)
                    score = (b.unsqueeze(1) * torch.minimum(q1, q2)).sum(dim=0)
                    a_np = A[int(torch.argmax(score).item())].cpu().numpy()

                    no, r, tm, tr, _ = e.step(a_np)
                    ep_r += float(r)
                    total_st += 1

                    # Patch #4: Tempered forgetting + info-gated Bayes update
                    at_t = torch.as_tensor(a_np, dtype=torch.float32, device=device).unsqueeze(0)
                    not_t = torch.as_tensor(no, dtype=torch.float32, device=device).unsqueeze(0)
                    rt_t = torch.tensor([float(r)], dtype=torch.float32, device=device)
                    if isinstance(model, SegregatedWorldEnsemble):
                        ll_c, info_v = model.cluster_ll_and_info(
                            s_1, at_t, not_t, rt_t, use_b0_only=(arm_name == "TrajEM-Within-RND")
                        )
                    else:
                        ll_c, info_v = model.cluster_ll_and_info(s_1, at_t, not_t, rt_t)
                    ll_c = ll_c.squeeze(0)
                    if float(info_v.item()) > eps_info:
                        gated_on += 1
                        ll_shift = ll_c - ll_c.max()
                        log_b = bayes_rho * log_b + (1.0 / T_filt) * ll_shift
                    else:
                        log_b = bayes_rho * log_b
                    b_new = torch.softmax(log_b - log_b.max(), dim=0)
                    b_new = 0.999 * b_new + 0.001 / C
                    log_b = torch.log(b_new)

                    t_step = step_i + 1
                    if t_step in ent_at_t:
                        ent_at_t[t_step].append(float(-(b_new * torch.log(b_new.clamp(min=1e-12))).sum().item()))

                    o = no
                    if tm or tr:
                        break
                rets.append(ep_r)
                info_gate_rates.append(gated_on / max(total_st, 1))
            e.close()
            per_reg_ob[reg["name"]] = round(float(np.mean(rets)), 2)

        ob_summary = _summarize_regime_scores(per_reg_ob, test_regimes)
        ob_summary["mode"] = "tempered_info_gated_bayes_filter"
        ob_summary["bayes_rho"] = bayes_rho
        ob_summary["bayes_T_filt"] = T_filt
        ob_summary["info_gate_active_frac"] = round(float(np.mean(info_gate_rates)), 4)
        ob_summary["belief_entropy_trace"] = {str(k): round(float(np.mean(v)), 4) for k, v in ent_at_t.items() if v}
        out["online_bayes"] = ob_summary
    else:
        out["online_bayes"] = {
            **zs_summary,
            "mode": "single_shared_critic_no_online_bayes",
        }
    return out
