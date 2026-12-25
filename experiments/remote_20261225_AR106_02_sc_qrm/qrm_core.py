#!/usr/bin/env python3
"""Core Twin-IQE Quasimetric Reward Models + Faithful HiRE (2609.27068v1 §4.2) + Veto-1a Terminal BCE + FP32 SAC.

Incorporates all blind-review (strategy HOLD) P0 fixes:
  1. Faithful HiRE (Veto-0e): B+ = G+ (success terminal goals), B- = G_fail_term (ONLY failed terminals, NOT full trajs!),
     LogSumExp vMF-KDE log-density ratio + PBRS.
  2. Veto-1a: Veto-0b (50/50 Stratified twin-IQE, untouched quasimetric geometry) + 10-line terminal BCE classifier
     distinguishing G+ vs G_fail_term.
  3. Uniform sigma_d ScaleNorm across ALL quasimetric arms (computed purely on D_succ).
  4. Drops Soft-min from Ours (per QRM Table 7 -9.0 pp falsification); replaces with multimodal pessimistic UCB
     d_pess(s, g) = mu_d(s, g) + beta_unc * |d_1(s, g) - d_2(s, g)| followed by hard min_{g in G+}.
  5. Bounded low-margin terminal push + forward failure-absorption risk (using asymmetric forward distance d(s, G_fail_term))
     to handle one-way irreversible slips without digging a continuous-space rim-repulsion moat around G+.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import tier1_harness as th  # noqa: E402


def enforce_fp32_strict(seed: int) -> dict[str, Any]:
    """Enforce strict FP32 (allow_tf32=False) and deterministic seeding."""
    receipt = th.enforce_strict_fp32(seed=seed, deterministic=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return receipt


# ---------------------------------------------------------------------------
# 1. Exact Interval Quasimetric Embedding (IQE-maxmean, Wang & Isola 2022 / QRL 2023)
# ---------------------------------------------------------------------------
class IQEHead(nn.Module):
    def __init__(self, latent_dim: int = 2048, num_components: int = 64):
        super().__init__()
        if latent_dim % num_components != 0:
            raise ValueError(f"latent_dim={latent_dim} must be divisible by num_components={num_components}")
        self.latent_dim = latent_dim
        self.num_components = num_components
        self.comp_size = latent_dim // num_components
        self.alpha_logit = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        orig_shape = torch.broadcast_shapes(u.shape[:-1], v.shape[:-1])
        u_b = u.expand(*orig_shape, self.latent_dim)
        v_b = v.expand(*orig_shape, self.latent_dim)
        a = u_b.reshape(*orig_shape, self.num_components, self.comp_size)
        b = torch.maximum(a, v_b.reshape(*orig_shape, self.num_components, self.comp_size))

        a_sorted, sort_idx = torch.sort(a, dim=-1)
        b_sorted = torch.gather(b, dim=-1, index=sort_idx)
        r_cummax, _ = torch.cummax(b_sorted, dim=-1)

        neg_inf = torch.full_like(r_cummax[..., :1], -1e30)
        r_prev = torch.cat([neg_inf, r_cummax[..., :-1]], dim=-1)
        left = torch.maximum(a_sorted, r_prev)
        contrib = torch.clamp(r_cummax - left, min=0.0)
        comp_dist = contrib.sum(dim=-1)

        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * comp_dist.max(dim=-1).values + (1.0 - alpha) * comp_dist.mean(dim=-1)


class SingleIQECritic(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 512, latent_dim: int = 2048, num_components: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.iqe = IQEHead(latent_dim=latent_dim, num_components=num_components)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def dist_from_latents(self, zs: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        return self.iqe(zs, zg)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.iqe(self.encode(s), self.encode(g))


class TwinIQENet(nn.Module):
    """Official QRL Twin-IQE parameterization (num_critics=2, d_bar = max(d_1, d_2))."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 512,
        latent_dim: int = 2048,
        num_components: int = 64,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_components = num_components
        self.critic1 = SingleIQECritic(obs_dim, hidden_dim, latent_dim, num_components)
        self.critic2 = SingleIQECritic(obs_dim, hidden_dim, latent_dim, num_components)

        mean_t = torch.zeros(obs_dim, dtype=torch.float32) if obs_mean is None else torch.as_tensor(obs_mean, dtype=torch.float32)
        std_t = torch.ones(obs_dim, dtype=torch.float32) if obs_std is None else torch.as_tensor(obs_std, dtype=torch.float32).clamp(min=1e-4)
        self.register_buffer("obs_mean", mean_t)
        self.register_buffer("obs_std", std_t)

    def normalize(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.obs_mean) / self.obs_std

    def encode_both(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sn = self.normalize(s)
        return self.critic1.encode(sn), self.critic2.encode(sn)

    def d_pair(self, s: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z1s, z2s = self.encode_both(s)
        z1g, z2g = self.encode_both(g)
        return self.critic1.dist_from_latents(z1s, z1g), self.critic2.dist_from_latents(z2s, z2g)

    def d_bar(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        d1, d2 = self.d_pair(s, g)
        return torch.maximum(d1, d2)

    @torch.no_grad()
    def verify_quasimetric_axioms(self, device: torch.device, n: int = 64) -> dict[str, Any]:
        x = torch.randn(n, self.obs_dim, device=device, dtype=torch.float32)
        y = torch.randn(n, self.obs_dim, device=device, dtype=torch.float32)
        z = torch.randn(n, self.obs_dim, device=device, dtype=torch.float32)
        d_xx = self.d_bar(x, x)
        d_xy = self.d_bar(x, y)
        d_yx = self.d_bar(y, x)
        d_yz = self.d_bar(y, z)
        d_xz = self.d_bar(x, z)
        tri_viol = float(torch.clamp(d_xz - (d_xy + d_yz), min=0.0).max().item())
        id_err = float(d_xx.abs().max().item())
        asym_mean = float((d_xy - d_yx).abs().mean().item())
        min_val = float(torch.minimum(d_xy, d_xz).min().item())
        assert id_err < 1e-5, f"IQE identity violated: {id_err}"
        assert tri_viol < 1e-4, f"IQE triangle inequality violated: {tri_viol}"
        assert min_val >= -1e-6, f"IQE non-negativity violated: {min_val}"
        return {
            "identity_max_err": id_err,
            "triangle_max_viol": tri_viol,
            "mean_asymmetry": asym_mean,
            "min_dist": min_val,
        }


# ---------------------------------------------------------------------------
# 2. Potential Models: Quasimetric, Faithful HiRE (§4.2), Veto-1a Terminal BCE
# ---------------------------------------------------------------------------
class QuasimetricPotential:
    """Uniformly scale-normalized PBRS potential Phi(s) with optional pessimistic UCB & forward failure-absorption risk.

    Aggregation modes:
      - 'hard_min': min_{g in G+} max(d_1(s,g), d_2(s,g))   [equivalent to beta_unc = 0.5]
      - 'pess_ucb': min_{g in G+} (mu_d(s,g) + beta_unc * |d_1(s,g) - d_2(s,g)|)  [preserves multimodality]
      - 'soft_min': -tau * log((1/M) sum exp(-max(d1,d2)/tau))  [diagnostic only; falsified by QRM Table 7]

    Optional forward failure-absorption risk (abs_alpha > 0, fail_term_bank provided):
      Uses the EXACT SAME learned asymmetric quasimetric forward distance d(s, G_fail_term):
        risk(s) = max(0, abs_tau - min_{s_T in G_fail_term} d_bar(s, s_T))
        Phi(s) = -(d_goal(s) + abs_alpha * risk(s)) / sigma_d
      Spares early shared prefixes (far forward from s_T) and spares true goal entrances, while penalizing
      BOTH stalled traps AND one-way irreversible slips (where forward d(s, s_T) is small even though d(s_T, s)=inf!).
    """

    def __init__(
        self,
        net: TwinIQENet,
        goal_bank: np.ndarray,
        agg: str = "hard_min",
        beta_unc: float = 0.5,
        tau: float = 1.5,
        sigma_d: float = 1.0,
        fail_term_bank: np.ndarray | None = None,
        abs_alpha: float = 0.0,
        abs_tau: float = 8.0,
        device: torch.device | None = None,
    ):
        if agg not in ("hard_min", "pess_ucb", "soft_min"):
            raise ValueError(f"Unknown agg={agg}")
        self.net = net.eval()
        self.agg = agg
        self.beta_unc = float(beta_unc)
        self.tau = float(tau)
        self.sigma_d = float(max(sigma_d, 1e-4))
        self.abs_alpha = float(abs_alpha)
        self.abs_tau = float(abs_tau)
        self.device = device or next(net.parameters()).device

        self.goal_bank_t = torch.as_tensor(goal_bank, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self.zg1, self.zg2 = self.net.encode_both(self.goal_bank_t)
            if fail_term_bank is not None and len(fail_term_bank) > 0 and self.abs_alpha > 0.0:
                # Subsample up to 64 representative failed terminals for fast O(1) GPU eval
                ft = np.asarray(fail_term_bank, dtype=np.float32)
                if len(ft) > 64:
                    idx = np.linspace(0, len(ft) - 1, 64).astype(int)
                    ft = ft[idx]
                ft_t = torch.as_tensor(ft, dtype=torch.float32, device=self.device)
                self.zf1, self.zf2 = self.net.encode_both(ft_t)
            else:
                self.zf1 = self.zf2 = None

    @torch.no_grad()
    def dist_to_bank(self, s: np.ndarray | torch.Tensor, batch_size: int = 512) -> np.ndarray | float:
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        single = s_t.ndim == 1
        if single:
            s_t = s_t.unsqueeze(0)
        outs = []
        M = self.zg1.shape[0]
        chunk = max(1, min(batch_size, max(1, 2048 // max(M, 1))))
        for i in range(0, s_t.shape[0], chunk):
            sb = s_t[i : i + chunk]
            z1s, z2s = self.net.encode_both(sb)
            d1 = self.net.critic1.dist_from_latents(z1s.unsqueeze(1), self.zg1.unsqueeze(0))
            d2 = self.net.critic2.dist_from_latents(z2s.unsqueeze(1), self.zg2.unsqueeze(0))
            if self.agg == "pess_ucb":
                mu = 0.5 * (d1 + d2)
                d_eff = mu + self.beta_unc * torch.abs(d1 - d2)
                d_agg = d_eff.min(dim=-1).values
            elif self.agg == "hard_min":
                d_bar = torch.maximum(d1, d2)
                d_agg = d_bar.min(dim=-1).values
            else:
                d_bar = torch.maximum(d1, d2)
                d_agg = -self.tau * (torch.logsumexp(-d_bar / self.tau, dim=-1) - math.log(M))
            outs.append(d_agg.cpu().numpy())
        res = np.concatenate(outs, axis=0).astype(np.float32)
        return float(res[0]) if single else res

    @torch.no_grad()
    def forward_fail_dist(self, s: np.ndarray | torch.Tensor, batch_size: int = 512) -> np.ndarray | float:
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        single = s_t.ndim == 1
        if single:
            s_t = s_t.unsqueeze(0)
        if self.zf1 is None:
            out = np.full(s_t.shape[0], 1e6, dtype=np.float32)
            return float(out[0]) if single else out
        outs = []
        Mf = self.zf1.shape[0]
        chunk = max(1, min(batch_size, max(1, 2048 // max(Mf, 1))))
        for i in range(0, s_t.shape[0], chunk):
            sb = s_t[i : i + chunk]
            z1s, z2s = self.net.encode_both(sb)
            d1 = self.net.critic1.dist_from_latents(z1s.unsqueeze(1), self.zf1.unsqueeze(0))
            d2 = self.net.critic2.dist_from_latents(z2s.unsqueeze(1), self.zf2.unsqueeze(0))
            d_f = torch.maximum(d1, d2).min(dim=-1).values
            outs.append(d_f.cpu().numpy())
        res = np.concatenate(outs, axis=0).astype(np.float32)
        return float(res[0]) if single else res

    @torch.no_grad()
    def potential(self, s: np.ndarray | torch.Tensor) -> np.ndarray | float:
        d = self.dist_to_bank(s)
        if self.abs_alpha > 0.0 and self.zf1 is not None:
            df = self.forward_fail_dist(s)
            if isinstance(d, float):
                risk = max(0.0, self.abs_tau - float(df))
                return -(d + self.abs_alpha * risk) / self.sigma_d
            risk = np.maximum(0.0, self.abs_tau - np.asarray(df, dtype=np.float32))
            return (-(np.asarray(d, dtype=np.float32) + self.abs_alpha * risk) / self.sigma_d).astype(np.float32)
        if isinstance(d, float):
            return -d / self.sigma_d
        return (-np.asarray(d, dtype=np.float32) / self.sigma_d).astype(np.float32)

    @torch.no_grad()
    def pairwise_dist(self, s: np.ndarray | torch.Tensor, g: np.ndarray | torch.Tensor) -> np.ndarray:
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        g_t = torch.as_tensor(g, dtype=torch.float32, device=self.device)
        outs = []
        bs = 256
        for i in range(0, s_t.shape[0], bs):
            outs.append(self.net.d_bar(s_t[i : i + bs], g_t[i : i + bs]).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)


class HiRERewardModel:
    """Faithful Veto-0e: HiRE (Niu et al., CoRL 2026, arXiv:2609.27068v1 §4.2).

    STRICTLY follows §4.2:
      - B+ = successful goal/terminal states G+ (NOT full trajectories)
      - B- = ONLY failed terminal states G_fail_term (explicitly avoiding prefix contamination!)
      - Potential = LogSumExp vMF-KDE log-density ratio log p_+(s) - log p_-(s), scale-normalized on D_succ.
    """

    def __init__(
        self,
        succ_states_for_norm: np.ndarray,
        goal_bank: np.ndarray,
        fail_term_states: np.ndarray,
        kappa: float = 15.0,
        device: torch.device | None = None,
    ):
        self.device = device or torch.device("cpu")
        self.kappa = float(kappa)
        ref = succ_states_for_norm if len(fail_term_states) == 0 else np.concatenate([succ_states_for_norm, fail_term_states], axis=0)
        self.mean = ref.mean(axis=0).astype(np.float32)
        self.std = np.maximum(ref.std(axis=0), 1e-4).astype(np.float32)

        self.b_pos_u = self._embed_t(goal_bank)
        self.b_neg_u = self._embed_t(fail_term_states) if len(fail_term_states) > 0 else None

        raw_succ = self._raw_potential(succ_states_for_norm)
        self.sigma = float(max(np.std(raw_succ), 1e-3))
        # Shift so goal states have potential ~ 0.0 and non-goal states <= 0.0 (consistent with PBRS absorbing Phi(g)=0)
        raw_goal = self._raw_potential(goal_bank)
        self.goal_offset = float(np.median(raw_goal))

    def _embed_t(self, x: np.ndarray) -> torch.Tensor:
        xt = torch.as_tensor((x - self.mean) / self.std, dtype=torch.float32, device=self.device)
        if xt.ndim == 1:
            xt = xt.unsqueeze(0)
        ones = torch.ones((xt.shape[0], 1), dtype=torch.float32, device=self.device)
        return F.normalize(torch.cat([xt, ones], dim=-1), p=2, dim=-1)

    @torch.no_grad()
    def _raw_potential(self, s: np.ndarray | torch.Tensor) -> np.ndarray:
        s_np = s.detach().cpu().numpy() if isinstance(s, torch.Tensor) else np.asarray(s, dtype=np.float32)
        single = s_np.ndim == 1
        if single:
            s_np = s_np[None, :]
        outs = []
        bs = 1024
        for i in range(0, len(s_np), bs):
            u = self._embed_t(s_np[i : i + bs])
            lp_pos = torch.logsumexp(self.kappa * (u @ self.b_pos_u.T), dim=-1) - math.log(self.b_pos_u.shape[0])
            if self.b_neg_u is not None and self.b_neg_u.shape[0] > 0:
                lp_neg = torch.logsumexp(self.kappa * (u @ self.b_neg_u.T), dim=-1) - math.log(self.b_neg_u.shape[0])
                val = lp_pos - lp_neg
            else:
                val = lp_pos
            outs.append(val.cpu().numpy())
        res = np.concatenate(outs, axis=0).astype(np.float32)
        return res[0:1] if single else res

    @torch.no_grad()
    def potential(self, s: np.ndarray | torch.Tensor) -> np.ndarray | float:
        is_single = (isinstance(s, np.ndarray) and s.ndim == 1) or (isinstance(s, torch.Tensor) and s.ndim == 1)
        val = (self._raw_potential(s) - self.goal_offset) / self.sigma
        return float(val[0]) if is_single else val.astype(np.float32)


class StratifiedPlusTermBCEPotential:
    """Mandatory Veto-1a Steelman: Veto-0b (50/50 Stratified Twin-IQE) + 10-line Terminal BCE Classifier.

    Leaves quasimetric geometry completely untouched; adds a VICE/RCE-style binary classifier
    trained with BCE on G+ (y=1) vs G_fail_term (y=0) to penalize failure terminals cleanly.
    """

    def __init__(
        self,
        base_pot: QuasimetricPotential,
        goal_bank: np.ndarray,
        fail_term_states: np.ndarray,
        succ_states_for_norm: np.ndarray,
        cls_weight: float = 0.5,
        seed: int = 101,
        device: torch.device | None = None,
    ):
        self.base_pot = base_pot
        self.cls_weight = float(cls_weight)
        self.device = device or base_pot.device
        obs_dim = goal_bank.shape[1]
        self.mean = base_pot.net.obs_mean.detach().clone()
        self.std = base_pot.net.obs_std.detach().clone()

        self.has_cls = len(fail_term_states) > 0
        if self.has_cls:
            torch.manual_seed(seed + 9991)
            # 10-line terminal BCE classifier (G+ vs G_fail_term)
            self.cls = nn.Sequential(
                nn.Linear(obs_dim, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
                nn.Linear(128, 1),
            ).to(self.device)
            opt = torch.optim.Adam(self.cls.parameters(), lr=1e-3, weight_decay=1e-3)
            gp = torch.as_tensor(goal_bank, dtype=torch.float32, device=self.device)
            fn = torch.as_tensor(fail_term_states, dtype=torch.float32, device=self.device)
            gp_n = (gp - self.mean) / self.std
            fn_n = (fn - self.mean) / self.std
            self.cls.train()
            for _ in range(300):
                ip = torch.randint(0, len(gp_n), (64,), device=self.device)
                in_ = torch.randint(0, len(fn_n), (64,), device=self.device)
                xb = torch.cat([gp_n[ip], fn_n[in_]], dim=0)
                yb = torch.cat([torch.ones(64, 1, device=self.device), torch.zeros(64, 1, device=self.device)], dim=0)
                loss = F.binary_cross_entropy_with_logits(self.cls(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            self.cls.eval()
        else:
            self.cls = None

    @torch.no_grad()
    def potential(self, s: np.ndarray | torch.Tensor) -> np.ndarray | float:
        base = self.base_pot.potential(s)
        if not self.has_cls or self.cls is None:
            return base
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        single = s_t.ndim == 1
        if single:
            s_t = s_t.unsqueeze(0)
        sn = (s_t - self.mean) / self.std
        # Log-prob of being goal-like (bounded in [-4, 0] so goal=0, fail_term=-4, matches PBRS sign)
        log_p = F.logsigmoid(self.cls(sn)).squeeze(-1).clamp(min=-4.0, max=0.0).cpu().numpy()
        if single:
            return float(base) + self.cls_weight * float(log_p[0])
        return (np.asarray(base, dtype=np.float32) + self.cls_weight * log_p.astype(np.float32)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Unified Quasimetric Trainer for ALL Arms
# ---------------------------------------------------------------------------
@dataclass
class QRMTrainConfig:
    hidden_dim: int = 512
    latent_dim: int = 2048
    num_components: int = 64
    batch_size: int = 256
    train_steps: int = 2000
    lr: float = 3e-4
    lam_lr: float = 1e-2
    init_lam: float = 0.05
    lam_max: float = 50.0
    eps: float = 0.25
    c_off: float = 40.0
    term_margin: float = 12.0   # Bounded low-margin terminal push (avoids continuous-space rim-repulsion moat!)
    softplus_beta: float = 0.2
    eta: float = 0.25
    beta_unc: float = 1.5       # Pessimistic UCB coefficient (>0.5; 0.5 == max(d1, d2))
    tau: float = 1.5            # Only for diagnostic soft_min check
    abs_alpha: float = 0.5      # Forward failure-absorption risk weight
    abs_tau: float = 8.0        # Forward failure-absorption distance threshold
    max_multistep: int = 1


ARM_SPECS: dict[str, dict[str, Any]] = {
    # --- Stage-0a Baselines & Veto-0/1 Steelmen ---
    "Vanilla_QRM_All": {
        "use_fail": True, "stratified": False, "dual_lagrange": False,
        "fail_push": "none", "agg": "hard_min", "use_abs_risk": False,
    },
    "Veto0a_SuccessOnly_QRM": {
        "use_fail": False, "stratified": False, "dual_lagrange": False,
        "fail_push": "none", "agg": "hard_min", "use_abs_risk": False,
    },
    "Veto0f_SuccessOnly_PessUCB": {
        "use_fail": False, "stratified": False, "dual_lagrange": False,
        "fail_push": "none", "agg": "pess_ucb", "use_abs_risk": False,
    },
    "Veto0b_Stratified5050_QRM": {
        "use_fail": True, "stratified": True, "dual_lagrange": False,
        "fail_push": "none", "agg": "hard_min", "use_abs_risk": False,
    },
    "Veto0c_QRM_PessUCBOnly": {
        "use_fail": True, "stratified": False, "dual_lagrange": False,
        "fail_push": "none", "agg": "pess_ucb", "use_abs_risk": False,
    },
    "Veto0d_UniformFailPush": {
        "use_fail": True, "stratified": True, "dual_lagrange": True,
        "fail_push": "uniform_all", "agg": "pess_ucb", "use_abs_risk": False,
    },
    # --- Diagnostic Legacy (blind c_off terminal push + soft_min, to verify blind-review critique in Part 0) ---
    "Legacy_SC_BlindCoff_SoftMin": {
        "use_fail": True, "stratified": True, "dual_lagrange": True,
        "fail_push": "terminal_coff", "agg": "soft_min", "use_abs_risk": False,
    },
    # --- Revised SC-QRM (P0-fixed: Dual-Lagrange + 50/50 + Bounded Term Push + Forward Absorption Risk + PessUCB HardMin) ---
    "Ours_SC_QRM": {
        "use_fail": True, "stratified": True, "dual_lagrange": True,
        "fail_push": "terminal_bounded", "agg": "pess_ucb", "use_abs_risk": True,
    },
    # --- Stage-0b Surgical Ablations ---
    "Abl1_NoTermOrAbsRisk": {
        "use_fail": True, "stratified": True, "dual_lagrange": True,
        "fail_push": "none", "agg": "pess_ucb", "use_abs_risk": False,
    },
    "Abl2_NoPessUCB": {
        "use_fail": True, "stratified": True, "dual_lagrange": True,
        "fail_push": "terminal_bounded", "agg": "hard_min", "use_abs_risk": True,
    },
    "Abl3_SingleLagrange": {
        "use_fail": True, "stratified": True, "dual_lagrange": False,
        "fail_push": "terminal_bounded", "agg": "pess_ucb", "use_abs_risk": True,
    },
    "Abl4_NoForwardAbsRisk": {
        "use_fail": True, "stratified": True, "dual_lagrange": True,
        "fail_push": "terminal_bounded", "agg": "pess_ucb", "use_abs_risk": False,
    },
}


def extract_transitions(trajs: list[np.ndarray], max_multistep: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    si_list, sj_list, c_list, term_list = [], [], [], []
    for tr in trajs:
        tr = np.asarray(tr, dtype=np.float32)
        if len(tr) < 2:
            continue
        term_list.append(tr[-1])
        si_list.append(tr[:-1])
        sj_list.append(tr[1:])
        c_list.append(np.ones(len(tr) - 1, dtype=np.float32))
        if max_multistep > 1:
            for step in (2, 4):
                if step <= max_multistep and len(tr) > step:
                    si_list.append(tr[:-step])
                    sj_list.append(tr[step:])
                    c_list.append(np.full(len(tr) - step, float(step), dtype=np.float32))
    if not si_list:
        return (
            np.zeros((0, 1), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
        )
    return (
        np.concatenate(si_list, axis=0),
        np.concatenate(sj_list, axis=0),
        np.concatenate(c_list, axis=0),
        np.stack(term_list, axis=0),
    )


def build_goal_bank(succ_trajs: list[np.ndarray], max_goals: int | None = None, tail_k: int = 5) -> np.ndarray:
    goals = []
    for tr in succ_trajs:
        tr = np.asarray(tr, dtype=np.float32)
        k = min(tail_k, len(tr))
        goals.append(tr[-k:])
    g_arr = np.concatenate(goals, axis=0)
    if max_goals is not None and len(g_arr) > max_goals:
        idx = np.linspace(0, len(g_arr) - 1, max_goals).astype(int)
        g_arr = g_arr[idx]
    return g_arr.astype(np.float32)


def calibrate_sigma_d(net: TwinIQENet, succ_states: np.ndarray, goal_bank: np.ndarray, agg: str, beta_unc: float, tau: float, device: torch.device) -> float:
    """Uniform ScaleNorm calibration strictly on D_succ states (identical across ALL quasimetric arms)."""
    tmp = QuasimetricPotential(net=net, goal_bank=goal_bank, agg=agg, beta_unc=beta_unc, tau=tau, sigma_d=1.0, device=device)
    d_succ = np.asarray(tmp.dist_to_bank(succ_states), dtype=np.float32)
    iqr = float(np.percentile(d_succ, 75) - np.percentile(d_succ, 25))
    return float(max(float(np.std(d_succ)), iqr, 1e-2))


def train_quasimetric_arm(
    arm_name: str,
    succ_trajs: list[np.ndarray],
    fail_trajs: list[np.ndarray],
    goal_bank: np.ndarray,
    cfg: QRMTrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[QuasimetricPotential, dict[str, Any]]:
    if arm_name not in ARM_SPECS:
        raise ValueError(f"Unknown quasimetric arm: {arm_name}")
    spec = ARM_SPECS[arm_name]
    enforce_fp32_strict(seed)

    s_si, s_sj, s_c, _ = extract_transitions(succ_trajs, max_multistep=cfg.max_multistep)
    has_fail = spec["use_fail"] and len(fail_trajs) > 0
    obs_dim = s_si.shape[1]
    if has_fail:
        f_si, f_sj, f_c, f_term = extract_transitions(fail_trajs, max_multistep=cfg.max_multistep)
    else:
        f_si = np.zeros((0, obs_dim), dtype=np.float32)
        f_sj = np.zeros((0, obs_dim), dtype=np.float32)
        f_c = np.zeros((0,), dtype=np.float32)
        f_term = np.zeros((0, obs_dim), dtype=np.float32)

    norm_pool = s_si if not has_fail else np.concatenate([s_si, f_si], axis=0)
    obs_mean = norm_pool.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(norm_pool.std(axis=0), 1e-4).astype(np.float32)

    net = TwinIQENet(
        obs_dim=obs_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_components=cfg.num_components,
        obs_mean=obs_mean,
        obs_std=obs_std,
    ).to(device)
    axiom_check = net.verify_quasimetric_axioms(device=device)

    s_si_t = torch.as_tensor(s_si, dtype=torch.float32, device=device)
    s_sj_t = torch.as_tensor(s_sj, dtype=torch.float32, device=device)
    s_c_t = torch.as_tensor(s_c, dtype=torch.float32, device=device)
    g_pos_t = torch.as_tensor(goal_bank, dtype=torch.float32, device=device)

    if has_fail:
        f_si_t = torch.as_tensor(f_si, dtype=torch.float32, device=device)
        f_sj_t = torch.as_tensor(f_sj, dtype=torch.float32, device=device)
        f_c_t = torch.as_tensor(f_c, dtype=torch.float32, device=device)
        f_term_t = torch.as_tensor(f_term, dtype=torch.float32, device=device)
        p_si_t = torch.cat([s_si_t, f_si_t], dim=0)
        p_sj_t = torch.cat([s_sj_t, f_sj_t], dim=0)
        p_c_t = torch.cat([s_c_t, f_c_t], dim=0)
    else:
        f_si_t = f_sj_t = f_c_t = f_term_t = None
        p_si_t, p_sj_t, p_c_t = s_si_t, s_sj_t, s_c_t

    n_s = s_si_t.shape[0]
    n_f = f_si_t.shape[0] if has_fail else 0
    n_p = p_si_t.shape[0]
    n_g = g_pos_t.shape[0]
    n_ft = f_term_t.shape[0] if has_fail else 0

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    init_raw = math.log(math.expm1(cfg.init_lam))
    raw_lam_s = nn.Parameter(torch.full((2,), init_raw, dtype=torch.float32, device=device))
    raw_lam_f = nn.Parameter(torch.full((2,), init_raw, dtype=torch.float32, device=device))
    lam_opt = torch.optim.Adam([raw_lam_s, raw_lam_f], lr=cfg.lam_lr)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1337)

    B = cfg.batch_size
    half_B = B // 2
    eps_sq = cfg.eps ** 2
    eta = cfg.eta if (has_fail and spec["fail_push"] != "none") else 0.0

    last_stats: dict[str, float] = {}
    net.train()
    for step in range(cfg.train_steps):
        if has_fail and spec["stratified"]:
            idx_s = torch.randint(0, n_s, (half_B,), generator=gen, device=device)
            idx_f = torch.randint(0, n_f, (B - half_B,), generator=gen, device=device)
            b_si = torch.cat([s_si_t[idx_s], f_si_t[idx_f]], dim=0)
            b_sj = torch.cat([s_sj_t[idx_s], f_sj_t[idx_f]], dim=0)
            b_c = torch.cat([s_c_t[idx_s], f_c_t[idx_f]], dim=0)
        else:
            idx_p = torch.randint(0, n_p, (B,), generator=gen, device=device)
            b_si, b_sj, b_c = p_si_t[idx_p], p_sj_t[idx_p], p_c_t[idx_p]

        z1_i, z2_i = net.encode_both(b_si)
        z1_j, z2_j = net.encode_both(b_sj)

        d1_loc = net.critic1.dist_from_latents(z1_i, z1_j)
        d2_loc = net.critic2.dist_from_latents(z2_i, z2_j)
        v1_all = F.relu(d1_loc - b_c).pow(2)
        v2_all = F.relu(d2_loc - b_c).pow(2)

        # Official QRL GlobalPushLoss via torch.roll
        z1_roll = torch.roll(z1_j, shifts=1, dims=0)
        z2_roll = torch.roll(z2_j, shifts=1, dims=0)
        d1_push = net.critic1.dist_from_latents(z1_i, z1_roll)
        d2_push = net.critic2.dist_from_latents(z2_i, z2_roll)
        push1 = F.softplus(cfg.c_off - d1_push, beta=cfg.softplus_beta).mean()
        push2 = F.softplus(cfg.c_off - d2_push, beta=cfg.softplus_beta).mean()

        if eta > 0.0:
            idx_g = torch.randint(0, n_g, (half_B,), generator=gen, device=device)
            bg = g_pos_t[idx_g]
            fp_mode = spec["fail_push"]
            if fp_mode in ("terminal_bounded", "terminal_coff"):
                idx_ft = torch.randint(0, n_ft, (half_B,), generator=gen, device=device)
                bf_rep = f_term_t[idx_ft]
                margin = cfg.term_margin if fp_mode == "terminal_bounded" else cfg.c_off
            elif fp_mode == "uniform_all":
                idx_fa = torch.randint(0, n_f, (half_B,), generator=gen, device=device)
                bf_rep = f_si_t[idx_fa]
                margin = cfg.c_off
            else:
                raise ValueError(f"Unknown fail_push={fp_mode}")
            d1_rep, d2_rep = net.d_pair(bf_rep, bg)
            if fp_mode == "terminal_bounded":
                # Bounded low-margin hinge repulsion: pushes s_T away from G+ ONLY up to term_margin,
                # avoiding the continuous-space rim-repulsion moat around goal entrances!
                rep1 = F.relu(margin - d1_rep).mean()
                rep2 = F.relu(margin - d2_rep).mean()
            else:
                rep1 = F.softplus(margin - d1_rep, beta=cfg.softplus_beta).mean()
                rep2 = F.softplus(margin - d2_rep, beta=cfg.softplus_beta).mean()
            push1 = (1.0 - eta) * push1 + eta * rep1
            push2 = (1.0 - eta) * push2 + eta * rep2

        lam_s = F.softplus(raw_lam_s).clamp(max=cfg.lam_max)
        lam_f = F.softplus(raw_lam_f).clamp(max=cfg.lam_max)

        if has_fail and spec["stratified"] and spec["dual_lagrange"]:
            v1_s, v2_s = v1_all[:half_B].mean(), v2_all[:half_B].mean()
            v1_f, v2_f = v1_all[half_B:].mean(), v2_all[half_B:].mean()
            primal_loss = (
                push1 + push2
                + lam_s[0].detach() * v1_s + lam_s[1].detach() * v2_s
                + lam_f[0].detach() * v1_f + lam_f[1].detach() * v2_f
            )
            dual_loss = (
                -lam_s[0] * (v1_s.detach() - eps_sq) - lam_s[1] * (v2_s.detach() - eps_sq)
                - lam_f[0] * (v1_f.detach() - eps_sq) - lam_f[1] * (v2_f.detach() - eps_sq)
            )
        else:
            v1_m, v2_m = v1_all.mean(), v2_all.mean()
            primal_loss = push1 + push2 + lam_s[0].detach() * v1_m + lam_s[1].detach() * v2_m
            dual_loss = -lam_s[0] * (v1_m.detach() - eps_sq) - lam_s[1] * (v2_m.detach() - eps_sq)

        opt.zero_grad(set_to_none=True)
        primal_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()

        lam_opt.zero_grad(set_to_none=True)
        dual_loss.backward()
        lam_opt.step()

        if step == cfg.train_steps - 1:
            with torch.no_grad():
                m_s = min(512, n_s)
                d1_s_ev, d2_s_ev = net.d_pair(s_si_t[:m_s], s_sj_t[:m_s])
                viol_succ = float(
                    0.5 * (F.relu(d1_s_ev - s_c_t[:m_s]).pow(2).mean() + F.relu(d2_s_ev - s_c_t[:m_s]).pow(2).mean()).item()
                )
                viol_fail = 0.0
                if has_fail:
                    m_f = min(512, n_f)
                    d1_f_ev, d2_f_ev = net.d_pair(f_si_t[:m_f], f_sj_t[:m_f])
                    viol_fail = float(
                        0.5 * (F.relu(d1_f_ev - f_c_t[:m_f]).pow(2).mean() + F.relu(d2_f_ev - f_c_t[:m_f]).pow(2).mean()).item()
                    )
                last_stats = {
                    "final_push_loss": float(0.5 * (push1.item() + push2.item())),
                    "final_viol_succ": viol_succ,
                    "final_viol_fail": viol_fail,
                    "final_lam_s": float(lam_s.mean().item()),
                    "final_lam_f": float(lam_f.mean().item()) if (has_fail and spec["dual_lagrange"]) else float(lam_s.mean().item()),
                }

    net.eval()
    sigma_d = calibrate_sigma_d(net, s_si, goal_bank, spec["agg"], cfg.beta_unc, cfg.tau, device)
    pot = QuasimetricPotential(
        net=net,
        goal_bank=goal_bank,
        agg=spec["agg"],
        beta_unc=cfg.beta_unc,
        tau=cfg.tau,
        sigma_d=sigma_d,
        fail_term_bank=f_term if (has_fail and spec["use_abs_risk"]) else None,
        abs_alpha=cfg.abs_alpha if (has_fail and spec["use_abs_risk"]) else 0.0,
        abs_tau=cfg.abs_tau,
        device=device,
    )
    meta = {
        "arm": arm_name,
        "spec": spec,
        "num_critics": 2,
        "latent_dim": cfg.latent_dim,
        "num_components": cfg.num_components,
        "n_succ_trans": int(n_s),
        "n_fail_trans": int(n_f),
        "n_goals": int(n_g),
        "sigma_d": sigma_d,
        "axiom_check": axiom_check,
        **last_stats,
    }
    return pot, meta


# ---------------------------------------------------------------------------
# 4. Strict-FP32 Twin-Q Soft Actor-Critic (SAC) — G20 Compliant (.sum over action dims)
# ---------------------------------------------------------------------------
class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        return self.mu(h), self.log_std(h).clamp(-5.0, 2.0)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        x_t = dist.rsample()
        y_t = torch.tanh(x_t)
        # Joint log-prob strictly summed across action dims (G20)
        log_prob = dist.log_prob(x_t).sum(dim=-1, keepdim=True)
        log_prob = log_prob - torch.log(1.0 - y_t.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        return y_t, log_prob, torch.tanh(mu)


class TwinQCritic(nn.Module):
    """RLPD-standard LayerNorm Twin-Q Critic for stable online & offline-to-online SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    """GPU-resident replay buffer eliminating per-update CPU->GPU PCIe copies (~31 MB for 200k x 39D FP32)."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 200000, device: torch.device = torch.device("cpu")):
        self.capacity = capacity
        self.device = device
        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.done = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, r: float, ns: np.ndarray, d: float) -> None:
        self.obs[self.ptr] = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        self.act[self.ptr] = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.rew[self.ptr, 0] = float(r)
        self.next_obs[self.ptr] = torch.as_tensor(ns, dtype=torch.float32, device=self.device)
        self.done[self.ptr, 0] = float(d)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(self, s: np.ndarray, a: np.ndarray, r: np.ndarray, ns: np.ndarray, d: np.ndarray) -> None:
        n = len(a)
        if n == 0:
            return
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        r_t = torch.as_tensor(r, dtype=torch.float32, device=self.device).reshape(n, 1)
        ns_t = torch.as_tensor(ns, dtype=torch.float32, device=self.device)
        d_t = torch.as_tensor(d, dtype=torch.float32, device=self.device).reshape(n, 1)
        end = self.ptr + n
        if end <= self.capacity:
            self.obs[self.ptr:end] = s_t
            self.act[self.ptr:end] = a_t
            self.rew[self.ptr:end] = r_t
            self.next_obs[self.ptr:end] = ns_t
            self.done[self.ptr:end] = d_t
        else:
            k1 = self.capacity - self.ptr
            k2 = n - k1
            self.obs[self.ptr:] = s_t[:k1]
            self.act[self.ptr:] = a_t[:k1]
            self.rew[self.ptr:] = r_t[:k1]
            self.next_obs[self.ptr:] = ns_t[:k1]
            self.done[self.ptr:] = d_t[:k1]
            self.obs[:k2] = s_t[k1:]
            self.act[:k2] = a_t[k1:]
            self.rew[:k2] = r_t[k1:]
            self.next_obs[:k2] = ns_t[k1:]
            self.done[:k2] = d_t[k1:]
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx])


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_limit: float = 1.0,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        device: torch.device = torch.device("cpu"),
    ):
        self.device = device
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.action_limit = float(action_limit)
        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden_dim).to(device)
        self.critic = TwinQCritic(obs_dim, act_dim, hidden_dim).to(device)
        self.critic_targ = TwinQCritic(obs_dim, act_dim, hidden_dim).to(device)
        self.critic_targ.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(act_dim)
        # Init alpha = 0.05 (log_alpha = -3.0) so entropy does not drown out sparse/PBRS rewards early
        self.log_alpha = torch.full((1,), math.log(0.05), dtype=torch.float32, device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @torch.inference_mode()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        act, _, mean_act = self.actor.sample(obs_t)
        out = mean_act if deterministic else act
        return (out.squeeze(0).cpu().numpy() * self.action_limit).astype(np.float32)

    def update(self, batch: tuple[torch.Tensor, ...]) -> dict[str, float]:
        obs, act, rew, next_obs, done = batch
        act_norm = act / self.action_limit
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_act, next_logp, _ = self.actor.sample(next_obs)
            tq1, tq2 = self.critic_targ(next_obs, next_act)
            min_tq = torch.minimum(tq1, tq2) - alpha * next_logp
            target_q = rew + self.gamma * (1.0 - done) * min_tq

        q1, q2 = self.critic(obs, act_norm)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        pi_act, logp, _ = self.actor.sample(obs)
        pq1, pq2 = self.critic(obs, pi_act)
        actor_loss = (alpha * logp - torch.minimum(pq1, pq2)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }
