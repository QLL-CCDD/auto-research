#!/usr/bin/env python3
"""Core models and algorithms for AR101-06: Basin-AC and all Stage-0a/0b comparators.

Strict torch.float32 (allow_tf32=False), single-forward MLP architectures (zero flow/diffusion
in Basin-AC; FQL included strictly as external flow-matching reference for SR & wall-clock).
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(
    in_dim: int,
    out_dim: int,
    hidden: int = 512,
    depth: int = 4,
    layer_norm: bool = True,
    zero_init_last: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.ReLU())
        d = hidden
    last = nn.Linear(d, out_dim)
    if zero_init_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class TwinCritic(nn.Module):
    """Standard 4-layer LN twin-Q critic (identical across all arms)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512, depth: int = 4):
        super().__init__()
        self.q1 = build_mlp(obs_dim + act_dim, 1, hidden=hidden, depth=depth, layer_norm=True)
        self.q2 = build_mlp(obs_dim + act_dim, 1, hidden=hidden, depth=depth, layer_norm=True)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_only(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1)

    def q_min(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, act)
        return torch.minimum(q1, q2)


class DecoupledMDN(nn.Module):
    """Component 1: Pure-MLE Decoupled Mixture Density Network Behavior Anchor.

    3-layer H=256 LN MLP outputting K mixture logits, tanh centers nu_k in (-1, 1)^d_a,
    and bounded diagonal scales sigma_k(s) in [sigma_min, sigma_max]^{d_a} = [0.05, 0.50]^{d_a}
    (or isotropic if diagonal=False, for ablation).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 256,
        depth: int = 3,
        sigma_min: float = 0.05,
        sigma_max: float = 0.50,
        diagonal: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.diagonal = bool(diagonal)

        layers: list[nn.Module] = []
        d = obs_dim
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.ReLU())
            d = hidden
        self.trunk = nn.Sequential(*layers)
        self.logit_head = nn.Linear(d, num_modes)
        self.mean_head = nn.Linear(d, num_modes * act_dim)
        self.sigma_head = nn.Linear(d, num_modes * act_dim if self.diagonal else num_modes)

        # Spread initial mode centers across [-0.6, 0.6]^{d_a} (atanh(0.6) ~= 0.693)
        # to break symmetry at t=0 without any domain-specific hardcoding.
        with torch.no_grad():
            nn.init.zeros_(self.logit_head.weight)
            nn.init.zeros_(self.logit_head.bias)
            nn.init.normal_(self.mean_head.weight, std=0.02)
            init_centers = torch.empty(num_modes, act_dim).uniform_(-0.6, 0.6)
            self.mean_head.bias.copy_(torch.atanh(init_centers).reshape(-1))
            nn.init.zeros_(self.sigma_head.weight)
            # Start near midpoint sigma ~= 0.25
            nn.init.zeros_(self.sigma_head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits [B,K], p_hat [B,K], nu [B,K,D], sigma [B,K,D] if diagonal else [B,K,1])."""
        h = self.trunk(obs)
        logits = self.logit_head(h)
        p_hat = F.softmax(logits, dim=-1)
        nu = torch.tanh(self.mean_head(h).view(-1, self.num_modes, self.act_dim))
        raw_sig = self.sigma_head(h)
        if self.diagonal:
            sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(
                raw_sig.view(-1, self.num_modes, self.act_dim)
            )
        else:
            sigma = (self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(raw_sig)).unsqueeze(-1)
        return logits, p_hat, nu, sigma

    def nll_loss(self, obs: torch.Tensor, act: torch.Tensor, log_info: bool = True) -> tuple[torch.Tensor, dict[str, float]]:
        """Numerically stable log-domain diagonal/isotropic Gaussian mixture NLL (summed over action dims)."""
        logits, p_hat, nu, sigma = self.forward(obs)
        log_p = F.log_softmax(logits, dim=-1)  # [B, K]
        diff = act.unsqueeze(1) - nu  # [B, K, D]
        # Explicit .sum(dim=-1) over action dims (G20 compliant)
        if self.diagonal:
            log_gauss = -0.5 * (
                math.log(2.0 * math.pi)
                + 2.0 * torch.log(sigma)
                + (diff * diff) / (sigma * sigma)
            ).sum(dim=-1)  # [B, K]
        else:
            sig = sigma.squeeze(-1)  # [B, K]
            sq_dist = (diff * diff).sum(dim=-1)
            d_a = float(self.act_dim)
            log_gauss = -0.5 * d_a * math.log(2.0 * math.pi) - d_a * torch.log(sig) - 0.5 * sq_dist / (sig * sig)
        log_mix = torch.logsumexp(log_p + log_gauss, dim=-1)  # [B]
        loss = -log_mix.mean()
        if not log_info:
            return loss, {}
        with torch.no_grad():
            ent = -(p_hat * torch.log(p_hat.clamp_min(1e-12))).sum(dim=-1)
            eff_modes = float(torch.exp(ent).mean().item())
            min_sig = float(sigma.min().item())
        return loss, {"mdn_nll": float(loss.item()), "eff_modes": eff_modes, "min_sigma": min_sig}


def within_state_q_spread(
    q_vals: torch.Tensor,
    p_hat: torch.Tensor,
    dead_thresh: float = 0.0,
) -> torch.Tensor:
    """P0-1a patched within-state multi-head spread: mean_{s in B} std_{k ~ p_hat}(q_k(s)).

    Strictly invariant to cross-state value offsets C(s) (eliminating sparse-reward cross-state
    variance), strictly immune to dead heads (p_k <= dead_thresh even if q_dead=+1e6), invariant
    to duplicate-head splitting, and affine-equivariant under q -> a*q + b (a > 0).
    """
    alive = p_hat > dead_thresh
    all_dead = ~alive.any(dim=-1, keepdim=True)
    max_idx = p_hat.argmax(dim=-1, keepdim=True)
    fallback = torch.zeros_like(alive).scatter_(-1, max_idx, True)
    alive = torch.where(all_dead, fallback, alive)
    p_clean = torch.where(alive, p_hat, torch.zeros_like(p_hat))
    p_clean = p_clean / p_clean.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q_safe = torch.where(alive, q_vals, torch.zeros_like(q_vals))
    q_mean = (p_clean * q_safe).sum(dim=-1, keepdim=True)
    q_var = (p_clean * (q_safe - q_mean) ** 2).sum(dim=-1).clamp_min(0.0)
    return torch.sqrt(q_var + 1e-12).mean()


def support_weighted_lse(
    q_vals: torch.Tensor,
    p_hat: torch.Tensor,
    lam_tilde: torch.Tensor | float,
    dead_thresh: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Component 3: Numerically exact support-weighted LogSumExp operator.

    V_MB(s) = lam_tilde * log sum_{k: p_k > dead_thresh} p_k * exp(q_k / lam_tilde)
    Exact dead-head OOD immunity: heads with p_k <= dead_thresh are masked to -inf
    before logsumexp so even q_dead = +1e6 contributes identically 0.0.
    Returns (V_MB [B], posterior_w [B, K]).
    """
    if not isinstance(lam_tilde, torch.Tensor):
        lam = torch.tensor(float(lam_tilde), dtype=q_vals.dtype, device=q_vals.device)
    else:
        lam = lam_tilde.to(dtype=q_vals.dtype, device=q_vals.device)
    lam = lam.clamp_min(1e-6)

    alive = p_hat > dead_thresh
    # Fallback safeguard if all entries are below dead_thresh in an edge case: keep argmax p_hat
    all_dead = ~alive.any(dim=-1, keepdim=True)
    max_idx = p_hat.argmax(dim=-1, keepdim=True)
    fallback = torch.zeros_like(alive).scatter_(-1, max_idx, True)
    alive = torch.where(all_dead, fallback, alive)

    # Renormalize p_hat over alive support if dead_thresh > 0
    if dead_thresh > 0.0:
        p_alive = torch.where(alive, p_hat, torch.zeros_like(p_hat))
        p_alive = p_alive / p_alive.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        p_alive = p_hat

    # Mask q_vals for dead heads BEFORE scaling/shift so q_dead=+1e6 never affects m
    neg_inf = torch.tensor(float("-inf"), dtype=q_vals.dtype, device=q_vals.device)
    log_p = torch.where(alive, torch.log(p_alive.clamp_min(1e-38)), neg_inf)
    scaled_q = torch.where(alive, q_vals / lam, neg_inf)
    z = log_p + scaled_q  # [B, K], dead heads are strictly -inf (even if q_dead=+1e6)
    z_max = z.max(dim=-1, keepdim=True).values  # [B, 1]
    shifted = torch.where(alive, z - z_max, neg_inf)
    exp_shifted = torch.where(alive, torch.exp(shifted), torch.zeros_like(z))
    sum_exp = exp_shifted.sum(dim=-1, keepdim=True).clamp_min(1e-38)
    v_mb = lam * (z_max.squeeze(-1) + torch.log(sum_exp.squeeze(-1)))
    w_post = exp_shifted / sum_exp
    return v_mb, w_post


class BasinACAgent(nn.Module):
    """Basin-AC (Patched v2): Mode-Decoupled Basin-Anchored Multi-Head Actor-Critic.

    Incorporates all P0 surgical patches:
      1. Within-state LSE temperature: lam_tilde = lambda_0 * EMA(mean_s std_k(q_k(s'))) + 1e-4
      2. EMA Target MDN (mdn_tgt) for Bellman target stability + explicit O2O frozen-MDN &
         optional PEX-style unconstrained online expansion heads (zero label-switching / OOD ratchet)
      3. Diagonal MDN covariance sigma_k(s) in [0.05, 0.50]^{d_a}, Twin-Critic min(Q1, Q2) in actor,
         and selectable actor weighting: hard_mask (1[p_hat >= 1e-3]), soft_p (sg(p_hat)), or
         uniform (1/K = Unweighted Basin-AC steelman).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 512,
        mdn_hidden: int = 256,
        beta: float = 2.0,
        beta_c: float = 0.0,
        lambda_0: float = 0.25,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
        policy_noise: float = 0.05,
        noise_clip: float = 0.15,
        backup_mode: str = "lse",  # "lse" | "one_sample" | "hard_max"
        shared_trunk: bool = False,
        dead_p_mask: float = 1e-3,
        head_weight_mode: str = "hard_mask",  # "hard_mask" | "soft_p" | "uniform"
        diagonal_mdn: bool = True,
        mahalanobis_prox: bool = False,
        num_online_heads: int = 0,  # PEX-style online expansion heads for O2O
        use_mode_selector_head: bool = False,
        update_critic_tgt_every_step: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.beta = float(beta)
        self.beta_c = float(beta_c)
        self.lambda_0 = float(lambda_0)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.backup_mode = backup_mode
        self.shared_trunk = bool(shared_trunk)
        self.dead_p_mask = float(dead_p_mask)
        self.head_weight_mode = head_weight_mode
        self.diagonal_mdn = bool(diagonal_mdn)
        self.mahalanobis_prox = bool(mahalanobis_prox)
        self.num_online_heads = int(num_online_heads)
        self.use_mode_selector_head = bool(use_mode_selector_head)
        self.update_critic_tgt_every_step = bool(update_critic_tgt_every_step)
        self.mdn_frozen = False
        self.o2o_active = False

        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)

        if shared_trunk:
            # Ablation-B: shared trunk between MDN and residual actor (Q-grads leak into trunk)
            self.shared_encoder = build_mlp(obs_dim, hidden, hidden=hidden, depth=3, layer_norm=True)
            self.mdn_logit_head = nn.Linear(hidden, num_modes)
            self.mdn_mean_head = nn.Linear(hidden, num_modes * act_dim)
            self.mdn_sigma_head = nn.Linear(hidden, num_modes * act_dim if self.diagonal_mdn else num_modes)
            self.res_head = nn.Linear(hidden, num_modes * act_dim)
            with torch.no_grad():
                nn.init.zeros_(self.mdn_logit_head.weight)
                nn.init.zeros_(self.mdn_logit_head.bias)
                init_c = torch.empty(num_modes, act_dim).uniform_(-0.6, 0.6)
                self.mdn_mean_head.bias.copy_(torch.atanh(init_c).reshape(-1))
                nn.init.zeros_(self.res_head.weight)
                nn.init.zeros_(self.res_head.bias)
            self.mdn = None
            self.mdn_tgt = None
            self.residual_actor = None
            self.shared_encoder_tgt = copy.deepcopy(self.shared_encoder)
            self.mdn_logit_head_tgt = copy.deepcopy(self.mdn_logit_head)
            self.mdn_mean_head_tgt = copy.deepcopy(self.mdn_mean_head)
            self.res_head_tgt = copy.deepcopy(self.res_head)
            for mod in (self.shared_encoder_tgt, self.mdn_logit_head_tgt, self.mdn_mean_head_tgt, self.res_head_tgt):
                for p in mod.parameters():
                    p.requires_grad_(False)
            self.opt_mdn = torch.optim.Adam(
                list(self.shared_encoder.parameters())
                + list(self.mdn_logit_head.parameters())
                + list(self.mdn_mean_head.parameters())
                + list(self.mdn_sigma_head.parameters()),
                lr=lr,
            )
            self.opt_actor = torch.optim.Adam(
                list(self.shared_encoder.parameters()) + list(self.res_head.parameters()),
                lr=lr,
            )
        else:
            self.mdn = DecoupledMDN(
                obs_dim, act_dim, num_modes=num_modes, hidden=mdn_hidden, depth=3, diagonal=self.diagonal_mdn
            )
            self.mdn_tgt = copy.deepcopy(self.mdn)
            for p in self.mdn_tgt.parameters():
                p.requires_grad_(False)
            self.residual_actor = build_mlp(
                obs_dim, num_modes * act_dim, hidden=hidden, depth=4, layer_norm=True, zero_init_last=True
            )
            self.residual_actor_tgt = copy.deepcopy(self.residual_actor)
            for p in self.residual_actor_tgt.parameters():
                p.requires_grad_(False)
            self.opt_mdn = torch.optim.Adam(self.mdn.parameters(), lr=lr)
            self.opt_actor = torch.optim.Adam(self.residual_actor.parameters(), lr=lr)

        # Optional PEX-style online expansion heads for O2O (frozen offline MDN + unconstrained online heads)
        if self.num_online_heads > 0:
            self.online_actor = build_mlp(obs_dim, self.num_online_heads * act_dim, hidden=hidden, depth=4, layer_norm=True)
            self.online_actor_tgt = copy.deepcopy(self.online_actor)
            for p in self.online_actor_tgt.parameters():
                p.requires_grad_(False)
            self.opt_online = torch.optim.Adam(self.online_actor.parameters(), lr=lr)
        else:
            self.online_actor = None
            self.online_actor_tgt = None
            self.opt_online = None

        # Optional lightweight mode-selector head k_hat(s) for zero-critic-forward inference benchmark
        if self.use_mode_selector_head:
            self.mode_selector = build_mlp(obs_dim, num_modes, hidden=256, depth=2, layer_norm=True)
            self.opt_selector = torch.optim.Adam(self.mode_selector.parameters(), lr=lr)
        else:
            self.mode_selector = None
            self.opt_selector = None

        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.register_buffer("q_std_ema", torch.tensor(1.0, dtype=torch.float32))
        self.ema_initialized = False

    def enter_o2o_phase(self, freeze_mdn: bool = True, beta_scale: float = 1.0) -> None:
        """Explicit O2O transition: freeze offline MDN anchor to prevent permutation drift (label switching)."""
        self.o2o_active = True
        self.beta = float(self.beta * beta_scale)
        if freeze_mdn and not self.shared_trunk and self.mdn is not None:
            self.mdn_frozen = True
            for p in self.mdn.parameters():
                p.requires_grad_(False)
            # Sync target MDN to frozen offline anchor
            if self.mdn_tgt is not None:
                self.mdn_tgt.load_state_dict(self.mdn.state_dict())
        if self.online_actor is not None and self.online_actor_tgt is not None:
            self.online_actor_tgt.load_state_dict(self.online_actor.state_dict())

    def _mdn_forward(self, obs: torch.Tensor, target: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.shared_trunk:
            net = self.mdn_tgt if (target and self.mdn_tgt is not None) else self.mdn
            return net(obs)
        enc = self.shared_encoder_tgt if target else self.shared_encoder
        lhead = self.mdn_logit_head_tgt if target else self.mdn_logit_head
        mhead = self.mdn_mean_head_tgt if target else self.mdn_mean_head
        h = enc(obs)
        logits = lhead(h)
        p_hat = F.softmax(logits, dim=-1)
        nu = torch.tanh(mhead(h).view(-1, self.num_modes, self.act_dim))
        raw_sig = self.mdn_sigma_head(h)
        if self.diagonal_mdn:
            sigma = 0.05 + 0.45 * torch.sigmoid(raw_sig.view(-1, self.num_modes, self.act_dim))
        else:
            sigma = (0.05 + 0.45 * torch.sigmoid(raw_sig)).unsqueeze(-1)
        return logits, p_hat, nu, sigma

    def _residual_forward(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        if not self.shared_trunk:
            net = self.residual_actor_tgt if target else self.residual_actor
            return net(obs).view(-1, self.num_modes, self.act_dim)
        enc = self.shared_encoder_tgt if target else self.shared_encoder
        head = self.res_head_tgt if target else self.res_head
        return head(enc(obs)).view(-1, self.num_modes, self.act_dim)

    def current_lambda_tilde(self) -> float:
        return float(self.lambda_0 * float(self.q_std_ema.item()) + 1e-4)

    def current_lambda_tilde_tensor(self) -> torch.Tensor:
        return self.lambda_0 * self.q_std_ema + 1e-4

    def update_mdn(self, obs: torch.Tensor, act: torch.Tensor, log_info: bool = True) -> dict[str, float]:
        if self.mdn_frozen:
            return {"mdn_nll": 0.0, "eff_modes": float(self.num_modes), "min_sigma": 0.05} if log_info else {}
        if not self.shared_trunk:
            loss, info = self.mdn.nll_loss(obs, act, log_info=log_info)
        else:
            logits, p_hat, nu, sigma = self._mdn_forward(obs, target=False)
            log_p = F.log_softmax(logits, dim=-1)
            diff = act.unsqueeze(1) - nu
            if self.diagonal_mdn:
                log_gauss = -0.5 * (
                    math.log(2.0 * math.pi) + 2.0 * torch.log(sigma) + (diff * diff) / (sigma * sigma)
                ).sum(dim=-1)
            else:
                sig = sigma.squeeze(-1)
                sq_dist = (diff * diff).sum(dim=-1)
                d_a = float(self.act_dim)
                log_gauss = -0.5 * d_a * math.log(2.0 * math.pi) - d_a * torch.log(sig) - 0.5 * sq_dist / (sig * sig)
            loss = -torch.logsumexp(log_p + log_gauss, dim=-1).mean()
            if log_info:
                with torch.no_grad():
                    ent = -(p_hat * torch.log(p_hat.clamp_min(1e-12))).sum(dim=-1)
                    info = {"mdn_nll": float(loss.item()), "eff_modes": float(torch.exp(ent).mean().item()), "min_sigma": float(sigma.min().item())}
            else:
                info = {}
        self.opt_mdn.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_mdn.step()
        return info

    def compute_critic_loss(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        has_next: bool = True,
        log_info: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = obs.shape[0]
        K = self.num_modes
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
            with torch.no_grad():
                # Compute within-state spread over current heads for execution temperature calibration
                _, p_cur, nu_cur, _ = self._mdn_forward(obs, target=True)
                delta_cur = self._residual_forward(obs, target=True)
                mu_cur = (nu_cur + delta_cur).clamp(-1.0, 1.0)
                obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                q_cur_flat = self.critic_tgt.q_min(obs_rep, mu_cur.reshape(B * K, self.act_dim)).view(B, K)
                spread_t = within_state_q_spread(q_cur_flat, p_cur, dead_thresh=self.dead_p_mask).clamp_min(1e-3)
                if not self.ema_initialized:
                    self.q_std_ema.copy_(spread_t)
                    self.ema_initialized = True
                else:
                    self.q_std_ema.mul_(0.99).add_(0.01 * spread_t)
        else:
            with torch.no_grad():
                # Use EMA target MDN (P0-1b) for stationary Bellman target
                _, p_nxt, nu_nxt, _ = self._mdn_forward(nxt_obs, target=True)
                delta_nxt = self._residual_forward(nxt_obs, target=True)
                mu_nxt = (nu_nxt + delta_nxt).clamp(-1.0, 1.0)
                if self.policy_noise > 0.0:
                    eps = (torch.randn_like(mu_nxt) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                    mu_nxt = (mu_nxt + eps).clamp(-1.0, 1.0)

                if self.backup_mode == "one_sample":
                    k_idx = torch.multinomial(p_nxt.clamp_min(1e-8), num_samples=1).squeeze(-1)
                    mu_1 = mu_nxt[torch.arange(B, device=obs.device), k_idx]
                    nu_1 = nu_nxt[torch.arange(B, device=obs.device), k_idx]
                    q_nxt = self.critic_tgt.q_min(nxt_obs, mu_1)
                    if self.beta_c > 0.0:
                        q_nxt = q_nxt - self.beta_c * ((mu_1 - nu_1) ** 2).sum(dim=-1)
                    v_next = q_nxt
                else:
                    obs_rep = nxt_obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                    mu_flat = mu_nxt.reshape(B * K, self.act_dim)
                    q_flat = self.critic_tgt.q_min(obs_rep, mu_flat).view(B, K)
                    if self.beta_c > 0.0:
                        pen = ((mu_nxt - nu_nxt) ** 2).sum(dim=-1)
                        q_flat = q_flat - self.beta_c * pen
                    # P0-1a: Within-state multi-head spread (zero cross-state variance, pure GPU tensor EMA)
                    spread_t = within_state_q_spread(q_flat, p_nxt, dead_thresh=self.dead_p_mask).clamp_min(1e-3)
                    if not self.ema_initialized:
                        self.q_std_ema.copy_(spread_t)
                        self.ema_initialized = True
                    else:
                        self.q_std_ema.mul_(0.99).add_(0.01 * spread_t)
                    lam_tilde = self.lambda_0 * self.q_std_ema + 1e-4
                    if self.backup_mode == "hard_max":
                        alive = p_nxt > max(self.dead_p_mask, 1e-4)
                        q_masked = torch.where(alive, q_flat, torch.tensor(-1e9, device=obs.device, dtype=q_flat.dtype))
                        v_next = q_masked.max(dim=-1).values
                    else:
                        v_next, _ = support_weighted_lse(q_flat, p_nxt, lam_tilde, dead_thresh=self.dead_p_mask)

                    # O2O PEX-style online expansion heads compete via max(V_MB, Q_online)
                    if self.o2o_active and self.online_actor_tgt is not None:
                        J = self.num_online_heads
                        mu_on = torch.tanh(self.online_actor_tgt(nxt_obs).view(B, J, self.act_dim))
                        if self.policy_noise > 0.0:
                            eps_on = (torch.randn_like(mu_on) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                            mu_on = (mu_on + eps_on).clamp(-1.0, 1.0)
                        obs_on = nxt_obs.unsqueeze(1).expand(B, J, self.obs_dim).reshape(B * J, self.obs_dim)
                        q_on = self.critic_tgt.q_min(obs_on, mu_on.reshape(B * J, self.act_dim)).view(B, J)
                        v_next = torch.maximum(v_next, q_on.max(dim=-1).values)
                target = rew + self.gamma * (1.0 - done) * v_next
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if not log_info:
            return loss, {}
        return loss, {
            "critic_loss": float(loss.item()),
            "q_mean": float(q1.detach().mean().item()),
            "within_q_std_ema": float(self.q_std_ema.item()),
        }

    def compute_actor_loss(self, obs: torch.Tensor, log_info: bool = True) -> tuple[torch.Tensor, dict[str, float]]:
        B = obs.shape[0]
        K = self.num_modes
        with torch.no_grad():
            _, p_hat, nu, sigma = self._mdn_forward(obs, target=False)
        p_sg = p_hat.detach()
        nu_sg = nu.detach()
        sig_sg = sigma.detach()

        if self.head_weight_mode == "uniform":
            # Veto-1 steelman #1: Unweighted Basin-AC (uniform 1/K proximal residual)
            w_head = torch.full_like(p_sg, 1.0 / float(K))
        elif self.head_weight_mode == "hard_mask":
            # P0-1c: Hard support mask 1[p_hat >= dead_p_mask] — zero gradient for dead heads,
            # equal shared-trunk gradient for active minority modes (avoids 19x suppression)
            alive = (p_sg >= self.dead_p_mask).float()
            all_dead = alive.sum(dim=-1, keepdim=True) < 0.5
            max_idx = p_sg.argmax(dim=-1, keepdim=True)
            fallback = torch.zeros_like(alive).scatter_(-1, max_idx, 1.0)
            alive = torch.where(all_dead, fallback, alive)
            w_head = alive / alive.sum(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            # Soft occupancy weight sg(p_hat), optionally zeroing below dead_p_mask
            if self.dead_p_mask > 0.0:
                p_clean = torch.where(p_sg >= self.dead_p_mask, p_sg, torch.zeros_like(p_sg))
                s = p_clean.sum(dim=-1, keepdim=True)
                w_head = torch.where(s > 1e-12, p_clean / s.clamp_min(1e-12), p_sg)
            else:
                w_head = p_sg

        delta = self._residual_forward(obs, target=False)
        mu = (nu_sg + delta).clamp(-1.0, 1.0)  # [B, K, D]

        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        mu_flat = mu.reshape(B * K, self.act_dim)
        # P0-1c: Twin-Critic min(Q1, Q2) in actor objective
        q_val = self.critic.q_min(obs_rep, mu_flat).view(B, K)  # [B, K]

        s_q = q_val.detach().abs().mean().clamp_min(1e-2)
        if self.mahalanobis_prox:
            # Local Gaussian log-density / Mahalanobis trust region: 0.5 * sum_j ((mu-nu)/sigma)^2
            prox = (0.5 * ((mu - nu_sg) / sig_sg.clamp_min(0.05)) ** 2).sum(dim=-1)  # [B, K]
        else:
            prox = ((mu - nu_sg) ** 2).sum(dim=-1)  # [B, K]
        per_head = -q_val / s_q + self.beta * prox
        loss = (w_head * per_head).sum(dim=-1).mean()
        if not log_info:
            return loss, {}
        return loss, {
            "actor_loss": float(loss.item()),
            "mean_delta_norm": float(delta.detach().norm(dim=-1).mean().item()),
        }

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
        log_info: bool = True,
    ) -> dict[str, float]:
        info = self.update_mdn(obs, act, log_info=log_info)
        c_loss, c_info = self.compute_critic_loss(obs, act, rew, nxt_obs, done, has_next=has_next, log_info=log_info)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()
        if log_info:
            info.update(c_info)

        if self.update_critic_tgt_every_step:
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                if not self.shared_trunk and self.mdn_tgt is not None and not self.mdn_frozen:
                    for p, pt in zip(self.mdn.parameters(), self.mdn_tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        if update_actor:
            a_loss, a_info = self.compute_actor_loss(obs, log_info=log_info)
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()
            if log_info:
                info.update(a_info)

            # Optional PEX-style online expansion head update during O2O (and offline warm-start BC)
            if self.online_actor is not None and self.opt_online is not None:
                B = obs.shape[0]
                J = self.num_online_heads
                with torch.no_grad():
                    K = self.num_modes
                    _, p_h, nu_h, _ = self._mdn_forward(obs, target=False)
                    mu_h = (nu_h + self._residual_forward(obs, target=False)).clamp(-1.0, 1.0)
                    obs_k = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                    q_k = self.critic.q_min(obs_k, mu_h.reshape(B * K, self.act_dim)).view(B, K)
                    sc = q_k - self.current_lambda_tilde_tensor() * torch.log(1.0 / (p_h + 1e-12))
                    if self.dead_p_mask > 0.0:
                        sc = torch.where(p_h >= self.dead_p_mask, sc, torch.tensor(-1e9, device=obs.device, dtype=sc.dtype))
                    top_idx = sc.topk(min(J, K), dim=-1).indices  # [B, min(J,K)]
                    if J > K:
                        top_idx = top_idx.repeat(1, (J + K - 1) // K)[:, :J]
                    tgt_on = mu_h.gather(1, top_idx.unsqueeze(-1).expand(B, J, self.act_dim))
                mu_on = torch.tanh(self.online_actor(obs).view(B, J, self.act_dim))
                if self.o2o_active:
                    obs_on = obs.unsqueeze(1).expand(B, J, self.obs_dim).reshape(B * J, self.obs_dim)
                    q_on = self.critic.q_min(obs_on, mu_on.reshape(B * J, self.act_dim)).view(B, J)
                    s_q = q_on.detach().abs().mean().clamp_min(1e-2)
                    # Loose trust-region (0.20*beta) prevents step-500k OOD critic blowup on offline-heavy buffer
                    # while letting PEX online heads expand beyond frozen offline MDN basins.
                    prox_on = ((mu_on - tgt_on) ** 2).sum(dim=-1)
                    on_loss = (-q_on / s_q + (0.20 * self.beta) * prox_on).mean()
                else:
                    # Offline warm-start: softly align PEX heads to best offline modes (zero OOD shock at step 500k)
                    on_loss = F.mse_loss(mu_on, tgt_on)
                self.opt_online.zero_grad(set_to_none=True)
                on_loss.backward()
                self.opt_online.step()

            # Optional lightweight mode-selector distillation for fast inference
            if self.mode_selector is not None and self.opt_selector is not None:
                with torch.no_grad():
                    B = obs.shape[0]
                    K = self.num_modes
                    _, p_hat, nu, _ = self._mdn_forward(obs, target=False)
                    mu = (nu + self._residual_forward(obs, target=False)).clamp(-1.0, 1.0)
                    obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                    q_min = self.critic.q_min(obs_rep, mu.reshape(B * K, self.act_dim)).view(B, K)
                    lam_t = self.current_lambda_tilde()
                    score = q_min - lam_t * torch.log(1.0 / (p_hat + 1e-12))
                    if self.dead_p_mask > 0.0:
                        score = torch.where(p_hat >= self.dead_p_mask, score, torch.tensor(-1e9, device=obs.device, dtype=score.dtype))
                    target_k = score.argmax(dim=-1)
                sel_loss = F.cross_entropy(self.mode_selector(obs), target_k)
                self.opt_selector.zero_grad(set_to_none=True)
                sel_loss.backward()
                self.opt_selector.step()

            with torch.no_grad():
                if not self.update_critic_tgt_every_step:
                    for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                if not self.shared_trunk:
                    for p, pt in zip(self.residual_actor.parameters(), self.residual_actor_tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                    if not self.update_critic_tgt_every_step and self.mdn_tgt is not None and not self.mdn_frozen:
                        for p, pt in zip(self.mdn.parameters(), self.mdn_tgt.parameters()):
                            pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                else:
                    for mod, mod_t in (
                        (self.shared_encoder, self.shared_encoder_tgt),
                        (self.mdn_logit_head, self.mdn_logit_head_tgt),
                        (self.mdn_mean_head, self.mdn_mean_head_tgt),
                        (self.res_head, self.res_head_tgt),
                    ):
                        for p, pt in zip(mod.parameters(), mod_t.parameters()):
                            pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                if self.o2o_active and self.online_actor is not None and self.online_actor_tgt is not None:
                    for p, pt in zip(self.online_actor.parameters(), self.online_actor_tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor, explore_o2o: bool = False, explore_std: float = 0.1) -> torch.Tensor:
        """Deterministic evaluation (or O2O Boltzmann exploration)."""
        B = obs.shape[0]
        K = self.num_modes
        _, p_hat, nu, _ = self._mdn_forward(obs, target=False)
        delta = self._residual_forward(obs, target=False)
        mu = (nu + delta).clamp(-1.0, 1.0)
        if self.mode_selector is not None and not explore_o2o and not (self.o2o_active and self.online_actor is not None):
            k_star = self.mode_selector(obs).argmax(dim=-1)
            return mu[torch.arange(B, device=obs.device), k_star]

        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        q_min = self.critic.q_min(obs_rep, mu.reshape(B * K, self.act_dim)).view(B, K)
        lam_tilde = self.current_lambda_tilde()
        score = q_min - lam_tilde * torch.log(1.0 / (p_hat + 1e-12))
        if self.dead_p_mask > 0.0:
            score = torch.where(p_hat >= self.dead_p_mask, score, torch.tensor(-1e9, device=obs.device, dtype=score.dtype))

        if self.o2o_active and self.online_actor is not None:
            J = self.num_online_heads
            mu_on = torch.tanh(self.online_actor(obs).view(B, J, self.act_dim))
            obs_on = obs.unsqueeze(1).expand(B, J, self.obs_dim).reshape(B * J, self.obs_dim)
            q_on = self.critic.q_min(obs_on, mu_on.reshape(B * J, self.act_dim)).view(B, J)
            all_mu = torch.cat([mu, mu_on], dim=1)  # [B, K+J, D]
            all_score = torch.cat([score, q_on], dim=1)  # [B, K+J]
            if explore_o2o:
                probs = F.softmax((all_score - all_score.max(dim=-1, keepdim=True).values) / max(lam_tilde, 1e-3), dim=-1)
                k_sel = torch.multinomial(probs, num_samples=1).squeeze(-1)
                a = all_mu[torch.arange(B, device=obs.device), k_sel]
                return (a + torch.randn_like(a) * explore_std).clamp(-1.0, 1.0)
            k_star = all_score.argmax(dim=-1)
            return all_mu[torch.arange(B, device=obs.device), k_star]

        if explore_o2o:
            _, w_post = support_weighted_lse(q_min, p_hat, lam_tilde, dead_thresh=self.dead_p_mask)
            k_sel = torch.multinomial(w_post.clamp_min(1e-8), num_samples=1).squeeze(-1)
            a = mu[torch.arange(B, device=obs.device), k_sel]
            return (a + torch.randn_like(a) * explore_std).clamp(-1.0, 1.0)

        k_star = score.argmax(dim=-1)
        return mu[torch.arange(B, device=obs.device), k_star]


class ReBRACAgent(nn.Module):
    """Unimodal ReBRAC (H=512 baseline, or H=1536/2048 Equal-WallClock, or Best-of-K Noise)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 512,
        beta: float = 2.0,
        beta_c: float = 0.0,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
        policy_noise: float = 0.05,
        noise_clip: float = 0.15,
        best_of_k_noise: int = 1,
        best_of_k_std: float = 0.25,
        actor_layer_norm: bool = True,
        use_q_min_in_actor: bool = False,
        update_critic_tgt_every_step: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.beta = float(beta)
        self.beta_c = float(beta_c)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.best_of_k_noise = int(best_of_k_noise)
        self.best_of_k_std = float(best_of_k_std)
        self.use_q_min_in_actor = bool(use_q_min_in_actor)
        self.update_critic_tgt_every_step = bool(update_critic_tgt_every_step)

        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.actor = build_mlp(obs_dim, act_dim, hidden=hidden, depth=4, layer_norm=actor_layer_norm)
        self.actor_tgt = copy.deepcopy(self.actor)
        for p in self.actor_tgt.parameters():
            p.requires_grad_(False)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
        nxt_act: torch.Tensor | None = None,
        log_info: bool = True,
    ) -> dict[str, float]:
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                a_nxt = torch.tanh(self.actor_tgt(nxt_obs))
                if self.policy_noise > 0.0:
                    eps = (torch.randn_like(a_nxt) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                    a_nxt = (a_nxt + eps).clamp(-1.0, 1.0)
                q_nxt = self.critic_tgt.q_min(nxt_obs, a_nxt)
                if self.beta_c > 0.0 and nxt_act is not None:
                    q_nxt = q_nxt - self.beta_c * ((a_nxt - nxt_act) ** 2).sum(dim=-1)
                target = rew + self.gamma * (1.0 - done) * q_nxt
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        if self.update_critic_tgt_every_step:
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        info = {"critic_loss": float(c_loss.item()), "q_mean": float(q1.detach().mean().item())} if log_info else {}
        if update_actor:
            pi = torch.tanh(self.actor(obs))
            q_val = self.critic.q_min(obs, pi) if self.use_q_min_in_actor else self.critic.q1_only(obs, pi)
            s_q = q_val.detach().abs().mean().clamp_min(1e-2)
            bc_loss = ((pi - act) ** 2).sum(dim=-1)
            a_loss = (-q_val / s_q + self.beta * bc_loss).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()
            if log_info:
                info["actor_loss"] = float(a_loss.item())
            with torch.no_grad():
                if not self.update_critic_tgt_every_step:
                    for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, pt in zip(self.actor.parameters(), self.actor_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor, explore_o2o: bool = False, explore_std: float = 0.1) -> torch.Tensor:
        pi = torch.tanh(self.actor(obs))
        if explore_o2o:
            return (pi + torch.randn_like(pi) * explore_std).clamp(-1.0, 1.0)
        if self.best_of_k_noise <= 1:
            return pi
        B = obs.shape[0]
        K = self.best_of_k_noise
        cands = pi.unsqueeze(1).expand(B, K, self.act_dim).clone()
        noise = torch.randn(B, K - 1, self.act_dim, device=obs.device) * self.best_of_k_std
        cands[:, 1:, :] = (cands[:, 1:, :] + noise).clamp(-1.0, 1.0)
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        q_min = self.critic.q_min(obs_rep, cands.reshape(B * K, self.act_dim)).view(B, K)
        best = q_min.argmax(dim=-1)
        return cands[torch.arange(B, device=obs.device), best]


class GMMBCArgmaxQAgent(nn.Module):
    """Veto1b: 5-line GMM-BC + argmax_k Q (K=8 parametric EMaQ/IDQL, zero dQ/da)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 512,
        mdn_hidden: int = 256,
        lambda_0: float = 0.25,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
        update_critic_tgt_every_step: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.lambda_0 = float(lambda_0)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.update_critic_tgt_every_step = bool(update_critic_tgt_every_step)
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.mdn = DecoupledMDN(obs_dim, act_dim, num_modes=num_modes, hidden=mdn_hidden, depth=3)
        self.mdn_tgt = copy.deepcopy(self.mdn)
        for p in self.mdn_tgt.parameters():
            p.requires_grad_(False)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_mdn = torch.optim.Adam(self.mdn.parameters(), lr=lr)
        self.register_buffer("q_std_ema", torch.tensor(1.0, dtype=torch.float32))
        self.ema_initialized = False

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
        log_info: bool = True,
    ) -> dict[str, float]:
        m_loss, info = self.mdn.nll_loss(obs, act, log_info=log_info)
        self.opt_mdn.zero_grad(set_to_none=True)
        m_loss.backward()
        self.opt_mdn.step()

        B = obs.shape[0]
        K = self.num_modes
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                mdn_ref = self.mdn_tgt if self.update_critic_tgt_every_step else self.mdn
                _, p_nxt, nu_nxt, _ = mdn_ref(nxt_obs)
                obs_rep = nxt_obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                q_flat = self.critic_tgt.q_min(obs_rep, nu_nxt.reshape(B * K, self.act_dim)).view(B, K)
                q_std_t = within_state_q_spread(q_flat, p_nxt, dead_thresh=1e-3).clamp_min(1e-3)
                if not self.ema_initialized:
                    self.q_std_ema.copy_(q_std_t)
                    self.ema_initialized = True
                else:
                    self.q_std_ema.mul_(0.99).add_(0.01 * q_std_t)
                v_next, _ = support_weighted_lse(q_flat, p_nxt, self.lambda_0 * self.q_std_ema + 1e-4, dead_thresh=1e-3)
                target = rew + self.gamma * (1.0 - done) * v_next
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()
        if update_actor or self.update_critic_tgt_every_step:
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, pt in zip(self.mdn.parameters(), self.mdn_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        if log_info:
            info["critic_loss"] = float(c_loss.item())
            info["q_mean"] = float(q1.detach().mean().item())
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        _, p_hat, nu, _ = self.mdn(obs)
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        q_min = self.critic.q_min(obs_rep, nu.reshape(B * K, self.act_dim)).view(B, K)
        lam_tilde = float(self.lambda_0 * float(self.q_std_ema.item()) + 1e-4)
        score = q_min - lam_tilde * torch.log(1.0 / (p_hat + 1e-12))
        k_star = score.argmax(dim=-1)
        return nu[torch.arange(B, device=obs.device), k_star]


class CFPIGMMAgent(GMMBCArgmaxQAgent):
    """Veto1c: CFPI-GMM (Li et al., ICML 2023, arXiv:2211.15956).

    Explicit 1-step first-order Taylor shift around GMM centers:
        mu_k = clip(nu_k + step_scale * sigma_k^2 * grad_a Q(s, nu_k), -1, 1)
    Requires inference-time autograd through Q and can overshoot high-curvature peaks.
    """

    def __init__(self, *args: Any, cfpi_beta: float = 0.08, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.cfpi_beta = float(cfpi_beta)

    def select_action(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        with torch.no_grad():
            _, p_hat, nu, sigma = self.mdn(obs)
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        nu_flat = nu.reshape(B * K, self.act_dim).detach().requires_grad_(True)
        q_flat = self.critic.q_min(obs_rep, nu_flat)
        grad_a = torch.autograd.grad(q_flat.sum(), nu_flat, create_graph=False)[0].view(B, K, self.act_dim)
        with torch.no_grad():
            s_q = q_flat.detach().abs().mean().clamp_min(1e-2)
            # Explicit 1-step forward-Euler shift scaled by covariance sigma_k^2 / (beta * s_Q)
            sig_sq = (sigma ** 2) if sigma.ndim == 3 else (sigma.unsqueeze(-1) ** 2)
            step = sig_sq / (self.cfpi_beta * s_q) * grad_a
            mu = (nu + step).clamp(-1.0, 1.0)
            q_shifted = self.critic.q_min(obs_rep, mu.reshape(B * K, self.act_dim)).view(B, K)
            lam_tilde = float(self.lambda_0 * float(self.q_std_ema.item()) + 1e-4)
            score = q_shifted - lam_tilde * torch.log(1.0 / (p_hat + 1e-12))
            k_star = score.argmax(dim=-1)
            return mu[torch.arange(B, device=obs.device), k_star]


class IQLMDNBestOfKAgent(nn.Module):
    """P0-3 Fatal Veto-1 Steelman #2: IQL Expectile Critic + Pure-MLE Diagonal MDN Best-of-K.

    Isolates multi-head residual ascent vs upper-expectile critic (IDQL/IQL family, 0 residual actor).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 512,
        mdn_hidden: int = 256,
        expectile: float = 0.7,
        lambda_0: float = 0.25,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
        update_critic_tgt_every_step: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.expectile = float(expectile)
        self.lambda_0 = float(lambda_0)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.update_critic_tgt_every_step = bool(update_critic_tgt_every_step)
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.v_net = build_mlp(obs_dim, 1, hidden=hidden, depth=4, layer_norm=True)
        self.mdn = DecoupledMDN(obs_dim, act_dim, num_modes=num_modes, hidden=mdn_hidden, depth=3, diagonal=True)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_v = torch.optim.Adam(self.v_net.parameters(), lr=lr)
        self.opt_mdn = torch.optim.Adam(self.mdn.parameters(), lr=lr)
        self.register_buffer("q_std_ema", torch.tensor(1.0, dtype=torch.float32))
        self.ema_initialized = False

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
        log_info: bool = True,
    ) -> dict[str, float]:
        m_loss, info = self.mdn.nll_loss(obs, act, log_info=log_info)
        self.opt_mdn.zero_grad(set_to_none=True)
        m_loss.backward()
        self.opt_mdn.step()

        # Expectile V(s) update
        with torch.no_grad():
            q_ref = self.critic_tgt.q_min(obs, act)
        v_pred = self.v_net(obs).squeeze(-1)
        diff = q_ref - v_pred
        weight = torch.where(diff > 0.0, self.expectile, 1.0 - self.expectile)
        v_loss = (weight * (diff ** 2)).mean()
        self.opt_v.zero_grad(set_to_none=True)
        v_loss.backward()
        self.opt_v.step()

        # Q(s,a) TD update against V(s')
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                v_nxt = self.v_net(nxt_obs).squeeze(-1)
                target = rew + self.gamma * (1.0 - done) * v_nxt
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        if update_actor or self.update_critic_tgt_every_step:
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                if update_actor:
                    B, K = obs.shape[0], self.num_modes
                    _, p_hat, nu, _ = self.mdn(obs)
                    obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                    q_k = self.critic_tgt.q_min(obs_rep, nu.reshape(B * K, self.act_dim)).view(B, K)
                    spread_t = within_state_q_spread(q_k, p_hat, dead_thresh=1e-3).clamp_min(1e-3)
                    if not self.ema_initialized:
                        self.q_std_ema.copy_(spread_t)
                        self.ema_initialized = True
                    else:
                        self.q_std_ema.mul_(0.99).add_(0.01 * spread_t)
        if log_info:
            info["critic_loss"] = float(c_loss.item())
            info["v_loss"] = float(v_loss.item())
            info["q_mean"] = float(q1.detach().mean().item())
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor, explore_o2o: bool = False, explore_std: float = 0.1) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        _, p_hat, nu, _ = self.mdn(obs)
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        q_min = self.critic.q_min(obs_rep, nu.reshape(B * K, self.act_dim)).view(B, K)
        lam_tilde = float(self.lambda_0 * float(self.q_std_ema.item()) + 1e-4)
        if explore_o2o:
            _, w_post = support_weighted_lse(q_min, p_hat, lam_tilde, dead_thresh=1e-3)
            k_sel = torch.multinomial(w_post.clamp_min(1e-8), num_samples=1).squeeze(-1)
            a = nu[torch.arange(B, device=obs.device), k_sel]
            return (a + torch.randn_like(a) * explore_std).clamp(-1.0, 1.0)
        score = q_min - lam_tilde * torch.log(1.0 / (p_hat + 1e-12))
        score = torch.where(p_hat >= 1e-3, score, torch.tensor(-1e9, device=obs.device, dtype=score.dtype))
        k_star = score.argmax(dim=-1)
        return nu[torch.arange(B, device=obs.device), k_star]


class MDN2StepProxGradAgent(GMMBCArgmaxQAgent):
    """P0-3 Fatal Veto-1 Steelman #4: Pure-MLE Diagonal MDN + 2-Step Clipped Proximal Gradient.

    Zero residual actor parameters! Performs 2 explicit clipped proximal gradient steps
    a^{(t+1)} = clip(a^{(t)} + eta * (grad_a Q_min / s_Q - 2*beta*(a^{(t)} - nu_k)), -1, 1)
    at inference time (incurring 2x inference autograd passes) to isolate amortized residual heads.
    """

    def __init__(self, *args: Any, beta: float = 0.6, prox_steps: int = 2, prox_eta: float = 0.15, max_step_norm: float = 0.20, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.beta = float(beta)
        self.prox_steps = int(prox_steps)
        self.prox_eta = float(prox_eta)
        self.max_step_norm = float(max_step_norm)

    def select_action(self, obs: torch.Tensor, explore_o2o: bool = False, explore_std: float = 0.1) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        with torch.no_grad():
            _, p_hat, nu, _ = self.mdn(obs)
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        nu_flat = nu.reshape(B * K, self.act_dim).detach()
        a_cur = nu_flat.clone()
        for _ in range(self.prox_steps):
            a_req = a_cur.detach().requires_grad_(True)
            q_flat = self.critic.q_min(obs_rep, a_req)
            grad_a = torch.autograd.grad(q_flat.sum(), a_req, create_graph=False)[0]
            with torch.no_grad():
                s_q = q_flat.detach().abs().mean().clamp_min(1e-2)
                g_prox = grad_a / s_q - 2.0 * self.beta * (a_cur - nu_flat)
                step = self.prox_eta * g_prox
                # Clipped proximal step (prevents catastrophic high-curvature explosion)
                step_norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                scale = (self.max_step_norm / step_norm).clamp_max(1.0)
                a_cur = (a_cur + step * scale).clamp(-1.0, 1.0)
        with torch.no_grad():
            q_final = self.critic.q_min(obs_rep, a_cur).view(B, K)
            lam_tilde = float(self.lambda_0 * float(self.q_std_ema.item()) + 1e-4)
            if explore_o2o:
                _, w_post = support_weighted_lse(q_final, p_hat, lam_tilde, dead_thresh=1e-3)
                k_sel = torch.multinomial(w_post.clamp_min(1e-8), num_samples=1).squeeze(-1)
                a = a_cur.view(B, K, self.act_dim)[torch.arange(B, device=obs.device), k_sel]
                return (a + torch.randn_like(a) * explore_std).clamp(-1.0, 1.0)
            score = q_final - lam_tilde * torch.log(1.0 / (p_hat + 1e-12))
            score = torch.where(p_hat >= 1e-3, score, torch.tensor(-1e9, device=obs.device, dtype=score.dtype))
            k_star = score.argmax(dim=-1)
            return a_cur.view(B, K, self.act_dim)[torch.arange(B, device=obs.device), k_star]


class RLPDAgent(nn.Module):
    """P0-3 Fatal Veto-1 Steelman #3: RLPD (Ball et al., ICML 2023) for O2O fine-tuning.

    LayerNorm twin-critic SAC with automatic entropy temperature, designed for 50/50
    offline+online batch mixing in Stage-0b O2O.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 512,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
        actor_layer_norm: bool = True,
        target_entropy_mult: float = 1.0,
        backup_entropy: bool = True,
        q_actor_agg: str = "min",
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.target_entropy = -float(target_entropy_mult) * float(act_dim)
        self.backup_entropy = bool(backup_entropy)
        self.q_actor_agg = q_actor_agg
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.actor = build_mlp(obs_dim, 2 * act_dim, hidden=hidden, depth=4, layer_norm=actor_layer_norm)
        self.log_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)

    def _sample_action(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.actor(obs)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        std = torch.exp(log_std)
        if deterministic:
            return torch.tanh(mean), torch.zeros(obs.shape[0], device=obs.device)
        eps = torch.randn_like(mean)
        raw = mean + std * eps
        act = torch.tanh(raw)
        # Joint Gaussian log-prob summed over action dims (G20 compliant)
        log_prob = (
            -0.5 * (((raw - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
            - torch.log((1.0 - act * act).clamp_min(1e-6))
        ).sum(dim=-1)
        return act, log_prob

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
        log_info: bool = True,
    ) -> dict[str, float]:
        alpha = self.log_alpha.exp().detach()
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                a_nxt, lp_nxt = self._sample_action(nxt_obs, deterministic=False)
                q_nxt = self.critic_tgt.q_min(nxt_obs, a_nxt)
                if self.backup_entropy:
                    q_nxt = q_nxt - alpha * lp_nxt
                target = rew + self.gamma * (1.0 - done) * q_nxt
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        info = {"critic_loss": float(c_loss.item()), "q_mean": float(q1.detach().mean().item())} if log_info else {}
        if update_actor:
            a_pi, lp_pi = self._sample_action(obs, deterministic=False)
            if self.q_actor_agg == "mean":
                q1_pi, q2_pi = self.critic(obs, a_pi)
                q_pi = 0.5 * (q1_pi + q2_pi)
            else:
                q_pi = self.critic.q_min(obs, a_pi)
            a_loss = (alpha * lp_pi - q_pi).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()

            alpha_loss = -(self.log_alpha * (lp_pi.detach() + self.target_entropy)).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.opt_alpha.step()
            if log_info:
                info["actor_loss"] = float(a_loss.item())
                info["alpha"] = float(self.log_alpha.exp().item())
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        a, _ = self._sample_action(obs, deterministic=deterministic)
        return a


class NaiveMoGReBRACAgent(nn.Module):
    """Veto1d: Naive MoG-ReBRAC (coupled Q-gradients into MDN weights and centers)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 512,
        beta: float = 2.0,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.beta = float(beta)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.mdn = DecoupledMDN(obs_dim, act_dim, num_modes=num_modes, hidden=hidden, depth=4)
        self.mdn_tgt = copy.deepcopy(self.mdn)
        for p in self.mdn_tgt.parameters():
            p.requires_grad_(False)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_actor = torch.optim.Adam(self.mdn.parameters(), lr=lr)

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
    ) -> dict[str, float]:
        B = obs.shape[0]
        K = self.num_modes
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                _, p_nxt, nu_nxt, _ = self.mdn_tgt(nxt_obs)
                obs_rep = nxt_obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                q_flat = self.critic_tgt.q_min(obs_rep, nu_nxt.reshape(B * K, self.act_dim)).view(B, K)
                v_next = (p_nxt * q_flat).sum(dim=-1)
                target = rew + self.gamma * (1.0 - done) * v_next
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        info = {"critic_loss": float(c_loss.item())}
        if update_actor:
            # Jointly optimize MDN weights & centers with Q-ascent + NLL (Responsibility Hijacking)
            nll, m_info = self.mdn.nll_loss(obs, act)
            _, p_hat, nu, _ = self.mdn(obs)
            obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
            q_val = self.critic.q1_only(obs_rep, nu.reshape(B * K, self.act_dim)).view(B, K)
            s_q = q_val.detach().abs().mean().clamp_min(1e-2)
            q_obj = -(p_hat * q_val).sum(dim=-1).mean() / s_q
            a_loss = q_obj + self.beta * 0.25 * nll
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()
            info.update(m_info)
            info["actor_loss"] = float(a_loss.item())
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, pt in zip(self.mdn.parameters(), self.mdn_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        _, p_hat, nu, _ = self.mdn(obs)
        k_star = p_hat.argmax(dim=-1)
        return nu[torch.arange(B, device=obs.device), k_star]


class GEMAgent(nn.Module):
    """Veto1e: GEM (Wang et al., Mar 2026, arXiv:2603.23232).

    Critic-guided Q-weighted EM on GMM + behavior-normalized LCB candidate reranking
    (no decoupled residual heads, no LSE multi-basin Bellman backup).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 512,
        temp: float = 1.0,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.temp = float(temp)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.mdn = DecoupledMDN(obs_dim, act_dim, num_modes=num_modes, hidden=hidden, depth=4)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_mdn = torch.optim.Adam(self.mdn.parameters(), lr=lr)

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
    ) -> dict[str, float]:
        B = obs.shape[0]
        K = self.num_modes
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                _, p_nxt, nu_nxt, _ = self.mdn(nxt_obs)
                obs_rep = nxt_obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                q_flat = self.critic_tgt.q_min(obs_rep, nu_nxt.reshape(B * K, self.act_dim)).view(B, K)
                k_idx = torch.multinomial(p_nxt.clamp_min(1e-8), num_samples=1).squeeze(-1)
                v_next = q_flat[torch.arange(B, device=obs.device), k_idx]
                target = rew + self.gamma * (1.0 - done) * v_next
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        # Critic-guided Q-weighted EM update on GMM
        with torch.no_grad():
            q_data = self.critic.q_min(obs, act)
            adv = q_data - q_data.mean()
            w_em = torch.exp((adv / (q_data.std().clamp_min(1e-2) * self.temp)).clamp(-5.0, 5.0))
            w_em = w_em / w_em.mean().clamp_min(1e-6)
        logits, p_hat, nu, sigma = self.mdn(obs)
        log_p = F.log_softmax(logits, dim=-1)
        diff = act.unsqueeze(1) - nu
        log_gauss = -0.5 * (
            math.log(2.0 * math.pi) + 2.0 * torch.log(sigma) + (diff * diff) / (sigma * sigma)
        ).sum(dim=-1)
        nll_per = -torch.logsumexp(log_p + log_gauss, dim=-1)
        m_loss = (w_em * nll_per).mean()
        self.opt_mdn.zero_grad(set_to_none=True)
        m_loss.backward()
        self.opt_mdn.step()

        if update_actor:
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        with torch.no_grad():
            ent = -(p_hat * torch.log(p_hat.clamp_min(1e-12))).sum(dim=-1)
        return {"critic_loss": float(c_loss.item()), "mdn_nll": float(m_loss.item()), "eff_modes": float(torch.exp(ent).mean().item())}

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        _, p_hat, nu, _ = self.mdn(obs)
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        q1, q2 = self.critic(obs_rep, nu.reshape(B * K, self.act_dim))
        q_lcb = torch.minimum(q1, q2).view(B, K)
        # Behavior-normalized candidate reranking
        score = q_lcb + 0.1 * torch.log(p_hat.clamp_min(1e-8))
        k_star = score.argmax(dim=-1)
        return nu[torch.arange(B, device=obs.device), k_star]


class LOMAgent(nn.Module):
    """Veto1f: LOM (Wang et al., ICLR 2025, arXiv:2412.03258) — single highest-return mode weighted imitation."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 512,
        temp: float = 0.3,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.temp = float(temp)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.actor = build_mlp(obs_dim, act_dim, hidden=hidden, depth=4, layer_norm=True)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
    ) -> dict[str, float]:
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                a_nxt = torch.tanh(self.actor(nxt_obs))
                q_nxt = self.critic_tgt.q_min(nxt_obs, a_nxt)
                target = rew + self.gamma * (1.0 - done) * q_nxt
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        info = {"critic_loss": float(c_loss.item())}
        if update_actor:
            with torch.no_grad():
                q_data = self.critic.q_min(obs, act)
                adv = (q_data - q_data.mean()) / q_data.std().clamp_min(1e-2)
                w = torch.exp((adv / self.temp).clamp(-5.0, 5.0))
                w = w / w.mean().clamp_min(1e-6)
            pi = torch.tanh(self.actor(obs))
            a_loss = (w * ((pi - act) ** 2).sum(dim=-1)).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()
            info["actor_loss"] = float(a_loss.item())
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))


class UnweightedWTAReBRACAgent(nn.Module):
    """Veto1g: Unweighted WTA-ReBRAC (tests Inverse-Occupancy 1/p_k OOD Runaway).

    Behavior anchor loss only applies to the closest winning head (scaling as occupancy p_k),
    while Q-ascent is averaged uniformly 1/K across all K heads -> starved heads get 1/(beta*p_k)
    effective OOD displacement and poison max_k Q backups & selection.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        hidden: int = 512,
        beta: float = 2.0,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_modes = num_modes
        self.beta = float(beta)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.actor = build_mlp(obs_dim, num_modes * act_dim, hidden=hidden, depth=4, layer_norm=True)
        with torch.no_grad():
            init_c = torch.empty(num_modes, act_dim).uniform_(-0.6, 0.6)
            self.actor[-1].bias.copy_(torch.atanh(init_c).reshape(-1))
        self.actor_tgt = copy.deepcopy(self.actor)
        for p in self.actor_tgt.parameters():
            p.requires_grad_(False)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
    ) -> dict[str, float]:
        B = obs.shape[0]
        K = self.num_modes
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                mu_nxt = torch.tanh(self.actor_tgt(nxt_obs).view(B, K, self.act_dim))
                obs_rep = nxt_obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
                q_flat = self.critic_tgt.q_min(obs_rep, mu_nxt.reshape(B * K, self.act_dim)).view(B, K)
                v_next = q_flat.max(dim=-1).values
                target = rew + self.gamma * (1.0 - done) * v_next
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        info = {"critic_loss": float(c_loss.item())}
        if update_actor:
            mu = torch.tanh(self.actor(obs).view(B, K, self.act_dim))  # [B, K, D]
            # Winner-Take-All BC anchor (scales with occupancy p_k)
            sq_dist = ((mu - act.unsqueeze(1)) ** 2).sum(dim=-1)  # [B, K]
            bc_wta = sq_dist.min(dim=-1).values  # [B]
            # Uniform 1/K Q-ascent across all heads
            obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
            q_val = self.critic.q1_only(obs_rep, mu.reshape(B * K, self.act_dim)).view(B, K)
            s_q = q_val.detach().abs().mean().clamp_min(1e-2)
            a_loss = (-q_val.mean(dim=-1) / s_q + self.beta * bc_wta).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()
            info["actor_loss"] = float(a_loss.item())
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, pt in zip(self.actor.parameters(), self.actor_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        K = self.num_modes
        mu = torch.tanh(self.actor(obs).view(B, K, self.act_dim))
        obs_rep = obs.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        q_min = self.critic.q_min(obs_rep, mu.reshape(B * K, self.act_dim)).view(B, K)
        k_star = q_min.argmax(dim=-1)
        return mu[torch.arange(B, device=obs.device), k_star]


class FQLAgent(nn.Module):
    """Reference FQL (Park et al., ICML 2025, arXiv:2502.02538):
    10-step Euler ODE flow-matching BC teacher + 1-step distilled student actor + 1-sample TD backup.
    Supports optional symmetric O2O PEX online expansion heads (`num_online_heads > 0`) for
    strictly matched attribution against Basin-AC's O2O PEX expansion heads.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 512,
        alpha: float = 10.0,
        flow_steps: int = 10,
        lr: float = 3e-4,
        tau: float = 0.005,
        gamma: float = 0.99,
        q_agg: str = "min",
        normalize_q_loss: bool = True,
        actor_layer_norm: bool = True,
        distill_reduce: str = "sum",
        num_online_heads: int = 0,
        pex_beta: float = 1.0,
        policy_noise: float = 0.1,
        noise_clip: float = 0.25,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.alpha = float(alpha)
        self.flow_steps = int(flow_steps)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.q_agg = q_agg
        self.normalize_q_loss = bool(normalize_q_loss)
        self.distill_reduce = distill_reduce
        self.num_online_heads = int(num_online_heads)
        self.pex_beta = float(pex_beta)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.o2o_active = False

        self.critic = TwinCritic(obs_dim, act_dim, hidden=hidden, depth=4)
        self.critic_tgt = copy.deepcopy(self.critic)
        for p in self.critic_tgt.parameters():
            p.requires_grad_(False)
        self.bc_flow = build_mlp(obs_dim + act_dim + 1, act_dim, hidden=hidden, depth=4, layer_norm=actor_layer_norm)
        self.actor = build_mlp(obs_dim + act_dim, act_dim, hidden=hidden, depth=4, layer_norm=actor_layer_norm)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_bc = torch.optim.Adam(self.bc_flow.parameters(), lr=lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)

        if self.num_online_heads > 0:
            self.online_actor = build_mlp(obs_dim, self.num_online_heads * act_dim, hidden=hidden, depth=4, layer_norm=True)
            self.online_actor_tgt = copy.deepcopy(self.online_actor)
            for p in self.online_actor_tgt.parameters():
                p.requires_grad_(False)
            self.opt_online = torch.optim.Adam(self.online_actor.parameters(), lr=lr)
        else:
            self.online_actor = None
            self.online_actor_tgt = None
            self.opt_online = None

    def enter_o2o_phase(self) -> None:
        """Activate symmetric PEX online expansion heads upon O2O transition."""
        self.o2o_active = True
        if self.online_actor is not None and self.online_actor_tgt is not None:
            self.online_actor_tgt.load_state_dict(self.online_actor.state_dict())

    @torch.no_grad()
    def sample_bc_flow(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x = z.clone()
        dt = 1.0 / float(self.flow_steps)
        B = obs.shape[0]
        for i in range(self.flow_steps):
            t = torch.full((B, 1), i * dt, dtype=obs.dtype, device=obs.device)
            v = self.bc_flow(torch.cat([obs, x, t], dim=-1))
            x = x + dt * v
        return x.clamp(-1.0, 1.0)

    def update_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt_obs: torch.Tensor,
        done: torch.Tensor,
        update_actor: bool = True,
        has_next: bool = True,
        log_info: bool = True,
    ) -> dict[str, float]:
        B = obs.shape[0]
        # 1. Critic update (1-sample backup via 1-step distilled actor; symmetric PEX max in O2O)
        q1, q2 = self.critic(obs, act)
        if not has_next:
            target = rew
        else:
            with torch.no_grad():
                z_nxt = torch.randn(B, self.act_dim, device=obs.device)
                a_nxt = self.actor(torch.cat([nxt_obs, z_nxt], dim=-1)).clamp(-1.0, 1.0)
                if self.q_agg == "mean":
                    nq1, nq2 = self.critic_tgt(nxt_obs, a_nxt)
                    q_nxt = 0.5 * (nq1 + nq2)
                else:
                    q_nxt = self.critic_tgt.q_min(nxt_obs, a_nxt)
                if self.o2o_active and self.online_actor_tgt is not None:
                    J = self.num_online_heads
                    mu_on = torch.tanh(self.online_actor_tgt(nxt_obs).view(B, J, self.act_dim))
                    if self.policy_noise > 0.0:
                        eps_on = (torch.randn_like(mu_on) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                        mu_on = (mu_on + eps_on).clamp(-1.0, 1.0)
                    obs_on = nxt_obs.unsqueeze(1).expand(B, J, self.obs_dim).reshape(B * J, self.obs_dim)
                    q_on = self.critic_tgt.q_min(obs_on, mu_on.reshape(B * J, self.act_dim)).view(B, J)
                    q_nxt = torch.maximum(q_nxt, q_on.max(dim=-1).values)
                target = rew + self.gamma * (1.0 - done) * q_nxt
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        self.opt_critic.step()

        # 2. BC flow-matching loss
        z0 = torch.randn(B, self.act_dim, device=obs.device)
        t = torch.rand(B, 1, device=obs.device)
        x_t = (1.0 - t) * z0 + t * act
        v_pred = self.bc_flow(torch.cat([obs, x_t, t], dim=-1))
        bc_loss = F.mse_loss(v_pred, act - z0)
        self.opt_bc.zero_grad(set_to_none=True)
        bc_loss.backward()
        self.opt_bc.step()

        info = {"critic_loss": float(c_loss.item()), "bc_flow_loss": float(bc_loss.item()), "q_mean": float(q1.detach().mean().item())} if log_info else {}
        # 3. 1-step distilled actor update against 10-step ODE teacher + Q-ascent
        if update_actor:
            z = torch.randn(B, self.act_dim, device=obs.device)
            with torch.no_grad():
                a_teacher = self.sample_bc_flow(obs, z)
            a_student_raw = self.actor(torch.cat([obs, z], dim=-1))
            a_student = a_student_raw.clamp(-1.0, 1.0)
            if self.q_agg == "mean":
                aq1, aq2 = self.critic(obs, a_student)
                q_val = 0.5 * (aq1 + aq2)
            else:
                q_val = self.critic.q1_only(obs, a_student)
            if self.distill_reduce == "mean":
                distill = ((a_student_raw - a_teacher) ** 2).mean()
            else:
                distill = ((a_student - a_teacher) ** 2).sum(dim=-1).mean()
            if self.normalize_q_loss:
                s_q = q_val.detach().abs().mean().clamp_min(1e-2)
                q_term = -(q_val / s_q).mean()
            else:
                q_term = -q_val.mean()
            a_loss = q_term + self.alpha * distill
            self.opt_actor.zero_grad(set_to_none=True)
            a_loss.backward()
            self.opt_actor.step()
            if log_info:
                info["actor_loss"] = float(a_loss.item())
                info["distill_loss"] = float(distill.detach().item())

            # Optional symmetric PEX online expansion head update (exact same objective as Basin-AC)
            if self.online_actor is not None and self.opt_online is not None:
                J = self.num_online_heads
                tgt_on = a_student.detach().unsqueeze(1).expand(B, J, self.act_dim)
                mu_on = torch.tanh(self.online_actor(obs).view(B, J, self.act_dim))
                if self.o2o_active:
                    obs_on = obs.unsqueeze(1).expand(B, J, self.obs_dim).reshape(B * J, self.obs_dim)
                    q_on = self.critic.q_min(obs_on, mu_on.reshape(B * J, self.act_dim)).view(B, J)
                    s_q_on = q_on.detach().abs().mean().clamp_min(1e-2)
                    prox_on = ((mu_on - tgt_on) ** 2).sum(dim=-1)
                    on_loss = (-q_on / s_q_on + (0.20 * self.pex_beta) * prox_on).mean()
                else:
                    on_loss = F.mse_loss(mu_on, tgt_on)
                self.opt_online.zero_grad(set_to_none=True)
                on_loss.backward()
                self.opt_online.step()

            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                if self.o2o_active and self.online_actor is not None and self.online_actor_tgt is not None:
                    for p, pt in zip(self.online_actor.parameters(), self.online_actor_tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return info

    @torch.no_grad()
    def select_action_1step(self, obs: torch.Tensor) -> torch.Tensor:
        z = torch.randn(obs.shape[0], self.act_dim, device=obs.device)
        return self.actor(torch.cat([obs, z], dim=-1)).clamp(-1.0, 1.0)

    @torch.no_grad()
    def select_action_pex(
        self, obs: torch.Tensor, explore_o2o: bool = False, explore_std: float = 0.1
    ) -> tuple[torch.Tensor, bool]:
        """Symmetric PEX selection competing FQL 1-step action against J online expansion heads."""
        a_fql = self.select_action_1step(obs)
        if not self.o2o_active or self.online_actor is None:
            return a_fql, False
        B = obs.shape[0]
        J = self.num_online_heads
        q_fql = self.critic.q_min(obs, a_fql).unsqueeze(-1)  # [B, 1]
        mu_on = torch.tanh(self.online_actor(obs).view(B, J, self.act_dim))
        obs_on = obs.unsqueeze(1).expand(B, J, self.obs_dim).reshape(B * J, self.obs_dim)
        q_on = self.critic.q_min(obs_on, mu_on.reshape(B * J, self.act_dim)).view(B, J)
        all_mu = torch.cat([a_fql.unsqueeze(1), mu_on], dim=1)  # [B, 1+J, D]
        all_q = torch.cat([q_fql, q_on], dim=1)  # [B, 1+J]
        if explore_o2o:
            q_spread = all_q.std(dim=-1, keepdim=True).clamp_min(1e-2)
            temp = (0.25 * q_spread).clamp_min(1e-3)
            probs = F.softmax((all_q - all_q.max(dim=-1, keepdim=True).values) / temp, dim=-1)
            k_sel = torch.multinomial(probs, num_samples=1).squeeze(-1)
            a = all_mu[torch.arange(B, device=obs.device), k_sel]
            picked_on = bool(int(k_sel[0].item()) >= 1)
            if picked_on:
                a = (a + torch.randn_like(a) * explore_std).clamp(-1.0, 1.0)
            return a, picked_on
        k_star = all_q.argmax(dim=-1)
        picked_on = bool(int(k_star[0].item()) >= 1)
        return all_mu[torch.arange(B, device=obs.device), k_star], picked_on

    @torch.no_grad()
    def select_action_10step(self, obs: torch.Tensor) -> torch.Tensor:
        z = torch.randn(obs.shape[0], self.act_dim, device=obs.device)
        return self.sample_bc_flow(obs, z)
