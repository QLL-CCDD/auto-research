"""Core implementation of SiblingPG-WM, R2-Dreamer RSSM (shared GRU projection),
and STORM (prefix-shared sequential tree attention) in strict FP32.

Experiment: AR108-15 (SiblingPG-WM)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Symlog / TwoHot utilities (DreamerV3 / R2-Dreamer)
# ---------------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class TwoHotHead(nn.Module):
    """DreamerV3-style 255-bin symexp twohot head."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, num_bins: int = 255, low: float = -20.0, high: float = 20.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_bins),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("bins", torch.linspace(low, high, num_bins, dtype=torch.float32))
        self.low = float(low)
        self.high = float(high)
        self.num_bins = int(num_bins)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        probs = F.softmax(logits, dim=-1)
        val_sym = (probs * self.bins).sum(dim=-1)
        return symexp(val_sym)

    def loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        t_sym = symlog(target).clamp(self.low, self.high)
        pos = (t_sym - self.low) / (self.high - self.low) * (self.num_bins - 1)
        below = torch.floor(pos).long().clamp(0, self.num_bins - 1)
        above = (below + 1).clamp(0, self.num_bins - 1)
        w_above = (pos - below.float()).clamp(0.0, 1.0)
        w_below = 1.0 - w_above
        log_probs = F.log_softmax(logits, dim=-1)
        lp_below = log_probs.gather(-1, below.unsqueeze(-1)).squeeze(-1)
        lp_above = log_probs.gather(-1, above.unsqueeze(-1)).squeeze(-1)
        return -(w_below * lp_below + w_above * lp_above).mean()


# ---------------------------------------------------------------------------
# Categorical Discrete Latent with unimix + Common Random Numbers (CRN)
# ---------------------------------------------------------------------------

def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    raw = F.softmax(logits, dim=-1)
    if unimix <= 0.0:
        return raw
    k = logits.shape[-1]
    return (1.0 - unimix) * raw + (unimix / float(k))


def sample_categorical_crn(
    logits: torch.Tensor,
    gumbel_noise: torch.Tensor | None = None,
    unimix: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample straight-through one-hot categorical with optional shared CRN Gumbel noise.
    Returns (z_st, probs) of shape (..., stoch_cats, stoch_classes).
    """
    probs = unimix_probs(logits, unimix=unimix)
    log_p = torch.log(probs.clamp_min(1e-8))
    if gumbel_noise is None:
        u = torch.rand_like(probs).clamp(1e-6, 1.0 - 1e-6)
        gumbel_noise = -torch.log(-torch.log(u))
    idx = (log_p + gumbel_noise).argmax(dim=-1)
    one_hot = F.one_hot(idx, num_classes=logits.shape[-1]).to(dtype=logits.dtype)
    z_st = one_hot + probs - probs.detach()
    return z_st, probs


def categorical_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """KL(p || q) summed over categorical dimensions (never .mean over dims)."""
    p = unimix_probs(p_logits, unimix=unimix).clamp_min(1e-8)
    q = unimix_probs(q_logits, unimix=unimix).clamp_min(1e-8)
    return (p * (torch.log(p) - torch.log(q))).sum(dim=(-2, -1))


def draw_gumbel(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    u = torch.rand(shape, device=device, dtype=dtype).clamp(1e-6, 1.0 - 1e-6)
    return -torch.log(-torch.log(u))


# ---------------------------------------------------------------------------
# Encoders (Image 64x64 RGB and Proprioceptive Vector)
# ---------------------------------------------------------------------------

class ConvEncoder(nn.Module):
    """64x64x3 RGB encoder -> embed_dim."""

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(256 * 4 * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (..., 3, 64, 64) float32 in [0, 1]
        lead = obs.shape[:-3]
        x = obs.reshape(-1, 3, 64, 64)
        h = self.conv(x).flatten(1)
        out = self.proj(h)
        return out.reshape(*lead, -1)


class MLPEncoder(nn.Module):
    """Proprioceptive vector encoder -> embed_dim."""

    def __init__(self, obs_dim: int, embed_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(symlog(obs))


# ---------------------------------------------------------------------------
# R2-Dreamer (2603.18202): Decoder-free Barlow-Twins RSSM with Shared GRU Proj
# ---------------------------------------------------------------------------

class SharedProjGRUCell(nn.Module):
    """GRU cell that splits input projection into W_z(z) + W_a(a) + W_h(h),
    enabling zero-recompute shared state projection across sibling actions.
    """

    def __init__(self, z_dim: int, action_dim: int, deter_dim: int):
        super().__init__()
        self.z_dim = int(z_dim)
        self.action_dim = int(action_dim)
        self.deter_dim = int(deter_dim)
        self.w_z = nn.Linear(z_dim, 3 * deter_dim, bias=True)
        self.w_a = nn.Embedding(action_dim, 3 * deter_dim)
        self.w_h = nn.Linear(deter_dim, 3 * deter_dim, bias=True)
        nn.init.normal_(self.w_a.weight, std=0.02)

    def precompute_state(self, h: torch.Tensor, z_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute W_z(z) and W_h(h) once per trunk state."""
        gz = self.w_z(z_flat)
        gh = self.w_h(h)
        rz, uz, nz = gz.chunk(3, dim=-1)
        rh, uh, nh = gh.chunk(3, dim=-1)
        return rz + rh, uz + uh, nz, nh

    def apply_action(
        self,
        h: torch.Tensor,
        pre: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        act_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Apply action embedding(s) using precomputed state projections.
        h: (..., D), pre elements: (..., D), act_idx: (...) or (..., M).
        """
        pre_r, pre_u, pre_nz, pre_nh = pre
        ga = self.w_a(act_idx)
        ra, ua, na = ga.chunk(3, dim=-1)
        if act_idx.ndim == h.ndim:
            # Broadcast over sibling dimension M: (..., 1, D) + (..., M, D)
            pre_r = pre_r.unsqueeze(-2)
            pre_u = pre_u.unsqueeze(-2)
            pre_nz = pre_nz.unsqueeze(-2)
            pre_nh = pre_nh.unsqueeze(-2)
            h_exp = h.unsqueeze(-2)
        else:
            h_exp = h
        r = torch.sigmoid(pre_r + ra)
        u = torch.sigmoid(pre_u + ua)
        n = torch.tanh(pre_nz + na + r * pre_nh)
        return (1.0 - u) * n + u * h_exp

    def forward(self, h: torch.Tensor, z_flat: torch.Tensor, act_idx: torch.Tensor) -> torch.Tensor:
        pre = self.precompute_state(h, z_flat)
        return self.apply_action(h, pre, act_idx)


class R2DreamerAgent(nn.Module):
    """Self-contained R2-Dreamer (Barlow-Twins decoder-free RSSM + discrete Actor + TwoHot Critic)."""

    def __init__(
        self,
        obs_type: str,
        obs_dim: int,
        action_dim: int,
        deter_dim: int = 512,
        stoch_cats: int = 32,
        stoch_classes: int = 32,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        unimix: float = 0.01,
        gamma: float = 0.997,
        lam: float = 0.95,
        slow_tau: float = 0.02,
    ):
        super().__init__()
        self.obs_type = obs_type
        self.action_dim = int(action_dim)
        self.deter_dim = int(deter_dim)
        self.stoch_cats = int(stoch_cats)
        self.stoch_classes = int(stoch_classes)
        self.stoch_dim = stoch_cats * stoch_classes
        self.feat_dim = deter_dim + self.stoch_dim
        self.embed_dim = int(embed_dim)
        self.unimix = float(unimix)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.slow_tau = float(slow_tau)

        if obs_type == "image":
            self.encoder = ConvEncoder(embed_dim=embed_dim)
        else:
            self.encoder = MLPEncoder(obs_dim=obs_dim, embed_dim=embed_dim)

        self.gru = SharedProjGRUCell(self.stoch_dim, action_dim, deter_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )
        # Barlow-Twins projector (decoder-free representation alignment, R2-Dreamer 2603.18202)
        self.bt_proj = nn.Linear(self.feat_dim, embed_dim, bias=False)
        self.reward_head = TwoHotHead(self.feat_dim, hidden_dim=hidden_dim)
        self.continue_head = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Actor & Critic + EMA slow critic
        self.actor = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = TwoHotHead(self.feat_dim, hidden_dim=hidden_dim)
        self.slow_critic = TwoHotHead(self.feat_dim, hidden_dim=hidden_dim)
        self.slow_critic.load_state_dict(self.critic.state_dict())
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)

        # Return scale EMA (P5, P95) & SiblingPG previous-step EMA alpha*/beta*
        self.register_buffer("ret_p5", torch.tensor(0.0))
        self.register_buffer("ret_p95", torch.tensor(1.0))
        self.register_buffer("alpha_cov_ema", torch.tensor(0.0))
        self.register_buffer("alpha_var_ema", torch.tensor(1e-4))
        self.register_buffer("alpha_ema", torch.tensor(0.05))
        self.register_buffer("beta_cov_ema", torch.tensor(0.0))
        self.register_buffer("beta_var_ema", torch.tensor(1e-4))
        self.register_buffer("beta_ema", torch.tensor(0.05))

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.deter_dim, device=device, dtype=torch.float32)
        z = torch.zeros(batch_size, self.stoch_dim, device=device, dtype=torch.float32)
        return h, z

    def feat(self, h: torch.Tensor, z_flat: torch.Tensor) -> torch.Tensor:
        return torch.cat([h, z_flat], dim=-1)

    def prior(self, h: torch.Tensor, gumbel_noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.prior_net(h).reshape(*h.shape[:-1], self.stoch_cats, self.stoch_classes)
        z_st, _ = sample_categorical_crn(logits, gumbel_noise=gumbel_noise, unimix=self.unimix)
        return z_st.reshape(*h.shape[:-1], self.stoch_dim), logits

    def posterior(self, h: torch.Tensor, embed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.post_net(torch.cat([h, embed], dim=-1)).reshape(*h.shape[:-1], self.stoch_cats, self.stoch_classes)
        z_st, _ = sample_categorical_crn(logits, gumbel_noise=None, unimix=self.unimix)
        return z_st.reshape(*h.shape[:-1], self.stoch_dim), logits

    def observe_sequence(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        is_first: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run posterior rollout over (B, T, ...) sequence."""
        B, T = actions.shape
        device = actions.device
        embeds = self.encoder(obs)
        h, z = self.init_state(B, device)
        hs, zs, post_logits, prior_logits = [], [], [], []
        for t in range(T):
            first = is_first[:, t].unsqueeze(-1)
            h = h * (1.0 - first)
            z = z * (1.0 - first)
            prev_a = actions[:, t - 1] if t > 0 else torch.zeros_like(actions[:, 0])
            h = torch.where(first > 0.5, torch.zeros_like(h), self.gru(h, z, prev_a))
            _, pri_l = self.prior(h)
            z, pos_l = self.posterior(h, embeds[:, t])
            hs.append(h)
            zs.append(z)
            post_logits.append(pos_l)
            prior_logits.append(pri_l)
        return {
            "h": torch.stack(hs, dim=1),
            "z": torch.stack(zs, dim=1),
            "embed": embeds,
            "post_logits": torch.stack(post_logits, dim=1),
            "prior_logits": torch.stack(prior_logits, dim=1),
        }

    def wm_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        continues: torch.Tensor,
        is_first: torch.Tensor,
        bt_lambda: float = 5e-4,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
        out = self.observe_sequence(obs, actions, is_first)
        feats = self.feat(out["h"], out["z"])
        # Barlow-Twins decoder-free loss (R2-Dreamer 2603.18202)
        z1 = self.bt_proj(feats).reshape(-1, self.embed_dim)
        z2 = out["embed"].reshape(-1, self.embed_dim)
        z1_n = (z1 - z1.mean(0)) / (z1.std(0, unbiased=False) + 1e-4)
        z2_n = (z2 - z2.mean(0)) / (z2.std(0, unbiased=False) + 1e-4)
        N = float(z1_n.shape[0])
        c_mat = (z1_n.T @ z2_n) / max(N, 1.0)
        on_diag = ((torch.diagonal(c_mat) - 1.0) ** 2).sum()
        off_mask = ~torch.eye(self.embed_dim, dtype=torch.bool, device=c_mat.device)
        off_diag = (c_mat[off_mask] ** 2).sum()
        bt_loss = (on_diag + bt_lambda * off_diag) / float(self.embed_dim)

        rew_loss = self.reward_head.loss(feats, rewards)
        cont_logits = self.continue_head(feats).squeeze(-1)
        cont_loss = F.binary_cross_entropy_with_logits(cont_logits, continues)

        dyn_kl = categorical_kl(out["post_logits"].detach(), out["prior_logits"], self.unimix).clamp_min(1.0).mean()
        rep_kl = categorical_kl(out["post_logits"], out["prior_logits"].detach(), self.unimix).clamp_min(1.0).mean()
        total = bt_loss + rew_loss + cont_loss + 0.5 * dyn_kl + 0.1 * rep_kl
        stats = {
            "wm_total": float(total.detach().item()),
            "bt_loss": float(bt_loss.detach().item()),
            "rew_loss": float(rew_loss.detach().item()),
            "cont_loss": float(cont_loss.detach().item()),
            "dyn_kl": float(dyn_kl.detach().item()),
        }
        return total, out, stats

    @torch.no_grad()
    def update_slow_critic(self) -> None:
        tau = self.slow_tau
        for p, ps in zip(self.critic.parameters(), self.slow_critic.parameters()):
            ps.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @torch.no_grad()
    def act_step(self, obs: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None, prev_action: torch.Tensor | None, is_first: torch.Tensor, greedy: bool = False):
        """Exact 1.00x test-time inference: pure actor forward, zero sibling expansion."""
        B = obs.shape[0]
        device = obs.device
        if state is None:
            h, z = self.init_state(B, device)
            prev_action = torch.zeros(B, dtype=torch.long, device=device)
        else:
            h, z = state
        first = is_first.unsqueeze(-1)
        h = torch.where(first > 0.5, torch.zeros_like(h), self.gru(h, z, prev_action))
        emb = self.encoder(obs)
        z, _ = self.posterior(h, emb)
        logits = self.actor(self.feat(h, z))
        probs = unimix_probs(logits, unimix=self.unimix)
        if greedy:
            act = probs.argmax(dim=-1)
        else:
            act = torch.distributions.Categorical(probs=probs).sample()
        return act, (h, z), probs

    def imagine_trunk(
        self,
        h0: torch.Tensor,
        z0: torch.Tensor,
        horizon: int = 15,
        gumbels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Imagine H-step trunk trajectory with recorded CRN Gumbel noise and GRU pre-projections."""
        B = h0.shape[0]
        device = h0.device
        h, z = h0.detach(), z0.detach()
        if gumbels is None:
            gumbels = draw_gumbel((horizon, B, self.stoch_cats, self.stoch_classes), device=device)

        hs, zs, feats, act_logits_l, act_probs_l, acts_l = [], [], [], [], [], []
        rews_l, conts_l, pre_r_l, pre_u_l, pre_nz_l, pre_nh_l = [], [], [], [], [], []

        for t in range(horizon):
            f_t = self.feat(h, z)
            a_logits = self.actor(f_t)
            a_probs = unimix_probs(a_logits, unimix=self.unimix)
            act = torch.distributions.Categorical(probs=a_probs).sample()

            hs.append(h)
            zs.append(z)
            feats.append(f_t)
            act_logits_l.append(a_logits)
            act_probs_l.append(a_probs)
            acts_l.append(act)

            with torch.no_grad():
                pre = self.gru.precompute_state(h, z)
                pre_r_l.append(pre[0])
                pre_u_l.append(pre[1])
                pre_nz_l.append(pre[2])
                pre_nh_l.append(pre[3])
                h_next = self.gru.apply_action(h, pre, act)
                z_next, _ = self.prior(h_next, gumbel_noise=gumbels[t])
                f_next = self.feat(h_next, z_next)
                r_next = self.reward_head.predict(f_next)
                c_next = torch.sigmoid(self.continue_head(f_next).squeeze(-1))

            rews_l.append(r_next)
            conts_l.append(c_next)
            h, z = h_next, z_next

        # Terminal state H
        f_H = self.feat(h, z)
        feats_all = torch.stack(feats + [f_H], dim=0)  # (H+1, B, F)
        with torch.no_grad():
            v_slow_all = self.slow_critic.predict(feats_all)  # (H+1, B)

        return {
            "h": torch.stack(hs, dim=0),               # (H, B, D)
            "z": torch.stack(zs, dim=0),               # (H, B, S)
            "feats": torch.stack(feats, dim=0),        # (H, B, F)
            "feats_all": feats_all,                    # (H+1, B, F)
            "act_logits": torch.stack(act_logits_l, 0),# (H, B, A)
            "act_probs": torch.stack(act_probs_l, 0),  # (H, B, A)
            "actions": torch.stack(acts_l, 0),         # (H, B)
            "rewards": torch.stack(rews_l, 0),         # (H, B)
            "continues": torch.stack(conts_l, 0),      # (H, B)
            "v_slow_all": v_slow_all,                  # (H+1, B)
            "gumbels": gumbels,                        # (H, B, C, K)
            "pre": (
                torch.stack(pre_r_l, 0),
                torch.stack(pre_u_l, 0),
                torch.stack(pre_nz_l, 0),
                torch.stack(pre_nh_l, 0),
            ),
        }

    @torch.no_grad()
    def eval_siblings_fused(
        self,
        trunk: dict[str, torch.Tensor],
        step_indices: list[int],
        top_m: int,
        use_crn: bool = True,
        min_prob_rare: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Evaluate 1-ply Q_hat^(1)(s_t, a) for a in S_m(s_t) at t in step_indices
        in ONE fused batched pass reusing trunk GRU precomputed projections and
        skipping recomputation of trunk action a_t when a_t in S_m.
        """
        idx_t = torch.tensor(step_indices, device=trunk["h"].device, dtype=torch.long)
        K = len(step_indices)
        B = trunk["h"].shape[1]
        m = min(int(top_m), self.action_dim)

        probs_k = trunk["act_probs"][idx_t]  # (K, B, A)
        acts_k = trunk["actions"][idx_t]     # (K, B)
        top_p, top_a = torch.topk(probs_k, k=m, dim=-1)  # (K, B, m)
        valid_mask = (top_p >= min_prob_rare) if min_prob_rare > 0.0 else torch.ones_like(top_p, dtype=torch.bool)
        # Always include top-1 if mask would be empty
        empty_rows = ~valid_mask.any(dim=-1, keepdim=True)
        valid_mask = valid_mask | (empty_rows & (torch.arange(m, device=probs_k.device).view(1, 1, m) == 0))

        # Trunk 1-ply Q1(s_t, a_t) already computed!
        q1_trunk = trunk["rewards"][idx_t] + self.gamma * trunk["continues"][idx_t] * trunk["v_slow_all"][idx_t + 1]  # (K, B)

        # Identify which top_a slots match trunk a_t so we only evaluate the remaining m-1 (or m) siblings!
        is_trunk = (top_a == acts_k.unsqueeze(-1))  # (K, B, m)
        # For maximum GPU fusion without dynamic irregular packing:
        # For each (k, b), put non-trunk sibling actions into shape (K, B, m) or pack non-trunk entries.
        # Even simpler and exact: gather the non-trunk slots using a single boolean mask -> flat (N_sib,) fused batch!
        need_eval = (~is_trunk) & valid_mask  # (K, B, m)
        q1_top = torch.zeros(K, B, m, device=probs_k.device, dtype=torch.float32)
        if is_trunk.any():
            q1_top[is_trunk] = q1_trunk.unsqueeze(-1).expand_as(q1_top)[is_trunk]

        if need_eval.any():
            k_ids, b_ids, m_ids = need_eval.nonzero(as_tuple=True)
            sib_act = top_a[k_ids, b_ids, m_ids]  # (N_sib,)
            h_sel = trunk["h"][idx_t[k_ids], b_ids]
            pre_r = trunk["pre"][0][idx_t[k_ids], b_ids]
            pre_u = trunk["pre"][1][idx_t[k_ids], b_ids]
            pre_nz = trunk["pre"][2][idx_t[k_ids], b_ids]
            pre_nh = trunk["pre"][3][idx_t[k_ids], b_ids]
            h_sib = self.gru.apply_action(h_sel, (pre_r, pre_u, pre_nz, pre_nh), sib_act)
            if use_crn:
                g_sel = trunk["gumbels"][idx_t[k_ids], b_ids]
            else:
                g_sel = draw_gumbel((sib_act.shape[0], self.stoch_cats, self.stoch_classes), device=probs_k.device)
            z_sib, _ = self.prior(h_sib, gumbel_noise=g_sel)
            f_sib = self.feat(h_sib, z_sib)
            r_sib = self.reward_head.predict(f_sib)
            c_sib = torch.sigmoid(self.continue_head(f_sib).squeeze(-1))
            v_sib = self.slow_critic.predict(f_sib)
            q1_sib = r_sib + self.gamma * c_sib * v_sib
            q1_top[k_ids, b_ids, m_ids] = q1_sib

        return {
            "step_indices": idx_t,
            "top_a": top_a,            # (K, B, m)
            "top_p": top_p,            # (K, B, m)
            "valid_mask": valid_mask,  # (K, B, m)
            "q1_top": q1_top,          # (K, B, m)
            "q1_trunk": q1_trunk,      # (K, B)
        }


# ---------------------------------------------------------------------------
# STORM (2310.09615): Causal Transformer WM with Prefix-Shared Tree Attention
# ---------------------------------------------------------------------------

class PrefixSharedCausalBlock(nn.Module):
    """Causal Transformer block supporting:
    1) Standard sequence forward with KV-cache return,
    2) Single-step trunk decode appending to KV-cache,
    3) Prefix-shared tree attention for M sibling queries attending read-only
       to shared prefix KV-cache 0..t-1 + 1 causal self-token (ZERO KV duplication).
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def _split_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        return q, k, v

    def forward_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        q, k, v = self._split_qkv(self.ln1(x))
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask.view(1, 1, L, L), float("-inf"))
        w = F.softmax(attn, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.out_proj(out)
        x = x + self.mlp(self.ln2(x))
        return x, k, v

    def forward_step(
        self,
        x_t: torch.Tensor,
        k_cache: torch.Tensor | None,
        v_cache: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_t: (B, 1, D)
        B, _, D = x_t.shape
        q, k, v = self._split_qkv(self.ln1(x_t))
        if k_cache is None:
            k_full, v_full = k, v
        else:
            k_full = torch.cat([k_cache, k], dim=2)
            v_full = torch.cat([v_cache, v], dim=2)
        attn = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
        w = F.softmax(attn, dim=-1)
        out = torch.matmul(w, v_full).transpose(1, 2).reshape(B, 1, D)
        x_t = x_t + self.out_proj(out)
        x_t = x_t + self.mlp(self.ln2(x_t))
        return x_t, k_full, v_full

    def forward_siblings_tree(
        self,
        x_sib: torch.Tensor,
        k_prefix: torch.Tensor | None,
        v_prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prefix-shared tree attention: x_sib has shape (B, M, D).
        Each sibling j attends read-only to shared prefix (0..t-1) PLUS itself (position t),
        never to sibling j' != j, with ZERO KV-cache duplication!
        """
        B, M, D = x_sib.shape
        q, k, v = self._split_qkv(self.ln1(x_sib))  # (B, H, M, hd)
        attn_self = (q * k).sum(dim=-1, keepdim=True) * self.scale  # (B, H, M, 1)
        if k_prefix is not None and k_prefix.shape[2] > 0:
            attn_pref = torch.matmul(q, k_prefix.transpose(-2, -1)) * self.scale  # (B, H, M, P)
            scores = torch.cat([attn_pref, attn_self], dim=-1)  # (B, H, M, P+1)
            w = F.softmax(scores, dim=-1)
            w_pref = w[:, :, :, :-1]
            w_self = w[:, :, :, -1:]
            ctx = torch.matmul(w_pref, v_prefix) + w_self * v  # (B, H, M, hd)
        else:
            ctx = v
        out = ctx.transpose(1, 2).reshape(B, M, D)
        x_sib = x_sib + self.out_proj(out)
        x_sib = x_sib + self.mlp(self.ln2(x_sib))
        return x_sib


class STORMAgent(nn.Module):
    """Self-contained STORM (2310.09615) Stochastic Transformer WM with Prefix-Shared Tree Attention."""

    def __init__(
        self,
        obs_type: str,
        obs_dim: int,
        action_dim: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
        stoch_cats: int = 32,
        stoch_classes: int = 32,
        hidden_dim: int = 256,
        unimix: float = 0.01,
        gamma: float = 0.997,
        lam: float = 0.95,
        slow_tau: float = 0.02,
        max_len: int = 64,
    ):
        super().__init__()
        self.obs_type = obs_type
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.stoch_cats = int(stoch_cats)
        self.stoch_classes = int(stoch_classes)
        self.stoch_dim = stoch_cats * stoch_classes
        self.feat_dim = d_model + self.stoch_dim
        self.unimix = float(unimix)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.slow_tau = float(slow_tau)

        if obs_type == "image":
            self.encoder = ConvEncoder(embed_dim=d_model)
        else:
            self.encoder = MLPEncoder(obs_dim=obs_dim, embed_dim=d_model)

        self.post_net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )
        self.bt_proj = nn.Linear(self.stoch_dim, d_model, bias=False)
        self.tok_z = nn.Linear(self.stoch_dim, d_model)
        self.tok_a = nn.Embedding(action_dim, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([PrefixSharedCausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.prior_net = nn.Linear(d_model, self.stoch_dim)
        self.reward_head = TwoHotHead(d_model, hidden_dim=hidden_dim)
        self.continue_head = nn.Linear(d_model, 1)

        self.actor = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = TwoHotHead(self.feat_dim, hidden_dim=hidden_dim)
        self.slow_critic = TwoHotHead(self.feat_dim, hidden_dim=hidden_dim)
        self.slow_critic.load_state_dict(self.critic.state_dict())
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)

        self.register_buffer("ret_p5", torch.tensor(0.0))
        self.register_buffer("ret_p95", torch.tensor(1.0))
        self.register_buffer("alpha_cov_ema", torch.tensor(0.0))
        self.register_buffer("alpha_var_ema", torch.tensor(1e-4))
        self.register_buffer("alpha_ema", torch.tensor(0.05))
        self.register_buffer("beta_cov_ema", torch.tensor(0.0))
        self.register_buffer("beta_var_ema", torch.tensor(1e-4))
        self.register_buffer("beta_ema", torch.tensor(0.05))

    def feat(self, h: torch.Tensor, z_flat: torch.Tensor) -> torch.Tensor:
        return torch.cat([h, z_flat], dim=-1)

    def encode_post(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encoder(obs)
        logits = self.post_net(emb).reshape(*emb.shape[:-1], self.stoch_cats, self.stoch_classes)
        z_st, _ = sample_categorical_crn(logits, gumbel_noise=None, unimix=self.unimix)
        return z_st.reshape(*emb.shape[:-1], self.stoch_dim), logits, emb

    def wm_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        continues: torch.Tensor,
        is_first: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
        B, T = actions.shape
        device = actions.device
        z_flat, post_logits, emb = self.encode_post(obs)  # (B, T, S)
        # Predict step t+1 from (z_t, a_t)
        pos = torch.arange(T, device=device).clamp_max(self.pos_emb.num_embeddings - 1)
        x = self.tok_z(z_flat) + self.tok_a(actions) + self.pos_emb(pos).unsqueeze(0)
        for blk in self.blocks:
            x, _, _ = blk.forward_seq(x)
        h = self.ln_f(x)  # h[:, t] predicts step t+1

        prior_logits_next = self.prior_net(h[:, :-1]).reshape(B, T - 1, self.stoch_cats, self.stoch_classes)
        dyn_kl = categorical_kl(post_logits[:, 1:].detach(), prior_logits_next, self.unimix).clamp_min(1.0).mean()
        rep_kl = categorical_kl(post_logits[:, 1:], prior_logits_next.detach(), self.unimix).clamp_min(1.0).mean()
        rew_loss = self.reward_head.loss(h[:, :-1], rewards[:, 1:])
        cont_loss = F.binary_cross_entropy_with_logits(self.continue_head(h[:, :-1]).squeeze(-1), continues[:, 1:])

        # Encoder representation alignment (Barlow-Twins on z -> emb)
        z1 = self.bt_proj(z_flat).reshape(-1, self.d_model)
        z2 = emb.reshape(-1, self.d_model)
        z1_n = (z1 - z1.mean(0)) / (z1.std(0, unbiased=False) + 1e-4)
        z2_n = (z2 - z2.mean(0)) / (z2.std(0, unbiased=False) + 1e-4)
        c_mat = (z1_n.T @ z2_n) / max(float(z1_n.shape[0]), 1.0)
        on_diag = ((torch.diagonal(c_mat) - 1.0) ** 2).sum()
        off_mask = ~torch.eye(self.d_model, dtype=torch.bool, device=c_mat.device)
        bt_loss = (on_diag + 5e-4 * (c_mat[off_mask] ** 2).sum()) / float(self.d_model)

        total = bt_loss + rew_loss + cont_loss + 0.5 * dyn_kl + 0.1 * rep_kl
        return total, {"h": h, "z": z_flat}, {
            "wm_total": float(total.detach().item()),
            "rew_loss": float(rew_loss.detach().item()),
            "dyn_kl": float(dyn_kl.detach().item()),
        }

    @torch.no_grad()
    def update_slow_critic(self) -> None:
        tau = self.slow_tau
        for p, ps in zip(self.critic.parameters(), self.slow_critic.parameters()):
            ps.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def imagine_trunk(
        self,
        z0: torch.Tensor,
        horizon: int = 15,
        gumbels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Unroll H-step trunk trajectory building ONE shared KV-cache."""
        B = z0.shape[0]
        device = z0.device
        z = z0.detach()
        h = torch.zeros(B, self.d_model, device=device, dtype=torch.float32)
        if gumbels is None:
            gumbels = draw_gumbel((horizon, B, self.stoch_cats, self.stoch_classes), device=device)

        k_caches: list[torch.Tensor | None] = [None] * self.n_layers
        v_caches: list[torch.Tensor | None] = [None] * self.n_layers

        hs, zs, feats, act_logits_l, act_probs_l, acts_l, rews_l, conts_l = [], [], [], [], [], [], [], []
        for t in range(horizon):
            f_t = self.feat(h, z)
            a_logits = self.actor(f_t)
            a_probs = unimix_probs(a_logits, unimix=self.unimix)
            act = torch.distributions.Categorical(probs=a_probs).sample()

            hs.append(h)
            zs.append(z)
            feats.append(f_t)
            act_logits_l.append(a_logits)
            act_probs_l.append(a_probs)
            acts_l.append(act)

            with torch.no_grad():
                pos_t = self.pos_emb(torch.tensor(t, device=device)).view(1, 1, -1)
                tok = (self.tok_z(z) + self.tok_a(act)).unsqueeze(1) + pos_t  # (B, 1, D)
                x = tok
                for l_idx, blk in enumerate(self.blocks):
                    x, k_caches[l_idx], v_caches[l_idx] = blk.forward_step(x, k_caches[l_idx], v_caches[l_idx])
                h_next = self.ln_f(x.squeeze(1))
                pri_logits = self.prior_net(h_next).reshape(B, self.stoch_cats, self.stoch_classes)
                z_next_st, _ = sample_categorical_crn(pri_logits, gumbel_noise=gumbels[t], unimix=self.unimix)
                z_next = z_next_st.reshape(B, self.stoch_dim)
                r_next = self.reward_head.predict(h_next)
                c_next = torch.sigmoid(self.continue_head(h_next).squeeze(-1))

            rews_l.append(r_next)
            conts_l.append(c_next)
            h, z = h_next, z_next

        f_H = self.feat(h, z)
        feats_all = torch.stack(feats + [f_H], dim=0)
        with torch.no_grad():
            v_slow_all = self.slow_critic.predict(feats_all)

        return {
            "h": torch.stack(hs, dim=0),
            "z": torch.stack(zs, dim=0),
            "feats": torch.stack(feats, dim=0),
            "feats_all": feats_all,
            "act_logits": torch.stack(act_logits_l, 0),
            "act_probs": torch.stack(act_probs_l, 0),
            "actions": torch.stack(acts_l, 0),
            "rewards": torch.stack(rews_l, 0),
            "continues": torch.stack(conts_l, 0),
            "v_slow_all": v_slow_all,
            "gumbels": gumbels,
            "k_caches": k_caches,
            "v_caches": v_caches,
        }

    @torch.no_grad()
    def eval_siblings_tree_attn(
        self,
        trunk: dict[str, Any],
        step_indices: list[int],
        top_m: int,
        use_crn: bool = True,
        min_prob_rare: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Prefix-shared sequential tree attention across t in step_indices.
        Zero KV-cache duplication across siblings or K steps.
        """
        device = trunk["z"].device
        idx_t = torch.tensor(step_indices, device=device, dtype=torch.long)
        K = len(step_indices)
        B = trunk["z"].shape[1]
        m = min(int(top_m), self.action_dim)

        probs_k = trunk["act_probs"][idx_t]
        acts_k = trunk["actions"][idx_t]
        top_p, top_a = torch.topk(probs_k, k=m, dim=-1)  # (K, B, m)
        valid_mask = (top_p >= min_prob_rare) if min_prob_rare > 0.0 else torch.ones_like(top_p, dtype=torch.bool)
        empty_rows = ~valid_mask.any(dim=-1, keepdim=True)
        valid_mask = valid_mask | (empty_rows & (torch.arange(m, device=device).view(1, 1, m) == 0))

        q1_trunk = trunk["rewards"][idx_t] + self.gamma * trunk["continues"][idx_t] * trunk["v_slow_all"][idx_t + 1]
        q1_top = torch.zeros(K, B, m, device=device, dtype=torch.float32)

        # Sequential loop over K steps: each step runs m-1 sibling queries (or m if trunk not in top-m)
        for ki, t in enumerate(step_indices):
            pos_t = self.pos_emb(torch.tensor(t, device=device)).view(1, 1, -1)
            z_tok = self.tok_z(trunk["z"][t]).unsqueeze(1)  # (B, 1, D)
            # Pack non-trunk actions: up to m siblings; for clean batched tensor on GPU without ragged loops:
            # If m >= 2, check whether trunk action is in top_a[ki]; replace trunk slot with dummy if needed
            # Wait: running all m slots or m-1 slots? Let's pack exactly m-1 when all rows have trunk in top_m,
            # else run m-1 for rows where trunk in top_m and overwrite trunk slot with exact q1_trunk!
            # Even better: when top_m == 1, no sibling call needed. Otherwise gather non-trunk slots of fixed width m_eff:
            is_tr = (top_a[ki] == acts_k[ki].unsqueeze(-1))  # (B, m)
            if is_tr.any():
                q1_top[ki][is_tr] = q1_trunk[ki].unsqueeze(-1).expand(B, m)[is_tr]

            if m == 1:
                continue
            # Sort non-trunk slots first so first m_run columns hold all non-trunk siblings
            order = is_tr.long().argsort(dim=-1, stable=True)  # False (0) first, True (1) last
            m_run = m - 1 if is_tr.any(dim=-1).all() else m
            run_slots = order[:, :m_run]  # (B, m_run)
            sib_acts = top_a[ki].gather(-1, run_slots)  # (B, m_run)

            x_sib = z_tok + self.tok_a(sib_acts) + pos_t  # (B, m_run, D)
            for l_idx, blk in enumerate(self.blocks):
                k_pref = trunk["k_caches"][l_idx][:, :, :t, :] if t > 0 else None
                v_pref = trunk["v_caches"][l_idx][:, :, :t, :] if t > 0 else None
                x_sib = blk.forward_siblings_tree(x_sib, k_pref, v_pref)
            h_sib = self.ln_f(x_sib)  # (B, m_run, D)
            pri_logits = self.prior_net(h_sib).reshape(B, m_run, self.stoch_cats, self.stoch_classes)
            if use_crn:
                g_sib = trunk["gumbels"][t].unsqueeze(1).expand(B, m_run, self.stoch_cats, self.stoch_classes)
            else:
                g_sib = draw_gumbel((B, m_run, self.stoch_cats, self.stoch_classes), device=device)
            z_sib_st, _ = sample_categorical_crn(pri_logits, gumbel_noise=g_sib, unimix=self.unimix)
            z_sib = z_sib_st.reshape(B, m_run, self.stoch_dim)
            f_sib = self.feat(h_sib, z_sib)
            r_sib = self.reward_head.predict(h_sib)
            c_sib = torch.sigmoid(self.continue_head(h_sib).squeeze(-1))
            v_sib = self.slow_critic.predict(f_sib)
            q1_sib = r_sib + self.gamma * c_sib * v_sib  # (B, m_run)
            # Scatter back into q1_top[ki], then restore exact q1_trunk at trunk slots
            q1_top[ki].scatter_(1, run_slots, q1_sib)
            if is_tr.any():
                q1_top[ki][is_tr] = q1_trunk[ki].unsqueeze(-1).expand(B, m)[is_tr]

        return {
            "step_indices": idx_t,
            "top_a": top_a,
            "top_p": top_p,
            "valid_mask": valid_mask,
            "q1_top": q1_top,
            "q1_trunk": q1_trunk,
        }


# ---------------------------------------------------------------------------
# SiblingPG-WM Exact Unbiased Top-m Adaptive Control-Variate Operator
# ---------------------------------------------------------------------------

def compute_lambda_returns(
    rewards: torch.Tensor,
    continues: torch.Tensor,
    v_all: torch.Tensor,
    gamma: float = 0.997,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute DreamerV3 G_t^lambda and discount weights w_t.
    rewards, continues: (H, B); v_all: (H+1, B).
    """
    H, B = rewards.shape
    g_lam = torch.zeros(H, B, device=rewards.device, dtype=torch.float32)
    nxt = v_all[-1]
    for t in range(H - 1, -1, -1):
        target = (1.0 - lam) * v_all[t + 1] + lam * nxt
        nxt = rewards[t] + gamma * continues[t] * target
        g_lam[t] = nxt
    # w_t = prod_{j<t} gamma * c_j
    w = torch.ones(H, B, device=rewards.device, dtype=torch.float32)
    for t in range(1, H):
        w[t] = w[t - 1] * (gamma * continues[t - 1])
    return g_lam, w


def exact_unimix_score_jacobians(
    logits: torch.Tensor,
    actions: torch.Tensor,
    unimix: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact logit-space Jacobians under unimix policy p = (1-u)*softmax(logits) + u/A:
      J_log(a) = d log p(a) / d logits  (shape: ..., A)
      J_p_all  = [d p(k) / d logits_j]  (we compute weighted sum directly without A^2 blowup!)
    Returns (probs, raw_probs, j_log_at).
    """
    A = logits.shape[-1]
    raw_p = F.softmax(logits, dim=-1)
    probs = (1.0 - unimix) * raw_p + (unimix / float(A)) if unimix > 0.0 else raw_p
    a_oh = F.one_hot(actions, num_classes=A).to(dtype=logits.dtype)
    p_at = probs.gather(-1, actions.unsqueeze(-1)).clamp_min(1e-8)
    raw_at = raw_p.gather(-1, actions.unsqueeze(-1))
    scale_at = ((1.0 - unimix) * raw_at / p_at)
    j_log_at = scale_at * (a_oh - raw_p)
    return probs, raw_p, j_log_at


def compute_recursive_cv_returns(
    rewards: torch.Tensor,         # (H, B)
    continues: torch.Tensor,       # (H, B)
    v_slow_all: torch.Tensor,      # (H+1, B)
    act_probs: torch.Tensor,       # (H, B, A)
    actions: torch.Tensor,         # (H, B)
    top_a: torch.Tensor,           # (H, B, m)
    valid_mask: torch.Tensor,      # (H, B, m)
    q1_top: torch.Tensor,          # (H, B, m)
    beta_per_step: torch.Tensor,   # (H,) previous-step EMA beta_use[t] in [0, 1]
    gamma: float = 0.997,
    lam: float = 0.95,
) -> dict[str, torch.Tensor]:
    """P0-1: Full-horizon K=H recursive damped control-variate backpropagation for Actor.
    At each step t = H-1..0:
      G_t^act = r_t + gamma * c_t * ((1 - lam) * V_slow(s_{t+1}) + lam * G_{t+1}^rec)
      C_t^val = 1[a_t in S_m] * (Q1(s_t, a_t) - Q_bar_m(s_t)) - sum_{a in S_m} pi(a) * (Q1(s_t, a) - Q_bar_m(s_t))
      G_t^rec = G_t^act - beta_t * C_t^val
    Because E[C_t^val | s_t] == 0 identically, E[G_t^act | s_t, a_t] == E[G_t^lambda | s_t, a_t]
    is EXACTLY UNBIASED at every step t while stripping future action-sampling variance!
    NOTE: Critic target strictly keeps beta_critic = 0 (uses standard G_t^lambda) to prevent
    symlog two-hot negative-target variance blow-up.
    """
    with torch.no_grad():
        H, B = rewards.shape
        top_p = act_probs.gather(-1, top_a) * valid_mask.float()
        mass_m = top_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        q_bar_m = (top_p * q1_top).sum(dim=-1, keepdim=True) / mass_m  # (H, B, 1)
        q_cent = (q1_top - q_bar_m) * valid_mask.float()               # (H, B, m)
        match = (top_a == actions.unsqueeze(-1)) & valid_mask
        in_sm = match.any(dim=-1).float()                              # (H, B)
        q_cent_at = (q_cent * match.float()).sum(dim=-1)               # (H, B)
        c_val = in_sm * q_cent_at - (top_p * q_cent).sum(dim=-1)       # (H, B), exact 0 conditional mean

        g_act = torch.zeros(H, B, device=rewards.device, dtype=torch.float32)
        g_rec = torch.zeros(H, B, device=rewards.device, dtype=torch.float32)
        nxt = v_slow_all[-1]
        for t in range(H - 1, -1, -1):
            g_act[t] = rewards[t] + gamma * continues[t] * ((1.0 - lam) * v_slow_all[t + 1] + lam * nxt)
            g_rec[t] = g_act[t] - beta_per_step[t] * c_val[t]
            nxt = g_rec[t]

        return {
            "g_act": g_act,
            "g_rec": g_rec,
            "c_val": c_val,
            "q_bar_m": q_bar_m.squeeze(-1),
            "q_cent": q_cent,
            "in_sm": in_sm,
            "q_cent_at": q_cent_at,
        }


def closed_form_sibling_alpha_beta(
    act_logits: torch.Tensor,     # (K, B, A)
    actions: torch.Tensor,        # (K, B)
    g_lam: torch.Tensor,          # (K, B)  (either G_t^lambda or recursive G_t^act)
    v_state: torch.Tensor,        # (K, B)
    weights: torch.Tensor,        # (K, B)
    ret_scale: float,
    top_a: torch.Tensor,          # (K, B, m)
    valid_mask: torch.Tensor,     # (K, B, m)
    q1_top: torch.Tensor,         # (K, B, m)
    unimix: float = 0.01,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """P0-3: Exact closed-form per-horizon logit-space X_t, C_t, alpha*[t], and beta*[t]
    with ZERO extra backward passes:
      (a) Horizon-grouped per-step alpha_star_per_step[t], beta_star_per_step[t] (separates t=H-1 vs t<H-1)
      (b) Normalized by 1 / sg(S) BEFORE cov/var accumulation so S-outliers never corrupt EMA
      (c) Exact unimix=0.01 logit-score Jacobian ((1-u)*raw_p[a]/p[a])*(e_a - raw_p)
    """
    with torch.no_grad():
        probs, raw_p, j_log_at = exact_unimix_score_jacobians(act_logits, actions, unimix=unimix)
        top_p = probs.gather(-1, top_a) * valid_mask.float()
        top_raw_p = raw_p.gather(-1, top_a) * valid_mask.float()
        mass_m = top_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        q_bar_m = (top_p * q1_top).sum(dim=-1, keepdim=True) / mass_m  # (K, B, 1)
        q_cent = (q1_top - q_bar_m) * valid_mask.float()               # (K, B, m)

        match = (top_a == actions.unsqueeze(-1)) & valid_mask          # (K, B, m)
        in_sm = match.any(dim=-1).float()                              # (K, B)
        q_cent_at = (q_cent * match.float()).sum(dim=-1)               # (K, B)

        inv_s = 1.0 / max(float(ret_scale), 1e-8)
        scale_w = (weights * inv_s).unsqueeze(-1)
        adv = g_lam - v_state                                          # (K, B)

        # X_t = (w_t / sg(S)) * J_log(a_t) * (G_t - V(s_t))
        X_t = scale_w * j_log_at * adv.unsqueeze(-1)                   # (K, B, A)

        # Analytical term with exact unimix Jacobian
        rq = top_raw_p * q_cent                                        # (K, B, m)
        scatter_rq = torch.zeros_like(probs)
        scatter_rq.scatter_add_(-1, top_a, rq)
        sum_rq = rq.sum(dim=-1, keepdim=True)
        analytic_grad = (1.0 - unimix) * (scatter_rq - raw_p * sum_rq) # (K, B, A)

        C_t = scale_w * (j_log_at * (in_sm * q_cent_at).unsqueeze(-1) - analytic_grad)

        # Per-horizon cov/var (K,) and global pooled
        cov_xc_step = (X_t * C_t).sum(dim=-1).mean(dim=1)              # (K,)
        var_c_step = (C_t * C_t).sum(dim=-1).mean(dim=1)               # (K,)
        alpha_star_step = (cov_xc_step / (var_c_step + eps)).clamp(0.0, 1.0)
        cov_xc = cov_xc_step.mean()
        var_c = var_c_step.mean()
        alpha_star = (cov_xc / (var_c + eps)).clamp(0.0, 1.0)

        # Scale by 1 / sg(S) BEFORE scalar cov/var for beta*[t]
        c_v = in_sm * q_cent_at - (top_p * q_cent).sum(dim=-1)
        adv_s = adv * inv_s
        cv_s = c_v * inv_s
        cov_v_step = (adv_s * cv_s).mean(dim=1)                        # (K,)
        var_cv_step = (cv_s * cv_s).mean(dim=1)                        # (K,)
        beta_star_step = (cov_v_step / (var_cv_step + eps)).clamp(0.0, 1.0)
        cov_v = cov_v_step.mean()
        var_cv = var_cv_step.mean()
        beta_star = (cov_v / (var_cv + eps)).clamp(0.0, 1.0)

        return {
            "X_t": X_t,
            "C_t": C_t,
            "cov_xc": cov_xc,
            "var_c": var_c,
            "cov_xc_step": cov_xc_step,
            "var_c_step": var_c_step,
            "alpha_star": alpha_star,
            "alpha_star_step": alpha_star_step,
            "c_v": c_v,
            "cov_v": cov_v,
            "var_cv": var_cv,
            "cov_v_step": cov_v_step,
            "var_cv_step": var_cv_step,
            "beta_star": beta_star,
            "beta_star_step": beta_star_step,
            "q_bar_m": q_bar_m.squeeze(-1),
            "q_cent": q_cent,
            "in_sm": in_sm,
            "q_cent_at": q_cent_at,
            "top_p_mass": top_p.sum(dim=-1).mean(),
        }


def build_actor_loss_arm(
    arm: str,
    act_logits: torch.Tensor,   # (H, B, A) — requires_grad=True
    actions: torch.Tensor,      # (H, B)
    g_lam: torch.Tensor,        # (H, B)  (pass g_act for recursive SiblingPG!)
    v_state: torch.Tensor,      # (H, B)
    weights: torch.Tensor,      # (H, B)
    ret_scale: float,
    rewards: torch.Tensor,      # (H, B)
    continues: torch.Tensor,    # (H, B)
    v_slow_all: torch.Tensor,   # (H+1, B)
    sib: dict[str, torch.Tensor] | None,
    alpha_use: float | torch.Tensor,
    unimix: float = 0.01,
    gamma: float = 0.997,
    lam: float = 0.95,
    ent_coef: float = 3e-4,
    only_branched_steps: bool = False,
) -> torch.Tensor:
    """Build exact differentiable actor loss for each arm:
    - B0_REINFORCE
    - Veto1a_NaiveAlpha1_FullRB (naive Expected-SARSA(lambda) + alpha=1 EPG, no lag baseline!)
    - Veto1h_ModelBased_1ply_EPG (pure 1-ply Q^(1) EPG with zero residual term!)
    - Abl_NoLagBaseline (alpha=1 with lag baseline omitted on residual)
    - SiblingPG_WM (exact unbiased Top-m Adaptive CV; supports scalar or per-horizon alpha_use (K,))
    """
    H, B, A = act_logits.shape
    probs = unimix_probs(act_logits, unimix=unimix)
    log_probs = torch.log(probs.clamp_min(1e-8))
    lp_at = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)  # (H, B)
    ent = -(probs * log_probs).sum(dim=-1)                           # (H, B)
    w_scaled = (weights / max(float(ret_scale), 1e-8)).detach()      # (H, B)

    if only_branched_steps and sib is not None:
        step_mask = torch.zeros(H, 1, device=act_logits.device, dtype=torch.float32)
        step_mask[sib["step_indices"], 0] = 1.0
    else:
        step_mask = torch.ones(H, 1, device=act_logits.device, dtype=torch.float32)

    adv_reinforce = (g_lam - v_state).detach()

    if arm == "B0_REINFORCE" or sib is None:
        pg = -(w_scaled * step_mask * lp_at * adv_reinforce).mean()
        return pg - ent_coef * (step_mask * ent).mean()

    idx_t = sib["step_indices"]      # (K,)
    top_a = sib["top_a"]             # (K, B, m)
    valid_mask = sib["valid_mask"]   # (K, B, m)
    q1_top = sib["q1_top"].detach()  # (K, B, m)

    probs_k = probs[idx_t]           # (K, B, A)
    top_p_grad = probs_k.gather(-1, top_a) * valid_mask.float()  # differentiable in theta!
    top_p_det = top_p_grad.detach()
    mass_m = top_p_det.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    q_bar_m = (top_p_det * q1_top).sum(dim=-1, keepdim=True) / mass_m  # (K, B, 1)
    q_cent = ((q1_top - q_bar_m) * valid_mask.float()).detach()

    acts_k = actions[idx_t]
    match = (top_a == acts_k.unsqueeze(-1)) & valid_mask
    in_sm = match.any(dim=-1).float()
    q_cent_at = (q_cent * match.float()).sum(dim=-1)  # (K, B)

    if arm == "Veto1h_ModelBased_1ply_EPG":
        # Pure 1-ply model-based EPG: sum_{a in S_m} grad pi(a) * (Q1(a) - Q_bar_m), NO sampled residual!
        analytic = torch.zeros(H, B, device=act_logits.device)
        analytic[idx_t] = (top_p_grad * q_cent).sum(dim=-1)
        pg = -(w_scaled * step_mask * analytic).mean()
        return pg - ent_coef * (step_mask * ent).mean()

    if arm == "Veto1a_NaiveAlpha1_FullRB":
        with torch.no_grad():
            q_bar_full = torch.zeros(H, B, device=act_logits.device)
            is_br = torch.zeros(H, device=act_logits.device, dtype=torch.bool)
            is_br[idx_t] = True
            q_bar_full[idx_t] = q_bar_m.squeeze(-1)
            g_tilde = torch.zeros(H, B, device=act_logits.device)
            nxt = v_slow_all[-1]
            for t in range(H - 1, -1, -1):
                if is_br[t]:
                    g_tilde[t] = q_bar_full[t] + gamma * continues[t] * lam * (nxt - v_slow_all[t + 1])
                else:
                    g_tilde[t] = rewards[t] + gamma * continues[t] * ((1.0 - lam) * v_slow_all[t + 1] + lam * nxt)
                nxt = g_tilde[t]
            g_tilde_next = torch.cat([g_tilde[1:], v_slow_all[-1:]], dim=0)
            res_naive = gamma * continues * lam * (g_tilde_next - v_slow_all[1:])  # (H, B)
        adv_used = adv_reinforce.clone()
        adv_used[idx_t] = res_naive[idx_t]
        analytic = torch.zeros(H, B, device=act_logits.device)
        analytic[idx_t] = (top_p_grad * q_cent).sum(dim=-1)
        pg = -(w_scaled * step_mask * (lp_at * adv_used.detach() + analytic)).mean()
        return pg - ent_coef * (step_mask * ent).mean()

    if arm == "Abl_NoLagBaseline":
        adv_used = adv_reinforce.clone()
        q1_at_k = (q1_top * match.float()).sum(dim=-1)
        adv_used[idx_t] = (g_lam[idx_t] - q1_at_k).detach()
        analytic = torch.zeros(H, B, device=act_logits.device)
        analytic[idx_t] = (top_p_grad * q_cent).sum(dim=-1)
        pg = -(w_scaled * step_mask * (lp_at * adv_used + analytic)).mean()
        return pg - ent_coef * (step_mask * ent).mean()

    # Exact Unbiased Top-m Adaptive CV (supports scalar or per-horizon alpha_use of shape (K,))
    if isinstance(alpha_use, torch.Tensor):
        alpha_k = alpha_use.to(device=act_logits.device, dtype=torch.float32).view(-1, 1)  # (K, 1)
    else:
        alpha_k = torch.full((idx_t.shape[0], 1), float(alpha_use), device=act_logits.device, dtype=torch.float32)

    adv_used = adv_reinforce.clone()
    adv_used[idx_t] = (adv_reinforce[idx_t] - alpha_k * in_sm * q_cent_at).detach()
    analytic = torch.zeros(H, B, device=act_logits.device)
    analytic[idx_t] = (alpha_k * (top_p_grad * q_cent).sum(dim=-1))
    pg = -(w_scaled * step_mask * (lp_at * adv_used + analytic)).mean()
    return pg - ent_coef * (step_mask * ent).mean()


def select_strided_steps(horizon: int, K: int, rng: np.random.Generator | None = None) -> list[int]:
    """Select K strided trunk steps in {0..H-1}, always including t=0."""
    K = min(max(int(K), 1), int(horizon))
    if K >= horizon:
        return list(range(horizon))
    if K == 1:
        return [0]
    # Uniformly strided indices starting at 0 (plus optional random offset within stride for K>=2)
    stride = horizon / float(K)
    offset = 0.0 if rng is None else float(rng.uniform(0.0, max(stride - 1.0, 0.0)))
    steps = [0]
    for i in range(1, K):
        idx = int(round(i * stride + offset * 0.5))
        idx = min(max(idx, steps[-1] + 1), horizon - (K - i))
        steps.append(idx)
    return steps
