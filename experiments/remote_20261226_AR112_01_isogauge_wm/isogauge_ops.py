"""Core world-model architectures (R2-Dreamer, TD-MPC2), LaProp optimizer,
IsoGauge-WM rejuvenation operator (with external red-team P0-1..P0-5 patches),
and Veto-1 baseline operators.

Strictly ZERO Actor/Critic components: Pure World-Model Isolation for AR112-01 Phase-0.0a.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers: symlog / symexp / RMSNorm (eps=1e-4 per R2-Dreamer) / SimNorm / BlockLinear
# ---------------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.clamp(torch.abs(x), max=15.0))


class RMSNorm(nn.Module):
    """R2-Dreamer / DreamerV3 RMSNorm with authentic default eps=1e-4 (P0-3)."""

    def __init__(self, dim: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.scale


class SimNorm(nn.Module):
    """TD-MPC2 Simplicial Normalization (V=8)."""

    def __init__(self, simnorm_dim: int = 8):
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


class BlockLinear(nn.Module):
    """DreamerV3 / R2-Dreamer BlockLinear(G=8) block-diagonal linear layer."""

    def __init__(self, in_features: int, out_features: int, groups: int = 8, bias: bool = True):
        super().__init__()
        assert in_features % groups == 0 and out_features % groups == 0
        self.in_features = in_features
        self.out_features = out_features
        self.groups = groups
        self.in_per_g = in_features // groups
        self.out_per_g = out_features // groups
        self.weight = nn.Parameter(torch.empty(groups, self.out_per_g, self.in_per_g))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_per_g)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape[:-1]
        n_batch = int(math.prod(shp))
        xg = x.reshape(n_batch, self.groups, self.in_per_g).transpose(0, 1)  # (G, B, in_g)
        yg = torch.bmm(xg, self.weight.transpose(1, 2)).transpose(0, 1)     # (B, G, out_g)
        y = yg.reshape(*shp, self.out_features)
        if self.bias is not None:
            y = y + self.bias
        return y


# ---------------------------------------------------------------------------
# Exact LaProp Optimizer (NM512/r2dreamer dreamer.py:L147)
# ---------------------------------------------------------------------------

class LaProp(torch.optim.Optimizer):
    """Exact LaProp optimizer (Ziyin et al., 2020) as used in R2-Dreamer."""

    def __init__(
        self,
        params,
        lr: float = 4e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-12,
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bc2 = 1.0 - beta2 ** step
                denom = torch.sqrt(exp_avg_sq / bc2) + eps
                norm_grad = grad / denom
                exp_avg.mul_(beta1).add_(norm_grad, alpha=1.0 - beta1)
                bc1 = 1.0 - beta1 ** step
                p.add_(exp_avg, alpha=-lr / bc1)
        return loss


# ---------------------------------------------------------------------------
# Fast Straight-Through OneHot Categorical (Unimix=0.01) & Corrected P0-4 Bound
# ---------------------------------------------------------------------------

def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    q = F.softmax(logits, dim=-1)
    c = logits.shape[-1]
    return (1.0 - unimix) * q + (unimix / float(c))


def st_unimix_sample(logits: torch.Tensor, unimix: float = 0.01, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = unimix_probs(logits, unimix=unimix)
    if deterministic:
        return probs, probs
    # Fast exact Gumbel-max categorical sampling (avoids slow Python Categorical object overhead)
    u = torch.empty_like(probs).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    idx = torch.argmax(torch.log(probs.clamp_min(1e-8)) + gumbel, dim=-1)
    onehot = F.one_hot(idx, num_classes=logits.shape[-1]).to(probs.dtype)
    st = onehot + probs - probs.detach()
    return st, probs


@torch.no_grad()
def compute_softmax_jacobian_stats(logits_grouped: torch.Tensor, unimix: float = 0.0) -> Dict[str, float]:
    """Exact spectral norm ||J(l)||_2 of dp/dl = (1-eps)(diag(q) - q q^T)
    and corrected P0-4 tight upper bound 2*(1-eps)*q_max*(1-q_max) (for q_max >= 0.5).
    """
    flat = logits_grouped.reshape(-1, logits_grouped.shape[-1])
    if flat.shape[0] > 1024:
        step = max(1, flat.shape[0] // 1024)
        flat = flat[::step][:1024]
    q = F.softmax(flat, dim=-1)
    top2 = torch.topk(flat, k=2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).mean().item()
    q_max = q.max(dim=-1).values
    # P0-4 tight bound: 2*(1-eps)*q_max*(1-q_max) when q_max >= 0.5, else 0.5*(1-eps)
    tight_ub = torch.where(
        q_max >= 0.5,
        2.0 * (1.0 - unimix) * q_max * (1.0 - q_max),
        torch.full_like(q_max, 0.5 * (1.0 - unimix)),
    ).mean().item()
    sub = q[:256]
    jac = (1.0 - unimix) * (torch.diag_embed(sub) - sub.unsqueeze(-1) * sub.unsqueeze(-2))
    svals = torch.linalg.svdvals(jac)
    exact_norm = svals[:, 0].mean().item()
    return {
        "jacobian_spectral_norm": float(exact_norm),
        "jacobian_tight_bound_p04": float(tight_ub),
        "logit_margin_mean": float(margin),
        "q_max_mean": float(q_max.mean().item()),
    }


def _barlow_twins_loss(z1: torch.Tensor, z2: torch.Tensor, lam_off: float = 5e-3) -> torch.Tensor:
    b, d = z1.shape
    if b < 4:
        return torch.tensor(0.0, device=z1.device, dtype=z1.dtype)
    z1_n = (z1 - z1.mean(dim=0, keepdim=True)) / (z1.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
    z2_n = (z2 - z2.mean(dim=0, keepdim=True)) / (z2.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
    c = (z1_n.T @ z2_n) / float(b)
    on_diag = torch.diagonal(c).add_(-1.0).pow_(2).sum()
    off_mask = ~torch.eye(d, device=c.device, dtype=torch.bool)
    off_diag = c[off_mask].pow_(2).sum()
    return (on_diag + lam_off * off_diag) / float(d)


# ---------------------------------------------------------------------------
# Architecture 1: R2-Dreamer World Model (P0-3 faithful: RMSNorm eps=1e-4,
# _dyn_gru excluded from scale reset, bias=False Barlow proj handled cleanly)
# ---------------------------------------------------------------------------

class R2DreamerWM(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        deter_dim: int = 256,
        hidden_dim: int = 256,
        n_cats: int = 16,
        n_classes: int = 32,
        groups: int = 8,
        unimix: float = 0.01,
        logit_cap: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.deter_dim = deter_dim
        self.hidden_dim = hidden_dim
        self.n_cats = n_cats
        self.n_classes = n_classes
        self.stoch_dim = n_cats * n_classes
        self.groups = groups
        self.unimix = unimix
        self.logit_cap = logit_cap

        # Encoder (Linear -> RMSNorm(eps=1e-4) -> SiLU)
        self.enc_l1 = nn.Linear(obs_dim, hidden_dim)
        self.enc_n1 = RMSNorm(hidden_dim, eps=1e-4)
        self.enc_l2 = nn.Linear(hidden_dim, hidden_dim)
        self.enc_n2 = RMSNorm(hidden_dim, eps=1e-4)

        # RSSM input projections
        self.in_deter = nn.Linear(deter_dim, deter_dim)
        self.in_deter_n = RMSNorm(deter_dim, eps=1e-4)
        self.in_stoch = nn.Linear(self.stoch_dim, deter_dim)
        self.in_stoch_n = RMSNorm(deter_dim, eps=1e-4)
        self.in_act = nn.Linear(act_dim, deter_dim)
        self.in_act_n = RMSNorm(deter_dim, eps=1e-4)

        # BlockLinear(G=8) GRU core: gru_l1 has RMSNorm, gru_gates (_dyn_gru) has NO RMSNorm (P0-3!)
        self.gru_l1 = BlockLinear(4 * deter_dim, deter_dim, groups=groups, bias=True)
        self.gru_n1 = RMSNorm(deter_dim, eps=1e-4)
        self.gru_gates = BlockLinear(deter_dim, 3 * deter_dim, groups=groups, bias=True)

        # Posterior & Prior categorical networks (unnormalized Linear -> OneHotDist unimix=0.01)
        self.obs_net_h = nn.Linear(deter_dim + hidden_dim, hidden_dim)
        self.obs_net_hn = RMSNorm(hidden_dim, eps=1e-4)
        self.obs_net_logit = nn.Linear(hidden_dim, self.stoch_dim)
        self.obs_logit_ln = nn.LayerNorm(self.stoch_dim) if logit_cap else None

        self.img_net_h = nn.Linear(deter_dim, hidden_dim)
        self.img_net_hn = RMSNorm(hidden_dim, eps=1e-4)
        self.img_net_logit = nn.Linear(hidden_dim, self.stoch_dim)
        self.img_logit_ln = nn.LayerNorm(self.stoch_dim) if logit_cap else None

        # Barlow-Twins projectors (bias=False per networks.py:L386, P0-3)
        self.bt_post = nn.Linear(deter_dim + self.stoch_dim, 128, bias=False)
        self.bt_enc = nn.Linear(hidden_dim, 128, bias=False)

        # Reward & physical observation prediction heads (for pure-WM eval)
        feat_dim = deter_dim + self.stoch_dim
        self.rew_l1 = nn.Linear(feat_dim, hidden_dim)
        self.rew_n1 = RMSNorm(hidden_dim, eps=1e-4)
        self.rew_out = nn.Linear(hidden_dim, 1)

        self.obs_l1 = nn.Linear(feat_dim, hidden_dim)
        self.obs_n1 = RMSNorm(hidden_dim, eps=1e-4)
        self.obs_out = nn.Linear(hidden_dim, obs_dim)

    def get_rejuvenation_layers(self) -> List[Tuple[str, nn.Module, str]]:
        """Dynamic layer-type tagging faithful to P0-3:
        - 'norm_hidden': immediately followed by RMSNorm/LayerNorm (scale reset safe)
        - 'gate_readout': _dyn_gru gates WITHOUT RMSNorm (c_ell MUST be 1.0!)
        - 'logit_readout': unnormalized categorical logit head (c_ell MUST be 1.0!)
        """
        return [
            ("enc_l1", self.enc_l1, "norm_hidden"),
            ("enc_l2", self.enc_l2, "norm_hidden"),
            ("in_deter", self.in_deter, "norm_hidden"),
            ("in_stoch", self.in_stoch, "norm_hidden"),
            ("in_act", self.in_act, "norm_hidden"),
            ("gru_l1", self.gru_l1, "norm_hidden"),
            ("gru_gates", self.gru_gates, "gate_readout"),
            ("obs_net_h", self.obs_net_h, "norm_hidden"),
            ("obs_net_logit", self.obs_net_logit, "logit_readout"),
            ("img_net_h", self.img_net_h, "norm_hidden"),
            ("img_net_logit", self.img_net_logit, "logit_readout"),
        ]

    def get_norm_modules(self) -> List[Tuple[str, nn.Module]]:
        mods: List[Tuple[str, nn.Module]] = [
            ("enc_n1", self.enc_n1),
            ("enc_n2", self.enc_n2),
            ("gru_n1", self.gru_n1),
            ("obs_net_hn", self.obs_net_hn),
            ("img_net_hn", self.img_net_hn),
        ]
        return mods

    def encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        x = symlog(obs)
        x = F.silu(self.enc_n1(self.enc_l1(x)))
        x = F.silu(self.enc_n2(self.enc_l2(x)))
        return x

    def _cap_logits(self, logits: torch.Tensor, ln: Optional[nn.LayerNorm]) -> torch.Tensor:
        if self.logit_cap and ln is not None:
            logits = 10.0 * torch.tanh(ln(logits) / 10.0)
        return logits

    def gru_step(
        self, deter: torch.Tensor, stoch: torch.Tensor, act: torch.Tensor, ha_pre: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        b = deter.shape[0]
        hd = F.silu(self.in_deter_n(self.in_deter(deter)))
        hs = F.silu(self.in_stoch_n(self.in_stoch(stoch)))
        ha = ha_pre if ha_pre is not None else F.silu(self.in_act_n(self.in_act(act)))
        g = self.groups
        per_g = self.deter_dim // g
        cat = torch.cat(
            [
                deter.view(b, g, per_g),
                hd.view(b, g, per_g),
                hs.view(b, g, per_g),
                ha.view(b, g, per_g),
            ],
            dim=-1,
        ).reshape(b, 4 * self.deter_dim)
        h = F.silu(self.gru_n1(self.gru_l1(cat)))
        gates = self.gru_gates(h)
        reset, cand, update = torch.chunk(gates, 3, dim=-1)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1.0)
        return update * cand + (1.0 - update) * deter

    def prior_logits(self, deter: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.img_net_hn(self.img_net_h(deter)))
        logits = self._cap_logits(self.img_net_logit(h), self.img_logit_ln)
        return logits.view(*deter.shape[:-1], self.n_cats, self.n_classes)

    def post_logits(self, deter: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.obs_net_hn(self.obs_net_h(torch.cat([deter, enc], dim=-1))))
        logits = self._cap_logits(self.obs_net_logit(h), self.obs_logit_ln)
        return logits.view(*deter.shape[:-1], self.n_cats, self.n_classes)

    def decode_heads(self, deter: torch.Tensor, stoch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat([deter, stoch], dim=-1)
        rh = F.silu(self.rew_n1(self.rew_l1(feat)))
        rew_sym = self.rew_out(rh).squeeze(-1)
        oh = F.silu(self.obs_n1(self.obs_l1(feat)))
        obs_sym = self.obs_out(oh)
        return obs_sym, rew_sym

    def compute_loss(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor, rew_seq: torch.Tensor, return_info: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, t_len, _ = obs_seq.shape
        device = obs_seq.device
        enc_seq = self.encode_obs(obs_seq)
        ha_seq = F.silu(self.in_act_n(self.in_act(act_seq)))

        deter = torch.zeros(b, self.deter_dim, device=device, dtype=obs_seq.dtype)
        stoch = torch.zeros(b, self.stoch_dim, device=device, dtype=obs_seq.dtype)

        deters, stochs, post_l_list, prior_l_list = [], [], [], []
        for t in range(t_len):
            if t > 0:
                deter = self.gru_step(deter, stoch, act_seq[:, t - 1], ha_pre=ha_seq[:, t - 1])
            pr_l = self.prior_logits(deter)
            po_l = self.post_logits(deter, enc_seq[:, t])
            st, _ = st_unimix_sample(po_l, unimix=self.unimix, deterministic=False)
            stoch = st.reshape(b, self.stoch_dim)
            deters.append(deter)
            stochs.append(stoch)
            post_l_list.append(po_l)
            prior_l_list.append(pr_l)

        deters_t = torch.stack(deters, dim=1)
        stochs_t = torch.stack(stochs, dim=1)
        post_l = torch.stack(post_l_list, dim=1)
        prior_l = torch.stack(prior_l_list, dim=1)

        p_post = unimix_probs(post_l, self.unimix)
        p_prior = unimix_probs(prior_l, self.unimix)
        log_post = torch.log(p_post.clamp_min(1e-8))
        log_prior = torch.log(p_prior.clamp_min(1e-8))

        kl_dyn_raw = (p_post.detach() * (log_post.detach() - log_prior)).sum(dim=(-1, -2))
        kl_rep_raw = (p_post * (log_post - log_prior.detach())).sum(dim=(-1, -2))
        kl_dyn = torch.clamp(kl_dyn_raw, min=1.0).mean()
        kl_rep = torch.clamp(kl_rep_raw, min=1.0).mean()

        obs_sym_pred, rew_sym_pred = self.decode_heads(deters_t, stochs_t)
        obs_loss = F.mse_loss(obs_sym_pred, symlog(obs_seq))
        rew_loss = F.mse_loss(rew_sym_pred, symlog(rew_seq))

        feat_flat = torch.cat([deters_t, stochs_t], dim=-1).reshape(b * t_len, -1)
        enc_flat = enc_seq.reshape(b * t_len, -1)
        bt_loss = _barlow_twins_loss(self.bt_post(feat_flat), self.bt_enc(enc_flat))

        total = obs_loss + rew_loss + 1.0 * kl_dyn + 0.1 * kl_rep + 0.05 * bt_loss
        if not return_info:
            return total, {}
        info = {
            "total": float(total.item()),
            "obs_loss": float(obs_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "kl_dyn": float(kl_dyn_raw.mean().item()),
            "bt_loss": float(bt_loss.item()),
        }
        return total, info

    @torch.no_grad()
    def open_loop_rollout(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor, rew_seq: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        b, t_len, _ = obs_seq.shape
        device = obs_seq.device
        enc0 = self.encode_obs(obs_seq[:, 0])
        deter = torch.zeros(b, self.deter_dim, device=device, dtype=obs_seq.dtype)
        po_l0 = self.post_logits(deter, enc0)
        st0, _ = st_unimix_sample(po_l0, unimix=self.unimix, deterministic=True)
        stoch = st0.reshape(b, self.stoch_dim)
        z0 = torch.cat([deter, stoch], dim=-1)

        obs_preds, rew_preds, latents, prior_logits_all = [], [], [z0], []
        o0, r0 = self.decode_heads(deter, stoch)
        obs_preds.append(symexp(o0))
        rew_preds.append(symexp(r0))

        for t in range(1, t_len):
            deter = self.gru_step(deter, stoch, act_seq[:, t - 1])
            pr_l = self.prior_logits(deter)
            prior_logits_all.append(pr_l)
            st, _ = st_unimix_sample(pr_l, unimix=self.unimix, deterministic=True)
            stoch = st.reshape(b, self.stoch_dim)
            latents.append(torch.cat([deter, stoch], dim=-1))
            ot, rt = self.decode_heads(deter, stoch)
            obs_preds.append(symexp(ot))
            rew_preds.append(symexp(rt))

        return {
            "obs_preds": torch.stack(obs_preds, dim=1),
            "rew_preds": torch.stack(rew_preds, dim=1),
            "latents": torch.stack(latents, dim=1),
            "post_logits_0": po_l0,
            "prior_logits": torch.stack(prior_logits_all, dim=1),
        }


# ---------------------------------------------------------------------------
# Architecture 2: TD-MPC2 World Model (P0-3 faithful: NormedLinear with
# nn.LayerNorm BEFORE SimNorm per nicklashansen/tdmpc2 layers.py:L107-132!)
# ---------------------------------------------------------------------------

class TDMPC2WM(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        lat_dim: int = 128,
        simnorm_dim: int = 8,
        logit_cap: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.lat_dim = lat_dim
        self.simnorm_dim = simnorm_dim
        self.logit_cap = logit_cap

        # Encoder: NormedLinear -> Mish -> NormedLinear -> Mish -> NormedLinear(act=SimNorm)
        self.enc_l1 = nn.Linear(obs_dim, hidden_dim)
        self.enc_n1 = nn.LayerNorm(hidden_dim)
        self.enc_l2 = nn.Linear(hidden_dim, hidden_dim)
        self.enc_n2 = nn.LayerNorm(hidden_dim)
        self.enc_out = nn.Linear(hidden_dim, lat_dim)
        self.enc_out_ln = nn.LayerNorm(lat_dim)  # Official TD-MPC2 NormedLinear (P0-3!)
        self.simnorm = SimNorm(simnorm_dim)

        # Dynamics f(z, a) -> z': NormedLinear -> Mish -> NormedLinear -> Mish -> NormedLinear(act=SimNorm)
        self.dyn_l1 = nn.Linear(lat_dim + act_dim, hidden_dim)
        self.dyn_n1 = nn.LayerNorm(hidden_dim)
        self.dyn_l2 = nn.Linear(hidden_dim, hidden_dim)
        self.dyn_n2 = nn.LayerNorm(hidden_dim)
        self.dyn_out = nn.Linear(hidden_dim, lat_dim)
        self.dyn_out_ln = nn.LayerNorm(lat_dim)  # Official TD-MPC2 NormedLinear (P0-3!)

        # Reward & physical observation readout heads
        self.rew_l1 = nn.Linear(lat_dim + act_dim, hidden_dim)
        self.rew_n1 = nn.LayerNorm(hidden_dim)
        self.rew_out = nn.Linear(hidden_dim, 1)

        self.obs_l1 = nn.Linear(lat_dim, hidden_dim)
        self.obs_n1 = nn.LayerNorm(hidden_dim)
        self.obs_out = nn.Linear(hidden_dim, obs_dim)

    def get_rejuvenation_layers(self) -> List[Tuple[str, nn.Module, str]]:
        # P0-3: enc_out and dyn_out ARE immediately followed by LayerNorm in official TD-MPC2!
        return [
            ("enc_l1", self.enc_l1, "norm_hidden"),
            ("enc_l2", self.enc_l2, "norm_hidden"),
            ("enc_out", self.enc_out, "norm_hidden"),
            ("dyn_l1", self.dyn_l1, "norm_hidden"),
            ("dyn_l2", self.dyn_l2, "norm_hidden"),
            ("dyn_out", self.dyn_out, "norm_hidden"),
        ]

    def get_norm_modules(self) -> List[Tuple[str, nn.Module]]:
        return [
            ("enc_n1", self.enc_n1),
            ("enc_n2", self.enc_n2),
            ("enc_out_ln", self.enc_out_ln),
            ("dyn_n1", self.dyn_n1),
            ("dyn_n2", self.dyn_n2),
            ("dyn_out_ln", self.dyn_out_ln),
        ]

    def encoder_params(self) -> List[nn.Parameter]:
        mods = [self.enc_l1, self.enc_n1, self.enc_l2, self.enc_n2, self.enc_out, self.enc_out_ln]
        return [p for m in mods for p in m.parameters()]

    def non_encoder_params(self) -> List[nn.Parameter]:
        enc_ids = {id(p) for p in self.encoder_params()}
        return [p for p in self.parameters() if id(p) not in enc_ids]

    def encode_with_logits(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.mish(self.enc_n1(self.enc_l1(obs)))
        x = F.mish(self.enc_n2(self.enc_l2(x)))
        logits = self.enc_out_ln(self.enc_out(x))
        if self.logit_cap:
            logits = 10.0 * torch.tanh(logits / 10.0)
        return self.simnorm(logits), logits

    def step_with_logits(self, z: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([z, act], dim=-1)
        x = F.mish(self.dyn_n1(self.dyn_l1(x)))
        x = F.mish(self.dyn_n2(self.dyn_l2(x)))
        logits = self.dyn_out_ln(self.dyn_out(x))
        if self.logit_cap:
            logits = 10.0 * torch.tanh(logits / 10.0)
        return self.simnorm(logits), logits

    def decode_obs(self, z: torch.Tensor) -> torch.Tensor:
        return self.obs_out(F.mish(self.obs_n1(self.obs_l1(z))))

    def decode_rew(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.rew_out(F.mish(self.rew_n1(self.rew_l1(torch.cat([z, act], dim=-1))))).squeeze(-1)

    def compute_loss(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor, rew_seq: torch.Tensor, horizon: int = 5, rho: float = 0.5, return_info: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, t_len, _ = obs_seq.shape
        h_steps = min(horizon, t_len - 1)
        z, _ = self.encode_with_logits(obs_seq[:, 0])
        obs_loss = F.mse_loss(self.decode_obs(z), symlog(obs_seq[:, 0]))
        cons_loss = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
        rew_loss = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)

        w_sum = 0.0
        for t in range(h_steps):
            wt = rho ** t
            w_sum += wt
            r_pred = self.decode_rew(z, act_seq[:, t])
            rew_loss = rew_loss + wt * F.mse_loss(r_pred, symlog(rew_seq[:, t]))
            z, _ = self.step_with_logits(z, act_seq[:, t])
            with torch.no_grad():
                z_tgt, _ = self.encode_with_logits(obs_seq[:, t + 1])
            cons_loss = cons_loss + wt * F.mse_loss(z, z_tgt)
            obs_loss = obs_loss + wt * F.mse_loss(self.decode_obs(z), symlog(obs_seq[:, t + 1]))

        cons_loss = cons_loss / max(w_sum, 1e-8)
        rew_loss = rew_loss / max(w_sum, 1e-8)
        obs_loss = obs_loss / (1.0 + w_sum)
        total = 20.0 * cons_loss + 1.0 * obs_loss + 1.0 * rew_loss
        if not return_info:
            return total, {}
        info = {
            "total": float(total.item()),
            "cons_loss": float(cons_loss.item()),
            "obs_loss": float(obs_loss.item()),
            "rew_loss": float(rew_loss.item()),
        }
        return total, info

    @torch.no_grad()
    def open_loop_rollout(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor, rew_seq: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        b, t_len, _ = obs_seq.shape
        z, enc_logits0 = self.encode_with_logits(obs_seq[:, 0])
        obs_preds = [symexp(self.decode_obs(z))]
        rew_preds = [symexp(self.decode_rew(z, act_seq[:, 0]))]
        latents = [z]
        dyn_logits_all = []

        for t in range(1, t_len):
            z, dl = self.step_with_logits(z, act_seq[:, t - 1])
            dyn_logits_all.append(dl)
            latents.append(z)
            obs_preds.append(symexp(self.decode_obs(z)))
            rew_preds.append(symexp(self.decode_rew(z, act_seq[:, min(t, t_len - 1)])))

        return {
            "obs_preds": torch.stack(obs_preds, dim=1),
            "rew_preds": torch.stack(rew_preds, dim=1),
            "latents": torch.stack(latents, dim=1),
            "enc_logits_0": enc_logits0.view(b, -1, self.simnorm_dim),
            "dyn_logits": torch.stack(dyn_logits_all, dim=1).view(b, t_len - 1, -1, self.simnorm_dim),
        }


# ---------------------------------------------------------------------------
# Parseval Regularization (Veto1c_AdamW_wd1e-4_plus_Parseval, P0-5)
# ---------------------------------------------------------------------------

def parseval_reg_loss(model: nn.Module) -> torch.Tensor:
    reg = torch.tensor(0.0, device=next(model.parameters()).device, dtype=torch.float32)
    cnt = 0
    for _, mod, ltype in model.get_rejuvenation_layers():
        if ltype != "norm_hidden":
            continue
        if isinstance(mod, BlockLinear):
            for g in range(mod.groups):
                w = mod.weight[g]
                m, n = w.shape
                if m <= n:
                    gram = w @ w.T
                    eye = torch.eye(m, device=w.device, dtype=w.dtype)
                else:
                    gram = w.T @ w
                    eye = torch.eye(n, device=w.device, dtype=w.dtype)
                reg = reg + torch.mean((gram - eye) ** 2)
                cnt += 1
        elif isinstance(mod, nn.Linear):
            w = mod.weight
            m, n = w.shape
            if m <= n:
                gram = w @ w.T
                eye = torch.eye(m, device=w.device, dtype=w.dtype)
            else:
                gram = w.T @ w
                eye = torch.eye(n, device=w.device, dtype=w.dtype)
            reg = reg + torch.mean((gram - eye) ** 2)
            cnt += 1
    return reg / float(max(1, cnt))


# ---------------------------------------------------------------------------
# Activation Collection & Spectral / Covariance / Effective-Rank Forensics (P0-5)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_layer_activations(
    model: nn.Module,
    obs_seq: torch.Tensor,
    act_seq: torch.Tensor,
    rew_seq: torch.Tensor,
    max_samples: int = 2048,
) -> Dict[str, torch.Tensor]:
    layers = model.get_rejuvenation_layers()
    captured: Dict[str, List[torch.Tensor]] = {name: [] for name, _, _ in layers}
    hooks = []

    def _make_hook(lname: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach()
            x = x.reshape(-1, x.shape[-1])
            captured[lname].append(x)
        return _hook

    for name, mod, _ in layers:
        hooks.append(mod.register_forward_hook(_make_hook(name)))

    try:
        model.eval()
        bs = min(64, obs_seq.shape[0])
        for start in range(0, obs_seq.shape[0], bs):
            ob = obs_seq[start : start + bs]
            ac = act_seq[start : start + bs]
            rw = rew_seq[start : start + bs]
            if isinstance(model, R2DreamerWM):
                model.compute_loss(ob, ac, rw)
            else:
                model.compute_loss(ob, ac, rw, horizon=min(5, ob.shape[1] - 1))
    finally:
        for h in hooks:
            h.remove()
        model.train()

    out: Dict[str, torch.Tensor] = {}
    for name, chunks in captured.items():
        if not chunks:
            continue
        a = torch.cat(chunks, dim=0)
        if a.shape[0] > max_samples:
            step = max(1, a.shape[0] // max_samples)
            a = a[::step][:max_samples]
        out[name] = a
    return out


def _effective_rank_from_sv(s: torch.Tensor) -> float:
    s = s.clamp_min(0.0)
    total = s.sum()
    if total.item() <= 1e-12:
        return 0.0
    p = (s / total).clamp_min(1e-12)
    h = -(p * torch.log(p)).sum()
    return float(torch.exp(h).item())


@torch.no_grad()
def compute_plasticity_forensics(
    model: nn.Module,
    val_obs: torch.Tensor,
    val_act: torch.Tensor,
    val_rew: torch.Tensor,
) -> Dict[str, Any]:
    """Measure weight eRank, min/max sv ratio, pre-norm weight norm, LayerNorm/RMSNorm gain norm,
    activation eRank, per-layer input covariance effective rank fraction r_eff(C_l)/d_in (P0-5),
    and exact straight-through Softmax Jacobian spectral norm.
    """
    layers = model.get_rejuvenation_layers()
    w_eranks, w_sv_ratios, pre_norm_norms = [], [], []
    per_layer_w_erank: Dict[str, float] = {}
    for name, mod, ltype in layers:
        if isinstance(mod, BlockLinear):
            g_ranks = []
            for g in range(mod.groups):
                sv = torch.linalg.svdvals(mod.weight[g])
                er = _effective_rank_from_sv(sv)
                w_eranks.append(er)
                g_ranks.append(er)
                w_sv_ratios.append(float((sv[-1] / sv[0].clamp_min(1e-12)).item()))
            per_layer_w_erank[name] = float(sum(g_ranks) / len(g_ranks))
            if ltype == "norm_hidden":
                pre_norm_norms.append(float(mod.weight.norm().item()))
        elif isinstance(mod, nn.Linear):
            sv = torch.linalg.svdvals(mod.weight)
            er = _effective_rank_from_sv(sv)
            w_eranks.append(er)
            per_layer_w_erank[name] = er
            w_sv_ratios.append(float((sv[-1] / sv[0].clamp_min(1e-12)).item()))
            if ltype == "norm_hidden":
                pre_norm_norms.append(float(mod.weight.norm().item()))

    # Monitor LayerNorm/RMSNorm gain & bias norms (P0-3)
    norm_gain_norms = {}
    for nname, nmod in model.get_norm_modules():
        if hasattr(nmod, "weight") and nmod.weight is not None:
            norm_gain_norms[f"{nname}_w"] = float(nmod.weight.norm().item())
        if hasattr(nmod, "bias") and nmod.bias is not None:
            norm_gain_norms[f"{nname}_b"] = float(nmod.bias.norm().item())
        if hasattr(nmod, "scale") and nmod.scale is not None:
            norm_gain_norms[f"{nname}_s"] = float(nmod.scale.norm().item())

    # Activation eRank & input covariance effective rank fraction r_eff(C_l) / d_in (P0-5)
    acts = collect_layer_activations(model, val_obs[:64], val_act[:64], val_rew[:64], max_samples=1024)
    act_eranks = []
    cov_erank_fracs: Dict[str, float] = {}
    for name, a in acts.items():
        ac = a - a.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(ac)
        er_a = _effective_rank_from_sv(sv)
        act_eranks.append(er_a)
        # Covariance eigenvalues are proportional to sv^2
        cov_eig = sv * sv
        er_c = _effective_rank_from_sv(cov_eig)
        cov_erank_fracs[name] = float(er_c / float(a.shape[-1]))

    roll = model.open_loop_rollout(val_obs[:64], val_act[:64], val_rew[:64])
    if isinstance(model, R2DreamerWM):
        j_post = compute_softmax_jacobian_stats(roll["post_logits_0"], unimix=model.unimix)
        j_prior = compute_softmax_jacobian_stats(roll["prior_logits"], unimix=model.unimix)
        j_stats = {
            "logit_jacobian_norm": 0.5 * (j_post["jacobian_spectral_norm"] + j_prior["jacobian_spectral_norm"]),
            "logit_jacobian_post": j_post["jacobian_spectral_norm"],
            "logit_jacobian_prior": j_prior["jacobian_spectral_norm"],
            "logit_margin_mean": 0.5 * (j_post["logit_margin_mean"] + j_prior["logit_margin_mean"]),
        }
    else:
        j_enc = compute_softmax_jacobian_stats(roll["enc_logits_0"], unimix=0.0)
        j_dyn = compute_softmax_jacobian_stats(roll["dyn_logits"], unimix=0.0)
        j_stats = {
            "logit_jacobian_norm": 0.5 * (j_enc["jacobian_spectral_norm"] + j_dyn["jacobian_spectral_norm"]),
            "logit_jacobian_enc": j_enc["jacobian_spectral_norm"],
            "logit_jacobian_dyn": j_dyn["jacobian_spectral_norm"],
            "logit_margin_mean": 0.5 * (j_enc["logit_margin_mean"] + j_dyn["logit_margin_mean"]),
        }

    return {
        "weight_erank_mean": float(sum(w_eranks) / max(1, len(w_eranks))),
        "weight_min_sv_ratio_mean": float(sum(w_sv_ratios) / max(1, len(w_sv_ratios))),
        "pre_norm_weight_norm_mean": float(sum(pre_norm_norms) / max(1, len(pre_norm_norms))),
        "act_erank_mean": float(sum(act_eranks) / max(1, len(act_eranks))),
        "cov_erank_frac_mean": float(sum(cov_erank_fracs.values()) / max(1, len(cov_erank_fracs))),
        "cov_erank_frac_by_layer": cov_erank_fracs,
        "weight_erank_by_layer": per_layer_w_erank,
        "norm_gain_norms": norm_gain_norms,
        **j_stats,
    }


# ---------------------------------------------------------------------------
# Polar / Nullspace-Orthogonal Target Helpers (with P0-2 Wide-Layer Fix!)
# ---------------------------------------------------------------------------

def polar_ns10(w: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """Verbatim isaac7778/FIRE (arXiv:2602.08040): 10-step cubic Newton-Schulz from W / ||W||_F."""
    m, n = w.shape
    transposed = m > n
    x = w.T if transposed else w
    x = x / (torch.linalg.norm(x, ord="fro") + 1e-12)
    for _ in range(steps):
        xxt = x @ x.T
        x = 1.5 * x - 0.5 * (xxt @ x)
    return x.T if transposed else x


def polar_exact_svd(w: torch.Tensor, eps_scale: float = 1e-6) -> torch.Tensor:
    """Exact reduced-SVD polar isometry U V^T with tiny full-rank completion jitter."""
    m, n = w.shape
    jitter = eps_scale * (torch.linalg.norm(w, ord="fro") / math.sqrt(m * n) + 1e-12)
    u, _, vh = torch.linalg.svd(w + jitter * torch.randn_like(w), full_matrices=False)
    return u @ vh


def nullspace_row_orthonormal_target(
    w_eff: torch.Tensor,
    p_perp: torch.Tensor,
    s_ell: float,
    use_polar_for_tall_square: bool = True,
) -> torch.Tensor:
    """P0-2 Fix for Wide Layers (d_out < d_in):
    - When d_out >= d_in (square or tall): Polar(W_eff) has full n-dim row space spanning range(P_perp).
    - When d_out < d_in (WIDE layer): row(Polar(W_eff)) collapses inside range(C_l), causing
      Polar(W_eff) @ P_perp to lose 98.6%-99.4% of its energy!
      Fix: construct row-orthonormal completion STRICTLY INSIDE range(P_perp) by projecting
      random Gaussian G onto P_perp, computing SVD of G @ P_perp, keeping active nullspace
      directions, and normalizing singular values to s_ell.
    """
    m, n = w_eff.shape
    if m >= n and use_polar_for_tall_square:
        return s_ell * polar_exact_svd(w_eff)

    if m < n:
        g_rand = torch.randn_like(w_eff)
        z_perp = g_rand @ p_perp
        u, s, vh = torch.linalg.svd(z_perp, full_matrices=False)
        tol = 1e-6 * s[0].clamp_min(1e-12)
        mask = (s > tol).to(w_eff.dtype)
        q_perp = (u * mask.unsqueeze(0)) @ vh
        return s_ell * q_perp

    # Random orthogonal for tall/square ablation (Abl_RandomOrth_IsoGauge)
    w_rand = torch.empty_like(w_eff)
    nn.init.orthogonal_(w_rand)
    return s_ell * w_rand


def _target_rms_scale(w: torch.Tensor, ltype: str, s_max_mult: float = 1.5) -> Tuple[float, float]:
    """P0-3 strict layer-type gauge separation:
    - norm_hidden (immediately followed by RMSNorm/LayerNorm): positive scale invariance reset to sqrt(2/d_in).
    - gate_readout (_dyn_gru) & logit_readout: c_ell == 1.0 STRICTLY!
    """
    m, n = w.shape
    cur_scale = float((torch.linalg.norm(w, ord="fro") / math.sqrt(min(m, n))).item())
    base_scale = math.sqrt(2.0 / float(n))
    if ltype == "norm_hidden":
        s_ell = base_scale
        c_ell = s_ell / max(cur_scale, 1e-8)
        return s_ell, c_ell
    # Strict gauge lock for non-normalized layers (P0-3)
    s_max = s_max_mult * base_scale
    s_ell = min(max(cur_scale, 0.25 * base_scale), s_max)
    return s_ell, 1.0


def _reset_opt_state_full(optimizer: torch.optim.Optimizer, param: nn.Parameter) -> None:
    st = optimizer.state.get(param)
    if st is not None:
        if "exp_avg" in st:
            st["exp_avg"].zero_()
        if "exp_avg_sq" in st:
            st["exp_avg_sq"].fill_(st["exp_avg_sq"].mean().clamp_min(1e-12))


def _project_opt_state_p01(
    optimizer: torch.optim.Optimizer,
    param: nn.Parameter,
    p_mat: torch.Tensor,
    p_perp: torch.Tensor,
    block_idx: Optional[int] = None,
    zero_momentum: bool = False,
) -> None:
    """P0-1 Strictly Non-Negative Second-Moment Variance Propagation:
      m_new = 0 if zero_momentum else m @ P
      v_new = v @ (P ** 2) + (v_bar * ones_like(v)) @ (P_perp ** 2)
      assert (v_new >= 0).all()
    Works identically for rectangular and square layers with ZERO negative variance!
    """
    st = optimizer.state.get(param)
    if st is None:
        return
    p_sq = p_mat * p_mat
    pp_sq = p_perp * p_perp

    if block_idx is None:
        if "exp_avg" in st:
            if zero_momentum:
                st["exp_avg"].zero_()
            else:
                st["exp_avg"].copy_(st["exp_avg"] @ p_mat)
        if "exp_avg_sq" in st:
            v = st["exp_avg_sq"]
            v_bar = v.mean().clamp_min(1e-12)
            v_new = v @ p_sq + (v_bar * torch.ones_like(v)) @ pp_sq
            assert (v_new >= 0.0).all(), "P0-1 assertion failed: negative v_new!"
            v.copy_(v_new)
    else:
        if "exp_avg" in st:
            if zero_momentum:
                st["exp_avg"][block_idx].zero_()
            else:
                st["exp_avg"][block_idx].copy_(st["exp_avg"][block_idx] @ p_mat)
        if "exp_avg_sq" in st:
            v = st["exp_avg_sq"][block_idx]
            v_bar = v.mean().clamp_min(1e-12)
            v_new = v @ p_sq + (v_bar * torch.ones_like(v)) @ pp_sq
            assert (v_new >= 0.0).all(), "P0-1 assertion failed: negative block v_new!"
            v.copy_(v_new)


# ---------------------------------------------------------------------------
# Closed-Form Covariance Projector & All Rejuvenation Operators
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_cov_projector(
    a_mat: torch.Tensor,
    gamma: float = 0.02,
    centered: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute C, P = C(C + lam I)^{-1}, P_perp = I - P, a_mean, lam via single Cholesky."""
    n_samples, d_in = a_mat.shape
    a_mean = a_mat.mean(dim=0)
    a_use = (a_mat - a_mean.unsqueeze(0)) if centered else a_mat
    c_mat = (a_use.T @ a_use) / float(max(1, n_samples))
    tr_c = float(torch.trace(c_mat).item())
    lam = max(gamma * tr_c / float(d_in), 1e-6)

    eye = torch.eye(d_in, device=c_mat.device, dtype=c_mat.dtype)
    spd = 0.5 * (c_mat + c_mat.T) + lam * eye
    chol = torch.linalg.cholesky(spd)
    p_mat = torch.cholesky_solve(c_mat, chol).T
    p_perp = eye - p_mat
    return c_mat, p_mat, p_perp, a_mean, lam


@torch.no_grad()
def _solve_kkt_residual(
    w_eff: torch.Tensor, w_target: torch.Tensor, w_new: torch.Tensor, c_mat: torch.Tensor, lam: float
) -> float:
    resid = (w_new - w_eff) @ c_mat + lam * (w_new - w_target)
    denom = torch.linalg.norm(w_eff @ c_mat, ord="fro") + torch.linalg.norm(lam * w_target, ord="fro") + 1e-12
    return float((torch.linalg.norm(resid, ord="fro") / denom).item())


@torch.no_grad()
def apply_rejuvenation(
    method: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    replay_obs: torch.Tensor,
    replay_act: torch.Tensor,
    replay_rew: torch.Tensor,
    gamma: float = 0.02,
    sp_alpha: float = 0.8,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    layers = model.get_rejuvenation_layers()

    need_acts = method in (
        "IsoGauge_WM_Full",
        "IsoGauge_WM_g020",
        "IsoGauge_NoBiasLock",
        "Abl_RandomOrth_IsoGauge",
        "Veto1a_R3_Centered_BiasLock_Orth_g002",
        "Veto1a_R3_Centered_BiasLock_Orth_g020",
        "Veto1_Naive_R3_plus_FIRE",
    )
    acts = collect_layer_activations(model, replay_obs, replay_act, replay_rew, max_samples=2048) if need_acts else {}

    kkt_errs: List[float] = []
    mean_shifts: List[float] = []
    wide_null_fracs: List[float] = []

    for name, mod, ltype in layers:
        if isinstance(mod, BlockLinear):
            a_full = acts.get(name)
            for g in range(mod.groups):
                w = mod.weight[g]
                b_slice = mod.bias[g * mod.out_per_g : (g + 1) * mod.out_per_g] if mod.bias is not None else None
                a_g = a_full[:, g * mod.in_per_g : (g + 1) * mod.in_per_g] if a_full is not None else None
                kkt_e, m_sh, wn_f = _rejuvenate_single_weight(
                    method, w, b_slice, ltype, a_g, optimizer, mod.weight, gamma, sp_alpha, block_idx=g
                )
                if kkt_e is not None:
                    kkt_errs.append(kkt_e)
                if m_sh is not None:
                    mean_shifts.append(m_sh)
                if wn_f is not None:
                    wide_null_fracs.append(wn_f)
        elif isinstance(mod, nn.Linear):
            w = mod.weight
            b = mod.bias
            a_l = acts.get(name)
            kkt_e, m_sh, wn_f = _rejuvenate_single_weight(
                method, w, b, ltype, a_l, optimizer, mod.weight, gamma, sp_alpha, block_idx=None
            )
            if kkt_e is not None:
                kkt_errs.append(kkt_e)
            if m_sh is not None:
                mean_shifts.append(m_sh)
            if wn_f is not None:
                wide_null_fracs.append(wn_f)

    dt = time.perf_counter() - t0
    return {
        "rejuv_time_s": float(dt),
        "max_kkt_rel_err": float(max(kkt_errs)) if kkt_errs else 0.0,
        "max_mean_shift": float(max(mean_shifts)) if mean_shifts else 0.0,
        "min_wide_null_energy_frac": float(min(wide_null_fracs)) if wide_null_fracs else 0.0,
    }


def _rejuvenate_single_weight(
    method: str,
    w: torch.Tensor,
    b: Optional[torch.Tensor],
    ltype: str,
    a_mat: Optional[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    opt_param: nn.Parameter,
    gamma: float,
    sp_alpha: float,
    block_idx: Optional[int],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    m, n = w.shape
    base_scale = math.sqrt(2.0 / float(n))

    if method == "Veto1_FIRE_NS10":
        cur_scale = float((torch.linalg.norm(w, ord="fro") / math.sqrt(min(m, n))).item())
        target_s = base_scale if ltype == "norm_hidden" else cur_scale
        w.copy_(target_s * polar_ns10(w, steps=10))
        if block_idx is None or block_idx == 0:
            _reset_opt_state_full(optimizer, opt_param)
        return None, None, None

    if method in ("Veto1_FIRE_SVD", "Veto1b_FIRE_SVD_plus_50StepReplayAnchor"):
        cur_scale = float((torch.linalg.norm(w, ord="fro") / math.sqrt(min(m, n))).item())
        target_s = base_scale if ltype == "norm_hidden" else cur_scale
        w.copy_(target_s * polar_exact_svd(w))
        if block_idx is None or block_idx == 0:
            _reset_opt_state_full(optimizer, opt_param)
        return None, None, None

    if method == "Veto1_SP":
        w_rand = torch.empty_like(w)
        nn.init.kaiming_uniform_(w_rand, a=math.sqrt(5))
        w.copy_(sp_alpha * w + (1.0 - sp_alpha) * w_rand)
        if b is not None:
            b.mul_(sp_alpha)
        if block_idx is None or block_idx == 0:
            _reset_opt_state_full(optimizer, opt_param)
        return None, None, None

    if method in ("Veto1a_R3_Centered_BiasLock_Orth_g002", "Veto1a_R3_Centered_BiasLock_Orth_g020"):
        assert a_mat is not None
        # P0-5 #1 Lethal 2-line Steelman: ZERO SVD! Centered C_l + exact bias lock + nn.init.orthogonal_!
        g_use = 0.02 if method.endswith("g002") else 0.20
        c_mat, p_mat, p_perp, a_mean, lam = _compute_cov_projector(a_mat, gamma=g_use, centered=True)
        w_rand = torch.empty_like(w)
        nn.init.orthogonal_(w_rand)
        cur_scale = float((torch.linalg.norm(w, ord="fro") / math.sqrt(min(m, n))).item())
        target_s = base_scale if ltype == "norm_hidden" else cur_scale
        w_target = target_s * w_rand
        w_new = w @ p_mat + w_target @ p_perp
        kkt_e = _solve_kkt_residual(w, w_target, w_new, c_mat, lam)
        if b is not None:
            b.add_((w - w_new) @ a_mean)
        wn_f = float((torch.linalg.norm(w_new @ p_perp, ord="fro") / torch.linalg.norm(w_new, ord="fro").clamp_min(1e-12)).item()) if m < n else None
        w.copy_(w_new)
        _project_opt_state_p01(optimizer, opt_param, p_mat, p_perp, block_idx=block_idx)
        return kkt_e, 0.0, wn_f

    if method == "Veto1_Naive_R3_plus_FIRE":
        assert a_mat is not None
        c_mat, p_mat, p_perp, a_mean, lam = _compute_cov_projector(a_mat, gamma=gamma, centered=False)
        cur_scale = float((torch.linalg.norm(w, ord="fro") / math.sqrt(min(m, n))).item())
        w_target = cur_scale * polar_ns10(w, steps=10)
        w_new = w @ p_mat + w_target @ p_perp
        kkt_e = _solve_kkt_residual(w, w_target, w_new, c_mat, lam)
        m_shift = float(torch.linalg.norm((w_new - w) @ a_mean).item())
        w.copy_(w_new)
        if block_idx is None or block_idx == 0:
            _reset_opt_state_full(optimizer, opt_param)
        return kkt_e, m_shift, None

    if method in ("IsoGauge_WM_Full", "IsoGauge_WM_g020", "IsoGauge_NoBiasLock", "Abl_RandomOrth_IsoGauge"):
        assert a_mat is not None
        g_use = 0.20 if method == "IsoGauge_WM_g020" else gamma
        # Step 1 (P0-3): Layer-type gauge separation (c_ell=1.0 strictly for non-normalized layers!)
        s_ell, c_ell = _target_rms_scale(w, ltype)
        if ltype != "norm_hidden":
            assert c_ell == 1.0
        w_eff = c_ell * w
        b_eff = (c_ell * b) if b is not None else None

        # Step 2: Centered covariance projector via single Cholesky
        c_mat, p_mat, p_perp, a_mean, lam = _compute_cov_projector(a_mat, gamma=g_use, centered=True)

        # Step 3 (P0-2): Wide-layer nullspace orthonormal completion / tall-square Exact-SVD Polar
        use_polar = method != "Abl_RandomOrth_IsoGauge"
        w_iso = nullspace_row_orthonormal_target(w_eff, p_perp, s_ell, use_polar_for_tall_square=use_polar)
        w_new = w_eff @ p_mat + w_iso @ p_perp
        kkt_e = _solve_kkt_residual(w_eff, w_iso, w_new, c_mat, lam)
        wn_f = float((torch.linalg.norm(w_new @ p_perp, ord="fro") / torch.linalg.norm(w_new, ord="fro").clamp_min(1e-12)).item()) if m < n else None

        # Step 4: Exact mean-preserving bias compensation (skipped if bias is None or IsoGauge_NoBiasLock)
        if method != "IsoGauge_NoBiasLock":
            if b is not None and b_eff is not None:
                b_new = b_eff + (w_eff - w_new) @ a_mean
                m_shift = float(torch.linalg.norm((w_new @ a_mean + b_new) - (w_eff @ a_mean + b_eff)).item())
                b.copy_(b_new)
            else:
                m_shift = 0.0
        else:
            if b is not None and b_eff is not None:
                b.copy_(b_eff)
            m_shift = float(torch.linalg.norm((w_new - w_eff) @ a_mean).item())

        w.copy_(w_new)
        # Step 5 (P0-1): Strictly non-negative second-moment variance propagation!
        _project_opt_state_p01(optimizer, opt_param, p_mat, p_perp, block_idx=block_idx)
        return kkt_e, m_shift, wn_f

    raise ValueError(f"Unknown rejuvenation method: {method}")


@torch.no_grad()
def capture_initial_norms(model: nn.Module) -> Dict[str, torch.Tensor]:
    norms: Dict[str, torch.Tensor] = {}
    for name, mod, ltype in model.get_rejuvenation_layers():
        if ltype == "norm_hidden":
            if isinstance(mod, BlockLinear):
                norms[name] = torch.linalg.norm(mod.weight.reshape(mod.groups, -1), dim=-1).clone()
            elif isinstance(mod, nn.Linear):
                norms[name] = torch.linalg.norm(mod.weight).clone()
    return norms


@torch.no_grad()
def apply_nap_projection(model: nn.Module, init_norms: Dict[str, torch.Tensor]) -> None:
    for name, mod, ltype in model.get_rejuvenation_layers():
        if name not in init_norms:
            continue
        if isinstance(mod, BlockLinear):
            cur = torch.linalg.norm(mod.weight.reshape(mod.groups, -1), dim=-1).clamp_min(1e-8)
            ratio = (init_norms[name] / cur).view(mod.groups, 1, 1)
            mod.weight.mul_(ratio)
            if mod.bias is not None:
                mod.bias.mul_(ratio.squeeze(-1).repeat_interleave(mod.out_per_g))
        elif isinstance(mod, nn.Linear):
            cur = torch.linalg.norm(mod.weight).clamp_min(1e-8)
            ratio = init_norms[name] / cur
            mod.weight.mul_(ratio)
            if mod.bias is not None:
                mod.bias.mul_(ratio)


@torch.no_grad()
def verify_fp64_kkt_and_p0_patches() -> Dict[str, float]:
    """Upfront FP64 unit assertions for:
    - scope.json assert_kkt_rel_err_lt_1e_12
    - P0-1 strictly non-negative second-moment propagation on rectangular layers
    - P0-2 wide-layer (64x256, row(W) subset of range(C)) nullspace energy restoration (>0.20, not <0.02!)
    """
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 1. Square layer KKT + mean shift + P0-1 variance non-negativity
    w_sq = torch.randn(64, 64, generator=gen, dtype=torch.float64)
    u = torch.randn(256, 12, generator=gen, dtype=torch.float64)
    v_f = torch.randn(12, 64, generator=gen, dtype=torch.float64)
    a_sq = u @ v_f + 2.5 * torch.ones(1, 64, dtype=torch.float64)
    c_sq, p_sq, pp_sq, am_sq, lam_sq = _compute_cov_projector(a_sq, gamma=0.02, centered=True)
    w_iso_sq = nullspace_row_orthonormal_target(w_sq, pp_sq, math.sqrt(2.0 / 64.0))
    w_new_sq = w_sq @ p_sq + w_iso_sq @ pp_sq
    kkt_sq = _solve_kkt_residual(w_sq, w_iso_sq, w_new_sq, c_sq, lam_sq)
    b_sq = torch.randn(64, generator=gen, dtype=torch.float64)
    b_new_sq = b_sq + (w_sq - w_new_sq) @ am_sq
    mean_shift = float(torch.linalg.norm((w_new_sq @ am_sq + b_new_sq) - (w_sq @ am_sq + b_sq)).item())
    assert kkt_sq < 1e-12, f"FP64 KKT residual {kkt_sq} >= 1e-12!"
    assert mean_shift < 1e-12, f"FP64 mean shift {mean_shift} >= 1e-12!"

    # 2. P0-2 Wide layer (32 x 128) with FULL-ROW-RANK row(W) strictly inside rank-32 range(C)
    #    (exact red-team failure case where unpatched polar_exact_svd(W) @ P_perp collapses to <0.02!)
    u_w = torch.randn(512, 32, generator=gen, dtype=torch.float64)
    basis_w = torch.linalg.qr(torch.randn(128, 32, generator=gen, dtype=torch.float64))[0].T  # (32, 128)
    a_wide = u_w @ basis_w + 1.5 * torch.ones(1, 128, dtype=torch.float64)
    w_wide_raw = torch.randn(32, 32, generator=gen, dtype=torch.float64) @ basis_w
    s_wide, c_wide = _target_rms_scale(w_wide_raw, "norm_hidden")
    w_wide = c_wide * w_wide_raw
    c_w, p_w, pp_w, am_w, lam_w = _compute_cov_projector(a_wide, gamma=0.02, centered=True)
    w_iso_wide = nullspace_row_orthonormal_target(w_wide, pp_w, s_wide)
    w_new_wide = w_wide @ p_w + w_iso_wide @ pp_w
    kkt_wide = _solve_kkt_residual(w_wide, w_iso_wide, w_new_wide, c_w, lam_w)
    wide_null_frac = float((torch.linalg.norm(w_new_wide @ pp_w, ord="fro") / torch.linalg.norm(w_new_wide, ord="fro")).item())
    old_null_frac = float((torch.linalg.norm((s_wide * polar_exact_svd(w_wide)) @ pp_w, ord="fro") / torch.linalg.norm(w_wide, ord="fro")).item())
    assert kkt_wide < 1e-12, f"Wide FP64 KKT {kkt_wide} >= 1e-12!"
    assert wide_null_frac > 0.50 and old_null_frac < 0.05, f"P0-2 wide test unexpected: patched={wide_null_frac}, unpatched={old_null_frac}"

    # 3. P0-1 Non-negative second-moment propagation on rectangular (32 x 128)
    v_rect = torch.rand(32, 128, generator=gen, dtype=torch.float64) + 1e-6
    v_bar = v_rect.mean()
    v_new_rect = v_rect @ (p_w * p_w) + (v_bar * torch.ones_like(v_rect)) @ (pp_w * pp_w)
    assert (v_new_rect >= 0.0).all(), "P0-1 rectangular variance went negative!"

    return {
        "fp64_kkt_rel_err_sq": kkt_sq,
        "fp64_kkt_rel_err_wide": kkt_wide,
        "fp64_mean_shift": mean_shift,
        "p02_wide_null_energy_frac_patched": wide_null_frac,
        "p02_wide_null_energy_frac_unpatched": old_null_frac,
        "p01_min_v_new_rect": float(v_new_rect.min().item()),
    }
