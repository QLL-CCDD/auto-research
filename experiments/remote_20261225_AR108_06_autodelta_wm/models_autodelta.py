"""
AR108-06 (AutoDelta-WM): Closed-Loop Householder Delta-State World Models
for Autonomous Unobserved Dynamics.

Modular strict-FP32 (allow_tf32=False) implementations of:
  - AutoDeltaWMCore (Ours) + internal ablations (Abl_SingleFactor, Abl_NoCrossHead,
    Abl_NoInnovGate, Abl_UnitaryOnly)
  - Open-loop baselines: B2_Mamba2, Veto1a_GDN_neg, Veto1b_DeltaProduct2_neg,
    Veto1d_Comba_KDN
  - Diagonal complex / nonlinear / spatial baselines: Veto1c_Slot_DLinOSS,
    Veto1e_GRU_FullBPTT, Veto1f_ConvGRU_FullBPTT, Veto1h_StateFeedback_Unconstrained,
    Veto1j_FloWM
  - SequenceModel (for S_5 state tracking) and VisualWorldModel (64x64 RGB)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def smooth_norm_bound(x: torch.Tensor, radius: float, eps: float = 1e-6) -> torch.Tensor:
    """Smooth C^inf projection strictly into the open L2 ball ||v||_2 < radius."""
    norm = x.pow(2).sum(dim=-1, keepdim=True).add_(1e-12).sqrt()
    scale = (radius * torch.tanh(norm * (1.0 / radius))) / (norm + eps)
    return x * scale


def unit_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x, p=2.0, dim=-1, eps=eps)


# ---------------------------------------------------------------------------
# 1. AutoDelta-WM Core (+ 4 Mechanistic Ablations)
# ---------------------------------------------------------------------------
class AutoDeltaWMCore(nn.Module):
    """
    Persistent multi-head matrix-state world model core: S_t in R^{B x H x d_k x d_v}.
    Decouples each physical step t-1 -> t into:
      (1) Predict: Closed-loop state-feedback 2-factor Householder propagator with
          cross-head self-attention + action FiLM + Lyapunov-coupled contraction.
      (2) Update: Innovation-gated Lyapunov-safe delta observation assimilation.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        num_heads: int = 8,
        d_k: int = 32,
        d_v: int = 32,
        num_probes: int = 2,
        num_read: int = 2,
        d_ctrl: int = 96,
        radius: float = 1.0,
        alpha_min: float = 0.5,
        n_factors: int = 2,
        use_cross_head: bool = True,
        use_innov_gate: bool = True,
        unitary_only: bool = False,
        fixed_gamma: float = 1.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.out_dim = out_dim
        self.H = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.P = num_probes
        self.P_read = num_read
        self.d_ctrl = d_ctrl
        self.R = float(radius)
        self.alpha_min = float(alpha_min)
        self.n_factors = int(n_factors)
        self.use_cross_head = bool(use_cross_head)
        self.use_innov_gate = bool(use_innov_gate)
        self.unitary_only = bool(unitary_only)
        self.fixed_gamma = float(fixed_gamma)
        self.bound_frobenius = math.sqrt(d_k) * self.R

        # Learned per-head probe & readout queries
        self.q_probe = nn.Parameter(torch.randn(num_heads, num_probes, d_k) * (1.0 / math.sqrt(d_k)))
        self.q_read = nn.Parameter(torch.randn(num_heads, num_read, d_k) * (1.0 / math.sqrt(d_k)))
        self.probe_norm = RMSNorm(d_v)

        # Control pathway: probe summary -> d_ctrl -> Cross-Head Attn + Action FiLM
        self.z_proj = nn.Linear(num_probes * d_v, d_ctrl)
        self.ctrl_norm1 = RMSNorm(d_ctrl)
        if self.use_cross_head:
            self.cross_qkv = nn.Linear(d_ctrl, 3 * d_ctrl, bias=False)
            self.cross_out = nn.Linear(d_ctrl, d_ctrl)
        else:
            # Parameter-matched per-head MLP when cross-head attention is ablated
            self.no_cross_mlp = nn.Sequential(
                nn.Linear(d_ctrl, 2 * d_ctrl),
                nn.SiLU(),
                nn.Linear(2 * d_ctrl, d_ctrl),
            )
        self.ctrl_norm2 = RMSNorm(d_ctrl)
        self.act_film = nn.Linear(max(act_dim, 1), 2 * d_ctrl)
        self.act_bias_proj = nn.Linear(max(act_dim, 1), d_ctrl)

        # Fused Predict head: predicts (u_1..u_nf, p, w, beta_1..beta_nf, eta, alpha)
        self.predict_dim = (self.n_factors + 1) * d_k + d_v + (self.n_factors + 2)
        self.predict_head = nn.Linear(d_ctrl, self.predict_dim)
        # Careful init: small forcing eta (~0.12), alpha near alpha_max, beta near ~1.0-1.5
        with torch.no_grad():
            self.predict_head.bias.zero_()
            # last (n_factors + 2) entries: [beta_1..beta_nf, eta, alpha]
            self.predict_head.bias[-2] = -2.0  # eta ~ sigmoid(-2) ~ 0.12
            self.predict_head.bias[-1] = 2.0   # alpha near alpha_max

        # Observation assimilation projections (pre-computed outside time loop!)
        self.obs_kv = nn.Linear(obs_dim, num_heads * (d_k + d_v))
        if self.use_innov_gate:
            gate_in = d_k + d_v + 1 + d_ctrl
            self.innov_gate = nn.Sequential(
                nn.Linear(gate_in, d_ctrl // 2),
                nn.SiLU(),
                nn.Linear(d_ctrl // 2, 1),
            )
            with torch.no_grad():
                self.innov_gate[-1].bias.fill_(0.0)

        # Output readout projection
        self.read_norm = RMSNorm(num_read * d_v)
        self.out_proj = nn.Linear(num_heads * num_read * d_v, out_dim)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)

    def _compute_ctrl(
        self,
        S: torch.Tensor,
        act_t: torch.Tensor | None = None,
        act_scale_t: torch.Tensor | None = None,
        act_shift_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # S: (B, H, d_k, d_v), q_probe: (H, P, d_k) -> raw_z: (B, H, P, d_v)
        raw_z = torch.matmul(self.q_probe, S)
        raw_z = self.probe_norm(raw_z).flatten(2)  # (B, H, P*d_v)
        z = self.z_proj(raw_z)  # (B, H, d_ctrl)
        h = self.ctrl_norm1(z)
        if self.use_cross_head:
            q, k, v = self.cross_qkv(h).chunk(3, dim=-1)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_ctrl)), dim=-1)
            z = z + self.cross_out(torch.matmul(attn, v))
        else:
            z = z + self.no_cross_mlp(h)
        if act_scale_t is None or act_shift_t is None:
            assert act_t is not None
            scale, shift = self.act_film(act_t).unsqueeze(1).chunk(2, dim=-1)
            shift = shift + self.act_bias_proj(act_t).unsqueeze(1)
        else:
            scale, shift = act_scale_t, act_shift_t
        return self.ctrl_norm2(z) * (1.0 + scale) + shift

    def predict_step(
        self,
        S: torch.Tensor,
        act_t: torch.Tensor | None = None,
        force_unforced: bool = False,
        act_scale_t: torch.Tensor | None = None,
        act_shift_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        z_tilde = self._compute_ctrl(S, act_t=act_t, act_scale_t=act_scale_t, act_shift_t=act_shift_t)
        raw = self.predict_head(z_tilde)  # (B, H, predict_dim)

        idx = 0
        us = []
        for _ in range(self.n_factors):
            us.append(unit_normalize(raw[..., idx : idx + self.d_k]))
            idx += self.d_k
        p = unit_normalize(raw[..., idx : idx + self.d_k])
        idx += self.d_k
        w = smooth_norm_bound(raw[..., idx : idx + self.d_v], self.R)
        idx += self.d_v
        scalars = raw[..., idx:]  # (B, H, n_factors + 2)

        betas = []
        for j in range(self.n_factors):
            if self.unitary_only:
                betas.append(torch.full_like(scalars[..., j : j + 1], 2.0))
            else:
                betas.append(2.0 * torch.sigmoid(scalars[..., j : j + 1]))

        if force_unforced:
            eta = torch.zeros_like(scalars[..., -2:-1])
            alpha = torch.ones_like(scalars[..., -1:])
            betas = [torch.full_like(b, 2.0) for b in betas]
        else:
            eta = torch.sigmoid(scalars[..., -2:-1])
            alpha_max = torch.sqrt((1.0 - eta * (1.0 / float(self.d_k))).clamp(min=1e-6))
            if self.unitary_only:
                alpha = alpha_max
            else:
                alpha = alpha_max * (self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(scalars[..., -1:]))

        # Apply Householder factors via direct batched matmul O(H d_k d_v)
        S_cur = S
        for u_j, b_j in zip(us, betas):
            proj = torch.matmul(u_j.unsqueeze(-2), S_cur)  # (B, H, 1, d_v)
            S_cur = S_cur - (b_j * u_j).unsqueeze(-1) * proj

        S_tilde = alpha.unsqueeze(-1) * S_cur
        proj_p = torch.matmul(p.unsqueeze(-2), S_tilde)  # (B, H, 1, d_v)
        S_pred = S_tilde + (eta * p).unsqueeze(-1) * (w.unsqueeze(-2) - proj_p)

        diag = {"alpha": alpha, "eta": eta, "beta1": betas[0]}
        if len(betas) > 1:
            diag["beta2"] = betas[1]
        return S_pred, z_tilde, diag

    def update_step(
        self,
        S_pred: torch.Tensor,
        z_tilde: torch.Tensor,
        k_tokens: torch.Tensor,
        v_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        k_tokens: (B, H, M, d_k) unit-normalized
        v_tokens: (B, H, M, d_v) norm-bounded <= R
        Computes all M innovation gates in ONE batched MLP launch (preserving exact Theorem 2).
        """
        B, H, M, _ = k_tokens.shape
        # Batched innovation prediction against S_pred: (B, H, M, d_k) @ (B, H, d_k, d_v) -> (B, H, M, d_v)
        v_pred_all = torch.matmul(k_tokens, S_pred)
        dv_all = v_tokens - v_pred_all
        if self.use_innov_gate:
            dv_norm = dv_all.pow(2).sum(dim=-1, keepdim=True).add_(1e-12).sqrt()
            z_exp = z_tilde.unsqueeze(2).expand(-1, -1, M, -1)
            gamma_all = torch.sigmoid(self.innov_gate(torch.cat([k_tokens, dv_all, dv_norm, z_exp], dim=-1)))  # (B, H, M, 1)
        else:
            gamma_all = torch.full((B, H, M, 1), self.fixed_gamma, device=S_pred.device, dtype=S_pred.dtype)

        alpha_all = torch.sqrt((1.0 - gamma_all * (1.0 / float(self.d_k))).clamp(min=1e-6))  # (B, H, M, 1)
        S_cur = S_pred
        for m in range(M):
            k_m = k_tokens[:, :, m]      # (B, H, d_k)
            v_m = v_tokens[:, :, m]      # (B, H, d_v)
            g_m = gamma_all[:, :, m]     # (B, H, 1)
            a_m = alpha_all[:, :, m]     # (B, H, 1)
            S_scaled = a_m.unsqueeze(-1) * S_cur
            proj_k = torch.matmul(k_m.unsqueeze(-2), S_scaled)  # (B, H, 1, d_v)
            S_cur = S_scaled + (g_m * k_m).unsqueeze(-1) * (v_m.unsqueeze(-2) - proj_k)
        gamma_mean = gamma_all.mean(dim=(1, 2, 3))  # (B,)
        return S_cur, gamma_mean

    def readout(self, S: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(self.q_read, S).flatten(2)  # (B, H, P_read*d_v)
        out = self.read_norm(out).flatten(1)  # (B, H*P_read*d_v)
        return self.out_proj(out)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """
        obs_seq: (B, T, M, obs_dim) or (B, T, obs_dim)
        act_seq: (B, T, act_dim)
        obs_mask: optional (B, T) bool/float mask (1=assimilate obs, 0=pure imagination)
        """
        if obs_seq.dim() == 3:
            obs_seq = obs_seq.unsqueeze(2)  # (B, T, 1, obs_dim)
        B, T, M, _ = obs_seq.shape
        device = obs_seq.device

        # Pre-compute observation KV AND action FiLM outside the time loop in parallel!
        kv_all = self.obs_kv(obs_seq).view(B, T, M, self.H, self.d_k + self.d_v).permute(0, 1, 3, 2, 4).contiguous()
        k_all = unit_normalize(kv_all[..., : self.d_k])                  # (B, T, H, M, d_k)
        v_all = smooth_norm_bound(kv_all[..., self.d_k :], self.R)       # (B, T, H, M, d_v)
        act_scale_all, act_shift_base = self.act_film(act_seq).chunk(2, dim=-1)
        act_shift_all = act_shift_base + self.act_bias_proj(act_seq)

        S = self.init_state(B, device)
        outs = []
        frob_ratios = []
        gamma_trace = []
        for t in range(T):
            S_pred, z_tilde, _ = self.predict_step(
                S,
                act_scale_t=act_scale_all[:, t].unsqueeze(1),
                act_shift_t=act_shift_all[:, t].unsqueeze(1),
            )
            if obs_mask is None:
                S, g_t = self.update_step(S_pred, z_tilde, k_all[:, t], v_all[:, t])
            else:
                m_t = obs_mask[:, t].view(B, 1, 1, 1)
                if bool((obs_mask[:, t] > 0.5).any()):
                    S_upd, g_t = self.update_step(S_pred, z_tilde, k_all[:, t], v_all[:, t])
                    S = torch.where(m_t > 0.5, S_upd, S_pred)
                    g_t = g_t * obs_mask[:, t]
                else:
                    S = S_pred
                    g_t = torch.zeros(B, device=device, dtype=S.dtype)
            outs.append(self.readout(S))
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / self.bound_frobenius
                frob_ratios.append(frob.max().detach())
                gamma_trace.append(g_t.detach())

        out_seq = torch.stack(outs, dim=1)
        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
            diags["gamma_trace"] = torch.stack(gamma_trace, dim=1)  # (B, T)
        return out_seq, S, diags


# ---------------------------------------------------------------------------
# 2. Open-Loop Veto-1 Baselines (GDN-neg, DeltaProduct2-neg, Comba-KDN, Mamba2)
# ---------------------------------------------------------------------------
class OpenLoopHouseholderCore(nn.Module):
    """
    Unified open-loop negative-eigenvalue DeltaNet (`Veto1a_GDN_neg`, n_factors=1)
    and 2-factor Householder Product (`Veto1b_DeltaProduct2_neg`, n_factors=2).
    Strictly open-loop: transition axes depend ONLY on external (obs_t, act_t),
    never reading S_{t-1}.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        num_heads: int = 8,
        d_k: int = 32,
        d_v: int = 32,
        num_read: int = 2,
        d_hidden: int = 160,
        n_factors: int = 2,
    ):
        super().__init__()
        self.H = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.n_factors = n_factors
        self.P_read = num_read

        in_dim = obs_dim + max(act_dim, 1)
        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        # Per-head open-loop parameters: n_factors*(d_k + 1) + d_k + d_v + 2 (k_obs, v_obs, gamma, alpha)
        per_h = n_factors * (d_k + 1) + d_k + d_v + 2
        self.param_proj = nn.Linear(d_hidden, num_heads * per_h)
        self.obs_tok_proj = nn.Linear(obs_dim, num_heads * (d_k + d_v + 1))
        self.q_read = nn.Parameter(torch.randn(num_heads, num_read, d_k) * (1.0 / math.sqrt(d_k)))
        self.read_norm = RMSNorm(num_read * d_v)
        self.out_proj = nn.Linear(num_heads * num_read * d_v, out_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if obs_seq.dim() == 3:
            obs_seq = obs_seq.unsqueeze(2)
        B, T, M, D = obs_seq.shape
        device = obs_seq.device

        # Mask unobserved frames to zero input so open-loop model gets no leaked obs during imagination
        if obs_mask is not None:
            obs_eff = obs_seq * obs_mask.view(B, T, 1, 1)
        else:
            obs_eff = obs_seq

        obs_pool = obs_eff.mean(dim=2)  # (B, T, D)
        x_in = torch.cat([obs_pool, act_seq], dim=-1)
        h = self.in_mlp(x_in)  # (B, T, d_hidden)
        per_h = self.n_factors * (self.d_k + 1) + self.d_k + self.d_v + 2
        raw = self.param_proj(h).view(B, T, self.H, per_h)

        # Pre-parse outside time loop (maximum speed for open-loop baseline!)
        idx = 0
        u_all = []
        for _ in range(self.n_factors):
            u_all.append(unit_normalize(raw[..., idx : idx + self.d_k]))
            idx += self.d_k
        beta_all = []
        for _ in range(self.n_factors):
            beta_all.append(2.0 * torch.sigmoid(raw[..., idx : idx + 1]))
            idx += 1
        p_all = unit_normalize(raw[..., idx : idx + self.d_k])
        idx += self.d_k
        w_all = smooth_norm_bound(raw[..., idx : idx + self.d_v], 1.0)
        idx += self.d_v
        eta_all = torch.sigmoid(raw[..., idx : idx + 1])
        alpha_all = torch.sigmoid(raw[..., idx + 1 : idx + 2] + 2.0)

        tok_raw = self.obs_tok_proj(obs_eff).view(B, T, M, self.H, self.d_k + self.d_v + 1)
        k_tok = unit_normalize(tok_raw[..., : self.d_k])
        v_tok = smooth_norm_bound(tok_raw[..., self.d_k : self.d_k + self.d_v], 1.0)
        g_tok = torch.sigmoid(tok_raw[..., -1:])

        S = torch.zeros(B, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            S_cur = S
            for j in range(self.n_factors):
                u_j = u_all[j][:, t]
                b_j = beta_all[j][:, t]
                proj = torch.einsum("bhk,bhkv->bhv", u_j, S_cur)
                S_cur = S_cur - (b_j * u_j).unsqueeze(-1) * proj.unsqueeze(-2)
            S_cur = alpha_all[:, t].unsqueeze(-1) * S_cur
            p_t = p_all[:, t]
            w_t = w_all[:, t]
            eta_t = eta_all[:, t]
            proj_p = torch.einsum("bhk,bhkv->bhv", p_t, S_cur)
            S_cur = S_cur + (eta_t * p_t).unsqueeze(-1) * (w_t - proj_p).unsqueeze(-2)

            # Assimilate M observation tokens when observed
            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                S_upd = S_cur
                for m in range(M):
                    km = k_tok[:, t, m]
                    vm = v_tok[:, t, m]
                    gm = g_tok[:, t, m]
                    proj_k = torch.einsum("bhk,bhkv->bhv", km, S_upd)
                    S_upd = S_upd + (gm * km).unsqueeze(-1) * (vm - proj_k).unsqueeze(-2)
                if obs_mask is not None:
                    S = torch.where(obs_mask[:, t].view(B, 1, 1, 1) > 0.5, S_upd, S_cur)
                else:
                    S = S_upd
            else:
                S = S_cur

            o = torch.einsum("hpk,bhkv->bhpv", self.q_read, S).flatten(2)
            outs.append(self.out_proj(self.read_norm(o).flatten(1)))
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / math.sqrt(self.d_k)
                frob_ratios.append(frob.max().detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), S, diags


class CombaKDNCore(nn.Module):
    """
    Veto1d_Comba_KDN: Open-loop Comba bilinear step + Kalman Delta Network
    uncertainty-gated observation assimilation (tracks per-head diagonal variance P_t).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        num_heads: int = 8,
        d_k: int = 32,
        d_v: int = 32,
        num_read: int = 2,
        d_hidden: int = 160,
    ):
        super().__init__()
        self.H = num_heads
        self.d_k = d_k
        self.d_v = d_v
        in_dim = obs_dim + max(act_dim, 1)
        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        # Predict open-loop (k_a, v_a, beta, alpha, q_noise)
        per_h = d_k + d_v + 3
        self.pred_proj = nn.Linear(d_hidden, num_heads * per_h)
        # Observation (k_obs, v_obs, r_noise)
        self.obs_proj = nn.Linear(obs_dim, num_heads * (d_k + d_v + 1))
        self.q_read = nn.Parameter(torch.randn(num_heads, num_read, d_k) * (1.0 / math.sqrt(d_k)))
        self.read_norm = RMSNorm(num_read * d_v)
        self.out_proj = nn.Linear(num_heads * num_read * d_v, out_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if obs_seq.dim() == 3:
            obs_seq = obs_seq.unsqueeze(2)
        B, T, M, _ = obs_seq.shape
        device = obs_seq.device
        obs_eff = obs_seq * obs_mask.view(B, T, 1, 1) if obs_mask is not None else obs_seq
        h = self.in_mlp(torch.cat([obs_eff.mean(dim=2), act_seq], dim=-1))
        raw = self.pred_proj(h).view(B, T, self.H, self.d_k + self.d_v + 3)

        ka = unit_normalize(raw[..., : self.d_k])
        va = smooth_norm_bound(raw[..., self.d_k : self.d_k + self.d_v], 1.0)
        beta = 2.0 * torch.sigmoid(raw[..., -3:-2])
        alpha = torch.sigmoid(raw[..., -2:-1] + 2.0)
        q_proc = F.softplus(raw[..., -1:]) * 0.1 + 1e-4

        oraw = self.obs_proj(obs_eff).view(B, T, M, self.H, self.d_k + self.d_v + 1)
        ko = unit_normalize(oraw[..., : self.d_k])
        vo = smooth_norm_bound(oraw[..., self.d_k : self.d_k + self.d_v], 1.0)
        r_obs = F.softplus(oraw[..., -1:]) + 1e-3

        S = torch.zeros(B, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)
        P = torch.ones(B, self.H, self.d_k, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            # Predict (open-loop Comba + scalar-diagonal Kalman covariance prediction)
            proj = torch.einsum("bhk,bhkv->bhv", ka[:, t], S)
            S_pred = alpha[:, t].unsqueeze(-1) * (S - (beta[:, t] * ka[:, t]).unsqueeze(-1) * proj.unsqueeze(-2))
            S_pred = S_pred + (beta[:, t] * ka[:, t]).unsqueeze(-1) * va[:, t].unsqueeze(-2)
            P_pred = (alpha[:, t] ** 2) * P + q_proc[:, t]

            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                S_u = S_pred
                P_u = P_pred
                for m in range(M):
                    km = ko[:, t, m]
                    vm = vo[:, t, m]
                    rm = r_obs[:, t, m]  # (B, H, 1)
                    # Kalman gain g = (k^T P k) / (k^T P k + r)
                    kpk = (P_u * (km ** 2)).sum(dim=-1, keepdim=True)
                    g = kpk / (kpk + rm)
                    proj_k = torch.einsum("bhk,bhkv->bhv", km, S_u)
                    S_u = S_u + (g * km).unsqueeze(-1) * (vm - proj_k).unsqueeze(-2)
                    P_u = (P_u * (1.0 - g * (km ** 2))).clamp(min=1e-4)
                if obs_mask is not None:
                    mask_s = obs_mask[:, t].view(B, 1, 1, 1) > 0.5
                    mask_p = obs_mask[:, t].view(B, 1, 1) > 0.5
                    S = torch.where(mask_s, S_u, S_pred)
                    P = torch.where(mask_p, P_u, P_pred)
                else:
                    S, P = S_u, P_u
            else:
                S, P = S_pred, P_pred

            o = torch.einsum("hpk,bhkv->bhpv", self.q_read, S).flatten(2)
            outs.append(self.out_proj(self.read_norm(o).flatten(1)))
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / math.sqrt(self.d_k)
                frob_ratios.append(frob.max().detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), S, diags


class Mamba2DiagonalCore(nn.Module):
    """B2_Mamba2: Selective nonnegative diagonal SSM (EDELINE / StateSpaceDiffuser)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        d_state: int = 512,
        d_hidden: int = 256,
    ):
        super().__init__()
        self.d_state = d_state
        in_dim = obs_dim + max(act_dim, 1)
        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        self.dt_proj = nn.Linear(d_hidden, d_state)
        self.B_proj = nn.Linear(d_hidden, d_state)
        self.C_proj = nn.Linear(d_hidden, d_state)
        self.A_log = nn.Parameter(torch.linspace(-4.0, -0.5, d_state))
        self.norm = RMSNorm(d_state)
        self.out_proj = nn.Linear(d_state, out_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if obs_seq.dim() == 4:
            obs_seq = obs_seq.mean(dim=2)
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        obs_eff = obs_seq * obs_mask.view(B, T, 1) if obs_mask is not None else obs_seq
        u = self.in_mlp(torch.cat([obs_eff, act_seq], dim=-1))

        dt = F.softplus(self.dt_proj(u) - 2.0)  # positive step
        A = torch.exp(-dt * torch.exp(self.A_log).view(1, 1, -1))  # strictly in (0, 1)
        Bu = self.B_proj(u) * dt
        C = self.C_proj(u)

        s = torch.zeros(B, self.d_state, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            s = A[:, t] * s + Bu[:, t]
            y = self.out_proj(self.norm(s * torch.sigmoid(C[:, t])))
            outs.append(y)
            if return_diagnostics:
                frob_ratios.append((torch.linalg.vector_norm(s, dim=-1) / math.sqrt(self.d_state)).max().detach())
        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), s, diags


# ---------------------------------------------------------------------------
# 3. Diagonal Complex Multi-Slot & Nonlinear Closed-Loop Veto-1 Baselines
# ---------------------------------------------------------------------------
class SlotDLinOSSCore(nn.Module):
    """
    Veto1c_Slot_DLinOSS: Multi-slot damped complex-diagonal oscillatory SSM
    (D-LinOSS 2505.12171 + SlotSSMs 2406.12272) with cross-slot self-attention
    and learned occlusion gate. Per-slot transitions are commuting complex diagonals.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        num_slots: int = 8,
        d_complex: int = 64,
        d_ctrl: int = 128,
    ):
        super().__init__()
        self.H = num_slots
        self.d_c = d_complex
        self.d_slot = 2 * d_complex  # real + imag
        # Learnable per-slot damped complex oscillator frequencies & damping
        self.omega = nn.Parameter(torch.randn(num_slots, d_complex) * 0.5)
        self.damp_logit = nn.Parameter(torch.full((num_slots, d_complex), 2.5))

        self.slot_norm1 = RMSNorm(self.d_slot)
        self.cross_qkv = nn.Linear(self.d_slot, 3 * self.d_slot, bias=False)
        self.cross_out = nn.Linear(self.d_slot, self.d_slot)
        self.act_proj = nn.Linear(max(act_dim, 1), num_slots * self.d_slot)

        self.obs_proj = nn.Linear(obs_dim, num_slots * self.d_slot)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * self.d_slot, d_ctrl // 2),
            nn.SiLU(),
            nn.Linear(d_ctrl // 2, 1),
        )
        self.out_norm = RMSNorm(self.d_slot)
        self.out_proj = nn.Linear(num_slots * self.d_slot, out_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if obs_seq.dim() == 4:
            obs_seq = obs_seq.mean(dim=2)
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        obs_eff = obs_seq * obs_mask.view(B, T, 1) if obs_mask is not None else obs_seq

        act_u = self.act_proj(act_seq).view(B, T, self.H, self.d_slot)
        obs_u = self.obs_proj(obs_eff).view(B, T, self.H, self.d_slot)

        r = torch.sigmoid(self.damp_logit)  # (H, d_c) in (0, 1)
        cos_w = (r * torch.cos(self.omega)).unsqueeze(0)  # (1, H, d_c)
        sin_w = (r * torch.sin(self.omega)).unsqueeze(0)

        zr = torch.zeros(B, self.H, self.d_c, device=device, dtype=torch.float32)
        zi = torch.zeros(B, self.H, self.d_c, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            # Exact damped complex-diagonal rotation per slot
            zr_new = cos_w * zr - sin_w * zi
            zi_new = sin_w * zr + cos_w * zi
            z_cat = torch.cat([zr_new, zi_new], dim=-1) + act_u[:, t]
            # Cross-slot attention
            hn = self.slot_norm1(z_cat)
            q, k, v = self.cross_qkv(hn).chunk(3, dim=-1)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_slot), dim=-1)
            z_pred = z_cat + 0.25 * self.cross_out(torch.matmul(attn, v))

            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                g = torch.sigmoid(self.gate_mlp(torch.cat([z_pred, obs_u[:, t]], dim=-1)))
                z_upd = (1.0 - g) * z_pred + g * obs_u[:, t]
                if obs_mask is not None:
                    z = torch.where(obs_mask[:, t].view(B, 1, 1) > 0.5, z_upd, z_pred)
                else:
                    z = z_upd
            else:
                z = z_pred
            zr, zi = z.chunk(2, dim=-1)
            outs.append(self.out_proj(self.out_norm(z).flatten(1)))
            if return_diagnostics:
                frob_ratios.append((torch.linalg.vector_norm(z, dim=-1) / math.sqrt(self.d_slot)).max().detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), torch.cat([zr, zi], dim=-1), diags


class GRUFullBPTTCore(nn.Module):
    """Veto1e_GRU_FullBPTT: Matched-parameter Residual GRU with full FP32 BPTT."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        d_hidden: int = 320,
    ):
        super().__init__()
        self.d_hidden = d_hidden
        in_dim = obs_dim + max(act_dim, 1) + 1  # +1 for obs_mask indicator
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.gru = nn.GRUCell(d_hidden, d_hidden)
        self.res_mlp = nn.Sequential(
            RMSNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.out_norm = RMSNorm(d_hidden)
        self.out_proj = nn.Linear(d_hidden, out_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if obs_seq.dim() == 4:
            obs_seq = obs_seq.mean(dim=2)
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        if obs_mask is None:
            m = torch.ones(B, T, 1, device=device, dtype=torch.float32)
            obs_eff = obs_seq
        else:
            m = obs_mask.view(B, T, 1)
            obs_eff = obs_seq * m
        x = F.silu(self.in_proj(torch.cat([obs_eff, act_seq, m], dim=-1)))
        h = torch.zeros(B, self.d_hidden, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            h = self.gru(x[:, t], h)
            h = h + 0.1 * self.res_mlp(h)
            outs.append(self.out_proj(self.out_norm(h)))
            if return_diagnostics:
                frob_ratios.append((torch.linalg.vector_norm(h, dim=-1) / math.sqrt(self.d_hidden)).max().detach())
        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), h, diags


class UnconstrainedStateFeedbackCore(nn.Module):
    """
    Veto1h_StateFeedback_Unconstrained: 1-line ablation of Theorem 2.
    Identical cross-head state readout + action FiLM + innovation-gated update
    as AutoDelta-WM, EXCEPT replaces the bounded 2-factor Householder + Lyapunov
    contraction with an unconstrained residual low-rank state-feedback update:
      S_pred = S + U_1(z) V_1(z)^T + U_2(z) V_2(z)^T.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        out_dim: int,
        num_heads: int = 8,
        d_k: int = 32,
        d_v: int = 32,
        num_probes: int = 2,
        num_read: int = 2,
        d_ctrl: int = 96,
    ):
        super().__init__()
        self.H = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.P = num_probes
        self.P_read = num_read
        self.d_ctrl = d_ctrl

        self.q_probe = nn.Parameter(torch.randn(num_heads, num_probes, d_k) * (1.0 / math.sqrt(d_k)))
        self.q_read = nn.Parameter(torch.randn(num_heads, num_read, d_k) * (1.0 / math.sqrt(d_k)))
        self.probe_norm = RMSNorm(d_v)
        self.z_proj = nn.Linear(num_probes * d_v, d_ctrl)
        self.ctrl_norm1 = RMSNorm(d_ctrl)
        self.cross_qkv = nn.Linear(d_ctrl, 3 * d_ctrl, bias=False)
        self.cross_out = nn.Linear(d_ctrl, d_ctrl)
        self.ctrl_norm2 = RMSNorm(d_ctrl)
        self.act_film = nn.Linear(max(act_dim, 1), 2 * d_ctrl)
        self.act_bias_proj = nn.Linear(max(act_dim, 1), d_ctrl)

        # Unconstrained rank-2 residual MLP update on S (no unit norm, no beta<=2, no Lyapunov bound)
        self.unconstrained_head = nn.Linear(d_ctrl, 2 * (d_k + d_v))
        with torch.no_grad():
            self.unconstrained_head.weight.mul_(0.2)
            self.unconstrained_head.bias.zero_()

        self.obs_kv = nn.Linear(obs_dim, num_heads * (d_k + d_v))
        self.innov_gate = nn.Sequential(
            nn.Linear(d_k + d_v + 1 + d_ctrl, d_ctrl // 2),
            nn.SiLU(),
            nn.Linear(d_ctrl // 2, 1),
        )
        self.read_norm = RMSNorm(num_read * d_v)
        self.out_proj = nn.Linear(num_heads * num_read * d_v, out_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if obs_seq.dim() == 3:
            obs_seq = obs_seq.unsqueeze(2)
        B, T, M, _ = obs_seq.shape
        device = obs_seq.device
        kv_all = self.obs_kv(obs_seq).view(B, T, M, self.H, self.d_k + self.d_v)
        k_all = unit_normalize(kv_all[..., : self.d_k])
        v_all = kv_all[..., self.d_k :]

        S = torch.zeros(B, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            raw_z = self.probe_norm(torch.einsum("hpk,bhkv->bhpv", self.q_probe, S)).flatten(2)
            z = self.z_proj(raw_z)
            h = self.ctrl_norm1(z)
            q, k, v = self.cross_qkv(h).chunk(3, dim=-1)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_ctrl), dim=-1)
            z = z + self.cross_out(torch.matmul(attn, v))
            scale, shift = self.act_film(act_seq[:, t]).unsqueeze(1).chunk(2, dim=-1)
            z_tilde = self.ctrl_norm2(z) * (1.0 + scale) + shift + self.act_bias_proj(act_seq[:, t]).unsqueeze(1)

            raw = self.unconstrained_head(z_tilde)
            u1 = raw[..., : self.d_k]
            v1 = raw[..., self.d_k : self.d_k + self.d_v]
            u2 = raw[..., self.d_k + self.d_v : 2 * self.d_k + self.d_v]
            v2 = raw[..., 2 * self.d_k + self.d_v :]
            # Unconstrained residual state update (no Householder spectral bound, no Lyapunov coupling)
            S_pred = S + 0.1 * (u1.unsqueeze(-1) * v1.unsqueeze(-2) + u2.unsqueeze(-1) * v2.unsqueeze(-2))

            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                S_u = S_pred
                for m in range(M):
                    km = k_all[:, t, m]
                    vm = v_all[:, t, m]
                    v_pred = torch.einsum("bhk,bhkv->bhv", km, S_u)
                    dv = vm - v_pred
                    dv_norm = torch.linalg.vector_norm(dv, dim=-1, keepdim=True)
                    g = torch.sigmoid(self.innov_gate(torch.cat([km, dv, dv_norm, z_tilde], dim=-1)))
                    S_u = S_u + (g * km).unsqueeze(-1) * dv.unsqueeze(-2)
                S = torch.where(obs_mask[:, t].view(B, 1, 1, 1) > 0.5, S_u, S_pred) if obs_mask is not None else S_u
            else:
                S = S_pred

            o = torch.einsum("hpk,bhkv->bhpv", self.q_read, S).flatten(2)
            outs.append(self.out_proj(self.read_norm(o).flatten(1)))
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / math.sqrt(self.d_k)
                frob_ratios.append(frob.max().detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), S, diags


# ---------------------------------------------------------------------------
# 4. Spatial 2D Visual Baselines (ConvGRU & FloWM for 64x64 Billiards)
# ---------------------------------------------------------------------------
class SpatialConvGRUCore(nn.Module):
    """Veto1f_ConvGRU_FullBPTT: Spatial 8x8 ConvGRU with full FP32 BPTT."""

    def __init__(self, in_ch: int = 64, hidden_ch: int = 96, act_dim: int = 2, out_ch: int = 64):
        super().__init__()
        self.hidden_ch = hidden_ch
        self.act_proj = nn.Linear(max(act_dim, 1), in_ch)
        self.gates = nn.Conv2d(in_ch + hidden_ch + 1, 2 * hidden_ch, kernel_size=3, padding=1)
        self.cand = nn.Conv2d(in_ch + hidden_ch + 1, hidden_ch, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(hidden_ch, out_ch, kernel_size=1)

    def forward_spatial(
        self,
        feat_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        # feat_seq: (B, T, C, 8, 8)
        B, T, C, H, W = feat_seq.shape
        device = feat_seq.device
        a_map = self.act_proj(act_seq).view(B, T, C, 1, 1).expand(B, T, C, H, W)
        h = torch.zeros(B, self.hidden_ch, H, W, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            if obs_mask is None:
                m = torch.ones(B, 1, H, W, device=device, dtype=torch.float32)
                x = feat_seq[:, t] + a_map[:, t]
            else:
                m = obs_mask[:, t].view(B, 1, 1, 1).expand(B, 1, H, W)
                x = feat_seq[:, t] * m + a_map[:, t]
            inp = torch.cat([x, h, m], dim=1)
            zr = torch.sigmoid(self.gates(inp))
            z, r = zr.chunk(2, dim=1)
            n = torch.tanh(self.cand(torch.cat([x, r * h, m], dim=1)))
            h = (1.0 - z) * h + z * n
            outs.append(self.out_conv(h))
            if return_diagnostics:
                frob_ratios.append((h.flatten(1).norm(dim=-1) / math.sqrt(self.hidden_ch * H * W)).max().detach())
        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), h, diags


class FloWMTorusCore(nn.Module):
    """
    Veto1j_FloWM (arXiv:2601.01075): Flow-Equivariant World Model with periodic
    discrete integer velocity torus shifts (torch.roll over V=9 velocities
    v_x, v_y in {-1, 0, +1} on the 8x8 latent map) + gated observation fusion.
    """

    def __init__(self, in_ch: int = 64, vel_ch: int = 24, act_dim: int = 2, out_ch: int = 64):
        super().__init__()
        self.vels = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        self.V = len(self.vels)
        self.vel_ch = vel_ch
        self.act_proj = nn.Linear(max(act_dim, 1), in_ch)
        self.in_lift = nn.Conv2d(in_ch, self.V * vel_ch, kernel_size=3, padding=1)
        self.gate_conv = nn.Conv2d(2 * vel_ch, vel_ch, kernel_size=1)
        self.vel_mix = nn.Conv2d(self.V * vel_ch, self.V * vel_ch, kernel_size=1)
        self.out_conv = nn.Sequential(
            nn.Conv2d(self.V * vel_ch, out_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
        )

    def forward_spatial(
        self,
        feat_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, T, C, H, W = feat_seq.shape
        device = feat_seq.device
        a_map = self.act_proj(act_seq).view(B, T, C, 1, 1).expand(B, T, C, H, W)
        state = torch.zeros(B, self.V, self.vel_ch, H, W, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            # Periodic discrete integer velocity torus shift (FloWM flow operator)
            shifted = [torch.roll(state[:, i], shifts=(dy, dx), dims=(-2, -1)) for i, (dy, dx) in enumerate(self.vels)]
            pred = torch.stack(shifted, dim=1)  # (B, V, C_v, H, W)
            # Lightweight local velocity-channel residual
            pred_flat = pred.view(B, self.V * self.vel_ch, H, W)
            pred = pred + 0.05 * torch.tanh(self.vel_mix(pred_flat)).view(B, self.V, self.vel_ch, H, W)

            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                lifted = self.in_lift(feat_seq[:, t] + a_map[:, t]).view(B, self.V, self.vel_ch, H, W)
                g = torch.sigmoid(
                    self.gate_conv(torch.cat([pred, lifted], dim=2).view(B * self.V, 2 * self.vel_ch, H, W))
                ).view(B, self.V, self.vel_ch, H, W)
                upd = (1.0 - g) * pred + g * lifted
                if obs_mask is not None:
                    state = torch.where(obs_mask[:, t].view(B, 1, 1, 1, 1) > 0.5, upd, pred)
                else:
                    state = upd
            else:
                state = pred
            outs.append(self.out_conv(state.view(B, self.V * self.vel_ch, H, W)))
            if return_diagnostics:
                frob_ratios.append((state.flatten(1).norm(dim=-1) / math.sqrt(self.V * self.vel_ch * H * W)).max().detach())
        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), state, diags


# ---------------------------------------------------------------------------
# 5. Shared Visual World Model Wrapper (64x64 RGB) + Factory with Param Parity
# ---------------------------------------------------------------------------
class SharedVisualEncoder(nn.Module):
    """64x64x3 -> 8x8x64 spatial feature map + M=4 learned attention-pooled tokens."""

    def __init__(self, feat_ch: int = 64, obs_dim: int = 128, num_tokens: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),  # 32x32
            nn.SiLU(),
            nn.Conv2d(32, 48, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(48, feat_ch, 4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1),
            nn.SiLU(),
        )
        # 2D sinusoidal/learned coord grid concatenated before token pooling so position is sharp!
        ys = torch.linspace(-1.0, 1.0, 8)
        xs = torch.linspace(-1.0, 1.0, 8)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0))  # (1, 2, 8, 8)
        self.num_tokens = num_tokens
        self.tok_attn = nn.Conv2d(feat_ch + 2, num_tokens, kernel_size=1)
        self.tok_val = nn.Conv2d(feat_ch + 2, obs_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N, 3, 64, 64)
        fmap = self.conv(x)  # (N, C, 8, 8)
        f_coord = torch.cat([fmap, self.coord_grid.expand(x.shape[0], -1, -1, -1)], dim=1)
        weights = F.softmax(self.tok_attn(f_coord).flatten(2), dim=-1)  # (N, M, 64)
        vals = self.tok_val(f_coord).flatten(2)  # (N, obs_dim, 64)
        tokens = torch.bmm(weights, vals.transpose(1, 2))  # (N, M, obs_dim)
        return fmap, tokens


class SharedVisualDecoder(nn.Module):
    """Decodes either a flat vector (from matrix/slot/GRU state) or 8x8 map -> 64x64x3 RGB."""

    def __init__(self, in_dim: int = 256, feat_ch: int = 64, is_spatial: bool = False):
        super().__init__()
        self.is_spatial = is_spatial
        self.feat_ch = feat_ch
        if not is_spatial:
            # Compact 256 -> 64x4x4 -> ConvTranspose2d -> 64x8x8 (~330K params, fast & parameter-balanced!)
            self.to_map = nn.Sequential(
                nn.Linear(in_dim, feat_ch * 4 * 4),
                nn.SiLU(),
            )
            self.up4to8 = nn.Sequential(
                nn.ConvTranspose2d(feat_ch, feat_ch, 4, stride=2, padding=1),
                nn.SiLU(),
            )
        self.deconv = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(feat_ch, 48, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(48, 32, 4, stride=2, padding=1),  # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),  # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not self.is_spatial:
            z = self.up4to8(self.to_map(z).view(-1, self.feat_ch, 4, 4))
        return self.deconv(z)


class VisualWorldModel(nn.Module):
    def __init__(self, arm_name: str, act_dim: int = 2, obs_dim: int = 128, out_dim: int = 256):
        super().__init__()
        self.arm_name = arm_name
        self.is_spatial = arm_name in ("Veto1f_ConvGRU_FullBPTT", "Veto1j_FloWM")
        self.encoder = SharedVisualEncoder(feat_ch=64, obs_dim=obs_dim, num_tokens=4)
        self.core = build_core(arm_name, obs_dim=obs_dim, act_dim=act_dim, out_dim=out_dim)
        self.decoder = SharedVisualDecoder(in_dim=out_dim, feat_ch=64, is_spatial=self.is_spatial)

    def forward(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        # frames: (B, T, 3, 64, 64), actions: (B, T, act_dim)
        B, T, C, H, W = frames.shape
        fmap, tokens = self.encoder(frames.reshape(B * T, C, H, W))
        if self.is_spatial:
            fmap_seq = fmap.reshape(B, T, 64, 8, 8)
            out_seq, final_state, diags = self.core.forward_spatial(
                fmap_seq, actions, obs_mask=obs_mask, return_diagnostics=return_diagnostics
            )
            pred_frames = self.decoder(out_seq.reshape(B * T, 64, 8, 8)).reshape(B, T, 3, 64, 64)
            latent_seq = out_seq.flatten(2)
        else:
            tok_seq = tokens.reshape(B, T, tokens.shape[1], tokens.shape[2])
            out_seq, final_state, diags = self.core.forward_sequence(
                tok_seq, actions, obs_mask=obs_mask, return_diagnostics=return_diagnostics
            )
            pred_frames = self.decoder(out_seq.reshape(B * T, -1)).reshape(B, T, 3, 64, 64)
            latent_seq = out_seq
        return pred_frames, latent_seq, diags


def build_core(
    arm_name: str,
    obs_dim: int = 128,
    act_dim: int = 11,
    out_dim: int = 128,
) -> nn.Module:
    """
    Factory returning tightly parameter-matched cores across all 14 arms
    (all sequence cores calibrated to ~268K-282K params; all 64x64 VisualWorldModels ~770K-810K).
    """
    if arm_name == "AutoDelta_WM":
        return AutoDeltaWMCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_probes=2, num_read=2, d_ctrl=128)
    if arm_name == "Abl_SingleFactor":
        return AutoDeltaWMCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_probes=2, num_read=2, d_ctrl=130, n_factors=1)
    if arm_name == "Abl_NoCrossHead":
        return AutoDeltaWMCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_probes=2, num_read=2, d_ctrl=128, use_cross_head=False)
    if arm_name == "Abl_NoInnovGate":
        return AutoDeltaWMCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_probes=2, num_read=2, d_ctrl=132, use_innov_gate=False, fixed_gamma=1.0)
    if arm_name == "Abl_UnitaryOnly":
        return AutoDeltaWMCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_probes=2, num_read=2, d_ctrl=128, unitary_only=True)
    if arm_name == "Veto1a_GDN_neg":
        return OpenLoopHouseholderCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_read=2, d_hidden=128, n_factors=1)
    if arm_name == "Veto1b_DeltaProduct2_neg":
        return OpenLoopHouseholderCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_read=2, d_hidden=108, n_factors=2)
    if arm_name == "Veto1d_Comba_KDN":
        return CombaKDNCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_read=2, d_hidden=148)
    if arm_name == "B2_Mamba2":
        return Mamba2DiagonalCore(obs_dim, act_dim, out_dim, d_state=296, d_hidden=196)
    if arm_name == "Veto1c_Slot_DLinOSS":
        return SlotDLinOSSCore(obs_dim, act_dim, out_dim, num_slots=8, d_complex=52, d_ctrl=128)
    if arm_name == "Veto1e_GRU_FullBPTT":
        return GRUFullBPTTCore(obs_dim, act_dim, out_dim, d_hidden=168)
    if arm_name == "Veto1h_StateFeedback_Unconstrained":
        return UnconstrainedStateFeedbackCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, num_probes=2, num_read=2, d_ctrl=128)
    if arm_name == "Veto1f_ConvGRU_FullBPTT":
        return SpatialConvGRUCore(in_ch=64, hidden_ch=136, act_dim=act_dim, out_ch=64)
    if arm_name == "Veto1j_FloWM":
        return FloWMTorusCore(in_ch=64, vel_ch=32, act_dim=act_dim, out_ch=64)
    raise ValueError(f"Unknown arm_name: {arm_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
