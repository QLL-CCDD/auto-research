"""
AR108-06 v2 (Post-External-Review-#55 Surgical Patch):
  P0-1: Lossless conditional Frobenius-ball projection Pi_{B_R}(S) (ZERO isotropic
        alpha_t / alpha_tilde decay) + damped feedback gradient sg(S) + lam_grad*S
        + beta=2 vs free beta in [0,2] ablation.
  P0-2: Decoupled open-loop action Householder factors T_act(a_{t-1}) x
        zero-initialized (bias=-4.0) closed-loop state-feedback Householder factors
        T_fb(S_{t-1}, a_{t-1}), plus lethal steelmen:
          - Steelman_Minimal_Decoupled_DP2 (decoupled open-loop DP2, NO state feedback)
          - Steelman_ChunkBoundary_SDG (C=4 chunk-boundary state feedback, ICLR'27 SDG)
          - Steelman_SF_ResMLP_Norm (1-line unconstrained state-feedback MLP + Pi_{B_R})
          - Veto1b_DeltaProduct2_ChunkParallel (TRUE chunk-parallel WY DeltaProduct-2)
          - Veto1e_GRU_FullBPTT & Veto1f_ConvGRU_FullBPTT (equal-params & equal-wall)
          - Veto1c_Slot_DLinOSS & Veto1a_GDN_neg
  P0-3: Exact intra-frame parallel WY block fusion via tiny MxM triangular solve
        (ZERO per-patch Python loop -> eliminates 80.5 GB activation blowup) +
        FP32 torch.compile support.
  P0-4: Content-addressed multi-head specialization (visible/action heads vs
        persistent hidden-memory heads via learned asymmetric gate init).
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


def unit_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x, p=2.0, dim=-1, eps=eps)


def smooth_norm_bound(x: torch.Tensor, radius: float, eps: float = 1e-6) -> torch.Tensor:
    norm = x.pow(2).sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    return x * ((radius * torch.tanh(norm * (1.0 / radius))) / (norm + eps))


def frobenius_ball_project(S: torch.Tensor, bound: float, eps: float = 1e-6) -> torch.Tensor:
    """
    P0-1 Lossless Conditional Frobenius-Ball Projection Pi_{B_R}(S):
      S <- S * min(1, bound / (||S||_F + eps)).
    Exact forward invariance ||S||_F <= bound with ZERO isotropic decay when ||S||_F <= bound!
    """
    frob = S.pow(2).sum(dim=(-2, -1), keepdim=True).add(1e-12).sqrt()
    scale = torch.clamp(bound / (frob + eps), max=1.0)
    return S * scale


def wy_parallel_delta_update(
    S: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    gamma: torch.Tensor,
    bound: float,
) -> torch.Tensor:
    """
    P0-3 Exact Intra-Frame Parallel WY Block Fusion (ZERO Python loop over M tokens!).
    Given S: (B, H, d_k, d_v), K: (B, H, M, d_k), V: (B, H, M, d_v), gamma: (B, H, M, 1):
    Algebraically identical to M sequential rank-1 delta updates via solving:
      (I_M + E) W = gamma * (V - K S),   E = strict_lower(gamma * K K^T).
    For M <= 4, E^4 == 0 so (I + E)^{-1} = (I - E)(I + E^2) EXACTLY using pure matmuls
    (avoiding slow cuBLAS TRSM launch overhead on tiny 4x4 matrices while staying 100% exact!).
    For M > 4, uses torch.linalg.solve_triangular.
    """
    B, H, M, _ = K.shape
    V_pred = torch.matmul(K, S)  # (B, H, M, d_v)
    rhs = gamma * (V - V_pred)   # (B, H, M, d_v)
    if M == 1:
        S_next = S + torch.matmul(K.transpose(-2, -1), rhs)
        return frobenius_ball_project(S_next, bound)

    KKT = torch.matmul(K, K.transpose(-2, -1))  # (B, H, M, M)
    E = gamma * torch.tril(KKT, diagonal=-1)    # strictly lower triangular
    if M <= 4:
        # Exact nilpotent identity: E^4 == 0 -> (I + E)^{-1} = (I - E)(I + E^2)
        E2 = torch.matmul(E, E)
        W1 = rhs + torch.matmul(E2, rhs)
        W = W1 - torch.matmul(E, W1)
    else:
        eye = torch.eye(M, device=S.device, dtype=S.dtype).view(1, 1, M, M)
        W = torch.linalg.solve_triangular(eye + E, rhs, upper=False, unitriangular=True)
    S_next = S + torch.matmul(K.transpose(-2, -1), W)
    return frobenius_ball_project(S_next, bound)


def wy_chunk_householder_apply(
    S: torch.Tensor,
    U: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """
    Exact application of L sequential Householder factors T = prod (I - beta_l u_l u_l^T) to S.
    For L <= 2, direct fused matmuls avoid cuBLAS TRSM launch latency on tiny 2x2 matrices!
    """
    L = U.shape[2]
    if L == 1:
        u0 = U[:, :, 0]
        b0 = beta[:, :, 0]
        proj = torch.matmul(u0.unsqueeze(-2), S)
        return S - (b0 * u0).unsqueeze(-1) * proj
    if L == 2:
        u0, u1 = U[:, :, 0], U[:, :, 1]
        b0, b1 = beta[:, :, 0], beta[:, :, 1]
        S1 = S - (b0 * u0).unsqueeze(-1) * torch.matmul(u0.unsqueeze(-2), S)
        return S1 - (b1 * u1).unsqueeze(-1) * torch.matmul(u1.unsqueeze(-2), S1)
    rhs = beta * torch.matmul(U, S)
    UUT = torch.matmul(U, U.transpose(-2, -1))
    eye = torch.eye(L, device=S.device, dtype=S.dtype).view(1, 1, L, L)
    M_mat = eye + beta * torch.tril(UUT, diagonal=-1)
    W = torch.linalg.solve_triangular(M_mat, rhs, upper=False, unitriangular=True)
    return S - torch.matmul(U.transpose(-2, -1), W)


# ---------------------------------------------------------------------------
# 1. AutoDelta-WM v2 (P0-1 + P0-2 + P0-3 + P0-4) & Chunk-Boundary SDG (C=4)
# ---------------------------------------------------------------------------
class AutoDeltaWMv2Core(nn.Module):
    """
    Patched AutoDelta-WM v2:
      - P0-1: Lossless conditional Frobenius-ball projection Pi_{B_R}(S) (ZERO global
              isotropic decay!) + damped feedback gradient S_ctrl = (1-lam)*sg(S) + lam*S
              + option for pure reflection beta_fb=2 vs free beta_fb in [0, 2].
      - P0-2: Decoupled open-loop action Householder factor(s) T_act(a_{t-1}) x
              zero-initialized (bias=-4.0) closed-loop state-feedback 2-factor
              Householder product T_fb(S_{t-1}, a_{t-1}).
      - P0-3: Exact intra-frame parallel WY block fusion for M observation tokens
              (ZERO patch loop) + optional chunk_size C>1 (ChunkBoundary_SDG ablation!).
      - P0-4: Content-addressed multi-head split (visible/action heads vs persistent
              hidden-memory heads via asymmetric initial gate biases).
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
        d_ctrl: int = 112,
        radius: float = 1.0,
        lam_grad: float = 0.0,
        n_act_factors: int = 2,
        n_fb_factors: int = 2,
        fb_chunk_size: int = 1,
        beta_fb_fixed2: bool = False,
        use_cross_head: bool = True,
        use_innov_gate: bool = True,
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
        self.bound = math.sqrt(d_k) * self.R
        self.lam_grad = float(lam_grad)
        self.n_act_factors = int(n_act_factors)
        self.n_fb_factors = int(n_fb_factors)
        self.fb_chunk_size = int(fb_chunk_size)
        self.beta_fb_fixed2 = bool(beta_fb_fixed2)
        self.use_cross_head = bool(use_cross_head)
        self.use_innov_gate = bool(use_innov_gate)

        # ---- P0-2 Part A: Pure Open-Loop Action Householder Branch T_act(a_{t-1}) ----
        # Completely isolated from S_{t-1} -> preserves exact group homomorphism on S_5!
        self.act_mlp = nn.Sequential(
            nn.Linear(max(act_dim, 1), d_ctrl),
            nn.SiLU(),
            nn.Linear(d_ctrl, num_heads * n_act_factors * (d_k + 1)),
        )
        # Action-triggered bias: near identity when action=0 if desired, learned freely

        # ---- P0-2 Part B: Zero-Initialized Closed-Loop State-Feedback Branch T_fb(S_{t-1}, a_{t-1}) ----
        self.q_probe = nn.Parameter(torch.randn(num_heads, num_probes, d_k) * (1.0 / math.sqrt(d_k)))
        self.q_read = nn.Parameter(torch.randn(num_heads, num_read, d_k) * (1.0 / math.sqrt(d_k)))
        self.probe_norm = RMSNorm(d_v)
        self.z_proj = nn.Linear(num_probes * d_v, d_ctrl)
        self.ctrl_norm1 = RMSNorm(d_ctrl)
        if self.use_cross_head:
            self.cross_qkv = nn.Linear(d_ctrl, 3 * d_ctrl, bias=False)
            self.cross_out = nn.Linear(d_ctrl, d_ctrl)
        else:
            self.no_cross_mlp = nn.Sequential(
                nn.Linear(d_ctrl, 2 * d_ctrl),
                nn.SiLU(),
                nn.Linear(2 * d_ctrl, d_ctrl),
            )
        self.ctrl_norm2 = RMSNorm(d_ctrl)
        self.act_film = nn.Linear(max(act_dim, 1), 2 * d_ctrl)

        # Fused feedback head: n_fb_factors*(d_k + 1) + forcing (p: d_k, w: d_v, eta: 1)
        self.fb_dim = n_fb_factors * (d_k + 1) + d_k + d_v + 1
        self.fb_head = nn.Linear(d_ctrl, self.fb_dim)
        with torch.no_grad():
            self.fb_head.weight.mul_(0.3)
            self.fb_head.bias.zero_()
            # P0-2 ZERO-INIT GATE: beta_fb logits = -4.0 -> T_fb approx I at step 0!
            b_start = n_fb_factors * d_k
            self.fb_head.bias[b_start : b_start + n_fb_factors] = -4.0
            # Forcing gate eta logit = -4.0 -> eta approx 0.018 at step 0!
            self.fb_head.bias[-1] = -4.0

        # ---- P0-3 + P0-4: Parallel WY Observation Assimilation with Content-Addressed Head Split ----
        self.obs_kv = nn.Linear(obs_dim, num_heads * (d_k + d_v))
        if self.use_innov_gate:
            # Lightweight gated projection: [k, dv, ||dv||, z_tilde] -> scalar gamma
            self.innov_gate = nn.Sequential(
                nn.Linear(d_k + d_v + 1 + d_ctrl, d_ctrl // 2),
                nn.SiLU(),
                nn.Linear(d_ctrl // 2, 1),
            )
            # P0-4 Asymmetric per-head bias: heads 0..H/2-1 responsive foreground/action heads (+0.5),
            # heads H/2..H-1 persistent hidden-memory heads (-1.5)
            head_bias = torch.zeros(1, num_heads, 1, 1)
            head_bias[:, : num_heads // 2] = 0.5
            head_bias[:, num_heads // 2 :] = -1.5
            self.head_gate_bias = nn.Parameter(head_bias)
            with torch.no_grad():
                self.innov_gate[-1].bias.zero_()

        self.read_norm = RMSNorm(num_read * d_v)
        self.out_proj = nn.Linear(num_heads * num_read * d_v, out_dim)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)

    def _feedback_ctrl(self, S: torch.Tensor, act_scale_t: torch.Tensor, act_shift_t: torch.Tensor) -> torch.Tensor:
        # P0-1 Damped feedback gradient: sg(S) + lam_grad * (S - sg(S))
        if self.lam_grad <= 0.0:
            S_ctrl = S.detach()
        elif self.lam_grad >= 1.0:
            S_ctrl = S
        else:
            S_ctrl = S.detach() + self.lam_grad * (S - S.detach())

        raw_z = self.probe_norm(torch.matmul(self.q_probe, S_ctrl)).flatten(2)  # (B, H, P*d_v)
        z = self.z_proj(raw_z)
        h = self.ctrl_norm1(z)
        if self.use_cross_head:
            q, k, v = self.cross_qkv(h).chunk(3, dim=-1)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_ctrl)), dim=-1)
            z = z + self.cross_out(torch.matmul(attn, v))
        else:
            z = z + self.no_cross_mlp(h)
        return self.ctrl_norm2(z) * (1.0 + act_scale_t) + act_shift_t

    def _apply_fb_from_z(self, S: torch.Tensor, z_tilde: torch.Tensor, force_unforced: bool = False) -> torch.Tensor:
        raw = self.fb_head(z_tilde)  # (B, H, fb_dim)
        u_end = self.n_fb_factors * self.d_k
        u_fb = unit_normalize(raw[..., :u_end].view(S.shape[0], self.H, self.n_fb_factors, self.d_k))
        b_raw = raw[..., u_end : u_end + self.n_fb_factors].unsqueeze(-1)  # (B, H, n_fb, 1)
        if self.beta_fb_fixed2 or force_unforced:
            # Gateable reflection or pure reflection
            if force_unforced:
                beta_fb = torch.full_like(b_raw, 2.0)
            else:
                # Straight-through binary {0, 2} or fixed 2.0 pure reflection
                beta_fb = torch.full_like(b_raw, 2.0)
        else:
            beta_fb = 2.0 * torch.sigmoid(b_raw)

        # Apply feedback Householder factors via exact parallel WY (for n_fb=2, tiny 2x2!)
        S_rot = wy_chunk_householder_apply(S, u_fb, beta_fb)

        if force_unforced:
            return S_rot

        rest = raw[..., u_end + self.n_fb_factors :]
        p = unit_normalize(rest[..., : self.d_k])
        w = smooth_norm_bound(rest[..., self.d_k : self.d_k + self.d_v], self.R)
        eta = torch.sigmoid(rest[..., -1:])  # (B, H, 1)
        proj_p = torch.matmul(p.unsqueeze(-2), S_rot)  # (B, H, 1, d_v)
        S_pred = S_rot + (eta * p).unsqueeze(-1) * (w.unsqueeze(-2) - proj_p)
        return frobenius_ball_project(S_pred, self.bound)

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

        # Pre-compute ALL open-loop action Householder factors & observation KV outside time loop!
        act_raw = self.act_mlp(act_seq).view(B, T, self.H, self.n_act_factors, self.d_k + 1)
        u_act_all = unit_normalize(act_raw[..., : self.d_k])         # (B, T, H, n_act, d_k)
        b_act_all = 2.0 * torch.sigmoid(act_raw[..., self.d_k :])    # (B, T, H, n_act, 1)

        act_scale_all, act_shift_all = self.act_film(act_seq).chunk(2, dim=-1)  # (B, T, d_ctrl)

        kv_all = self.obs_kv(obs_seq).view(B, T, M, self.H, self.d_k + self.d_v).permute(0, 1, 3, 2, 4).contiguous()
        k_all = unit_normalize(kv_all[..., : self.d_k])              # (B, T, H, M, d_k)
        v_all = smooth_norm_bound(kv_all[..., self.d_k :], self.R)   # (B, T, H, M, d_v)

        S = self.init_state(B, device)
        outs = []
        frob_ratios = []
        gamma_trace = []
        cached_z_tilde: torch.Tensor | None = None

        for t in range(T):
            # Step 1a: Pure Open-Loop Action Householder Factor T_act(a_t)
            S_act = wy_chunk_householder_apply(S, u_act_all[:, t], b_act_all[:, t])

            # Step 1b: Closed-Loop State-Feedback Factor T_fb(S, a_t)
            # When fb_chunk_size > 1 (ChunkBoundary_SDG ablation), refresh z_tilde only at chunk boundaries!
            if (cached_z_tilde is None) or (t % self.fb_chunk_size == 0):
                cached_z_tilde = self._feedback_ctrl(
                    S_act, act_scale_all[:, t].unsqueeze(1), act_shift_all[:, t].unsqueeze(1)
                )
            z_tilde = cached_z_tilde
            S_pred = self._apply_fb_from_z(S_act, z_tilde)

            # Step 2: Parallel Intra-Frame WY Observation Assimilation (ZERO patch loop!)
            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                k_t = k_all[:, t]  # (B, H, M, d_k)
                v_t = v_all[:, t]  # (B, H, M, d_v)
                if self.use_innov_gate:
                    v_pred = torch.matmul(k_t, S_pred)
                    dv = v_t - v_pred
                    dv_norm = dv.pow(2).sum(dim=-1, keepdim=True).add(1e-12).sqrt()
                    z_exp = z_tilde.unsqueeze(2).expand(-1, -1, M, -1)
                    logits = self.innov_gate(torch.cat([k_t, dv, dv_norm, z_exp], dim=-1)) + self.head_gate_bias
                    gamma = torch.sigmoid(logits)  # (B, H, M, 1)
                else:
                    gamma = torch.ones(B, self.H, M, 1, device=device, dtype=S.dtype)

                S_upd = wy_parallel_delta_update(S_pred, k_t, v_t, gamma, self.bound)
                if obs_mask is not None:
                    m_t = obs_mask[:, t].view(B, 1, 1, 1)
                    S = torch.where(m_t > 0.5, S_upd, S_pred)
                    g_mean = gamma.mean(dim=(1, 2, 3)) * obs_mask[:, t]
                else:
                    S = S_upd
                    g_mean = gamma.mean(dim=(1, 2, 3))
            else:
                S = S_pred
                g_mean = torch.zeros(B, device=device, dtype=S.dtype)

            o = torch.matmul(self.q_read, S).flatten(2)
            outs.append(self.out_proj(self.read_norm(o).flatten(1)))
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / self.bound
                frob_ratios.append(frob.max().detach())
                gamma_trace.append(g_mean.detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
            diags["gamma_trace"] = torch.stack(gamma_trace, dim=1)
        return torch.stack(outs, dim=1), S, diags


# ---------------------------------------------------------------------------
# 2. TRUE Chunk-Parallel WY DeltaProduct-2 (G12 Fair Wall-Clock!) & Minimal-Decoupled-DP2
# ---------------------------------------------------------------------------
class ChunkParallelDeltaProduct2Core(nn.Module):
    """
    G12 Fair TRUE Chunk-Parallel WY Open-Loop DeltaProduct-2 (arXiv:2502.10297)
    & 2-line Steelman Minimal_Decoupled_DP2 (decoupled action-factor DP2 + WY obs update,
    strictly open-loop in S_{t-1}).
    Processes chunks of C=8 timesteps via exact parallel WY triangular solves!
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
        d_hidden: int = 128,
        n_factors: int = 2,
        decoupled_action: bool = False,
        chunk_size: int = 8,
        radius: float = 1.0,
    ):
        super().__init__()
        self.H = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.n_factors = n_factors
        self.decoupled_action = decoupled_action
        self.chunk_size = chunk_size
        self.R = float(radius)
        self.bound = math.sqrt(d_k) * self.R

        if decoupled_action:
            # 2-line Minimal-Decoupled-DP2: action factors strictly from a_t, obs KV strictly from x_t
            self.act_net = nn.Sequential(
                nn.Linear(max(act_dim, 1), d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, num_heads * n_factors * (d_k + 1)),
            )
            self.obs_net = nn.Sequential(
                nn.Linear(obs_dim, d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, num_heads * (d_k + d_v + 1)),
            )
        else:
            self.in_net = nn.Sequential(
                nn.Linear(obs_dim + max(act_dim, 1), d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, d_hidden),
                nn.SiLU(),
            )
            self.trans_proj = nn.Linear(d_hidden, num_heads * n_factors * (d_k + 1))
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

        if self.decoupled_action:
            t_raw = self.act_net(act_seq).view(B, T, self.H, self.n_factors, self.d_k + 1)
            o_raw = self.obs_net(obs_eff).view(B, T, M, self.H, self.d_k + self.d_v + 1).permute(0, 1, 3, 2, 4).contiguous()
        else:
            h = self.in_net(torch.cat([obs_eff.mean(dim=2), act_seq], dim=-1))
            t_raw = self.trans_proj(h).view(B, T, self.H, self.n_factors, self.d_k + 1)
            o_raw = self.obs_proj(obs_eff).view(B, T, M, self.H, self.d_k + self.d_v + 1).permute(0, 1, 3, 2, 4).contiguous()

        u_all = unit_normalize(t_raw[..., : self.d_k])       # (B, T, H, n_f, d_k)
        b_all = 2.0 * torch.sigmoid(t_raw[..., self.d_k :])  # (B, T, H, n_f, 1)

        k_all = unit_normalize(o_raw[..., : self.d_k])
        v_all = smooth_norm_bound(o_raw[..., self.d_k : self.d_k + self.d_v], self.R)
        g_all = torch.sigmoid(o_raw[..., -1:])
        if obs_mask is not None:
            g_all = g_all * obs_mask.view(B, T, 1, 1, 1)

        # TRUE Chunk-Parallel WY execution across C=chunk_size frames at once!
        # Combine each step's (n_f Householder reflections + M delta updates) as rank-1 operators
        # inside a chunk of length C: total L = C * (n_f + M) rank-1 updates solved in ONE WY block!
        S = torch.zeros(B, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        C = self.chunk_size
        for s_idx in range(0, T, C):
            e_idx = min(s_idx + C, T)
            c_len = e_idx - s_idx
            # Within a chunk, build sequence of rank-1 updates (k_l, beta_l, v_l)
            # Reflection step: S <- S - beta u (u^T S)  => v_l = 0, gamma_l = beta_l
            # Delta obs step:  S <- S + gamma k (v^T - k^T S) => v_l = v, gamma_l = gamma
            u_c = u_all[:, s_idx:e_idx]       # (B, c, H, n_f, d_k)
            b_c = b_all[:, s_idx:e_idx]       # (B, c, H, n_f, 1)
            z_v = torch.zeros(B, c_len, self.H, self.n_factors, self.d_v, device=device, dtype=S.dtype)

            k_c = k_all[:, s_idx:e_idx]       # (B, c, H, M, d_k)
            g_c = g_all[:, s_idx:e_idx]       # (B, c, H, M, 1)
            v_c = v_all[:, s_idx:e_idx]       # (B, c, H, M, d_v)

            # Interleave per step t: [n_f reflections, M obs delta updates] -> (B, H, c*(n_f+M), d)
            step_K = torch.cat([u_c, k_c], dim=3).permute(0, 2, 1, 3, 4).reshape(B, self.H, c_len * (self.n_factors + M), self.d_k)
            step_G = torch.cat([b_c, g_c], dim=3).permute(0, 2, 1, 3, 4).reshape(B, self.H, c_len * (self.n_factors + M), 1)
            step_V = torch.cat([z_v, v_c], dim=3).permute(0, 2, 1, 3, 4).reshape(B, self.H, c_len * (self.n_factors + M), self.d_v)

            L = c_len * (self.n_factors + M)
            # Solve exact WY system across entire chunk in ONE batched triangular solve!
            KKT = torch.matmul(step_K, step_K.transpose(-2, -1))  # (B, H, L, L)
            eye = torch.eye(L, device=device, dtype=S.dtype).view(1, 1, L, L)
            L_mat = eye + step_G * torch.tril(KKT, diagonal=-1)
            rhs = step_G * (step_V - torch.matmul(step_K, S))
            W = torch.linalg.solve_triangular(L_mat, rhs, upper=False, unitriangular=True)  # (B, H, L, d_v)

            # Extract per-step readouts in parallel from prefix sums of (q_read @ K^T) @ W!
            # QK: (B, H, P_read, L) = q_read @ step_K^T
            QK = torch.matmul(self.q_read, step_K.transpose(-2, -1))  # (B, H, P_read, L)
            # Base readout from chunk start state S: (B, H, P_read, d_v)
            base_o = torch.matmul(self.q_read, S)  # (B, H, P_read, d_v)
            # Per-step contribution: reshape L = c_len x stride, sum over each step's block, then cumsum over c_len!
            stride = self.n_factors + M
            QK_blk = QK.view(B, self.H, self.q_read.shape[1], c_len, stride)
            W_blk = W.view(B, self.H, c_len, stride, self.d_v)
            # (B, H, c_len, P_read, d_v)
            delta_o = torch.einsum("bhpcs,bhcsd->bhcpd", QK_blk, W_blk)
            chunk_o = base_o.unsqueeze(2) + torch.cumsum(delta_o, dim=2)  # (B, H, c_len, P_read, d_v)
            # Project chunk readouts in parallel
            chunk_o = chunk_o.permute(0, 2, 1, 3, 4).reshape(B, c_len, self.H, -1)
            chunk_out = self.out_proj(self.read_norm(chunk_o).flatten(2))  # (B, c_len, out_dim)
            outs.append(chunk_out)

            # Update state S at chunk boundary in ONE matmul!
            S = frobenius_ball_project(S + torch.matmul(step_K.transpose(-2, -1), W), self.bound)
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / self.bound
                for _ in range(c_len):
                    frob_ratios.append(frob.max().detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.cat(outs, dim=1), S, diags


# ---------------------------------------------------------------------------
# 3. Steelman SF-ResMLP-Norm (1-line Normalized Residual State-Feedback MLP)
# ---------------------------------------------------------------------------
class SFResMLPNormCore(nn.Module):
    """
    External Review #55 Lethal 1-Line Steelman:
    Identical cross-head state readout + parallel WY observation assimilation +
    exact SAME lossless Frobenius-ball projection Pi_{B_R}(S) as AutoDelta-WM v2,
    EXCEPT replaces the 2-factor Householder transition with a plain residual MLP
    state-feedback update: S_pred = Pi_{B_R}(S + U_1 V_1^T + U_2 V_2^T).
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
        d_ctrl: int = 112,
        radius: float = 1.0,
        lam_grad: float = 0.0,
    ):
        super().__init__()
        self.H = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.R = float(radius)
        self.bound = math.sqrt(d_k) * self.R
        self.lam_grad = float(lam_grad)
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
        self.act_bias = nn.Linear(max(act_dim, 1), d_ctrl)

        self.res_head = nn.Linear(d_ctrl, 2 * (d_k + d_v))
        with torch.no_grad():
            self.res_head.weight.mul_(0.2)
            self.res_head.bias.zero_()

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

        act_scale, act_shift = self.act_film(act_seq).chunk(2, dim=-1)
        act_shift = act_shift + self.act_bias(act_seq)
        kv_all = self.obs_kv(obs_seq).view(B, T, M, self.H, self.d_k + self.d_v).permute(0, 1, 3, 2, 4).contiguous()
        k_all = unit_normalize(kv_all[..., : self.d_k])
        v_all = smooth_norm_bound(kv_all[..., self.d_k :], self.R)

        S = torch.zeros(B, self.H, self.d_k, self.d_v, device=device, dtype=torch.float32)
        outs = []
        frob_ratios = []
        for t in range(T):
            S_ctrl = S.detach() + self.lam_grad * (S - S.detach()) if self.lam_grad > 0 else S.detach()
            raw_z = self.probe_norm(torch.matmul(self.q_probe, S_ctrl)).flatten(2)
            z = self.z_proj(raw_z)
            h = self.ctrl_norm1(z)
            q, k, v = self.cross_qkv(h).chunk(3, dim=-1)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_ctrl)), dim=-1)
            z = z + self.cross_out(torch.matmul(attn, v))
            z_tilde = self.ctrl_norm2(z) * (1.0 + act_scale[:, t].unsqueeze(1)) + act_shift[:, t].unsqueeze(1)

            raw = self.res_head(z_tilde)
            u1 = raw[..., : self.d_k]
            v1 = raw[..., self.d_k : self.d_k + self.d_v]
            u2 = raw[..., self.d_k + self.d_v : 2 * self.d_k + self.d_v]
            v2 = raw[..., 2 * self.d_k + self.d_v :]
            S_pred = frobenius_ball_project(
                S + 0.15 * (u1.unsqueeze(-1) * v1.unsqueeze(-2) + u2.unsqueeze(-1) * v2.unsqueeze(-2)),
                self.bound,
            )

            do_obs = (obs_mask is None) or bool((obs_mask[:, t] > 0.5).any())
            if do_obs:
                k_t, v_t = k_all[:, t], v_all[:, t]
                dv = v_t - torch.matmul(k_t, S_pred)
                dv_norm = dv.pow(2).sum(dim=-1, keepdim=True).add(1e-12).sqrt()
                z_exp = z_tilde.unsqueeze(2).expand(-1, -1, M, -1)
                gamma = torch.sigmoid(self.innov_gate(torch.cat([k_t, dv, dv_norm, z_exp], dim=-1)))
                S_upd = wy_parallel_delta_update(S_pred, k_t, v_t, gamma, self.bound)
                S = torch.where(obs_mask[:, t].view(B, 1, 1, 1) > 0.5, S_upd, S_pred) if obs_mask is not None else S_upd
            else:
                S = S_pred

            o = torch.matmul(self.q_read, S).flatten(2)
            outs.append(self.out_proj(self.read_norm(o).flatten(1)))
            if return_diagnostics:
                frob = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / self.bound
                frob_ratios.append(frob.max().detach())

        diags: dict[str, Any] = {}
        if return_diagnostics:
            diags["max_frob_ratio_per_step"] = torch.stack(frob_ratios)
        return torch.stack(outs, dim=1), S, diags


# ---------------------------------------------------------------------------
# 4. Remaining Veto-1 Baselines (Slot-D-LinOSS, GRU, ConvGRU, GDN-neg)
# ---------------------------------------------------------------------------
from models_autodelta import (
    GRUFullBPTTCore,
    SharedVisualDecoder,
    SharedVisualEncoder,
    SlotDLinOSSCore,
    SpatialConvGRUCore,
    count_parameters,
)


def build_core_v2(
    arm_name: str,
    obs_dim: int = 128,
    act_dim: int = 11,
    out_dim: int = 128,
) -> nn.Module:
    """
    Parameter-matched v2 cores (~265K-295K params across all sequence cores).
    """
    if arm_name == "AutoDelta_v2":
        return AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=0.0, fb_chunk_size=1)
    if arm_name == "AutoDelta_v2_Lam01":
        return AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=0.1, fb_chunk_size=1)
    if arm_name == "AutoDelta_v2_BetaFixed2":
        return AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=0.0, beta_fb_fixed2=True)
    if arm_name == "Steelman_ChunkBoundary_SDG":
        return AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=0.0, fb_chunk_size=4)
    if arm_name == "Steelman_Minimal_Decoupled_DP2":
        return ChunkParallelDeltaProduct2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_hidden=128, n_factors=2, decoupled_action=True, chunk_size=8)
    if arm_name == "Veto1b_DeltaProduct2_ChunkParallel":
        return ChunkParallelDeltaProduct2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_hidden=112, n_factors=2, decoupled_action=False, chunk_size=8)
    if arm_name == "Veto1a_GDN_neg_ChunkParallel":
        return ChunkParallelDeltaProduct2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_hidden=136, n_factors=1, decoupled_action=False, chunk_size=8)
    if arm_name == "Steelman_SF_ResMLP_Norm":
        return SFResMLPNormCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=120, lam_grad=0.0)
    if arm_name == "Veto1c_Slot_DLinOSS":
        return SlotDLinOSSCore(obs_dim, act_dim, out_dim, num_slots=8, d_complex=52, d_ctrl=128)
    if arm_name == "Veto1e_GRU_FullBPTT":
        return GRUFullBPTTCore(obs_dim, act_dim, out_dim, d_hidden=172)
    if arm_name == "Veto1f_ConvGRU_FullBPTT":
        return SpatialConvGRUCore(in_ch=64, hidden_ch=136, act_dim=act_dim, out_ch=64)
    raise ValueError(f"Unknown v2 arm_name: {arm_name}")


class VisualWorldModelV2(nn.Module):
    def __init__(self, arm_name: str, act_dim: int = 2, obs_dim: int = 128, out_dim: int = 256):
        super().__init__()
        self.arm_name = arm_name
        self.is_spatial = arm_name == "Veto1f_ConvGRU_FullBPTT"
        self.encoder = SharedVisualEncoder(feat_ch=64, obs_dim=obs_dim, num_tokens=4)
        self.core = build_core_v2(arm_name, obs_dim=obs_dim, act_dim=act_dim, out_dim=out_dim)
        self.decoder = SharedVisualDecoder(in_dim=out_dim, feat_ch=64, is_spatial=self.is_spatial)

    def forward(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, T, C, H, W = frames.shape
        fmap, tokens = self.encoder(frames.reshape(B * T, C, H, W))
        if self.is_spatial:
            fmap_seq = fmap.reshape(B, T, 64, 8, 8)
            out_seq, _, diags = self.core.forward_spatial(
                fmap_seq, actions, obs_mask=obs_mask, return_diagnostics=return_diagnostics
            )
            pred_frames = self.decoder(out_seq.reshape(B * T, 64, 8, 8)).reshape(B, T, 3, 64, 64)
            latent_seq = out_seq.flatten(2)
        else:
            tok_seq = tokens.reshape(B, T, tokens.shape[1], tokens.shape[2])
            out_seq, _, diags = self.core.forward_sequence(
                tok_seq, actions, obs_mask=obs_mask, return_diagnostics=return_diagnostics
            )
            pred_frames = self.decoder(out_seq.reshape(B * T, -1)).reshape(B, T, 3, 64, 64)
            latent_seq = out_seq
        return pred_frames, latent_seq, diags
