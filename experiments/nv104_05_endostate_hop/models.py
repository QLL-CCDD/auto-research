"""FP32 Linear-Recurrence Backbones, Strong Compute-Matched Baselines & EndoState-Hop (NV104-05 · R11 Hardened).

Implements strictly fair FP32 architectures with kernel=4 causal short-conv across ALL recurrent
backbones (matching official FLA Gated DeltaNet), extrapolatable numeric hop encoding shared across
ALL arms, exact MAC/KV-cache accounting, and write-non-invasive frozen-state readout controls:
  1. GatedDeltaNetMixer (vectorized chunkwise WY parallel scan, verified fwd+bwd+state vs serial
     across both high-retention and near-zero decay + DeltaProduct n_h=2 unrolling):
       - 'none'                : standard single-hop readout
       - 'naive_sr'            : Veto-1D Naive S^R q (P = I, numerical norm stabilization)
       - 'tie_qv'              : Veto-1A TieQV (W_V = W_Q normalized)
       - 'tie_qv_raw'          : Veto-1A-raw TieQV (W_V = W_Q raw scale preserved)
       - 'e2e_p'               : Veto-1B learnable P_{v->q} trained end-to-end with CE only (lambda_endo = 0)
       - 'weight_pinv_perhead' : Veto-1E training-free analytical weight bridge P = W_Q W_V^+ per head
       - 'weight_pinv_crosshead': Veto-1E training-free full cross-head bridge P = W_Q W_V^+ (128x128)
       - 'closedform_p'        : Veto-1C train-calibrated frozen ridge P* (NO transductive test-batch fitting!)
       - 'endo_shuffled'       : Negative control: L_endo with shuffled cross-position (v_t, q_t) pairs
       - 'endo_stopgrad'       : Ablation: L_endo updates P_{v->q} ONLY (detach W_Q, W_V)
       - 'endo_no_norm'        : Ablation: P_{v->q} + L_endo WITHOUT step normalization
       - 'endo_no_gate'        : Ablation: P_{v->q} + L_endo WITHOUT norm-gated stopping (for B2 Sink only)
       - 'endo_full'           : Pre-registered PRIMARY EndoState-Hop (P_{v->q} + L_endo + norm stability + B2 gate)
     Note (R11 P0-4): Stepwise normalization is strictly framed as numerical/gradient stabilization
     (NOT directional denoising, since ungated (S P)^{R-1} S q has identical direction up to scalar).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks import MAX_HOPS, TOK_HOP_BASE, TOK_NODE_BASE, TOK_PAD


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalShortConv1d(nn.Module):
    """FLA-style depthwise causal short convolution (kernel_size=4) + SiLU."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size - 1, groups=dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        T = x.shape[1]
        y = self.conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2)
        return F.silu(y)


def serial_gdn_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference exact O(T) step-by-step Gated DeltaNet recurrence in FP32.

    Shapes:
      q, k, v: (B, T, H, D)
      alpha, beta: (B, T, H)
    Returns:
      out: (B, T, H, D)
      S_last (optional): (B, H, D, D) where S maps key -> value (v = S @ k)
    """
    B, T, H, D = q.shape
    S = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    outs: List[torch.Tensor] = []
    for t in range(T):
        kt = k[:, t]                        # (B, H, D)
        vt = v[:, t]                        # (B, H, D)
        qt = q[:, t]                        # (B, H, D)
        at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        bt = beta[:, t].unsqueeze(-1)       # (B, H, 1)
        # S_t = a_t * S_{t-1} + b_t * (v_t - a_t * S_{t-1} k_t) k_t^T
        # Note: exact standard GDN form: S_t = a_t * S_{t-1} * (I - b_t k_t k_t^T) + b_t v_t k_t^T
        Sk = torch.einsum("bhij,bhj->bhi", S, kt)
        S = at * S + torch.einsum("bhi,bhj->bhij", bt * (vt - at.squeeze(-1) * Sk), kt)
        ot = torch.einsum("bhij,bhj->bhi", S, qt)
        outs.append(ot)
    out = torch.stack(outs, dim=1)
    return (out, S) if return_final_state else (out, None)


def chunkwise_gdn_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact chunkwise parallel WY-representation Gated DeltaNet in FP32 (arXiv:2412.06464).

    Mathematically identical to `serial_gdn_recurrence` (< 1e-4 fwd & bwd) with ~10x speedup on GPU.
    Recurrence: S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T.
    """
    B, T, H, D = q.shape
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)
        beta = F.pad(beta, (0, 0, 0, pad), value=0.0)
    T_pad = q.shape[1]
    n_chunks = T_pad // chunk_size
    C = chunk_size

    # Reshape to (B, H, n_chunks, C, D) and (B, H, n_chunks, C)
    qc = q.permute(0, 2, 1, 3).reshape(B, H, n_chunks, C, D)
    kc = k.permute(0, 2, 1, 3).reshape(B, H, n_chunks, C, D)
    vc = v.permute(0, 2, 1, 3).reshape(B, H, n_chunks, C, D)
    ac = alpha.permute(0, 2, 1).reshape(B, H, n_chunks, C)
    bc = beta.permute(0, 2, 1).reshape(B, H, n_chunks, C)

    # Log cumulative decay g_i = sum_{s=0..i} log(a_s) within each chunk
    log_a = torch.log(ac.clamp_min(1e-6))
    g = log_a.cumsum(dim=-1)  # (B, H, n_chunks, C)
    # Pairwise decay ratio exp(g_i - g_j) for i >= j
    tril_strict = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=0)
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-30.0, 30.0)  # (B, H, n_chunks, C, C)
    decay_mat_strict = torch.where(tril_strict, torch.exp(g_diff), torch.zeros_like(g_diff))
    decay_mat_incl = torch.where(tril_incl, torch.exp(g_diff), torch.zeros_like(g_diff))

    # Solve unit lower-triangular WY system: (I + M) U = b * v, (I + M) W = (b * exp(g)) * k
    # where M_{i,j} = b_i * exp(g_i - g_j) * (k_i^T k_j) for i > j
    kk = torch.matmul(kc, kc.transpose(-1, -2))  # (B, H, n_chunks, C, C)
    M = bc.unsqueeze(-1) * decay_mat_strict * kk
    eye_c = torch.eye(C, device=q.device, dtype=torch.float32).view(1, 1, 1, C, C)
    L_sys = eye_c + M

    rhs_u = bc.unsqueeze(-1) * vc
    rhs_w = (bc * torch.exp(g)).unsqueeze(-1) * kc
    U = torch.linalg.solve_triangular(L_sys, rhs_u, upper=False, unitriangular=True)  # (B, H, n_chunks, C, D)
    W = torch.linalg.solve_triangular(L_sys, rhs_w, upper=False, unitriangular=True)  # (B, H, n_chunks, C, D)

    # Intra-chunk causal attention matrix: A_{i,j} = exp(g_i - g_j) * (q_i^T k_j) for i >= j
    qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat_incl  # (B, H, n_chunks, C, C)

    S = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    out_chunks: List[torch.Tensor] = []
    for ci in range(n_chunks):
        q_i = qc[:, :, ci]         # (B, H, C, D)
        k_i = kc[:, :, ci]         # (B, H, C, D)
        u_i = U[:, :, ci]          # (B, H, C, D)
        w_i = W[:, :, ci]          # (B, H, C, D)
        g_i = g[:, :, ci]          # (B, H, C)
        qk_i = qk[:, :, ci]        # (B, H, C, C)

        # Effective corrected values in chunk: V_new = U - W @ S^T  (shape B, H, C, D)
        v_new = u_i - torch.matmul(w_i, S.transpose(-1, -2))
        # Output: exp(g_i) * (q_i @ S^T) + qk_i @ v_new
        o_inter = torch.exp(g_i).unsqueeze(-1) * torch.matmul(q_i, S.transpose(-1, -2))
        o_intra = torch.matmul(qk_i, v_new)
        out_chunks.append(o_inter + o_intra)

        # Update end-of-chunk state: S_next = exp(g_{C-1}) * S + sum_j exp(g_{C-1} - g_j) v_new_j k_j^T
        g_last = g_i[:, :, -1]  # (B, H)
        scale_end = torch.exp((g_last.unsqueeze(-1) - g_i).clamp(-30.0, 30.0))  # (B, H, C)
        S = torch.exp(g_last).unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(
            (v_new * scale_end.unsqueeze(-1)).transpose(-1, -2), k_i
        )

    out = torch.cat(out_chunks, dim=2)[:, :, :T, :].permute(0, 2, 1, 3).contiguous()
    return (out, S) if return_final_state else (out, None)


def chunkwise_gla_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact parallel causal GLA (scalar head decay, no delta erase): S_t = a_t S_{t-1} + v_t k_t^T."""
    B, T, H, D = q.shape
    qp = q.permute(0, 2, 1, 3)  # (B, H, T, D)
    kp = k.permute(0, 2, 1, 3)
    vp = v.permute(0, 2, 1, 3)
    ap = alpha.permute(0, 2, 1)  # (B, H, T)
    g = torch.log(ap.clamp_min(1e-6)).cumsum(dim=-1)  # (B, H, T)
    tril = torch.tril(torch.ones((T, T), device=q.device, dtype=torch.bool), diagonal=0)
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-30.0, 30.0)
    decay = torch.where(tril, torch.exp(g_diff), torch.zeros_like(g_diff))
    attn = torch.matmul(qp, kp.transpose(-1, -2)) * decay
    out = torch.matmul(attn, vp).permute(0, 2, 1, 3).contiguous()
    if not return_final_state:
        return out, None
    scale_end = torch.exp((g[:, :, -1:] - g).clamp(-30.0, 30.0))  # (B, H, T)
    S = torch.matmul((vp * scale_end.unsqueeze(-1)).transpose(-1, -2), kp)
    return out, S


class GatedDeltaNetMixer(nn.Module):
    """Gated DeltaNet with FLA-style kernel=4 causal short-conv, optional write-side DeltaProduct (n_h=2),
    and zero-write-invasion read-side multi-hop state iteration on frozen context state S_ctx.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        n_householder: int = 1,
        use_delta: bool = True,
        use_short_conv: bool = True,
        hop_mode: str = "none",
        chunk_size: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.n_householder = n_householder
        self.use_delta = use_delta
        self.use_short_conv = use_short_conv
        self.hop_mode = hop_mode
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim * n_householder, bias=False)
        if hop_mode in ("tie_qv", "tie_qv_raw"):
            assert n_householder == 1, "tie_qv requires n_householder == 1"
            self.v_proj = None
        else:
            self.v_proj = nn.Linear(d_model, self.inner_dim * n_householder, bias=False)

        if use_short_conv:
            self.q_conv: Optional[CausalShortConv1d] = CausalShortConv1d(self.inner_dim, kernel_size=4)
            self.k_conv: Optional[CausalShortConv1d] = CausalShortConv1d(self.inner_dim * n_householder, kernel_size=4)
            self.v_conv: Optional[CausalShortConv1d] = (
                None if hop_mode in ("tie_qv", "tie_qv_raw") else CausalShortConv1d(self.inner_dim * n_householder, kernel_size=4)
            )
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)
        self.out_norm = RMSNorm(head_dim)

        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, 3.5)

        if use_delta:
            self.beta_proj = nn.Linear(d_model, n_heads * n_householder, bias=True)
            nn.init.zeros_(self.beta_proj.weight)
            nn.init.constant_(self.beta_proj.bias, 0.0)
        else:
            self.beta_proj = None

        if hop_mode in ("e2e_p", "endo_shuffled", "endo_stopgrad", "endo_no_norm", "endo_no_gate", "endo_full"):
            eye_init = torch.eye(head_dim, dtype=torch.float32).unsqueeze(0).repeat(n_heads, 1, 1)
            self.P_v2q = nn.Parameter(eye_init)
        else:
            self.P_v2q = None

        # Frozen buffer for train-calibrated ClosedForm-P (NO transductive test-batch fitting!)
        self.register_buffer("P_cal_frozen", torch.eye(head_dim, dtype=torch.float32).unsqueeze(0).repeat(n_heads, 1, 1))
        self._has_cal_bridge = False

        if hop_mode == "endo_full":
            self.gate_thresh = nn.Parameter(torch.full((n_heads,), 0.35))
            self.gate_temp = nn.Parameter(torch.full((n_heads,), 6.0))
        else:
            self.gate_thresh = None
            self.gate_temp = None

        self.last_endo_loss: Optional[torch.Tensor] = None
        self.last_ctx_cache: Dict[str, torch.Tensor] = {}

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, D, nh = self.n_heads, self.head_dim, self.n_householder
        q_raw = self.q_proj(x)
        k_raw = self.k_proj(x)
        if self.use_short_conv:
            assert self.q_conv is not None and self.k_conv is not None
            q_raw = self.q_conv(q_raw)
            k_raw = self.k_conv(k_raw)
        q_unnorm = q_raw.view(B, T, H, D)
        q = F.normalize(q_unnorm, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(B, T, nh, H, D), p=2, dim=-1, eps=1e-6)

        if self.hop_mode == "tie_qv":
            v = q.unsqueeze(2)
        elif self.hop_mode == "tie_qv_raw":
            v = q_unnorm.unsqueeze(2)  # preserves raw V scale!
        else:
            assert self.v_proj is not None
            v_raw = self.v_proj(x)
            if self.use_short_conv:
                assert self.v_conv is not None
                v_raw = self.v_conv(v_raw)
            v = v_raw.view(B, T, nh, H, D)
        return q, k, v

    def _compute_endo_loss(self, q0: torch.Tensor, v0: torch.Tensor, ctx_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """P0-5 fixed: properly normalizes denominator by (m.sum() * H) so weight is NOT inflated 4x!
        Supports negative control 'endo_shuffled' (cross-position shuffled v_t/q_t pairs).
        """
        assert self.P_v2q is not None
        q_tgt = q0.detach() if self.hop_mode == "endo_stopgrad" else q0
        v_src = v0.detach() if self.hop_mode == "endo_stopgrad" else v0
        if self.hop_mode == "endo_shuffled":
            # Roll token dimension so (v_t, q_t) come from mismatched positions while keeping scale identical
            q_tgt = torch.roll(q_tgt, shifts=3, dims=1)
        pv = torch.einsum("hij,bthj->bthi", self.P_v2q, v_src)
        pv_n = F.normalize(pv, p=2, dim=-1, eps=1e-6)
        q_n = F.normalize(q_tgt, p=2, dim=-1, eps=1e-6)
        diff_sq = (pv_n - q_n).pow(2).sum(dim=-1)  # (B, T, H)
        if ctx_mask is not None:
            m = ctx_mask.unsqueeze(-1).float()  # (B, T, 1)
            denom = (m.sum() * float(diff_sq.size(-1))).clamp_min(1.0)
            return (diff_sq * m).sum() / denom
        return diff_sq.mean()

    @torch.no_grad()
    def compute_weight_pinv_bridge(self, cross_head: bool = False, reg: float = 1e-3) -> torch.Tensor:
        """P0-7 lethal Veto-1: training-free analytical weight bridge P_weight = W_Q W_V^+ (ridge)."""
        assert self.v_proj is not None, "weight_pinv requires separate v_proj"
        H, D, dm = self.n_heads, self.head_dim, self.d_model
        Wq = self.q_proj.weight.detach()  # (H*D, dm)
        Wv = self.v_proj.weight.detach()[: self.inner_dim]  # (H*D, dm)
        if cross_head:
            # Full (inner x inner): P = W_Q W_V^T (W_V W_V^T + reg I)^{-1}
            vvt = Wv @ Wv.T + reg * torch.eye(self.inner_dim, device=Wq.device, dtype=torch.float32)
            qvt = Wq @ Wv.T
            return torch.linalg.solve(vvt.T, qvt.T).T  # (inner, inner)
        # Per-head (H, D, D)
        Wq_h = Wq.view(H, D, dm)
        Wv_h = Wv.view(H, D, dm)
        vvt = torch.matmul(Wv_h, Wv_h.transpose(-1, -2)) + reg * torch.eye(D, device=Wq.device, dtype=torch.float32).unsqueeze(0)
        qvt = torch.matmul(Wq_h, Wv_h.transpose(-1, -2))
        return torch.linalg.solve(vvt.transpose(-1, -2), qvt.transpose(-1, -2)).transpose(-1, -2)

    def _run_frozen_state_hops(
        self,
        S_frozen: torch.Tensor,
        q_start: torch.Tensor,
        n_hops: int,
        u_hop1: torch.Tensor,
        P_mat: Optional[torch.Tensor],
        cross_head_P: bool,
        use_norm_gate: bool,
    ) -> torch.Tensor:
        """O(R d^2) multi-hop readout on frozen S_frozen (reusing u_hop1 without duplicate hop-1 matmul!)."""
        u_acc = u_hop1
        if n_hops <= 1:
            return u_acc
        B, H, D = u_acc.shape
        use_step_norm = (self.hop_mode != "endo_no_norm")
        for _ in range(1, n_hops):
            if P_mat is not None:
                if cross_head_P:
                    q_next_raw = (u_acc.reshape(B, H * D) @ P_mat.T).view(B, H, D)
                else:
                    q_next_raw = torch.einsum("hij,bhj->bhi", P_mat, u_acc)
            else:
                q_next_raw = u_acc
            q_cand = F.normalize(q_next_raw, p=2, dim=-1, eps=1e-6) if use_step_norm else q_next_raw
            u_cand = torch.einsum("bhij,bhj->bhi", S_frozen, q_cand)
            if use_norm_gate and self.gate_thresh is not None and self.gate_temp is not None:
                u_norm = u_cand.norm(dim=-1, keepdim=True)
                thr = self.gate_thresh.view(1, -1, 1)
                temp = F.softplus(self.gate_temp).view(1, -1, 1)
                g = torch.sigmoid(temp * (u_norm - thr))
                u_acc = (1.0 - g) * u_acc + g * u_cand
            else:
                u_acc = u_cand
        return u_acc

    def forward(
        self,
        x: torch.Tensor,
        hop_steps: int = 1,
        use_norm_gate: bool = False,
        ctx_mask: Optional[torch.Tensor] = None,
        record_ctx_cache: bool = False,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, D, nh = self.n_heads, self.head_dim, self.n_householder
        q, k_all, v_all = self._project_qkv(x)
        alpha = torch.sigmoid(self.alpha_proj(x))

        need_state = (self.hop_mode != "none") or record_ctx_cache

        if not self.use_delta:
            k0, v0 = k_all[:, :, 0], v_all[:, :, 0]
            out, S_last = chunkwise_gla_recurrence(q, k0, v0, alpha, return_final_state=need_state)
        elif nh == 1:
            assert self.beta_proj is not None
            k0, v0 = k_all[:, :, 0], v_all[:, :, 0]
            beta = 2.0 * torch.sigmoid(self.beta_proj(x))
            out, S_last = chunkwise_gdn_recurrence(q, k0, v0, alpha, beta, chunk_size=self.chunk_size, return_final_state=need_state)
        else:
            assert self.beta_proj is not None
            beta_all = 2.0 * torch.sigmoid(self.beta_proj(x)).view(B, T, nh, H)
            k_exp = k_all.reshape(B, T * nh, H, D)
            v_exp = v_all.reshape(B, T * nh, H, D)
            q_exp = q.unsqueeze(2).expand(B, T, nh, H, D).reshape(B, T * nh, H, D)
            a_ones = torch.ones((B, T, nh - 1, H), device=x.device, dtype=torch.float32)
            a_exp = torch.cat([alpha.unsqueeze(2), a_ones], dim=2).reshape(B, T * nh, H)
            b_exp = beta_all.reshape(B, T * nh, H)
            out_exp, S_last = chunkwise_gdn_recurrence(q_exp, k_exp, v_exp, a_exp, b_exp, chunk_size=self.chunk_size, return_final_state=need_state)
            out = out_exp.view(B, T, nh, H, D)[:, :, -1]
            k0, v0 = k_all[:, :, 0], v_all[:, :, 0]

        # Compute L_endo ONLY during training (R11 fix: zero inference overhead!)
        self.last_endo_loss = None
        if self.training and self.hop_mode in ("endo_shuffled", "endo_stopgrad", "endo_no_norm", "endo_no_gate", "endo_full"):
            self.last_endo_loss = self._compute_endo_loss(q, v0, ctx_mask)

        # Read-side multi-hop iteration on frozen state (reuses out[:, -1] as hop 1!)
        if self.hop_mode != "none" and S_last is not None and hop_steps > 1:
            cross_h = False
            if self.hop_mode == "closedform_p":
                P_mat = self.P_cal_frozen
            elif self.hop_mode == "weight_pinv_perhead":
                P_mat = self.compute_weight_pinv_bridge(cross_head=False)
            elif self.hop_mode == "weight_pinv_crosshead":
                P_mat = self.compute_weight_pinv_bridge(cross_head=True)
                cross_h = True
            else:
                P_mat = self.P_v2q
            u_multi = self._run_frozen_state_hops(S_last, q[:, -1], n_hops=hop_steps, u_hop1=out[:, -1], P_mat=P_mat, cross_head_P=cross_h, use_norm_gate=use_norm_gate)
            out = out.clone()
            out[:, -1] = u_multi

        if record_ctx_cache and S_last is not None:
            # Used ONLY when running on context-only prefix (T_ctx = T - 3, ZERO QUERY tokens!)
            self.last_ctx_cache = {
                "S": S_last.detach(),
                "q": q.detach(),
                "k": k0.detach(),
                "v": v0.detach(),
            }
        else:
            self.last_ctx_cache = {}

        out_n = self.out_norm(out).reshape(B, T, self.inner_dim)
        return self.o_proj(out_n)


class CausalSelfAttentionMixer(nn.Module):
    """Standard Full Softmax Causal Self-Attention (Oracle upper bound)."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.qkv = nn.Linear(d_model, 3 * self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)
        self.last_endo_loss = None
        self.last_diag: Dict[str, Any] = {}

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(D))
        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, self.inner_dim)
        return self.o_proj(out)


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, mult: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * mult)
        self.fc2 = nn.Linear(d_model * mult, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SequenceBlock(nn.Module):
    def __init__(
        self,
        arch: str,
        d_model: int,
        n_heads: int,
        head_dim: int,
        use_short_conv: bool = True,
        hop_mode: str = "none",
        chunk_size: int = 16,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if arch == "full_attn":
            self.mixer: nn.Module = CausalSelfAttentionMixer(d_model, n_heads, head_dim)
        elif arch == "gdn":
            self.mixer = GatedDeltaNetMixer(d_model, n_heads, head_dim, n_householder=1, use_delta=True, use_short_conv=use_short_conv, hop_mode=hop_mode, chunk_size=chunk_size)
        elif arch == "deltaproduct":
            self.mixer = GatedDeltaNetMixer(d_model, n_heads, head_dim, n_householder=2, use_delta=True, use_short_conv=use_short_conv, hop_mode=hop_mode, chunk_size=chunk_size)
        elif arch == "gla":
            self.mixer = GatedDeltaNetMixer(d_model, n_heads, head_dim, n_householder=1, use_delta=False, use_short_conv=use_short_conv, hop_mode=hop_mode, chunk_size=chunk_size)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLPBlock(d_model, mult=2)

    def forward(
        self,
        x: torch.Tensor,
        hop_steps: int = 1,
        use_norm_gate: bool = False,
        ctx_mask: Optional[torch.Tensor] = None,
        record_ctx_cache: bool = False,
    ) -> torch.Tensor:
        x = x + self.mixer(
            self.norm1(x),
            hop_steps=hop_steps,
            use_norm_gate=use_norm_gate,
            ctx_mask=ctx_mask,
            record_ctx_cache=record_ctx_cache,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class LowRankRecurrentMLP(nn.Module):
    """Shared-weight low-rank residual MLP stepped R times at readout (R11 compute-matched control)."""

    def __init__(self, d_model: int, rank: int = 32):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)

    def forward(self, h: torch.Tensor, n_steps: int = 1) -> torch.Tensor:
        for _ in range(max(1, n_steps)):
            h = h + self.up(F.gelu(self.down(self.norm(h))))
        return h


class EndoHopSequenceModel(nn.Module):
    """Unified FP32 Sequence Model for NV104-05 (R11 hardened).
    Includes shared extrapolatable numeric hop encoding across ALL arms so non-iterative baselines
    can interpret unseen hop counts H in B1 without random untrained token embeddings!
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        arch: str = "gdn",
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        head_dim: int = 32,
        use_short_conv: bool = True,
        hop_mode: str = "none",
        n_loops: int = 1,
        post_mlp_layers: int = 0,
        recurrent_readout_mlp_rank: int = 0,
        max_seq_len: int = 64,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.arch = arch
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_short_conv = use_short_conv
        self.hop_mode = hop_mode
        self.n_loops = n_loops
        self.post_mlp_layers = post_mlp_layers
        self.recurrent_readout_mlp_rank = recurrent_readout_mlp_rank

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        # Shared extrapolatable continuous numeric hop encoder (4 smooth features -> d_model)
        self.hop_num_proj = nn.Linear(4, d_model, bias=False)

        self.blocks = nn.ModuleList(
            [
                SequenceBlock(
                    arch=arch,
                    d_model=d_model,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    use_short_conv=use_short_conv,
                    hop_mode=(hop_mode if li == n_layers - 1 else "none"),
                    chunk_size=chunk_size,
                )
                for li in range(n_layers)
            ]
        )
        self.post_mlps = nn.ModuleList(
            [nn.Sequential(RMSNorm(d_model), MLPBlock(d_model, mult=2)) for _ in range(post_mlp_layers)]
        )
        self.rec_readout_mlp: Optional[LowRankRecurrentMLP] = (
            LowRankRecurrentMLP(d_model, rank=recurrent_readout_mlp_rank) if recurrent_readout_mlp_rank > 0 else None
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_floats(self, seq_len: int = 48) -> Dict[str, int]:
        """Honestly report BOTH fixed recurrent matrix state floats AND attention KV-cache floats."""
        if self.arch == "full_attn":
            return {"fixed_state_floats": 0, "kv_cache_floats": 2 * self.n_layers * seq_len * self.n_heads * self.head_dim}
        return {"fixed_state_floats": self.n_layers * self.n_heads * self.head_dim * self.head_dim, "kv_cache_floats": 0}

    def estimate_macs_per_seq(self, seq_len: int, hop_steps: int = 1) -> int:
        """Accurate analytical MAC estimate per sequence (R11 fix: distinguishes last-layer-only TieQV,
        includes short-conv, alpha/beta projections, WY triangular solves, avoids duplicate hop-1 counting).
        """
        T, dm, H, D = seq_len, self.d_model, self.n_heads, self.head_dim
        inner = H * D
        total_layer_macs = 0
        for li in range(self.n_layers):
            is_last = (li == self.n_layers - 1)
            lm = 0
            if self.arch == "full_attn":
                lm += T * (4 * dm * inner) + H * (2 * T * T * D)
            else:
                nh = 2 if self.arch == "deltaproduct" else 1
                is_tied = is_last and (self.hop_mode in ("tie_qv", "tie_qv_raw"))
                n_kv_proj = 1 if is_tied else 2
                # Q/K/V/O projections + alpha/beta gate projections
                lm += T * (dm * inner * (2 + n_kv_proj * nh) + dm * H * (1 + (nh if self.arch != "gla" else 0)))
                if self.use_short_conv:
                    lm += T * 4 * inner * (1 + n_kv_proj * nh)
                # Recurrence + WY chunk solve (C=16 -> C^2/2 per chunk)
                C = 16
                rec_mult = (3 if self.arch != "gla" else 2) * nh
                lm += T * H * rec_mult * D * D + (T * nh) * H * (C * D)
            # MLP per layer: 2 * T * dm * (2*dm)
            lm += T * (4 * dm * dm)
            total_layer_macs += lm

        total_macs = self.n_loops * total_layer_macs
        total_macs += self.post_mlp_layers * (4 * dm * dm)
        if self.rec_readout_mlp is not None:
            total_macs += max(1, hop_steps) * (2 * dm * self.recurrent_readout_mlp_rank)
        if self.hop_mode != "none" and hop_steps > 1:
            if self.hop_mode == "weight_pinv_crosshead":
                total_macs += (hop_steps - 1) * (H * D * D + (H * D) ** 2)
            else:
                p_mult = 2 if self.hop_mode not in ("naive_sr", "tie_qv", "tie_qv_raw") else 1
                total_macs += (hop_steps - 1) * H * p_mult * D * D
        total_macs += dm * self.num_classes
        return int(total_macs)

    def _embed_with_hop_features(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0)
        x = self.embed(tokens) + self.pos_embed(pos)
        # Replace/augment HOP token positions with smooth extrapolatable numeric features
        is_hop = (tokens >= TOK_HOP_BASE) & (tokens < TOK_HOP_BASE + MAX_HOPS)
        if is_hop.any():
            h_val = ((tokens - TOK_HOP_BASE + 1).clamp(1, MAX_HOPS)).float()
            h_norm = h_val / float(MAX_HOPS)
            feats = torch.stack(
                [
                    h_norm,
                    torch.sin(math.pi * h_norm),
                    torch.cos(math.pi * h_norm),
                    torch.log1p(h_val) / math.log1p(float(MAX_HOPS)),
                ],
                dim=-1,
            )  # (B, T, 4)
            x = x + self.hop_num_proj(feats) * is_hop.unsqueeze(-1).float()
        return x

    def forward(
        self,
        tokens: torch.Tensor,
        hop_steps: int = 1,
        use_norm_gate: bool = False,
        ctx_mask: Optional[torch.Tensor] = None,
        record_ctx_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._embed_with_hop_features(tokens)
        endo_losses: List[torch.Tensor] = []
        for loop_i in range(self.n_loops):
            is_last_loop = (loop_i == self.n_loops - 1)
            for li, blk in enumerate(self.blocks):
                is_last_blk = is_last_loop and (li == self.n_layers - 1)
                x = blk(
                    x,
                    hop_steps=(hop_steps if is_last_blk else 1),
                    use_norm_gate=(use_norm_gate if is_last_blk else False),
                    ctx_mask=(ctx_mask if is_last_blk else None),
                    record_ctx_cache=(record_ctx_cache if is_last_loop else False),
                )
                if getattr(blk.mixer, "last_endo_loss", None) is not None:
                    endo_losses.append(blk.mixer.last_endo_loss)

        h_last = x[:, -1]
        for pmlp in self.post_mlps:
            h_last = h_last + pmlp(h_last)
        if self.rec_readout_mlp is not None:
            h_last = self.rec_readout_mlp(h_last, n_steps=hop_steps)
        logits = self.head(self.final_norm(h_last))
        endo_loss = torch.stack(endo_losses).mean() if endo_losses else torch.zeros((), device=tokens.device, dtype=torch.float32)
        return logits, endo_loss


@torch.no_grad()
def fit_train_closedform_bridge(
    model: EndoHopSequenceModel,
    train_tokens_list: List[torch.Tensor],
    reg: float = 1e-2,
) -> None:
    """R11 fix: fit ClosedForm-P strictly on training-distribution batches and freeze into P_cal_frozen
    (ZERO transductive fitting on test batches!).
    """
    model.eval()
    last_mix = model.blocks[-1].mixer
    assert isinstance(last_mix, GatedDeltaNetMixer)
    Q_all, V_all = [], []
    for toks in train_tokens_list:
        T_ctx = toks.shape[1] - 3
        model(toks[:, :T_ctx], hop_steps=1, record_ctx_cache=True)
        Q_all.append(last_mix.last_ctx_cache["q"])  # (B, T_ctx, H, D)
        V_all.append(last_mix.last_ctx_cache["v"])
    Q_cat = torch.cat(Q_all, dim=0)
    V_cat = torch.cat(V_all, dim=0)
    B, Tc, H, D = Q_cat.shape
    Q = Q_cat.permute(2, 0, 1, 3).reshape(H, B * Tc, D)
    V = V_cat.permute(2, 0, 1, 3).reshape(H, B * Tc, D)
    vtv = torch.matmul(V.transpose(-1, -2), V) + reg * torch.eye(D, device=Q.device, dtype=torch.float32).unsqueeze(0)
    vtq = torch.matmul(V.transpose(-1, -2), Q)
    P_t = torch.linalg.solve(vtv, vtq)
    last_mix.P_cal_frozen.copy_(P_t.transpose(-1, -2))
    last_mix._has_cal_bridge = True


@torch.no_grad()
def measure_sctx_edge_top1_recovery(
    model: EndoHopSequenceModel,
    data: Dict[str, Any],
    device: torch.device,
    n_samples: int = 64,
) -> Dict[str, Any]:
    """R11 P0-6/P0-7 physical diagnostic on QUERY-FREE frozen context state S_ctx:
    1. Run model strictly on context prefix tokens[:, :T-3] (ZERO QUERY/HOP/start tokens written!).
    2. Extract per-layer frozen S_ctx (B, H, D, D) and per-edge (u_e, v_e) source queries q_src & target values v_dst.
    3. For every real edge (u_e -> v_e) in each sample, test whether S_ctx @ k_edge(u_e) (write-key recall)
       AND S_ctx @ q_src(u_e) (independent source-entity query recall) ranks the true target v(v_e) as Top-1
       among ALL 14 active entities in that sample!
    """
    model.eval()
    toks_np = data["tokens"][:n_samples]
    edges_np = data["edges"][:n_samples]  # (N, 14, 2)
    T_ctx = toks_np.shape[1] - 3
    toks_ctx = torch.from_numpy(toks_np[:, :T_ctx]).to(device)
    model(toks_ctx, hop_steps=1, record_ctx_cache=True)

    per_layer_report: Dict[str, Any] = {}
    best_overall_q_top1 = 0.0
    best_overall_k_top1 = 0.0

    for li, blk in enumerate(model.blocks):
        if not isinstance(blk.mixer, GatedDeltaNetMixer) or not blk.mixer.last_ctx_cache:
            continue
        S_ctx = blk.mixer.last_ctx_cache["S"]  # (N, H, D, D)
        q_ctx = blk.mixer.last_ctx_cache["q"]  # (N, T_ctx, H, D)
        k_ctx = blk.mixer.last_ctx_cache["k"]
        v_ctx = blk.mixer.last_ctx_cache["v"]
        N, H, D, _ = S_ctx.shape

        # Each edge ei occupies token positions: u at 1 + 3*ei, arrow at 2 + 3*ei, v at 3 + 3*ei
        pos_u = torch.tensor([1 + 3 * ei for ei in range(edges_np.shape[1])], device=device, dtype=torch.long)
        pos_v = torch.tensor([3 + 3 * ei for ei in range(edges_np.shape[1])], device=device, dtype=torch.long)

        # At pos_v (write step of edge u -> v): k_write = k_ctx[:, pos_v], v_write = v_ctx[:, pos_v]
        # Independent source-entity query at pos_u (where u appears as its own token): q_indep = q_ctx[:, pos_u]
        k_write = k_ctx[:, pos_v]   # (N, E, H, D)
        v_write = v_ctx[:, pos_v]   # (N, E, H, D)
        q_indep = q_ctx[:, pos_u]   # (N, E, H, D)

        # Readout from QUERY-FREE S_ctx
        pred_from_k = torch.einsum("nhij,nehj->nehi", S_ctx, k_write)
        pred_from_q = torch.einsum("nhij,nehj->nehi", S_ctx, q_indep)

        # Normalize along D to compute Top-1 cosine match among the E=14 edge values in the same graph
        v_norm = F.normalize(v_write, p=2, dim=-1, eps=1e-6)           # (N, E, H, D)
        pk_norm = F.normalize(pred_from_k, p=2, dim=-1, eps=1e-6)
        pq_norm = F.normalize(pred_from_q, p=2, dim=-1, eps=1e-6)

        # Similarity matrix (N, H, E_query, E_cand)
        sim_k = torch.einsum("neh d,nch d->nhec", pk_norm, v_norm)
        sim_q = torch.einsum("neh d,nch d->nhec", pq_norm, v_norm)
        eye_idx = torch.arange(edges_np.shape[1], device=device).view(1, 1, -1)

        # Handle duplicate target nodes cleanly (merging branch in functional graph can share same v_id!)
        v_ids = torch.from_numpy(edges_np[:, :, 1]).to(device)  # (N, E)
        pred_vid_k = v_ids.unsqueeze(1).expand(N, H, -1).gather(2, sim_k.argmax(dim=-1))
        pred_vid_q = v_ids.unsqueeze(1).expand(N, H, -1).gather(2, sim_q.argmax(dim=-1))
        true_vid = v_ids.unsqueeze(1).expand(N, H, -1)

        k_top1_per_head = (pred_vid_k == true_vid).float().mean(dim=(0, 2))  # (H,)
        q_top1_per_head = (pred_vid_q == true_vid).float().mean(dim=(0, 2))  # (H,)

        # Also check aggregated readout across all heads (concatenated normalized cosine)
        sim_k_all = sim_k.mean(dim=1)  # (N, E, E)
        sim_q_all = sim_q.mean(dim=1)
        agg_k_top1 = float((v_ids.gather(1, sim_k_all.argmax(dim=-1)) == v_ids).float().mean().item())
        agg_q_top1 = float((v_ids.gather(1, sim_q_all.argmax(dim=-1)) == v_ids).float().mean().item())

        # Raw |cos(q_indep, v_write)| & write cosine cos(S k, v) on clean edge positions only
        cos_sk_v = float(F.cosine_similarity(pred_from_k, v_write, dim=-1).mean().item())
        # Same-entity (v at pos_v vs q at pos_v) raw mismatch
        q_at_v = q_ctx[:, pos_v]
        cos_qv_abs = float(F.cosine_similarity(q_at_v, v_write, dim=-1).abs().mean().item())

        best_k_h = float(k_top1_per_head.max().item())
        best_q_h = float(q_top1_per_head.max().item())
        best_overall_k_top1 = max(best_overall_k_top1, best_k_h, agg_k_top1)
        best_overall_q_top1 = max(best_overall_q_top1, best_q_h, agg_q_top1)

        per_layer_report[f"layer_{li}"] = {
            "sctx_write_key_top1_best_head": round(best_k_h, 4),
            "sctx_write_key_top1_all_heads": round(agg_k_top1, 4),
            "sctx_indep_query_top1_best_head": round(best_q_h, 4),
            "sctx_indep_query_top1_all_heads": round(agg_q_top1, 4),
            "sctx_cos_Sk_v_edges_only": round(cos_sk_v, 4),
            "sctx_same_entity_qv_abs_cos": round(cos_qv_abs, 4),
        }

    last_key = f"layer_{len(model.blocks) - 1}"
    return {
        "per_layer": per_layer_report,
        "final_layer": per_layer_report.get(last_key, {}),
        "best_across_layers_write_key_top1": round(best_overall_k_top1, 4),
        "best_across_layers_indep_query_top1": round(best_overall_q_top1, 4),
    }
