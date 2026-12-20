"""FP32 Linear Recurrence Backbones for NV104-04 (PoleGauge-Merge).

Implements two simplified linear-recurrence families with exact verifiable gauge symmetries
(explicitly NOT claimed as official Mamba-2 or FLA GatedDeltaNet kernels):
  1. SelectiveDiagSSMModel (Selective Diagonal SSM with input-dependent dt_t):
       Per-channel recurrence (N channels per layer, parallel associative scan in FP32):
         dt_t = softplus(W_dt x_t + b_dt)               # (B, L, N)
         a_t  = exp(-dt_t * exp(log_A)) in (0, 1)       # (B, L, N)  explicit discrete poles!
         u_t  = W_B x_t                                 # (B, L, N)
         h_t  = a_t * h_{t-1} + dt_t * u_t              # (B, L, N)
         y_t  = W_C h_t                                 # (B, L, d_model)
       Note: Unlike official Mamba-2 (input-dependent B/C, short conv, SiLU, output gating),
       this controlled Selective Diagonal SSM isolates input-dependent step-size dynamics
       with exact continuous similarity gauge symmetry (Pi * D):
         W_B' = Pi D W_B,  W_C' = W_C D^{-1} Pi^T,
         W_dt' = Pi W_dt,  b_dt' = Pi b_dt,  log_A' = Pi log_A
       leaving y_t functionally identical (< 1e-5 in FP32).

  2. GatedDeltaNetModel (Simplified Matrix-State Gated Linear Attention):
       Per-head recurrence (H heads, head_dim D):
         q_t = W_Q x_t,  k_t = L2Norm(W_K x_t),  v_t = W_V x_t
         a_t = sigmoid(W_a x_t + b_a) in (0, 1)
         beta_t = 2 * sigmoid(W_b x_t + b_b) in (0, 2)
         S_t = a_t * (S_{t-1} - beta_t (S_{t-1} k_t) k_t^T) + beta_t v_t k_t^T
         o_t = W_O concat_h(RMSNorm_scalar(S_t q_t))
       Note: Simplified GDN without short conv or elementwise output gate; real FLA GDN
       requires subgroup derivation. Deferred until SelectiveDiagSSM Stage-0 passes.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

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


class HeadScalarRMSNorm(nn.Module):
    """Per-head scalar RMSNorm (isotropic inside each head, preserving exact O(d_v) symmetry)."""

    def __init__(self, n_heads: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(n_heads, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, H, D)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.scale.view(1, 1, -1, 1)


def parallel_scalar_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact O(log L) Hillis-Steele associative scan for h_t = a_t * h_{t-1} + u_t.

    a, u: (B, L, N) float32 -> returns h: (B, L, N).
    """
    _, L, _ = a.shape
    m = a
    b = u
    offset = 1
    while offset < L:
        m_left = m[:, offset:]
        b_left = b[:, offset:]
        m_right = m[:, :-offset]
        b_right = b[:, :-offset]
        m = torch.cat([m[:, :offset], m_left * m_right], dim=1)
        b = torch.cat([b[:, :offset], m_left * b_right + b_left], dim=1)
        offset *= 2
    return b


def serial_scalar_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Reference O(L) sequential recurrence h_t = a_t * h_{t-1} + u_t for unit testing."""
    B, L, N = a.shape
    h = torch.zeros((B, N), device=a.device, dtype=a.dtype)
    outs: List[torch.Tensor] = []
    for t in range(L):
        h = a[:, t] * h + u[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)


def assert_model_device_dtype(model: nn.Module, ref_model: nn.Module) -> None:
    """P0-1 hard guard: assert every parameter & buffer matches ref_model device and dtype."""
    ref_p = next(ref_model.parameters())
    ref_dev, ref_dt = ref_p.device, ref_p.dtype
    for name, p in model.named_parameters():
        if p.device != ref_dev or p.dtype != ref_dt:
            raise AssertionError(
                f"Device/dtype mismatch on param '{name}': got ({p.device}, {p.dtype}), expected ({ref_dev}, {ref_dt})"
            )
    for name, b in model.named_buffers():
        if b.device != ref_dev:
            raise AssertionError(
                f"Device mismatch on buffer '{name}': got {b.device}, expected {ref_dev}"
            )


class SelectiveDiagSSMMixer(nn.Module):
    """Mamba-style Diagonal Selective State-Space Mixer with exact (Pi * D) similarity gauge."""

    def __init__(self, d_model: int, n_channels: int):
        super().__init__()
        self.d_model = d_model
        self.n_channels = n_channels

        # B_proj: (N, d_model), C_proj: (d_model, N) -> exact D scaling gauge: B'=D B, C'=C D^{-1}
        self.B_proj = nn.Linear(d_model, n_channels, bias=False)
        self.C_proj = nn.Linear(n_channels, d_model, bias=False)
        # Input-dependent step size dt_t = softplus(W_dt x_t + b_dt) and log_A pole parameter
        self.dt_proj = nn.Linear(d_model, n_channels, bias=True)
        # Initialize log_A across moderate multi-scale range (tau ~ 5..40 steps) like real SSM init
        init_rates = torch.logspace(math.log10(0.025), math.log10(0.35), steps=n_channels)
        self.log_A = nn.Parameter(torch.log(init_rates))
        nn.init.zeros_(self.dt_proj.weight)
        nn.init.constant_(self.dt_proj.bias, -0.5)  # softplus(-0.5) ~ 0.47

        # Optional residual skip D_skip (independent of state gauge)
        self.D_skip = nn.Parameter(torch.zeros(d_model))
        self.last_stats: Dict[str, torch.Tensor] = {}

    def static_poles(self) -> torch.Tensor:
        """Rest-state discrete poles a_0 = exp(-softplus(b_dt) * exp(log_A)) in (0, 1)."""
        dt0 = F.softplus(self.dt_proj.bias)
        rate = torch.exp(self.log_A.clamp(-10.0, 4.0))
        return torch.exp(-dt0 * rate).clamp(1e-4, 1.0 - 1e-6)

    def forward(self, x: torch.Tensor, record_stats: bool = False) -> torch.Tensor:
        dt = F.softplus(self.dt_proj(x))  # (B, L, N)
        rate = torch.exp(self.log_A.clamp(-10.0, 4.0)).view(1, 1, -1)
        a = torch.exp(-dt * rate)  # (B, L, N) in (0, 1)
        u_raw = self.B_proj(x)     # (B, L, N)
        u = dt * u_raw
        h = parallel_scalar_scan(a, u)  # (B, L, N)
        y = self.C_proj(h) + x * self.D_skip.view(1, 1, -1)
        if record_stats:
            with torch.no_grad():
                # Geometric retention rate r_i = -E[log a_{i,t}] = E[dt_{i,t}] * exp(log_A_i)
                log_a = (-dt * rate).clamp_min(-20.0)  # exact log(a_t) without exp/log roundtrip loss
                h_rms = h.pow(2).mean(dim=(0, 1)).sqrt()
                c_norm = self.C_proj.weight.norm(dim=0)
                stats: Dict[str, torch.Tensor] = {
                    "a_mean": a.mean(dim=(0, 1)).detach(),                     # (N,) arithmetic mean pole
                    "log_a_mean": log_a.mean(dim=(0, 1)).detach(),             # (N,) -r_i (exact geometric log-pole)
                    "dt_mean": dt.mean(dim=(0, 1)).detach(),                   # (N,)
                    "u_rms": u.pow(2).mean(dim=(0, 1)).sqrt().detach(),        # (N,)
                    "h_rms": h_rms.detach(),                                   # (N,)
                    "channel_energy": (c_norm * h_rms).pow(2).detach(),        # (N,) active output energy
                }
                # Multi-window exact cumulative retention E[prod_{s=t}^{t+w-1} a_s]
                L_seq = log_a.shape[1]
                zero_pad = torch.zeros((log_a.shape[0], 1, log_a.shape[2]), device=log_a.device, dtype=log_a.dtype)
                csum = torch.cat([zero_pad, log_a.cumsum(dim=1)], dim=1)  # (B, L+1, N)
                for w in (32, 64, 128, 160):
                    if L_seq >= w:
                        win_log_prod = csum[:, w:, :] - csum[:, :-w, :]  # (B, L-w+1, N)
                        stats[f"cum_ret_{w}"] = torch.exp(win_log_prod.clamp_min(-40.0)).mean(dim=(0, 1)).detach()
                self.last_stats = stats
        return y

    def clear_stats(self) -> None:
        self.last_stats = {}

    @torch.no_grad()
    def apply_gauge(self, scales: Optional[torch.Tensor] = None, perm: Optional[torch.Tensor] = None) -> None:
        """Apply exact similarity transformation T = Pi * diag(scales):
        B' = T B,  C' = C T^{-1},  dt_proj' = Pi dt_proj,  log_A' = Pi log_A.
        """
        if scales is not None:
            s = scales.to(device=self.B_proj.weight.device, dtype=self.B_proj.weight.dtype)
            self.B_proj.weight.mul_(s.unsqueeze(1))
            self.C_proj.weight.div_(s.unsqueeze(0))
        if perm is not None:
            p = perm.to(device=self.B_proj.weight.device, dtype=torch.long)
            self.B_proj.weight.copy_(self.B_proj.weight.index_select(0, p))
            self.C_proj.weight.copy_(self.C_proj.weight.index_select(1, p))
            self.dt_proj.weight.copy_(self.dt_proj.weight.index_select(0, p))
            self.dt_proj.bias.copy_(self.dt_proj.bias.index_select(0, p))
            self.log_A.copy_(self.log_A.index_select(0, p))


class GatedDeltaNetMixer(nn.Module):
    """Matrix-state Gated DeltaNet with exact per-head O(d_k) x O(d_v) & head-permutation gauge."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)
        self.out_norm = HeadScalarRMSNorm(n_heads)

        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            # Moderate multi-scale initial poles sigmoid(1.0..3.5) ~ 0.73..0.97
            self.alpha_proj.bias.copy_(torch.linspace(1.0, 3.5, steps=n_heads))
            nn.init.zeros_(self.alpha_proj.weight)
            nn.init.constant_(self.beta_proj.bias, -1.0)
            nn.init.zeros_(self.beta_proj.weight)

        self.last_stats: Dict[str, torch.Tensor] = {}

    def static_poles(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_proj.bias).clamp(1e-4, 1.0 - 1e-6)

    def forward(self, x: torch.Tensor, record_stats: bool = False) -> torch.Tensor:
        B, L, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, L, H, D)
        k = F.normalize(self.k_proj(x).view(B, L, H, D), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(x).view(B, L, H, D)
        alpha = torch.sigmoid(self.alpha_proj(x))        # (B, L, H)
        beta = 2.0 * torch.sigmoid(self.beta_proj(x))    # (B, L, H)

        S = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
        k_u, k_t, v_u, q_u = k.unsqueeze(-1), k.unsqueeze(-2), v.unsqueeze(-1), q.unsqueeze(-1)
        a_4 = alpha.unsqueeze(-1).unsqueeze(-1)
        b_4 = beta.unsqueeze(-1).unsqueeze(-1)
        outs: List[torch.Tensor] = []
        for t in range(L):
            Sk = torch.matmul(S, k_u[:, t])
            S = a_4[:, t] * (S - (b_4[:, t] * Sk) * k_t[:, t]) + (b_4[:, t] * v_u[:, t]) * k_t[:, t]
            outs.append(torch.matmul(S, q_u[:, t]).squeeze(-1))

        out = torch.stack(outs, dim=1)  # (B, L, H, D)
        out_n = self.out_norm(out)
        if record_stats:
            with torch.no_grad():
                self.last_stats = {
                    "a_mean": alpha.mean(dim=(0, 1)).detach(),                       # (H,)
                    "beta_mean": beta.mean(dim=(0, 1)).detach(),                     # (H,)
                    "v_rms": (beta.unsqueeze(-1) * v).norm(dim=-1).mean(dim=(0, 1)).detach(),  # (H,)
                    "q_rms": q.norm(dim=-1).mean(dim=(0, 1)).detach(),               # (H,)
                    "out_rms": out.norm(dim=-1).mean(dim=(0, 1)).detach(),           # (H,)
                }
        return self.o_proj(out_n.reshape(B, L, self.inner_dim))

    @torch.no_grad()
    def apply_gauge(
        self,
        Q_list: Optional[List[torch.Tensor]] = None,
        R_list: Optional[List[torch.Tensor]] = None,
        perm: Optional[torch.Tensor] = None,
    ) -> None:
        """Apply exact per-head orthogonal gauge (Q_h in O(d_k), R_h in O(d_v)) and head permutation."""
        H, D = self.n_heads, self.head_dim
        if Q_list is not None:
            wq = self.q_proj.weight.view(H, D, self.d_model)
            wk = self.k_proj.weight.view(H, D, self.d_model)
            for h in range(H):
                Qh = Q_list[h].to(device=wq.device, dtype=wq.dtype)
                wq[h].copy_(Qh @ wq[h])
                wk[h].copy_(Qh @ wk[h])
        if R_list is not None:
            wv = self.v_proj.weight.view(H, D, self.d_model)
            wo = self.o_proj.weight.view(self.d_model, H, D)
            for h in range(H):
                Rh = R_list[h].to(device=wv.device, dtype=wv.dtype)
                wv[h].copy_(Rh @ wv[h])
                wo[:, h, :].copy_(wo[:, h, :] @ Rh.T)
        if perm is not None:
            p = perm.to(device=self.q_proj.weight.device, dtype=torch.long)
            for proj in (self.q_proj, self.k_proj, self.v_proj):
                w = proj.weight.view(H, D, self.d_model)
                proj.weight.copy_(w.index_select(0, p).reshape(self.inner_dim, self.d_model))
            wo = self.o_proj.weight.view(self.d_model, H, D)
            self.o_proj.weight.copy_(wo.index_select(1, p).reshape(self.d_model, self.inner_dim))
            self.out_norm.scale.copy_(self.out_norm.scale.index_select(0, p))
            for gproj in (self.alpha_proj, self.beta_proj):
                gproj.weight.copy_(gproj.weight.index_select(0, p))
                gproj.bias.copy_(gproj.bias.index_select(0, p))


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, mult: int = 2):
        super().__init__()
        hidden = d_model * mult
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class RecurrenceBlock(nn.Module):
    def __init__(
        self,
        backbone: str,
        d_model: int,
        n_channels: int = 64,
        n_heads: int = 8,
        head_dim: int = 16,
    ):
        super().__init__()
        self.backbone = backbone
        self.norm1 = RMSNorm(d_model)
        if backbone == "selective_ssm":
            self.mixer: nn.Module = SelectiveDiagSSMMixer(d_model=d_model, n_channels=n_channels)
        elif backbone == "gated_deltanet":
            self.mixer = GatedDeltaNetMixer(d_model=d_model, n_heads=n_heads, head_dim=head_dim)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLPBlock(d_model, mult=2)

    def forward(self, x: torch.Tensor, record_stats: bool = False) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x), record_stats=record_stats)
        x = x + self.mlp(self.norm2(x))
        return x


class PoleGaugeSequenceModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        backbone: str = "selective_ssm",
        d_model: int = 128,
        n_layers: int = 3,
        n_channels: int = 64,
        n_heads: int = 8,
        head_dim: int = 16,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_channels = n_channels
        self.n_heads = n_heads
        self.head_dim = head_dim

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                RecurrenceBlock(
                    backbone=backbone,
                    d_model=d_model,
                    n_channels=n_channels,
                    n_heads=n_heads,
                    head_dim=head_dim,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_floats(self) -> int:
        if self.backbone == "selective_ssm":
            return self.n_layers * self.n_channels
        return self.n_layers * self.n_heads * self.head_dim * self.head_dim

    def clear_stats(self) -> None:
        for blk in self.blocks:
            if hasattr(blk.mixer, "last_stats"):
                blk.mixer.last_stats = {}

    def clone_model(self) -> "PoleGaugeSequenceModel":
        """P0-1 fix: preserve exact device & dtype via deepcopy and clear cached stats."""
        # Temporarily clear stats before deepcopy to avoid copying bulky cached tensors
        saved_stats = [getattr(blk.mixer, "last_stats", {}) for blk in self.blocks]
        self.clear_stats()
        try:
            cloned = copy.deepcopy(self)
        finally:
            for blk, st in zip(self.blocks, saved_stats):
                blk.mixer.last_stats = st
        cloned.clear_stats()
        assert_model_device_dtype(cloned, self)
        return cloned

    def forward(self, tokens: torch.Tensor, record_stats: bool = False) -> torch.Tensor:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x, record_stats=record_stats)
        return self.head(self.final_norm(x))
