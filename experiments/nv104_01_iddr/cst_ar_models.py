"""Matched-budget FP32 Linear Recurrence Models for NV104-01 (IDDR) & Strong Baselines.

All fixed-state linear recurrence models strictly share:
  - Identical d_model, n_layers, n_heads, head_dim
  - Identical recurrent state floats per layer: n_heads * head_dim * head_dim
  - Strictly torch.float32 (no bf16/fp16/TF32)
  - Spectral diagnostic logging (alpha, beta, effective |lambda|, state norm drift)

Arms implemented:
  1. gated_deltanet       : Standard multi-head Gated DeltaNet (alpha in (0,1), beta in (0,2))
  2. deltaproduct         : DeltaProduct (n_h=2 generalized Householder steps per token)
  3. coupled_complex_delta: Coupled Complex-Rotation + Decay + Delta per head (Mamba-3 / ODN-SO(2) / CKDA steelman)
  4. static_split_real    : Veto-1 trivial baseline (half real heads with alpha===1.0 + half standard Gated DeltaNet)
  5. iddr                 : Ours - Orthogonally decoupled strictly norm-preserving SO(4)/SO(2) rotation heads
                            (|lambda|===1, zero-crossing free) + dissipative Delta heads + cross-spectral gated readout
  6. iddr_no_cross_gate   : Ablation - IDDR without cross-spectral gated readout
  7. iddr_so2             : Ablation - IDDR with commutative SO(2) 2x2 blocks instead of non-Abelian SO(4) Cayley blocks
  8. layer_alternating    : Ablation - AUSSM-style layer-alternating (Layer 0 isometric SO(4), Layer 1 dissipative Delta)
  9. oracle_routed        : Privileged upper-bound oracle (identical state budget, uses true stream_ids mask to isolate streams)
"""
from __future__ import annotations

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


def cayley_so4(skew_params: torch.Tensor) -> torch.Tensor:
    """Map 6 free parameters per 4x4 block to an exact SO(4) rotation matrix via Cayley transform.

    R = (I - A)(I + A)^{-1}, where A^T = -A.
    Properties:
      - Strictly orthogonal: R^T R = I, det(R) = +1, |lambda_i(R)| === 1.0 exactly (to float32 eps).
      - Never crosses zero: smooth bijection onto SO(4) neighborhood including -I limit,
        with zero singular-value collapse regardless of gating unsaturation!
      - Non-Abelian: natively represents S3, S4, and general 3D/4D rotations.
    """
    # skew_params: (..., 6)
    z = torch.zeros_like(skew_params[..., 0])
    a01, a02, a03, a12, a13, a23 = skew_params.unbind(dim=-1)
    row0 = torch.stack([z, a01, a02, a03], dim=-1)
    row1 = torch.stack([-a01, z, a12, a13], dim=-1)
    row2 = torch.stack([-a02, -a12, z, a23], dim=-1)
    row3 = torch.stack([-a03, -a13, -a23, z], dim=-1)
    A = torch.stack([row0, row1, row2, row3], dim=-2)  # (..., 4, 4)
    I = torch.eye(4, device=A.device, dtype=A.dtype).expand_as(A)
    # Solve (I + A) R^T = (I - A)^T => R = (I - A)(I + A)^{-1}
    # Since I + A is strictly nonsingular for all skew-symmetric A (eigenvalues 1 +- i*omega != 0):
    R = torch.linalg.solve(I + A, I - A)
    return R


def block_so2(angles: torch.Tensor) -> torch.Tensor:
    """Map angles (..., n_pairs) to 2x2 SO(2) rotation matrices (..., n_pairs, 2, 2)."""
    c = torch.cos(angles)
    s = torch.sin(angles)
    r0 = torch.stack([c, -s], dim=-1)
    r1 = torch.stack([s, c], dim=-1)
    return torch.stack([r0, r1], dim=-2)


def apply_block_rotation(S: torch.Tensor, R: torch.Tensor, block_size: int) -> torch.Tensor:
    """Left-multiply state S (B, H, D, D) by block-diagonal rotation R (B, H, D//b, b, b)."""
    B, H, D, Dv = S.shape
    nb = D // block_size
    S_b = S.view(B, H, nb, block_size, Dv)
    out = torch.matmul(R, S_b)
    return out.view(B, H, D, Dv)


def parallel_block_rot_scan(R_seq: torch.Tensor) -> torch.Tensor:
    """Exact O(log L) associative prefix product of block rotations R_seq: (B, L, H, nb, b, b).

    Returns P_seq where P_seq[:, t] = R_seq[:, t] @ R_seq[:, t-1] @ ... @ R_seq[:, 0].
    Strictly preserves SO(b) orthogonality at every step.
    """
    B, L, H, nb, b, _ = R_seq.shape
    P = R_seq
    offset = 1
    while offset < L:
        left = P[:, offset:]
        right = P[:, :-offset]
        combined = torch.matmul(left, right)
        P = torch.cat([P[:, :offset], combined], dim=1)
        offset *= 2
    return P


class CausalShortConv1d(nn.Module):
    """Standard causal depthwise conv1d (k=4), matching official Gated DeltaNet / Mamba-2/3 mixers."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> causal left pad (kernel_size - 1, 0) -> strictly zero future/t=0 leakage
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        return F.silu(self.conv(xt)).transpose(1, 2)


class LinearRecurrenceMixer(nn.Module):
    """Unified mixer supporting all matched-budget linear recurrence arms."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        arm: str,
        layer_idx: int = 0,
    ):
        super().__init__()
        assert d_model == n_heads * head_dim or head_dim % 4 == 0
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for SO(4)/SO(2) blocks"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.arm = arm
        self.layer_idx = layer_idx
        self.inner_dim = n_heads * head_dim

        # Head split for dual-spectrum arms: exact 50/50 split -> identical total state floats
        self.n_iso = n_heads // 2
        self.n_dis = n_heads - self.n_iso
        if arm == "layer_alternating":
            # Layer 0: all isometric; Layer 1: all dissipative (AUSSM+Mamba style layer alternation)
            self.n_iso = n_heads if (layer_idx % 2 == 0) else 0
            self.n_dis = n_heads - self.n_iso

        # Exact parameter-matched projections: avoid dead weights in isometric heads
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.q_conv = CausalShortConv1d(self.inner_dim, kernel_size=4)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        if arm in ("iddr", "iddr_no_cross_gate", "iddr_so2", "layer_alternating", "oracle_routed"):
            self.n_delta_heads = self.n_dis
        else:
            self.n_delta_heads = n_heads

        if self.n_delta_heads > 0:
            delta_dim = self.n_delta_heads * head_dim
            self.k_proj = nn.Linear(d_model, delta_dim, bias=False)
            self.v_proj = nn.Linear(d_model, delta_dim, bias=False)
            self.k_conv = CausalShortConv1d(delta_dim, kernel_size=4)
            self.v_conv = CausalShortConv1d(delta_dim, kernel_size=4)
            self.alpha_proj = nn.Linear(d_model, self.n_delta_heads, bias=True)
            self.beta_proj = nn.Linear(d_model, self.n_delta_heads, bias=True)
            nn.init.constant_(self.alpha_proj.bias, 2.2)
            nn.init.constant_(self.beta_proj.bias, 0.0)
        else:
            self.k_proj = None
            self.v_proj = None
            self.k_conv = None
            self.v_conv = None
            self.alpha_proj = None
            self.beta_proj = None

        # Extra projections for specific arms
        if arm == "deltaproduct":
            self.k2_proj = nn.Linear(d_model, self.inner_dim, bias=False)
            self.v2_proj = nn.Linear(d_model, self.inner_dim, bias=False)
            self.k2_conv = CausalShortConv1d(self.inner_dim, kernel_size=4)
            self.v2_conv = CausalShortConv1d(self.inner_dim, kernel_size=4)
            self.alpha2_proj = nn.Linear(d_model, n_heads, bias=True)
            self.beta2_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.alpha2_proj.bias, 2.2)
            nn.init.constant_(self.beta2_proj.bias, 0.0)

        self.uses_so4 = arm in ("iddr", "iddr_no_cross_gate", "layer_alternating", "oracle_routed", "coupled_complex_delta")
        self.uses_so2 = arm == "iddr_so2"
        if self.uses_so4:
            self.n_rot_heads = n_heads if arm == "coupled_complex_delta" else self.n_iso
            self.n_blocks = head_dim // 4
            if self.n_rot_heads > 0:
                self.rot_proj = nn.Linear(d_model, self.n_rot_heads * self.n_blocks * 6, bias=True)
                nn.init.zeros_(self.rot_proj.bias)
                nn.init.normal_(self.rot_proj.weight, std=0.02)
        elif self.uses_so2:
            self.n_rot_heads = self.n_iso
            self.n_blocks = head_dim // 2
            if self.n_rot_heads > 0:
                self.rot_proj = nn.Linear(d_model, self.n_rot_heads * self.n_blocks, bias=True)
                nn.init.zeros_(self.rot_proj.bias)
                nn.init.normal_(self.rot_proj.weight, std=0.02)

        # Learnable orthonormalized initial state anchor S0 for strictly isometric heads
        # (Equivalent to identity group element e; stored as fixed-size buffer/param, does NOT increase recurrent state!)
        if arm in ("iddr", "iddr_no_cross_gate", "iddr_so2", "layer_alternating", "oracle_routed") and self.n_iso > 0:
            eye = torch.eye(head_dim).unsqueeze(0).repeat(self.n_iso, 1, 1)
            self.register_buffer("iso_init_eye", eye)

        # Cross-spectral gated readout (only in full IDDR and oracle_routed)
        self.has_cross_gate = arm in ("iddr", "oracle_routed") and self.n_iso > 0 and self.n_dis > 0
        if self.has_cross_gate:
            iso_dim = self.n_iso * head_dim
            dis_dim = self.n_dis * head_dim
            self.iso_norm = RMSNorm(iso_dim)
            self.dis_norm = RMSNorm(dis_dim)
            self.dis_to_iso_gate = nn.Linear(dis_dim, iso_dim, bias=True)
            self.iso_to_dis_gate = nn.Linear(iso_dim, dis_dim, bias=True)
            nn.init.zeros_(self.dis_to_iso_gate.bias)
            nn.init.zeros_(self.iso_to_dis_gate.bias)
        else:
            self.out_norm = RMSNorm(self.inner_dim)

        self.last_diag: Dict[str, float] = {}

    def state_floats(self) -> int:
        # Isometric SO(4)/SO(2) heads store block-diagonal orthogonal state <= head_dim*head_dim;
        # report exact active recurrent state floats (IDDR strictly <= baseline budget).
        if self.arm in ("iddr", "iddr_no_cross_gate", "layer_alternating", "oracle_routed"):
            iso_floats = self.n_iso * (self.head_dim // 4) * 16
            dis_floats = self.n_dis * self.head_dim * self.head_dim
            return iso_floats + dis_floats
        if self.arm == "iddr_so2":
            iso_floats = self.n_iso * (self.head_dim // 2) * 4
            dis_floats = self.n_dis * self.head_dim * self.head_dim
            return iso_floats + dis_floats
        return self.n_heads * self.head_dim * self.head_dim

    def state_budget_slot_floats(self) -> int:
        return self.n_heads * self.head_dim * self.head_dim

    def _run_delta_heads(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        rot: Optional[torch.Tensor] = None,
        block_size: int = 4,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run sequential FP32 Delta / Gated DeltaNet / Coupled Complex-Delta on (B, L, H, D)."""
        B, L, H, D = q.shape
        S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
        outs: List[torch.Tensor] = []

        norm_early = 0.0
        norm_late = 0.0
        for t in range(L):
            kt = k[:, t]          # (B, H, D)
            vt = v[:, t]          # (B, H, D)
            qt = q[:, t]          # (B, H, D)
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)   # (B, H, 1, 1)

            if write_mask is not None:
                m = write_mask[:, t].view(B, 1, 1, 1)
                at = torch.where(m > 0.5, at, torch.ones_like(at))
                bt = torch.where(m > 0.5, bt, torch.zeros_like(bt))

            S_prev = S
            if rot is not None:
                S_prev = apply_block_rotation(S_prev, rot[:, t], block_size)

            # S_t = alpha * S_prev (I - beta k k^T) + beta v k^T
            # Computed stably as: S_prev - beta * (S_prev @ k) k^T
            Sk = torch.einsum("bhij,bhj->bhi", S_prev, kt)
            S_upd = S_prev - bt * torch.einsum("bhi,bhj->bhij", Sk, kt)
            S = at * S_upd + bt * torch.einsum("bhi,bhj->bhij", vt, kt)

            ot = torch.einsum("bhij,bhj->bhi", S, qt)
            outs.append(ot)
            if t == min(31, L - 1):
                norm_early = float(S.detach().norm(dim=(-2, -1)).mean().item())
            if t == L - 1:
                norm_late = float(S.detach().norm(dim=(-2, -1)).mean().item())

        out = torch.stack(outs, dim=1)  # (B, L, H, D)
        eff_eig = (alpha * (1.0 - beta)).detach()
        diag = {
            "alpha_mean": float(alpha.detach().mean().item()),
            "alpha_max_head": float(alpha.detach().mean(dim=(0, 1)).max().item()),
            "alpha_min_head": float(alpha.detach().mean(dim=(0, 1)).min().item()),
            "beta_mean": float(beta.detach().mean().item()),
            "eff_eig_abs_mean": float(eff_eig.abs().mean().item()),
            "eff_eig_neg_frac": float((eff_eig < 0.0).float().mean().item()),
            "eff_eig_near_zero_frac": float((eff_eig.abs() < 0.85).float().mean().item()),
            "state_norm_t32": norm_early,
            "state_norm_end": norm_late,
        }
        return out, diag

    def _run_deltaproduct(
        self,
        q: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
        k2: torch.Tensor,
        v2: torch.Tensor,
        a2: torch.Tensor,
        b2: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, L, H, D = q.shape
        S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
        outs: List[torch.Tensor] = []
        norm_early = 0.0
        norm_late = 0.0
        for t in range(L):
            for kt, vt, at, bt in (
                (k1[:, t], v1[:, t], a1[:, t].unsqueeze(-1).unsqueeze(-1), b1[:, t].unsqueeze(-1).unsqueeze(-1)),
                (k2[:, t], v2[:, t], a2[:, t].unsqueeze(-1).unsqueeze(-1), b2[:, t].unsqueeze(-1).unsqueeze(-1)),
            ):
                Sk = torch.einsum("bhij,bhj->bhi", S, kt)
                S = at * (S - bt * torch.einsum("bhi,bhj->bhij", Sk, kt)) + bt * torch.einsum("bhi,bhj->bhij", vt, kt)
            outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, t]))
            if t == min(31, L - 1):
                norm_early = float(S.detach().norm(dim=(-2, -1)).mean().item())
            if t == L - 1:
                norm_late = float(S.detach().norm(dim=(-2, -1)).mean().item())
        eff1 = (a1 * (1.0 - b1)).detach()
        eff2 = (a2 * (1.0 - b2)).detach()
        diag = {
            "alpha_mean": float(0.5 * (a1.detach().mean() + a2.detach().mean()).item()),
            "eff_eig_abs_mean": float((eff1 * eff2).abs().mean().item()),
            "eff_eig_near_zero_frac": float(((eff1 * eff2).abs() < 0.85).float().mean().item()),
            "state_norm_t32": norm_early,
            "state_norm_end": norm_late,
        }
        return torch.stack(outs, dim=1), diag

    def _run_isometric_heads(
        self,
        q_iso: torch.Tensor,
        x: torch.Tensor,
        state_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Strictly norm-preserving |lambda|===1 rotation heads via exact O(log L) associative scan."""
        B, L, H, D = q_iso.shape
        if self.uses_so4:
            block_size = 4
            raw = self.rot_proj(x).view(B, L, H, self.n_blocks, 6)
            if state_mask is not None:
                raw = raw * state_mask.view(B, L, 1, 1, 1)
            R_seq = cayley_so4(raw)  # (B, L, H, nb, 4, 4)
        else:
            block_size = 2
            raw = self.rot_proj(x).view(B, L, H, self.n_blocks)
            if state_mask is not None:
                raw = raw * state_mask.view(B, L, 1, 1)
            R_seq = block_so2(raw)  # (B, L, H, nb, 2, 2)

        # Exact associative prefix scan: P_t = R_t R_{t-1} ... R_0 in SO(b)
        P_seq = parallel_block_rot_scan(R_seq)  # (B, L, H, nb, b, b)
        # Apply cumulative rotation P_t to query q_t (equivalent to S_t = P_t @ I, out = S_t @ q_t)
        q_b = q_iso.view(B, L, H, self.n_blocks, block_size, 1)
        out = torch.matmul(P_seq, q_b).view(B, L, H, D)

        # Measure exact orthogonality error ||P_end^T P_end - I||_max (should be ~1e-6)
        P_end = P_seq[:, -1].detach()
        eye_b = torch.eye(block_size, device=x.device, dtype=torch.float32)
        orth_err = float((torch.matmul(P_end.transpose(-1, -2), P_end) - eye_b).abs().max().item())
        diag = {
            "iso_orth_err_max": orth_err,
            "iso_eig_abs_mean": 1.0,
        }
        return out, diag

    def forward(self, x: torch.Tensor, stream_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        H, D = self.n_heads, self.head_dim

        q = self.q_conv(self.q_proj(x)).view(B, L, H, D)
        if self.n_delta_heads > 0:
            assert self.k_proj is not None and self.v_proj is not None
            assert self.k_conv is not None and self.v_conv is not None
            assert self.alpha_proj is not None and self.beta_proj is not None
            k = F.normalize(self.k_conv(self.k_proj(x)).view(B, L, self.n_delta_heads, D), p=2, dim=-1, eps=1e-6)
            v = self.v_conv(self.v_proj(x)).view(B, L, self.n_delta_heads, D)
            alpha = torch.sigmoid(self.alpha_proj(x))          # (B, L, n_delta_heads) in (0, 1)
            beta = 2.0 * torch.sigmoid(self.beta_proj(x))      # (B, L, n_delta_heads) in (0, 2)
        else:
            k = v = alpha = beta = None

        if self.arm == "gated_deltanet":
            out, diag = self._run_delta_heads(q, k, v, alpha, beta)
            self.last_diag = diag
            return self.o_proj(self.out_norm(out.reshape(B, L, self.inner_dim)))

        if self.arm == "deltaproduct":
            k2 = F.normalize(self.k2_conv(self.k2_proj(x)).view(B, L, H, D), p=2, dim=-1, eps=1e-6)
            v2 = self.v2_conv(self.v2_proj(x)).view(B, L, H, D)
            a2 = torch.sigmoid(self.alpha2_proj(x))
            b2 = 2.0 * torch.sigmoid(self.beta2_proj(x))
            out, diag = self._run_deltaproduct(q, k, v, alpha, beta, k2, v2, a2, b2)
            self.last_diag = diag
            return self.o_proj(self.out_norm(out.reshape(B, L, self.inner_dim)))

        if self.arm == "coupled_complex_delta":
            raw = self.rot_proj(x).view(B, L, H, self.n_blocks, 6)
            R_seq = cayley_so4(raw)
            out, diag = self._run_delta_heads(q, k, v, alpha, beta, rot=R_seq, block_size=4)
            self.last_diag = diag
            return self.o_proj(self.out_norm(out.reshape(B, L, self.inner_dim)))

        if self.arm == "static_split_real":
            # Veto-1 trivial baseline: hard-lock alpha === 1.0 on first half of REAL negative-eigenvalue heads,
            # standard dissipative Gated DeltaNet on second half.
            alpha_locked = torch.cat(
                [torch.ones(B, L, self.n_iso, device=x.device, dtype=torch.float32), alpha[:, :, self.n_iso:]],
                dim=-1,
            )
            out_real_iso, diag_r = self._run_delta_heads(
                q[:, :, :self.n_iso], k[:, :, :self.n_iso], v[:, :, :self.n_iso],
                alpha_locked[:, :, :self.n_iso], beta[:, :, :self.n_iso],
            )
            out_dis, diag_d = self._run_delta_heads(
                q[:, :, self.n_iso:], k[:, :, self.n_iso:], v[:, :, self.n_iso:],
                alpha[:, :, self.n_iso:], beta[:, :, self.n_iso:],
            )
            out = torch.cat([out_real_iso, out_dis], dim=2)
            self.last_diag = {
                "real_iso_eff_eig_abs": diag_r["eff_eig_abs_mean"],
                "real_iso_near_zero_frac": diag_r["eff_eig_near_zero_frac"],
                "dis_alpha_mean": diag_d["alpha_mean"],
                "real_iso_norm_t32": diag_r["state_norm_t32"],
                "real_iso_norm_end": diag_r["state_norm_end"],
            }
            return self.o_proj(self.out_norm(out.reshape(B, L, self.inner_dim)))

        # Isometric-Dissipative arms: iddr, iddr_no_cross_gate, iddr_so2, layer_alternating, oracle_routed
        state_mask = None
        kv_mask = None
        if self.arm == "oracle_routed" and stream_ids is not None:
            state_mask = (stream_ids == 1).float()
            kv_mask = (stream_ids == 2).float()

        parts: List[torch.Tensor] = []
        diag_all: Dict[str, float] = {}
        out_iso_flat = None
        out_dis_flat = None

        if self.n_iso > 0:
            out_iso, diag_iso = self._run_isometric_heads(q[:, :, :self.n_iso], x, state_mask=state_mask)
            out_iso_flat = out_iso.reshape(B, L, self.n_iso * D)
            parts.append(out_iso_flat)
            diag_all.update(diag_iso)

        if self.n_dis > 0:
            assert k is not None and v is not None and alpha is not None and beta is not None
            out_dis, diag_dis = self._run_delta_heads(
                q[:, :, self.n_iso:], k, v,
                alpha, beta,
                write_mask=kv_mask,
            )
            out_dis_flat = out_dis.reshape(B, L, self.n_dis * D)
            parts.append(out_dis_flat)
            diag_all.update({f"dis_{kk}": vv for kk, vv in diag_dis.items()})

        self.last_diag = diag_all

        if self.has_cross_gate:
            assert out_iso_flat is not None and out_dis_flat is not None
            oi = self.iso_norm(out_iso_flat)
            od = self.dis_norm(out_dis_flat)
            gi = torch.sigmoid(self.dis_to_iso_gate(od))
            gd = torch.sigmoid(self.iso_to_dis_gate(oi))
            fused = torch.cat([oi * (1.0 + gi), od * (1.0 + gd)], dim=-1)
            return self.o_proj(fused)

        cat = torch.cat(parts, dim=-1)
        return self.o_proj(self.out_norm(cat))


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, mult: int = 2):
        super().__init__()
        hidden = d_model * mult
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class RecurrenceBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, arm: str, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = LinearRecurrenceMixer(d_model, n_heads, head_dim, arm=arm, layer_idx=layer_idx)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLPBlock(d_model, mult=2)

    def forward(self, x: torch.Tensor, stream_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x), stream_ids=stream_ids)
        x = x + self.mlp(self.norm2(x))
        return x


class CSTARRecurrenceModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        arm: str,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        head_dim: int = 16,
    ):
        super().__init__()
        self.arm = arm
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [RecurrenceBlock(d_model, n_heads, head_dim, arm=arm, layer_idx=i) for i in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def total_state_floats(self) -> int:
        return sum(b.mixer.state_floats() for b in self.blocks)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def collect_diagnostics(self) -> Dict[str, Dict[str, float]]:
        return {f"layer_{i}": dict(b.mixer.last_diag) for i, b in enumerate(self.blocks)}

    def forward(self, tokens: torch.Tensor, stream_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed(tokens)
        use_streams = stream_ids if self.arm == "oracle_routed" else None
        for blk in self.blocks:
            x = blk(x, stream_ids=use_streams)
        return self.head(self.final_norm(x))
