"""BayesScan-WM core (v2 — External Review #82 P0-1..P0-6 patched) and parameter-matched Veto-1 steelmen.

Strict torch.float32 (allow_tf32=False, cudnn.allow_tf32=False, matmul_precision="highest").
Implements all P0-1..P0-6 fixes:
  - P0-1: Uniform transition mixing floor eta_min=1e-3, tightened log-emission clamp l_tilde in [-6, 0]
          (warmup [-4, 0], never -20), and custom torch.autograd.Function reverse adjoint vector scan
          (ProjectiveBayesScanFn) eliminating 1/s_d tree-division blowup and cutting backward VRAM 3-5x.
  - P0-2: Widened multi-timescale bias beta_g in [-4.0, +2.0], low-temp Sinkhorn (temp=0.12 <= 0.15)
          with near-permutation init (|lambda_2| >= 0.90), adaptive basis count R >= min(12, |A|+2).
  - P0-3: DreamerV3 free_bits (0.5-1.0 nat/head) in balanced dual belief-consistency KL.
  - P0-4: Symmetric de-confounding (Veto1a shares beta_g in [-4, +2] and R), modern SSM steelman
          Veto1h_GatedDeltaNet_Mask (2412.06464), and DreamerV3_Serial_GRUCell vs cuDNN nn.GRU benchmarks.
  - P0-5: Single-layer L=1 vs L=2 support to quantify mean-field Jensen gap on coupled bimodal POMDPs.
  - P0-6: Hard-coded POPGYM_MAZE_BLACKLIST guard preventing any spatial maze/navigation task.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_NORM = 1e-30
EPS_BELIEF = 1e-12
DEFAULT_ETA_MIN = 1e-3
DEFAULT_L_MAX = 6.0

# P0-6 Hard-coded Maze / Navigation Blacklist (strictly forbidden in Stage-0a / Tier-1 / Confirm)
POPGYM_MAZE_BLACKLIST = frozenset({
    "Navigator",
    "Labyrinth",
    "MineSweeper",
    "BattleShip",
    "Maze",
    "Navigation",
})


def assert_not_maze_task(task_name: str) -> None:
    """Hard guardrail enforcing zero maze/navigation tasks (P0-6)."""
    low = task_name.lower()
    for banned in POPGYM_MAZE_BLACKLIST:
        if banned.lower() in low:
            raise ValueError(f"P0-6 HARD BLOCK: task '{task_name}' matches forbidden maze/nav blacklist '{banned}'")


# ---------------------------------------------------------------------------
# 1. Low-Temperature Near-Permutation Sinkhorn Basis (P0-2: |lambda_2| >= 0.90)
# ---------------------------------------------------------------------------

def sinkhorn_doubly_stochastic(
    logits: torch.Tensor,
    n_iters: int = 10,
    temp: float = 0.12,
) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp returning sharp doubly-stochastic near-permutation matrices.

    temp=0.12 (<= 0.15) with n_iters=10 preserves |lambda_2| >= 0.90 (negative/complex eigenvalues)
    while exact final column normalization guarantees 1^T B = 1^T to FP32 machine precision.
    """
    log_p = logits / temp
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    p = torch.exp(log_p)
    col_sum = p.sum(dim=-2, keepdim=True).clamp_min(EPS_NORM)
    return p / col_sum


def apply_transition_floor(t_mat: torch.Tensor, eta_min: float = DEFAULT_ETA_MIN) -> torch.Tensor:
    """P0-1: Column-stochastic uniform mixing floor T <- (1 - eta_min) T + (eta_min / K) 1 1^T."""
    if eta_min <= 0.0:
        return t_mat
    k_dim = t_mat.shape[-1]
    return (1.0 - eta_min) * t_mat + (eta_min / float(k_dim))


# ---------------------------------------------------------------------------
# 2. Projective Semigroup Operators & Blelloch Parallel Prefix Scans
# ---------------------------------------------------------------------------

def l1_projective_combine(
    b_bar: torch.Tensor,
    beta: torch.Tensor,
    a_bar: torch.Tensor,
    alpha: torch.Tensor,
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = torch.matmul(b_bar, a_bar)
    s = c.sum(dim=(-2, -1), keepdim=True).clamp_min(eps)
    c_bar = c / s
    gamma = alpha + beta + torch.log(s.squeeze(-1).squeeze(-1))
    return c_bar, gamma


def max_projective_combine(
    b_bar: torch.Tensor,
    beta: torch.Tensor,
    a_bar: torch.Tensor,
    alpha: torch.Tensor,
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = torch.matmul(b_bar, a_bar)
    s = c.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    c_bar = c / s
    gamma = alpha + beta + torch.log(s.squeeze(-1).squeeze(-1))
    return c_bar, gamma


def frob_projective_combine(
    b_bar: torch.Tensor,
    beta: torch.Tensor,
    a_bar: torch.Tensor,
    alpha: torch.Tensor,
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = torch.matmul(b_bar, a_bar)
    s = torch.sqrt((c * c).sum(dim=(-2, -1), keepdim=True).clamp_min(eps * eps))
    c_bar = c / s
    gamma = alpha + beta + torch.log(s.squeeze(-1).squeeze(-1))
    return c_bar, gamma


def _init_projective_elements(
    m: torch.Tensor,
    norm_mode: str = "l1",
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if norm_mode == "l1":
        s = m.sum(dim=(-2, -1), keepdim=True).clamp_min(eps)
    elif norm_mode == "max":
        s = m.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    elif norm_mode == "frob":
        s = torch.sqrt((m * m).sum(dim=(-2, -1), keepdim=True).clamp_min(eps * eps))
    else:
        raise ValueError(f"Unknown norm_mode={norm_mode}")
    return m / s, torch.log(s.squeeze(-1).squeeze(-1))


def _blelloch_scan_pow2(
    a_bar: torch.Tensor,
    alpha: torch.Tensor,
    combine_fn: Callable,
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t_len = a_bar.shape[1]
    if t_len == 1:
        return a_bar, alpha
    even_a, odd_a = a_bar[:, 0::2], a_bar[:, 1::2]
    even_al, odd_al = alpha[:, 0::2], alpha[:, 1::2]
    pair_a, pair_al = combine_fn(odd_a, odd_al, even_a, even_al, eps=eps)
    scan_odd_a, scan_odd_al = _blelloch_scan_pow2(pair_a, pair_al, combine_fn, eps=eps)
    if t_len == 2:
        return (
            torch.stack((even_a, scan_odd_a), dim=2).reshape_as(a_bar),
            torch.stack((even_al, scan_odd_al), dim=2).reshape_as(alpha),
        )
    upd_even_a, upd_even_al = combine_fn(
        even_a[:, 1:], even_al[:, 1:], scan_odd_a[:, :-1], scan_odd_al[:, :-1], eps=eps
    )
    scan_even_a = torch.cat((even_a[:, :1], upd_even_a), dim=1)
    scan_even_al = torch.cat((even_al[:, :1], upd_even_al), dim=1)
    return (
        torch.stack((scan_even_a, scan_odd_a), dim=2).reshape_as(a_bar),
        torch.stack((scan_even_al, scan_odd_al), dim=2).reshape_as(alpha),
    )


def blelloch_projective_scan(
    m: torch.Tensor,
    b0: torch.Tensor,
    norm_mode: str = "l1",
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full work-efficient Blelloch parallel prefix scan over projective semigroup."""
    bsz, t_len, n_g, k_dim, _ = m.shape
    combine_fn = {
        "l1": l1_projective_combine,
        "max": max_projective_combine,
        "frob": frob_projective_combine,
    }[norm_mode]

    a_bar, alpha = _init_projective_elements(m, norm_mode=norm_mode, eps=eps)
    pow2 = 1 << (t_len - 1).bit_length()
    if pow2 > t_len:
        pad_n = pow2 - t_len
        eye = torch.eye(k_dim, dtype=m.dtype, device=m.device)
        if norm_mode == "l1":
            id_a, id_al = eye / float(k_dim), math.log(float(k_dim))
        elif norm_mode == "max":
            id_a, id_al = eye, 0.0
        else:
            id_a, id_al = eye / math.sqrt(float(k_dim)), 0.5 * math.log(float(k_dim))
        a_bar = torch.cat((a_bar, id_a.view(1, 1, 1, k_dim, k_dim).expand(bsz, pad_n, n_g, k_dim, k_dim)), dim=1)
        alpha = torch.cat((alpha, torch.full((bsz, pad_n, n_g), id_al, dtype=m.dtype, device=m.device)), dim=1)

    p_bar, pi = _blelloch_scan_pow2(a_bar, alpha, combine_fn, eps=eps)
    if pow2 > t_len:
        p_bar, pi = p_bar[:, :t_len], pi[:, :t_len]

    u = torch.matmul(p_bar, b0.unsqueeze(1).unsqueeze(-1)).squeeze(-1)
    if norm_mode in ("l1", "max"):
        z = u.sum(dim=-1, keepdim=True).clamp_min(eps)
    else:
        z = torch.sqrt((u * u).sum(dim=-1, keepdim=True).clamp_min(eps * eps))
    return u / z, pi + torch.log(z.squeeze(-1))


def chunked_blelloch_projective_scan(
    m: torch.Tensor,
    b0: torch.Tensor,
    norm_mode: str = "l1",
    chunk_size: int = 16,
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two-level work-efficient Chunked Blelloch parallel scan (O(log T) depth, ~2x fewer matmuls)."""
    bsz, t_len, n_g, k_dim, _ = m.shape
    if t_len <= chunk_size or (chunk_size & (chunk_size - 1)) != 0:
        return blelloch_projective_scan(m, b0, norm_mode=norm_mode, eps=eps)

    combine_fn = {
        "l1": l1_projective_combine,
        "max": max_projective_combine,
        "frob": frob_projective_combine,
    }[norm_mode]

    rem = t_len % chunk_size
    pad_t = (chunk_size - rem) if rem != 0 else 0
    if pad_t > 0:
        eye = torch.eye(k_dim, dtype=m.dtype, device=m.device).view(1, 1, 1, k_dim, k_dim)
        m_pad = torch.cat((m, eye.expand(bsz, pad_t, n_g, k_dim, k_dim)), dim=1)
    else:
        m_pad = m

    n_chunks = m_pad.shape[1] // chunk_size
    m_chunks = m_pad.view(bsz, n_chunks, chunk_size, n_g, k_dim, k_dim)
    a_c, al_c = _init_projective_elements(
        m_chunks.reshape(bsz * n_chunks, chunk_size, n_g, k_dim, k_dim),
        norm_mode=norm_mode,
        eps=eps,
    )

    # Stage 1: Parallel intra-chunk tree reduction (depth log2(C))
    cur_a, cur_al = a_c, al_c
    while cur_a.shape[1] > 1:
        cur_a, cur_al = combine_fn(
            cur_a[:, 1::2], cur_al[:, 1::2], cur_a[:, 0::2], cur_al[:, 0::2], eps=eps
        )
    chunk_a = cur_a.view(bsz, n_chunks, n_g, k_dim, k_dim)
    chunk_al = cur_al.view(bsz, n_chunks, n_g)

    # Stage 2: Exclusive Blelloch scan over chunks
    if n_chunks > 1:
        n_scan = n_chunks - 1
        pow2 = 1 << (n_scan - 1).bit_length()
        sa, sal = chunk_a[:, :n_scan], chunk_al[:, :n_scan]
        if pow2 > n_scan:
            pad_n = pow2 - n_scan
            eye = torch.eye(k_dim, dtype=m.dtype, device=m.device)
            if norm_mode == "l1":
                id_a, id_al = eye / float(k_dim), math.log(float(k_dim))
            elif norm_mode == "max":
                id_a, id_al = eye, 0.0
            else:
                id_a, id_al = eye / math.sqrt(float(k_dim)), 0.5 * math.log(float(k_dim))
            sa = torch.cat((sa, id_a.view(1, 1, 1, k_dim, k_dim).expand(bsz, pad_n, n_g, k_dim, k_dim)), dim=1)
            sal = torch.cat((sal, torch.full((bsz, pad_n, n_g), id_al, dtype=m.dtype, device=m.device)), dim=1)
        pref_a, pref_al = _blelloch_scan_pow2(sa, sal, combine_fn, eps=eps)
        if pow2 > n_scan:
            pref_a, pref_al = pref_a[:, :n_scan], pref_al[:, :n_scan]

        u_start = torch.matmul(pref_a, b0.unsqueeze(1).unsqueeze(-1)).squeeze(-1)
        if norm_mode in ("l1", "max"):
            z_start = u_start.sum(dim=-1, keepdim=True).clamp_min(eps)
        else:
            z_start = torch.sqrt((u_start * u_start).sum(dim=-1, keepdim=True).clamp_min(eps * eps))
        b_start = torch.cat((b0.unsqueeze(1), u_start / z_start), dim=1)
        lz_start = torch.cat(
            (torch.zeros((bsz, 1, n_g), dtype=m.dtype, device=m.device), pref_al + torch.log(z_start.squeeze(-1))),
            dim=1,
        )
    else:
        b_start = b0.unsqueeze(1)
        lz_start = torch.zeros((bsz, 1, n_g), dtype=m.dtype, device=m.device)

    # Stage 3: Parallel intra-chunk vector propagation (O(K^2) matvecs)
    b_cur, lz_cur = b_start, lz_start
    b_steps, lz_steps = [], []
    is_pos = norm_mode in ("l1", "max")
    for tau in range(chunk_size):
        u_tau = torch.matmul(m_chunks[:, :, tau], b_cur.unsqueeze(-1)).squeeze(-1)
        if is_pos:
            z_tau = u_tau.sum(dim=-1, keepdim=True).clamp_min(eps)
        else:
            z_tau = torch.sqrt((u_tau * u_tau).sum(dim=-1, keepdim=True).clamp_min(eps * eps))
        b_cur = u_tau / z_tau
        lz_cur = lz_cur + torch.log(z_tau.squeeze(-1))
        b_steps.append(b_cur)
        lz_steps.append(lz_cur)

    beliefs = torch.stack(b_steps, dim=2).reshape(bsz, n_chunks * chunk_size, n_g, k_dim)
    log_z = torch.stack(lz_steps, dim=2).reshape(bsz, n_chunks * chunk_size, n_g)
    if pad_t > 0:
        beliefs, log_z = beliefs[:, :t_len], log_z[:, :t_len]
    return beliefs, log_z


# ---------------------------------------------------------------------------
# 3. P0-1 Custom Autograd Function: Reverse Adjoint Vector Scan
#    - Zero saved Blelloch tree activations (3-5x lower peak VRAM)
#    - Zero 1/s_d tree-division cascade in backward (only single-step z_t)
#    - O(log T) parallel depth in BOTH forward and backward!
# ---------------------------------------------------------------------------

def _blelloch_mat_affine_pow2(
    m: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Work-efficient Blelloch scan for h_t = M_t @ h_{t-1} + v_t."""
    t_len = m.shape[1]
    if t_len == 1:
        return m, v
    m_even, m_odd = m[:, 0::2], m[:, 1::2]
    v_even, v_odd = v[:, 0::2], v[:, 1::2]
    pair_m = torch.matmul(m_odd, m_even)
    pair_v = torch.matmul(m_odd, v_even.unsqueeze(-1)).squeeze(-1) + v_odd
    sm_odd, sv_odd = _blelloch_mat_affine_pow2(pair_m, pair_v)
    if t_len == 2:
        return (
            torch.stack((m_even, sm_odd), dim=2).reshape_as(m),
            torch.stack((v_even, sv_odd), dim=2).reshape_as(v),
        )
    upd_m = torch.matmul(m_even[:, 1:], sm_odd[:, :-1])
    upd_v = torch.matmul(m_even[:, 1:], sv_odd[:, :-1].unsqueeze(-1)).squeeze(-1) + v_even[:, 1:]
    sm_even = torch.cat((m_even[:, :1], upd_m), dim=1)
    sv_even = torch.cat((v_even[:, :1], upd_v), dim=1)
    return (
        torch.stack((sm_even, sm_odd), dim=2).reshape_as(m),
        torch.stack((sv_even, sv_odd), dim=2).reshape_as(v),
    )


def blelloch_mat_affine_scan(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bsz, t_len, n_g, k_dim, _ = m.shape
    pow2 = 1 << (t_len - 1).bit_length()
    if pow2 > t_len:
        pad_n = pow2 - t_len
        eye = torch.eye(k_dim, dtype=m.dtype, device=m.device).view(1, 1, 1, k_dim, k_dim)
        m_in = torch.cat((m, eye.expand(bsz, pad_n, n_g, k_dim, k_dim)), dim=1)
        v_in = torch.cat(
            (v, torch.zeros((bsz, pad_n, n_g, k_dim), dtype=v.dtype, device=v.device)), dim=1
        )
    else:
        m_in, v_in = m, v
    _, h = _blelloch_mat_affine_pow2(m_in, v_in)
    return h[:, :t_len]


class ProjectiveBayesScanFn(torch.autograd.Function):
    """P0-1 Custom autograd projective Bayes-filter parallel scan with reverse adjoint vector scan.

    Forward: exact smooth-L1 Chunked/Full Blelloch scan in torch.no_grad() -> saves ONLY (m, b0, b_all).
    Backward: exact O(log T) chunked reverse adjoint vector scan using ONLY single-step z_t = 1^T (M_t b_{t-1})
              and bounded Birkhoff-contractive simplex Jacobians (zero 1/s_d cascade, 3-5x less VRAM).
    """

    @staticmethod
    def forward(
        ctx,
        m: torch.Tensor,
        b0: torch.Tensor,
        chunk_size: int = 16,
        use_chunked: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            if use_chunked:
                b_all, log_z = chunked_blelloch_projective_scan(
                    m, b0, norm_mode="l1", chunk_size=chunk_size
                )
            else:
                b_all, log_z = blelloch_projective_scan(m, b0, norm_mode="l1")
        ctx.save_for_backward(m, b0, b_all)
        ctx.chunk_size = chunk_size
        return b_all, log_z

    @staticmethod
    def backward(ctx, grad_b: Optional[torch.Tensor], grad_log_z: Optional[torch.Tensor]):
        m, b0, b_all = ctx.saved_tensors
        bsz, t_len, n_g, k_dim, _ = m.shape
        c_sz = ctx.chunk_size

        g = torch.zeros_like(b_all) if grad_b is None else grad_b
        if grad_log_z is not None:
            c_tilde = torch.flip(torch.cumsum(torch.flip(grad_log_z, dims=[1]), dim=1), dims=[1])
        else:
            c_tilde = torch.zeros((bsz, t_len, n_g), dtype=m.dtype, device=m.device)

        b_prev = torch.cat((b0.unsqueeze(1), b_all[:, :-1]), dim=1)
        u_step = torch.matmul(m, b_prev.unsqueeze(-1)).squeeze(-1)
        z_step = u_step.sum(dim=-1).clamp_min(EPS_NORM)  # (B, T, G)

        # Pad to multiple of c_sz for parallel chunked reverse adjoint scan
        if t_len <= c_sz or (c_sz & (c_sz - 1)) != 0:
            # Direct reverse vector scan for short sequences
            lam = torch.zeros((bsz, n_g, k_dim), dtype=m.dtype, device=m.device)
            grad_m_list = [None] * t_len
            for t in range(t_len - 1, -1, -1):
                v = g[:, t] + lam
                dot = (v * b_all[:, t]).sum(dim=-1, keepdim=True)
                psi = (v - dot + c_tilde[:, t].unsqueeze(-1)) / z_step[:, t].unsqueeze(-1)
                grad_m_list[t] = psi.unsqueeze(-1) * b_prev[:, t].unsqueeze(-2)
                lam = torch.matmul(m[:, t].transpose(-1, -2), psi.unsqueeze(-1)).squeeze(-1)
            return torch.stack(grad_m_list, dim=1), lam, None, None

        rem = t_len % c_sz
        pad_t = (c_sz - rem) if rem != 0 else 0
        if pad_t > 0:
            eye = torch.eye(k_dim, dtype=m.dtype, device=m.device).view(1, 1, 1, k_dim, k_dim)
            m_pad = torch.cat((m, eye.expand(bsz, pad_t, n_g, k_dim, k_dim)), dim=1)
            b_pad = torch.cat((b_all, b_all[:, -1:].expand(bsz, pad_t, n_g, k_dim)), dim=1)
            bp_pad = torch.cat((b_prev, b_all[:, -1:].expand(bsz, pad_t, n_g, k_dim)), dim=1)
            g_pad = torch.cat((g, torch.zeros((bsz, pad_t, n_g, k_dim), dtype=m.dtype, device=m.device)), dim=1)
            ct_pad = torch.cat((c_tilde, torch.zeros((bsz, pad_t, n_g), dtype=m.dtype, device=m.device)), dim=1)
            z_pad = torch.cat((z_step, torch.ones((bsz, pad_t, n_g), dtype=m.dtype, device=m.device)), dim=1)
            valid_pad = torch.cat(
                (torch.ones((t_len,), dtype=torch.bool, device=m.device),
                 torch.zeros((pad_t,), dtype=torch.bool, device=m.device)),
                dim=0,
            )
        else:
            m_pad, b_pad, bp_pad, g_pad, ct_pad, z_pad = m, b_all, b_prev, g, c_tilde, z_step
            valid_pad = torch.ones((t_len,), dtype=torch.bool, device=m.device)

        n_chunks = m_pad.shape[1] // c_sz
        m_c = m_pad.view(bsz, n_chunks, c_sz, n_g, k_dim, k_dim)
        b_c = b_pad.view(bsz, n_chunks, c_sz, n_g, k_dim)
        bp_c = bp_pad.view(bsz, n_chunks, c_sz, n_g, k_dim)
        g_c = g_pad.view(bsz, n_chunks, c_sz, n_g, k_dim)
        ct_c = ct_pad.view(bsz, n_chunks, c_sz, n_g)
        z_c = z_pad.view(bsz, n_chunks, c_sz, n_g)
        val_c = valid_pad.view(n_chunks, c_sz)

        # Stage 1: Parallel chunk adjoint summaries (P_c, w_c): lam_out = P_c @ lam_in + w_c
        eye_c = torch.eye(k_dim, dtype=m.dtype, device=m.device).view(1, 1, 1, k_dim, k_dim)
        p_mat = eye_c.expand(bsz, n_chunks, n_g, k_dim, k_dim).clone()
        w_vec = torch.zeros((bsz, n_chunks, n_g, k_dim), dtype=m.dtype, device=m.device)
        for tau in range(c_sz - 1, -1, -1):
            mt_t = m_c[:, :, tau].transpose(-1, -2)  # (B, N_c, G, K, K)
            bt = b_c[:, :, tau]                      # (B, N_c, G, K)
            zt = z_c[:, :, tau]                      # (B, N_c, G)
            inv_z = 1.0 / zt
            v = g_c[:, :, tau] + w_vec
            dot_v = (v * bt).sum(dim=-1, keepdim=True)
            psi_w = (v - dot_v + ct_c[:, :, tau].unsqueeze(-1)) * inv_z.unsqueeze(-1)
            w_new = torch.matmul(mt_t, psi_w.unsqueeze(-1)).squeeze(-1)

            # A_adj @ P = (1/z) M^T (I - 1 b^T) P
            b_dot_p = torch.matmul(bt.unsqueeze(-2), p_mat)  # (B, N_c, G, 1, K)
            p_new = torch.matmul(mt_t, p_mat - b_dot_p) * inv_z.unsqueeze(-1).unsqueeze(-1)

            if pad_t > 0:
                vm = val_c[:, tau].view(1, n_chunks, 1, 1)
                w_vec = torch.where(vm, w_new, w_vec)
                p_mat = torch.where(vm.unsqueeze(-1), p_new, p_mat)
            else:
                w_vec = w_new
                p_mat = p_new

        # Stage 2: Reverse Blelloch matrix-affine scan across N_c chunks (depth O(log(T/C)))
        if n_chunks > 1:
            p_rev = torch.flip(p_mat, dims=[1])
            w_rev = torch.flip(w_vec, dims=[1])
            lam_out_rev = blelloch_mat_affine_scan(p_rev, w_rev)
            lam_out = torch.flip(lam_out_rev, dims=[1])  # (B, N_c, G, K)
            lam_in = torch.cat(
                (lam_out[:, 1:], torch.zeros((bsz, 1, n_g, k_dim), dtype=m.dtype, device=m.device)),
                dim=1,
            )
        else:
            lam_in = torch.zeros((bsz, 1, n_g, k_dim), dtype=m.dtype, device=m.device)

        # Stage 3: Parallel intra-chunk reverse vector propagation (pure O(K^2) matvecs)
        lam = lam_in
        grad_m_steps = [None] * c_sz
        for tau in range(c_sz - 1, -1, -1):
            mt_t = m_c[:, :, tau].transpose(-1, -2)
            bt = b_c[:, :, tau]
            bpt = bp_c[:, :, tau]
            inv_z = 1.0 / z_c[:, :, tau]
            v = g_c[:, :, tau] + lam
            dot_v = (v * bt).sum(dim=-1, keepdim=True)
            psi = (v - dot_v + ct_c[:, :, tau].unsqueeze(-1)) * inv_z.unsqueeze(-1)
            gm_tau = psi.unsqueeze(-1) * bpt.unsqueeze(-2)
            lam_new = torch.matmul(mt_t, psi.unsqueeze(-1)).squeeze(-1)
            if pad_t > 0:
                vm = val_c[:, tau].view(1, n_chunks, 1, 1)
                lam = torch.where(vm, lam_new, lam)
                gm_tau = torch.where(vm.unsqueeze(-1), gm_tau, torch.zeros_like(gm_tau))
            else:
                lam = lam_new
            grad_m_steps[tau] = gm_tau

        grad_m = torch.stack(grad_m_steps, dim=2).reshape(bsz, n_chunks * c_sz, n_g, k_dim, k_dim)
        if pad_t > 0:
            grad_m = grad_m[:, :t_len]
        grad_b0 = lam[:, 0]
        return grad_m, grad_b0, None, None


def projective_bayes_scan(
    m: torch.Tensor,
    b0: torch.Tensor,
    chunk_size: int = 16,
    use_chunked: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """P0-1 patched projective Bayes parallel scan with custom reverse adjoint vector scan."""
    return ProjectiveBayesScanFn.apply(m, b0, chunk_size, use_chunked)


def sequential_bayes_filter(
    m: torch.Tensor,
    b0: torch.Tensor,
    norm_mode: str = "l1",
    eps: float = EPS_NORM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference exact sequential Bayes filter for numerical parity verification."""
    bsz, t_len, n_g, k_dim, _ = m.shape
    b_cur = b0
    lz_cur = torch.zeros((bsz, n_g), dtype=m.dtype, device=m.device)
    b_list, lz_list = [], []
    is_pos = norm_mode in ("l1", "max")
    for t in range(t_len):
        u = torch.matmul(m[:, t], b_cur.unsqueeze(-1)).squeeze(-1)
        if is_pos:
            z = u.sum(dim=-1, keepdim=True).clamp_min(eps)
        else:
            z = torch.sqrt((u * u).sum(dim=-1, keepdim=True).clamp_min(eps * eps))
        b_cur = u / z
        lz_cur = lz_cur + torch.log(z.squeeze(-1))
        b_list.append(b_cur)
        lz_list.append(lz_cur)
    return torch.stack(b_list, dim=1), torch.stack(lz_list, dim=1)


# ---------------------------------------------------------------------------
# 4. Auxiliary Parallel Scans (Affine, Diagonal Kalman, Matrix-Matrix Affine for GatedDeltaNet)
# ---------------------------------------------------------------------------

def _blelloch_affine_pow2(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    t_len = a.shape[1]
    if t_len == 1:
        return a, b
    a_even, a_odd = a[:, 0::2], a[:, 1::2]
    b_even, b_odd = b[:, 0::2], b[:, 1::2]
    pair_a = a_odd * a_even
    pair_b = a_odd * b_even + b_odd
    sa_odd, sb_odd = _blelloch_affine_pow2(pair_a, pair_b)
    if t_len == 2:
        return (
            torch.stack((a_even, sa_odd), dim=2).reshape_as(a),
            torch.stack((b_even, sb_odd), dim=2).reshape_as(b),
        )
    upd_a = a_even[:, 1:] * sa_odd[:, :-1]
    upd_b = a_even[:, 1:] * sb_odd[:, :-1] + b_even[:, 1:]
    sa_even = torch.cat((a_even[:, :1], upd_a), dim=1)
    sb_even = torch.cat((b_even[:, :1], upd_b), dim=1)
    return (
        torch.stack((sa_even, sa_odd), dim=2).reshape_as(a),
        torch.stack((sb_even, sb_odd), dim=2).reshape_as(b),
    )


def blelloch_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    t_len = a.shape[1]
    pow2 = 1 << (t_len - 1).bit_length()
    if pow2 > t_len:
        pad_n = pow2 - t_len
        a_in = torch.cat((a, torch.ones((a.shape[0], pad_n) + a.shape[2:], dtype=a.dtype, device=a.device)), dim=1)
        b_in = torch.cat((b, torch.zeros((b.shape[0], pad_n) + b.shape[2:], dtype=b.dtype, device=b.device)), dim=1)
    else:
        a_in, b_in = a, b
    _, h = _blelloch_affine_pow2(a_in, b_in)
    return h[:, :t_len]


def _blelloch_mat_mat_affine_pow2(
    a: torch.Tensor, b: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Blelloch scan for right-multiplied matrix recurrence S_t = S_{t-1} @ A_t + B_t (GatedDeltaNet)."""
    t_len = a.shape[1]
    if t_len == 1:
        return a, b
    a_even, a_odd = a[:, 0::2], a[:, 1::2]
    b_even, b_odd = b[:, 0::2], b[:, 1::2]
    # Apply even then odd: S_odd = (S_prev @ A_even + B_even) @ A_odd + B_odd
    pair_a = torch.matmul(a_even, a_odd)
    pair_b = torch.matmul(b_even, a_odd) + b_odd
    sa_odd, sb_odd = _blelloch_mat_mat_affine_pow2(pair_a, pair_b)
    if t_len == 2:
        return (
            torch.stack((a_even, sa_odd), dim=2).reshape_as(a),
            torch.stack((b_even, sb_odd), dim=2).reshape_as(b),
        )
    upd_a = torch.matmul(sa_odd[:, :-1], a_even[:, 1:])
    upd_b = torch.matmul(sb_odd[:, :-1], a_even[:, 1:]) + b_even[:, 1:]
    sa_even = torch.cat((a_even[:, :1], upd_a), dim=1)
    sb_even = torch.cat((b_even[:, :1], upd_b), dim=1)
    return (
        torch.stack((sa_even, sa_odd), dim=2).reshape_as(a),
        torch.stack((sb_even, sb_odd), dim=2).reshape_as(b),
    )


def blelloch_gated_deltanet_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    bsz, t_len, n_g, k_dim, _ = a.shape
    pow2 = 1 << (t_len - 1).bit_length()
    if pow2 > t_len:
        pad_n = pow2 - t_len
        eye = torch.eye(k_dim, dtype=a.dtype, device=a.device).view(1, 1, 1, k_dim, k_dim)
        a_in = torch.cat((a, eye.expand(bsz, pad_n, n_g, k_dim, k_dim)), dim=1)
        b_in = torch.cat((b, torch.zeros((bsz, pad_n, n_g, k_dim, k_dim), dtype=b.dtype, device=b.device)), dim=1)
    else:
        a_in, b_in = a, b
    _, s_all = _blelloch_mat_mat_affine_pow2(a_in, b_in)
    return s_all[:, :t_len]


def _kalman_combine(e2: Tuple[torch.Tensor, ...], e1: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
    a2, b2, c2, eta2, j2 = e2
    a1, b1, c1, eta1, j1 = e1
    inv_d = 1.0 / (1.0 + c1 * j2).clamp_min(1.0)
    return (
        a2 * a1 * inv_d,
        a2 * (b1 + c1 * eta2) * inv_d + b2,
        (a2 * a2 * c1) * inv_d + c2,
        a1 * (eta2 - j2 * b1) * inv_d + eta1,
        (a1 * a1 * j2) * inv_d + j1,
    )


def _blelloch_kalman_pow2(elems: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
    t_len = elems[0].shape[1]
    if t_len == 1:
        return elems
    evens = tuple(x[:, 0::2] for x in elems)
    odds = tuple(x[:, 1::2] for x in elems)
    scan_odd = _blelloch_kalman_pow2(_kalman_combine(odds, evens))
    if t_len == 2:
        return tuple(torch.stack((e, o), dim=2).reshape_as(x) for e, o, x in zip(evens, scan_odd, elems))
    upd_even = _kalman_combine(tuple(e[:, 1:] for e in evens), tuple(o[:, :-1] for o in scan_odd))
    scan_even = tuple(torch.cat((e[:, :1], u), dim=1) for e, u in zip(evens, upd_even))
    return tuple(torch.stack((e, o), dim=2).reshape_as(x) for e, o, x in zip(scan_even, scan_odd, elems))


def parallel_diagonal_kalman_scan(
    f_t: torch.Tensor,
    u_t: torch.Tensor,
    q_t: torch.Tensor,
    y_t: torch.Tensor,
    obs_prec_t: torch.Tensor,
    mu0: torch.Tensor,
    p0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, t_len, d_dim = f_t.shape
    f_eff = torch.cat((torch.zeros((bsz, 1, d_dim), dtype=f_t.dtype, device=f_t.device), f_t[:, 1:]), dim=1)
    u_eff = torch.cat((mu0.unsqueeze(1), u_t[:, 1:]), dim=1)
    q_eff = torch.cat((p0.unsqueeze(1), q_t[:, 1:]), dim=1)

    inv_denom = 1.0 / (1.0 + obs_prec_t * q_eff)
    c_t = q_eff * inv_denom
    k_t = obs_prec_t * c_t
    a_t = (1.0 - k_t) * f_eff
    b_t = (1.0 - k_t) * u_eff + k_t * y_t
    s_inv = obs_prec_t * inv_denom
    j_t = f_eff * f_eff * s_inv
    eta_t = f_eff * s_inv * (y_t - u_eff)

    pow2 = 1 << (t_len - 1).bit_length()
    if pow2 > t_len:
        pad_n = pow2 - t_len
        z = torch.zeros((bsz, pad_n, d_dim), dtype=f_t.dtype, device=f_t.device)
        o = torch.ones((bsz, pad_n, d_dim), dtype=f_t.dtype, device=f_t.device)
        elems = (
            torch.cat((a_t, o), dim=1),
            torch.cat((b_t, z), dim=1),
            torch.cat((c_t, z), dim=1),
            torch.cat((eta_t, z), dim=1),
            torch.cat((j_t, z), dim=1),
        )
    else:
        elems = (a_t, b_t, c_t, eta_t, j_t)
    _, mean_all, var_all, _, _ = _blelloch_kalman_pow2(elems)
    return mean_all[:, :t_len], var_all[:, :t_len]


def sequential_diagonal_kalman_filter(
    f_t: torch.Tensor,
    u_t: torch.Tensor,
    q_t: torch.Tensor,
    y_t: torch.Tensor,
    obs_prec_t: torch.Tensor,
    mu0: torch.Tensor,
    p0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, t_len, d_dim = f_t.shape
    means, vars_ = [], []
    mu, var = mu0, p0
    for t in range(t_len):
        if t == 0:
            mu_pred, var_pred = mu0, p0
        else:
            mu_pred = f_t[:, t] * mu + u_t[:, t]
            var_pred = f_t[:, t] * f_t[:, t] * var + q_t[:, t]
        tau = obs_prec_t[:, t]
        var = var_pred / (1.0 + tau * var_pred)
        k_gain = tau * var
        mu = (1.0 - k_gain) * mu_pred + k_gain * y_t[:, t]
        means.append(mu)
        vars_.append(var)
    return torch.stack(means, dim=1), torch.stack(vars_, dim=1)


# ---------------------------------------------------------------------------
# 5. Patched BayesScan-WM (P0-1, P0-2, P0-3, P0-5)
# ---------------------------------------------------------------------------

class BayesScanLayer(nn.Module):
    """Patched projective discrete Bayes-filter parallel-scan layer (P0-1 & P0-2)."""

    def __init__(
        self,
        ctrl_dim: int,
        obs_dim: int,
        n_groups: int = 16,
        n_states: int = 8,
        n_bases_total: int = 6,
        beta_range: Tuple[float, float] = (-4.0, 2.0),
        eta_min: float = DEFAULT_ETA_MIN,
        sinkhorn_temp: float = 0.12,
        use_custom_adjoint: bool = True,
        use_chunked_scan: bool = True,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.n_groups = n_groups
        self.n_states = n_states
        self.n_bases_total = max(6, n_bases_total)
        self.n_non_id = self.n_bases_total - 1
        self.n_sinkhorn = min(3, max(2, self.n_non_id // 2))
        self.n_mixing = self.n_non_id - self.n_sinkhorn
        self.eta_min = eta_min
        self.sinkhorn_temp = sinkhorn_temp
        self.use_custom_adjoint = use_custom_adjoint
        self.use_chunked_scan = use_chunked_scan
        self.chunk_size = chunk_size

        self.prior_logits = nn.Parameter(torch.zeros(n_groups, n_states))

        # P0-2: Sharp near-permutation Sinkhorn bases (temp=0.12, strong perm bias -> |lambda_2| >= 0.90)
        sink_init = torch.randn(n_groups, self.n_sinkhorn, n_states, n_states) * 0.15
        idx = torch.arange(n_states)
        for g in range(n_groups):
            # Basis 0: cyclic shift (+1 or head-dependent shift)
            sh = (g % max(n_states - 1, 1)) + 1
            sink_init[g, 0, (idx + sh) % n_states, idx] += 2.2
            # Basis 1: involution (adjacent swaps -> negative eigenvalues -1)
            perm2 = idx.clone()
            for j in range(0, n_states - 1, 2):
                perm2[j], perm2[j + 1] = idx[j + 1], idx[j]
            sink_init[g, 1, perm2, idx] += 2.2
            if self.n_sinkhorn >= 3:
                # Basis 2: shifted involution / 3-cycle (non-commuting with Basis 1 for S3!)
                perm3 = idx.clone()
                for j in range(1, n_states - 1, 2):
                    perm3[j], perm3[j + 1] = idx[j + 1], idx[j]
                sink_init[g, 2, perm3, idx] += 2.2
        self.sinkhorn_logits = nn.Parameter(sink_init)

        # Low-temperature column-stochastic mixing bases
        self.mixing_logits = nn.Parameter(torch.randn(n_groups, self.n_mixing, n_states, n_states) * 0.8)

        # Control -> (alpha_logit, pi_logits[n_non_id])
        self.ctrl_to_gates = nn.Linear(ctrl_dim, n_groups * (1 + self.n_non_id))
        nn.init.normal_(self.ctrl_to_gates.weight, std=0.1)
        nn.init.zeros_(self.ctrl_to_gates.bias)

        # P0-2: Widened multi-timescale bias beta_g in [-4.0, +2.0] (cures 65.6% slow-head lock-in)
        self.alpha_bias = nn.Parameter(torch.linspace(beta_range[0], beta_range[1], n_groups))

        self.obs_to_log_emit = nn.Linear(obs_dim, n_groups * n_states)
        nn.init.normal_(self.obs_to_log_emit.weight, std=0.15)
        nn.init.zeros_(self.obs_to_log_emit.bias)

        self.register_buffer("eye_k", torch.eye(n_states, dtype=torch.float32), persistent=False)

    def get_bases(self) -> Tuple[torch.Tensor, torch.Tensor]:
        b_sink = sinkhorn_doubly_stochastic(self.sinkhorn_logits, n_iters=10, temp=self.sinkhorn_temp)
        b_mix = F.softmax(self.mixing_logits / 0.4, dim=-2)
        return torch.cat((b_sink, b_mix), dim=1), b_sink

    def compute_transitions(
        self, ctrl_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_len, _ = ctrl_seq.shape
        gates = self.ctrl_to_gates(ctrl_seq).view(bsz, t_len, self.n_groups, 1 + self.n_non_id)
        alpha = torch.sigmoid(gates[..., 0] + self.alpha_bias.view(1, 1, self.n_groups))
        pi = F.softmax(gates[..., 1:], dim=-1)
        bases, _ = self.get_bases()
        t_mix = torch.einsum("btgr,grij->btgij", pi, bases)
        a_exp = alpha.unsqueeze(-1).unsqueeze(-1)
        t_raw = (1.0 - a_exp) * self.eye_k.view(1, 1, 1, self.n_states, self.n_states) + a_exp * t_mix
        # P0-1: Uniform column-stochastic mixing floor eta_min=1e-3
        t_mat = apply_transition_floor(t_raw, eta_min=self.eta_min)
        return t_mat, alpha, pi

    def compute_emissions(
        self, obs_seq: torch.Tensor, obs_mask: torch.Tensor, l_max: float = DEFAULT_L_MAX
    ) -> torch.Tensor:
        """P0-1: Tightened pre-shifted clamped log-emissions l_tilde in [-l_max, 0] (default l_max=6.0)."""
        bsz, t_len, _ = obs_seq.shape
        raw = self.obs_to_log_emit(obs_seq).view(bsz, t_len, self.n_groups, self.n_states)
        shifted = (raw - raw.amax(dim=-1, keepdim=True)).clamp(-l_max, 0.0)
        return shifted * obs_mask.view(bsz, t_len, 1, 1)

    def forward(
        self,
        ctrl_prev_seq: torch.Tensor,
        ctrl_curr_seq: torch.Tensor,
        obs_seq: torch.Tensor,
        obs_mask: torch.Tensor,
        l_max: float = DEFAULT_L_MAX,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, t_len, _ = obs_seq.shape
        t_prev, _, _ = self.compute_transitions(ctrl_prev_seq)
        eye_step0 = self.eye_k.view(1, 1, 1, self.n_states, self.n_states).expand(
            bsz, 1, self.n_groups, self.n_states, self.n_states
        )
        t_scan = torch.cat((eye_step0, t_prev[:, 1:]), dim=1)

        l_tilde = self.compute_emissions(obs_seq, obs_mask, l_max=l_max)
        emit = torch.exp(l_tilde)
        m_ops = emit.unsqueeze(-1) * t_scan

        b0 = F.softmax(self.prior_logits, dim=-1).unsqueeze(0).expand(bsz, -1, -1)
        if self.use_custom_adjoint:
            b_filt, log_z = projective_bayes_scan(
                m_ops, b0, chunk_size=self.chunk_size, use_chunked=self.use_chunked_scan
            )
        elif self.use_chunked_scan:
            b_filt, log_z = chunked_blelloch_projective_scan(
                m_ops, b0, norm_mode="l1", chunk_size=self.chunk_size
            )
        else:
            b_filt, log_z = blelloch_projective_scan(m_ops, b0, norm_mode="l1")

        t_curr, alpha_curr, pi_curr = self.compute_transitions(ctrl_curr_seq)
        b_pred = torch.matmul(t_curr, b_filt.unsqueeze(-1)).squeeze(-1)

        ent = -(b_filt.clamp_min(EPS_BELIEF) * torch.log(b_filt.clamp_min(EPS_BELIEF))).sum(dim=-1)
        info = {
            "alpha": alpha_curr,
            "pi": pi_curr,
            "log_z": log_z,
            "belief_entropy": ent.mean(dim=-1),
        }
        return b_filt, b_pred, info


class BayesScanWM(nn.Module):
    """Patched L in {1, 2} Hierarchical Factored Projective Discrete Bayes-Filter World Model."""

    def __init__(
        self,
        vocab_size: int,
        n_actions: int,
        n_groups: int = 16,
        n_states: int = 8,
        embed_dim: int = 64,
        n_layers: int = 2,
        n_bases_total: Optional[int] = None,
        beta_range: Tuple[float, float] = (-4.0, 2.0),
        eta_min: float = DEFAULT_ETA_MIN,
        use_custom_adjoint: bool = True,
        use_chunked_scan: bool = True,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.n_groups = n_groups
        self.n_states = n_states
        self.n_layers = n_layers
        self.d_belief = n_groups * n_states
        # P0-2: Adaptive basis count R >= min(12, |A| + 2)
        if n_bases_total is None:
            n_bases_total = max(6, min(12, n_actions + 2))
        self.n_bases_total = n_bases_total

        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)

        self.layer1 = BayesScanLayer(
            ctrl_dim=embed_dim,
            obs_dim=embed_dim,
            n_groups=n_groups,
            n_states=n_states,
            n_bases_total=n_bases_total,
            beta_range=beta_range,
            eta_min=eta_min,
            use_custom_adjoint=use_custom_adjoint,
            use_chunked_scan=use_chunked_scan,
            chunk_size=chunk_size,
        )

        if n_layers == 2:
            self.l2_ctrl_proj = nn.Sequential(nn.Linear(self.d_belief + embed_dim, embed_dim), nn.SiLU())
            self.l2_obs_proj = nn.Sequential(nn.Linear(self.d_belief + embed_dim, embed_dim), nn.SiLU())
            self.layer2 = BayesScanLayer(
                ctrl_dim=embed_dim,
                obs_dim=embed_dim,
                n_groups=n_groups,
                n_states=n_states,
                n_bases_total=n_bases_total,
                beta_range=beta_range,
                eta_min=eta_min,
                use_custom_adjoint=use_custom_adjoint,
                use_chunked_scan=use_chunked_scan,
                chunk_size=chunk_size,
            )
            read_in = 2 * self.d_belief
        else:
            self.layer2 = None
            read_in = self.d_belief

        self.readout = nn.Sequential(
            nn.Linear(read_in, self.d_belief),
            nn.SiLU(),
            nn.Linear(self.d_belief, vocab_size),
        )

    def _encode_inputs(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor):
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((act_ids.shape[0], 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        return e_obs, e_act_prev, e_act

    def forward(
        self,
        obs_ids: torch.Tensor,
        act_ids: torch.Tensor,
        obs_mask: torch.Tensor,
        l_max: float = DEFAULT_L_MAX,
    ) -> Dict[str, torch.Tensor]:
        bsz, t_len = obs_ids.shape
        e_obs, e_act_prev, e_act = self._encode_inputs(obs_ids, act_ids, obs_mask)

        b1_filt, b1_pred, info1 = self.layer1(e_act_prev, e_act, e_obs, obs_mask, l_max=l_max)
        b1_flat = b1_filt.reshape(bsz, t_len, self.d_belief)
        b1_pred_flat = b1_pred.reshape(bsz, t_len, self.d_belief)

        if self.n_layers == 1:
            logits = self.readout(b1_pred_flat)
            return {
                "logits": logits,
                "state_repr": b1_flat,
                "b1_filt": b1_filt,
                "b2_filt": b1_filt,
                "native_entropy": info1["belief_entropy"],
                "alpha_l1": info1["alpha"],
                "alpha_l2": info1["alpha"],
                "pi_l1": info1["pi"],
                "pi_l2": info1["pi"],
            }

        zero_b = torch.zeros((bsz, 1, self.d_belief), dtype=b1_flat.dtype, device=b1_flat.device)
        b1_prev = torch.cat((zero_b, b1_flat[:, :-1]), dim=1)
        l2_ctrl_prev = self.l2_ctrl_proj(torch.cat((b1_prev, e_act_prev), dim=-1))
        l2_ctrl_curr = self.l2_ctrl_proj(torch.cat((b1_flat, e_act), dim=-1))
        l2_obs = self.l2_obs_proj(torch.cat((b1_flat, e_obs), dim=-1))

        b2_filt, b2_pred, info2 = self.layer2(l2_ctrl_prev, l2_ctrl_curr, l2_obs, obs_mask, l_max=l_max)
        b2_flat = b2_filt.reshape(bsz, t_len, self.d_belief)
        b2_pred_flat = b2_pred.reshape(bsz, t_len, self.d_belief)

        logits = self.readout(torch.cat((b1_pred_flat, b2_pred_flat), dim=-1))
        return {
            "logits": logits,
            "state_repr": torch.cat((b1_flat, b2_flat), dim=-1),
            "b1_filt": b1_filt,
            "b2_filt": b2_filt,
            "native_entropy": 0.5 * (info1["belief_entropy"] + info2["belief_entropy"]),
            "alpha_l1": info1["alpha"],
            "alpha_l2": info2["alpha"],
            "pi_l1": info1["pi"],
            "pi_l2": info2["pi"],
        }


# ---------------------------------------------------------------------------
# 6. Veto1a_UnconstrainedBlockSSM (P0-4: Symmetric beta_g in [-4, +2] and R)
# ---------------------------------------------------------------------------

class UnconstrainedBlockLayer(nn.Module):
    def __init__(
        self,
        ctrl_dim: int,
        obs_dim: int,
        n_groups: int = 16,
        n_states: int = 8,
        n_bases_total: int = 6,
        beta_range: Tuple[float, float] = (-4.0, 2.0),
        use_chunked_scan: bool = True,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.n_groups = n_groups
        self.n_states = n_states
        self.n_non_id = max(5, n_bases_total - 1)
        self.use_chunked_scan = use_chunked_scan
        self.chunk_size = chunk_size

        self.init_vec = nn.Parameter(torch.ones(n_groups, n_states) / math.sqrt(float(n_states)))
        bases = torch.empty(n_groups, self.n_non_id, n_states, n_states)
        for g in range(n_groups):
            for r in range(self.n_non_id):
                q, _ = torch.linalg.qr(torch.randn(n_states, n_states))
                bases[g, r] = q * 0.90
        self.real_bases = nn.Parameter(bases)

        self.ctrl_to_gates = nn.Linear(ctrl_dim, n_groups * (1 + self.n_non_id))
        nn.init.normal_(self.ctrl_to_gates.weight, std=0.1)
        nn.init.zeros_(self.ctrl_to_gates.bias)
        # P0-4: Identical beta_g in [-4, +2] lazy bias as BayesScan-WM
        self.alpha_bias = nn.Parameter(torch.linspace(beta_range[0], beta_range[1], n_groups))

        self.obs_to_emit = nn.Linear(obs_dim, n_groups * n_states)
        nn.init.normal_(self.obs_to_emit.weight, std=0.15)
        nn.init.zeros_(self.obs_to_emit.bias)
        self.register_buffer("eye_k", torch.eye(n_states, dtype=torch.float32), persistent=False)

    def compute_transitions(self, ctrl_seq: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = ctrl_seq.shape
        gates = self.ctrl_to_gates(ctrl_seq).view(bsz, t_len, self.n_groups, 1 + self.n_non_id)
        alpha = torch.sigmoid(gates[..., 0] + self.alpha_bias.view(1, 1, self.n_groups))
        w = torch.tanh(gates[..., 1:])
        t_mix = torch.einsum("btgr,grij->btgij", w, self.real_bases)
        a_exp = alpha.unsqueeze(-1).unsqueeze(-1)
        return (1.0 - a_exp) * self.eye_k.view(1, 1, 1, self.n_states, self.n_states) + a_exp * t_mix

    def forward(
        self,
        ctrl_prev_seq: torch.Tensor,
        ctrl_curr_seq: torch.Tensor,
        obs_seq: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_len, _ = obs_seq.shape
        t_prev = self.compute_transitions(ctrl_prev_seq)
        eye_step0 = self.eye_k.view(1, 1, 1, self.n_states, self.n_states).expand(
            bsz, 1, self.n_groups, self.n_states, self.n_states
        )
        t_scan = torch.cat((eye_step0, t_prev[:, 1:]), dim=1)
        raw_e = self.obs_to_emit(obs_seq).view(bsz, t_len, self.n_groups, self.n_states)
        emit_diag = 1.0 + obs_mask.view(bsz, t_len, 1, 1) * (2.0 * torch.tanh(raw_e))
        m_ops = emit_diag.unsqueeze(-1) * t_scan

        v0 = F.normalize(self.init_vec, p=2, dim=-1).unsqueeze(0).expand(bsz, -1, -1)
        if self.use_chunked_scan:
            h_filt, _ = chunked_blelloch_projective_scan(m_ops, v0, norm_mode="frob", chunk_size=self.chunk_size)
        else:
            h_filt, _ = blelloch_projective_scan(m_ops, v0, norm_mode="frob")

        t_curr = self.compute_transitions(ctrl_curr_seq)
        h_pred = F.normalize(torch.matmul(t_curr, h_filt.unsqueeze(-1)).squeeze(-1), p=2, dim=-1, eps=EPS_BELIEF)
        return h_filt, h_pred


class Veto1aUnconstrainedBlockSSM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_actions: int,
        n_groups: int = 16,
        n_states: int = 8,
        embed_dim: int = 64,
        n_bases_total: Optional[int] = None,
        beta_range: Tuple[float, float] = (-4.0, 2.0),
        use_chunked_scan: bool = True,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.d_state = n_groups * n_states
        if n_bases_total is None:
            n_bases_total = max(6, min(12, n_actions + 2))
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.layer1 = UnconstrainedBlockLayer(
            embed_dim, embed_dim, n_groups, n_states, n_bases_total, beta_range, use_chunked_scan, chunk_size
        )
        self.l2_ctrl_proj = nn.Sequential(nn.Linear(self.d_state + embed_dim, embed_dim), nn.SiLU())
        self.l2_obs_proj = nn.Sequential(nn.Linear(self.d_state + embed_dim, embed_dim), nn.SiLU())
        self.layer2 = UnconstrainedBlockLayer(
            embed_dim, embed_dim, n_groups, n_states, n_bases_total, beta_range, use_chunked_scan, chunk_size
        )
        self.readout = nn.Sequential(
            nn.Linear(2 * self.d_state, self.d_state),
            nn.SiLU(),
            nn.Linear(self.d_state, vocab_size),
        )

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz, t_len = obs_ids.shape
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))

        h1_filt, h1_pred = self.layer1(e_act_prev, e_act, e_obs, obs_mask)
        h1_flat = h1_filt.reshape(bsz, t_len, self.d_state)
        h1_pred_flat = h1_pred.reshape(bsz, t_len, self.d_state)

        zero_h = torch.zeros((bsz, 1, self.d_state), dtype=h1_flat.dtype, device=h1_flat.device)
        h1_prev = torch.cat((zero_h, h1_flat[:, :-1]), dim=1)
        l2_ctrl_prev = self.l2_ctrl_proj(torch.cat((h1_prev, e_act_prev), dim=-1))
        l2_ctrl_curr = self.l2_ctrl_proj(torch.cat((h1_flat, e_act), dim=-1))
        l2_obs = self.l2_obs_proj(torch.cat((h1_flat, e_obs), dim=-1))

        h2_filt, h2_pred = self.layer2(l2_ctrl_prev, l2_ctrl_curr, l2_obs, obs_mask)
        h2_flat = h2_filt.reshape(bsz, t_len, self.d_state)
        h2_pred_flat = h2_pred.reshape(bsz, t_len, self.d_state)

        logits = self.readout(torch.cat((h1_pred_flat, h2_pred_flat), dim=-1))
        p_pseudo = (h2_filt * h2_filt).clamp_min(EPS_BELIEF)
        p_pseudo = p_pseudo / p_pseudo.sum(dim=-1, keepdim=True)
        pseudo_ent = -(p_pseudo * torch.log(p_pseudo)).sum(dim=-1).mean(dim=-1)
        return {"logits": logits, "state_repr": torch.cat((h1_flat, h2_flat), dim=-1), "native_entropy": pseudo_ent}


# ---------------------------------------------------------------------------
# 7. Veto1b_KLA, Veto1c_GRU (cuDNN & DreamerV3 Serial GRUCell), Veto1d_S5,
#    Veto1e_MinGRU, Veto1f_PDSSM, Veto1h_GatedDeltaNet (P0-4)
# ---------------------------------------------------------------------------

class KLAGaussLayer(nn.Module):
    def __init__(self, ctrl_dim: int, obs_dim: int, d_state: int):
        super().__init__()
        self.mu0 = nn.Parameter(torch.zeros(d_state))
        self.log_p0 = nn.Parameter(torch.zeros(d_state))
        self.ctrl_proj = nn.Linear(ctrl_dim, 3 * d_state)
        self.obs_proj = nn.Linear(obs_dim, 2 * d_state)

    def _dyn_params(self, ctrl_seq: torch.Tensor):
        f_raw, u_t, q_raw = self.ctrl_proj(ctrl_seq).chunk(3, dim=-1)
        return torch.tanh(f_raw), u_t, F.softplus(q_raw) + 1e-4

    def forward(self, ctrl_prev_seq, ctrl_curr_seq, obs_seq, obs_mask):
        bsz = obs_seq.shape[0]
        f_prev, u_prev, q_prev = self._dyn_params(ctrl_prev_seq)
        y_t, r_raw = self.obs_proj(obs_seq).chunk(2, dim=-1)
        obs_prec = (F.softplus(r_raw) + 1e-4) * obs_mask.unsqueeze(-1)
        mu0 = self.mu0.unsqueeze(0).expand(bsz, -1)
        p0 = (F.softplus(self.log_p0) + 1e-3).unsqueeze(0).expand(bsz, -1)
        mu_filt, var_filt = parallel_diagonal_kalman_scan(f_prev, u_prev, q_prev, y_t, obs_prec, mu0, p0)
        f_curr, u_curr, q_curr = self._dyn_params(ctrl_curr_seq)
        mu_pred = f_curr * mu_filt + u_curr
        var_pred = f_curr * f_curr * var_filt + q_curr
        gauss_ent = 0.5 * torch.log(var_filt.clamp_min(1e-6)).mean(dim=-1)
        return (
            torch.cat((mu_filt, torch.log(var_filt.clamp_min(1e-6))), dim=-1),
            torch.cat((mu_pred, torch.log(var_pred.clamp_min(1e-6))), dim=-1),
            gauss_ent,
        )


class Veto1bKLAGaussBayesSSM(nn.Module):
    def __init__(self, vocab_size: int, n_actions: int, d_state: int = 64, embed_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.d_state = d_state
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.layer1 = KLAGaussLayer(embed_dim, embed_dim, d_state)
        self.l2_ctrl_proj = nn.Sequential(nn.Linear(2 * d_state + embed_dim, embed_dim), nn.SiLU())
        self.l2_obs_proj = nn.Sequential(nn.Linear(2 * d_state + embed_dim, embed_dim), nn.SiLU())
        self.layer2 = KLAGaussLayer(embed_dim, embed_dim, d_state)
        self.readout = nn.Sequential(nn.Linear(4 * d_state, 2 * d_state), nn.SiLU(), nn.Linear(2 * d_state, vocab_size))

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = obs_ids.shape[0]
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        h1_filt, h1_pred, ent1 = self.layer1(e_act_prev, e_act, e_obs, obs_mask)
        zero_h = torch.zeros((bsz, 1, 2 * self.d_state), dtype=h1_filt.dtype, device=h1_filt.device)
        h1_prev = torch.cat((zero_h, h1_filt[:, :-1]), dim=1)
        h2_filt, h2_pred, ent2 = self.layer2(
            self.l2_ctrl_proj(torch.cat((h1_prev, e_act_prev), dim=-1)),
            self.l2_ctrl_proj(torch.cat((h1_filt, e_act), dim=-1)),
            self.l2_obs_proj(torch.cat((h1_filt, e_obs), dim=-1)),
            obs_mask,
        )
        return {
            "logits": self.readout(torch.cat((h1_pred, h2_pred), dim=-1)),
            "state_repr": torch.cat((h1_filt, h2_filt), dim=-1),
            "native_entropy": 0.5 * (ent1 + ent2),
        }


class Veto1cSoftGRUMask(nn.Module):
    """Fused cuDNN 2-layer nn.GRU + obs mask."""

    def __init__(self, vocab_size: int, n_actions: int, d_hidden: int = 82, embed_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.in_proj = nn.Linear(2 * embed_dim + 1, d_hidden)
        self.gru = nn.GRU(d_hidden, d_hidden, num_layers=2, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(d_hidden + embed_dim, d_hidden), nn.SiLU(), nn.Linear(d_hidden, vocab_size))

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = obs_ids.shape[0]
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        x = self.in_proj(torch.cat((e_obs, e_act_prev, obs_mask.unsqueeze(-1)), dim=-1))
        h, _ = self.gru(x)
        return {"logits": self.readout(torch.cat((h, e_act), dim=-1)), "state_repr": h}


class DreamerV3SerialGRUCellRSSM(nn.Module):
    """P0-4: True DreamerV3-style step-by-step serial GRUCell RSSM (autoregressive z_{t-1} feedback).

    Unlike fused nn.GRU, DreamerV3 RSSMs cannot fuse across time because each step samples/mixes
    posterior/prior stochastic state z_t fed back into step t+1. Used as the authentic serial WM
    wall-clock reference alongside fused cuDNN nn.GRU.
    """

    def __init__(self, vocab_size: int, n_actions: int, d_hidden: int = 164, embed_dim: int = 64, n_stoch: int = 32, n_cls: int = 8):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.d_hidden = d_hidden
        self.d_stoch = n_stoch * n_cls
        self.n_stoch = n_stoch
        self.n_cls = n_cls
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.in_proj = nn.Linear(self.d_stoch + embed_dim, d_hidden)
        self.cell1 = nn.GRUCell(d_hidden, d_hidden)
        self.cell2 = nn.GRUCell(d_hidden, d_hidden)
        self.prior_net = nn.Linear(d_hidden, self.d_stoch)
        self.post_net = nn.Linear(d_hidden + embed_dim, self.d_stoch)
        self.readout = nn.Sequential(nn.Linear(d_hidden + embed_dim, d_hidden), nn.SiLU(), nn.Linear(d_hidden, vocab_size))

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz, t_len = obs_ids.shape
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))

        h1 = torch.zeros((bsz, self.d_hidden), dtype=e_obs.dtype, device=e_obs.device)
        h2 = torch.zeros((bsz, self.d_hidden), dtype=e_obs.dtype, device=e_obs.device)
        z = torch.zeros((bsz, self.d_stoch), dtype=e_obs.dtype, device=e_obs.device)
        hs = []
        for t in range(t_len):
            inp = F.silu(self.in_proj(torch.cat((z, e_act_prev[:, t]), dim=-1)))
            h1 = self.cell1(inp, h1)
            h2 = self.cell2(h1, h2)
            p_logits = self.prior_net(h2).view(bsz, self.n_stoch, self.n_cls)
            q_logits = self.post_net(torch.cat((h2, e_obs[:, t]), dim=-1)).view(bsz, self.n_stoch, self.n_cls)
            m_t = obs_mask[:, t].view(bsz, 1, 1)
            z_probs = F.softmax(torch.where(m_t > 0.5, q_logits, p_logits), dim=-1)
            z = z_probs.reshape(bsz, self.d_stoch)
            hs.append(h2)
        h_all = torch.stack(hs, dim=1)
        return {"logits": self.readout(torch.cat((h_all, e_act), dim=-1)), "state_repr": h_all}


class S5ComplexLayer(nn.Module):
    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.log_neg_re = nn.Parameter(torch.linspace(-4.0, -0.5, d_state))
        self.imag = nn.Parameter(torch.linspace(0.0, math.pi, d_state))
        self.log_dt = nn.Parameter(torch.linspace(-2.5, -0.3, d_state))
        self.b_re = nn.Linear(d_model, d_state)
        self.b_im = nn.Linear(d_model, d_state)
        self.c_re = nn.Linear(d_state, d_model, bias=False)
        self.c_im = nn.Linear(d_state, d_model, bias=False)
        self.d_skip = nn.Linear(d_model, d_model)
        self.out_gate = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = x.shape
        u = self.norm(x)
        dt = torch.exp(self.log_dt).clamp(1e-3, 1.0)
        decay = torch.exp(-dt * torch.exp(self.log_neg_re))
        angle = dt * self.imag
        a_c = torch.complex(
            (decay * torch.cos(angle)).view(1, 1, self.d_state).expand(bsz, t_len, -1),
            (decay * torch.sin(angle)).view(1, 1, self.d_state).expand(bsz, t_len, -1),
        )
        b_c = torch.complex(self.b_re(u) * dt, self.b_im(u) * dt)
        h_c = blelloch_affine_scan(a_c, b_c)
        y = self.c_re(h_c.real) - self.c_im(h_c.imag) + self.d_skip(u)
        return x + F.silu(y) * torch.sigmoid(self.out_gate(u))


class Veto1dDiagSSMS5Mask(nn.Module):
    def __init__(self, vocab_size: int, n_actions: int, d_model: int = 80, d_state: int = 80, embed_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.in_proj = nn.Linear(2 * embed_dim + 1, d_model)
        self.layer1 = S5ComplexLayer(d_model, d_state)
        self.layer2 = S5ComplexLayer(d_model, d_state)
        self.readout = nn.Sequential(nn.Linear(d_model + embed_dim, d_model), nn.SiLU(), nn.Linear(d_model, vocab_size))

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = obs_ids.shape[0]
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        h = self.layer2(self.layer1(self.in_proj(torch.cat((e_obs, e_act_prev, obs_mask.unsqueeze(-1)), dim=-1))))
        return {"logits": self.readout(torch.cat((h, e_act), dim=-1)), "state_repr": h}


class MinGRULayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.to_zh = nn.Linear(d_model, 2 * d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        z_raw, h_tilde = self.to_zh(u).chunk(2, dim=-1)
        z = torch.sigmoid(z_raw)
        return x + self.ffn(blelloch_affine_scan(1.0 - z, z * h_tilde))


class Veto1eMinGRUMask(nn.Module):
    def __init__(self, vocab_size: int, n_actions: int, d_model: int = 92, embed_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.in_proj = nn.Linear(2 * embed_dim + 1, d_model)
        self.layer1 = MinGRULayer(d_model)
        self.layer2 = MinGRULayer(d_model)
        self.readout = nn.Sequential(nn.Linear(d_model + embed_dim, d_model), nn.SiLU(), nn.Linear(d_model, vocab_size))

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = obs_ids.shape[0]
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        h = self.layer2(self.layer1(self.in_proj(torch.cat((e_obs, e_act_prev, obs_mask.unsqueeze(-1)), dim=-1))))
        return {"logits": self.readout(torch.cat((h, e_act), dim=-1)), "state_repr": h}


class PDSSMLayer(nn.Module):
    def __init__(self, ctrl_dim: int, obs_dim: int, n_groups: int = 16, n_states: int = 8):
        super().__init__()
        self.n_groups = n_groups
        self.n_states = n_states
        self.n_bases = 5
        self.route_logits = nn.Parameter(torch.randn(n_groups, self.n_bases, n_states, n_states) * 0.8)
        self.ctrl_to_sel = nn.Linear(ctrl_dim, n_groups * self.n_bases)
        self.ctrl_to_diag = nn.Linear(ctrl_dim, n_groups * n_states)
        self.obs_to_b = nn.Linear(obs_dim + ctrl_dim + 1, n_groups * n_states)
        self.norm = nn.LayerNorm(n_groups * n_states)

    def _get_hard_column_onehot(self, logits: torch.Tensor) -> torch.Tensor:
        soft = F.softmax(logits / 0.3, dim=-2)
        hard = torch.zeros_like(soft).scatter_(-2, soft.argmax(dim=-2, keepdim=True), 1.0)
        return hard - soft.detach() + soft

    def forward(self, ctrl_prev_seq: torch.Tensor, obs_seq: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = obs_seq.shape
        sel_soft = F.softmax(self.ctrl_to_sel(ctrl_prev_seq).view(bsz, t_len, self.n_groups, self.n_bases), dim=-1)
        sel_hard = torch.zeros_like(sel_soft).scatter_(-1, sel_soft.argmax(dim=-1, keepdim=True), 1.0)
        sel = sel_hard - sel_soft.detach() + sel_soft
        p_t = torch.einsum("btgr,grij->btgij", sel, self._get_hard_column_onehot(self.route_logits))
        d_t = torch.tanh(self.ctrl_to_diag(ctrl_prev_seq)).view(bsz, t_len, self.n_groups, self.n_states)
        m_t = p_t * d_t.unsqueeze(-2)
        m_t = torch.cat(
            (torch.zeros((bsz, 1, self.n_groups, self.n_states, self.n_states), dtype=m_t.dtype, device=m_t.device), m_t[:, 1:]),
            dim=1,
        )
        v_t = self.obs_to_b(torch.cat((obs_seq, ctrl_prev_seq, obs_mask.unsqueeze(-1)), dim=-1)).view(
            bsz, t_len, self.n_groups, self.n_states
        )
        return self.norm(blelloch_mat_affine_scan(m_t, v_t).reshape(bsz, t_len, self.n_groups * self.n_states))


class Veto1fPDSSMMask(nn.Module):
    def __init__(self, vocab_size: int, n_actions: int, n_groups: int = 16, n_states: int = 8, embed_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.d_state = n_groups * n_states
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.layer1 = PDSSMLayer(embed_dim, embed_dim, n_groups, n_states)
        self.l2_ctrl_proj = nn.Sequential(nn.Linear(self.d_state + embed_dim, embed_dim), nn.SiLU())
        self.l2_obs_proj = nn.Sequential(nn.Linear(self.d_state + embed_dim, embed_dim), nn.SiLU())
        self.layer2 = PDSSMLayer(embed_dim, embed_dim, n_groups, n_states)
        self.readout = nn.Sequential(
            nn.Linear(2 * self.d_state + embed_dim, self.d_state), nn.SiLU(), nn.Linear(self.d_state, vocab_size)
        )

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = obs_ids.shape[0]
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        h1 = self.layer1(e_act_prev, e_obs, obs_mask)
        zero_h = torch.zeros((bsz, 1, self.d_state), dtype=h1.dtype, device=h1.device)
        h1_prev = torch.cat((zero_h, h1[:, :-1]), dim=1)
        h2 = self.layer2(
            self.l2_ctrl_proj(torch.cat((h1_prev, e_act_prev), dim=-1)),
            self.l2_obs_proj(torch.cat((h1, e_obs), dim=-1)),
            obs_mask,
        )
        return {"logits": self.readout(torch.cat((h1, h2, e_act), dim=-1)), "state_repr": torch.cat((h1, h2), dim=-1)}


class GatedDeltaNetLayer(nn.Module):
    """P0-4: Modern SSM Steelman — Gated DeltaNet (ICLR 2025, arXiv:2412.06464) via parallel Blelloch scan.

    State S_t in R^{G x K x K}: S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,
    output o_t = S_t q_t. Uses exact Householder-like rank-1 erasure + gated exponential decay.
    """

    def __init__(self, d_model: int, n_groups: int = 12, k_dim: int = 8):
        super().__init__()
        self.n_groups = n_groups
        self.k_dim = k_dim
        self.d_inner = n_groups * k_dim
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * self.d_inner)
        self.ab_gate = nn.Linear(d_model, 2 * n_groups)
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.register_buffer("eye_k", torch.eye(k_dim, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = x.shape
        u = self.norm(x)
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = F.normalize(q.view(bsz, t_len, self.n_groups, self.k_dim), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.view(bsz, t_len, self.n_groups, self.k_dim), p=2, dim=-1, eps=1e-6)
        v = v.view(bsz, t_len, self.n_groups, self.k_dim)

        a_raw, b_raw = self.ab_gate(u).chunk(2, dim=-1)
        alpha = torch.sigmoid(a_raw + 1.5).unsqueeze(-1).unsqueeze(-1)  # decay in (0, 1)
        beta = (2.0 * torch.sigmoid(b_raw)).unsqueeze(-1).unsqueeze(-1)  # Householder step in (0, 2)

        kk = k.unsqueeze(-1) * k.unsqueeze(-2)  # (B, T, G, K, K)
        vk = v.unsqueeze(-1) * k.unsqueeze(-2)
        a_mat = alpha * (self.eye_k.view(1, 1, 1, self.k_dim, self.k_dim) - beta * kk)
        b_mat = beta * vk
        s_all = blelloch_gated_deltanet_scan(a_mat, b_mat)  # (B, T, G, K, K)
        y = torch.matmul(s_all, q.unsqueeze(-1)).squeeze(-1).reshape(bsz, t_len, self.d_inner)
        return x + self.out_proj(F.silu(y))


class Veto1hGatedDeltaNetMask(nn.Module):
    """P0-4: Parameter-matched L=2 Gated DeltaNet World Model + explicit obs mask."""

    def __init__(self, vocab_size: int, n_actions: int, d_model: int = 80, n_groups: int = 10, k_dim: int = 8, embed_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_actions = n_actions
        self.obs_embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.act_embed = nn.Embedding(n_actions + 1, embed_dim)
        self.in_proj = nn.Linear(2 * embed_dim + 1, d_model)
        self.layer1 = GatedDeltaNetLayer(d_model, n_groups=n_groups, k_dim=k_dim)
        self.layer2 = GatedDeltaNetLayer(d_model, n_groups=n_groups, k_dim=k_dim)
        self.readout = nn.Sequential(nn.Linear(d_model + embed_dim, d_model), nn.SiLU(), nn.Linear(d_model, vocab_size))

    def forward(self, obs_ids: torch.Tensor, act_ids: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = obs_ids.shape[0]
        masked_obs = torch.where(obs_mask > 0.5, obs_ids, torch.full_like(obs_ids, self.vocab_size))
        e_obs = self.obs_embed(masked_obs) * obs_mask.unsqueeze(-1)
        e_act = self.act_embed(act_ids)
        pad_a = torch.full((bsz, 1), self.n_actions, dtype=act_ids.dtype, device=act_ids.device)
        e_act_prev = self.act_embed(torch.cat((pad_a, act_ids[:, :-1]), dim=1))
        h = self.layer2(self.layer1(self.in_proj(torch.cat((e_obs, e_act_prev, obs_mask.unsqueeze(-1)), dim=-1))))
        return {"logits": self.readout(torch.cat((h, e_act), dim=-1)), "state_repr": h}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_phase0_model(
    arm_name: str,
    vocab_size: int,
    n_actions: int,
    n_groups: int = 16,
    n_states: int = 8,
    embed_dim: int = 64,
    use_chunked_scan: bool = True,
    chunk_size: int = 16,
) -> nn.Module:
    """Build parameter-matched Phase 0 v2 models (all P0-1..P0-5 patched)."""
    n_bases = max(6, min(12, n_actions + 2))
    d_tot = n_groups * n_states
    if arm_name in ("BayesScan_Full_L2", "Abl_NoSpanKL_L2", "Abl_NoFreeBits_L2"):
        return BayesScanWM(
            vocab_size, n_actions, n_groups, n_states, embed_dim,
            n_layers=2, n_bases_total=n_bases, beta_range=(-4.0, 2.0),
            eta_min=DEFAULT_ETA_MIN, use_custom_adjoint=True,
            use_chunked_scan=use_chunked_scan, chunk_size=chunk_size,
        )
    if arm_name == "Abl_SingleLayer_L1":
        return BayesScanWM(
            vocab_size, n_actions, n_groups=n_groups * 2, n_states=n_states, embed_dim=embed_dim,
            n_layers=1, n_bases_total=n_bases, beta_range=(-4.0, 2.0),
            eta_min=DEFAULT_ETA_MIN, use_custom_adjoint=True,
            use_chunked_scan=use_chunked_scan, chunk_size=chunk_size,
        )
    if arm_name == "Abl_SingleLayer_L1_K16":
        return BayesScanWM(
            vocab_size, n_actions, n_groups=n_groups, n_states=16, embed_dim=embed_dim,
            n_layers=1, n_bases_total=n_bases, beta_range=(-4.0, 2.0),
            eta_min=DEFAULT_ETA_MIN, use_custom_adjoint=True,
            use_chunked_scan=use_chunked_scan, chunk_size=chunk_size,
        )
    if arm_name == "Veto1a_UnconstrainedBlockSSM":
        return Veto1aUnconstrainedBlockSSM(
            vocab_size, n_actions, n_groups, n_states, embed_dim,
            n_bases_total=n_bases, beta_range=(-4.0, 2.0),
            use_chunked_scan=use_chunked_scan, chunk_size=chunk_size,
        )
    if arm_name == "Veto1b_KLA_GaussBayesSSM":
        return Veto1bKLAGaussBayesSSM(vocab_size, n_actions, d_state=int(round(d_tot * 0.50)), embed_dim=embed_dim)
    if arm_name == "Veto1c_SoftGRU_Mask":
        return Veto1cSoftGRUMask(vocab_size, n_actions, d_hidden=int(round(d_tot * 0.64)), embed_dim=embed_dim)
    if arm_name == "Veto1d_DiagSSM_S5_Mask":
        d_m = int(round(d_tot * 0.625))
        return Veto1dDiagSSMS5Mask(vocab_size, n_actions, d_model=d_m, d_state=d_m, embed_dim=embed_dim)
    if arm_name == "Veto1e_MinGRU_Mask":
        return Veto1eMinGRUMask(vocab_size, n_actions, d_model=int(round(d_tot * 0.72)), embed_dim=embed_dim)
    if arm_name == "Veto1f_PDSSM_Mask":
        return Veto1fPDSSMMask(vocab_size, n_actions, n_groups, n_states, embed_dim)
    if arm_name == "Veto1h_GatedDeltaNet_Mask":
        return Veto1hGatedDeltaNetMask(vocab_size, n_actions, d_model=int(round(d_tot * 0.72)), n_groups=12, k_dim=8, embed_dim=embed_dim)
    raise ValueError(f"Unknown arm_name: {arm_name}")
