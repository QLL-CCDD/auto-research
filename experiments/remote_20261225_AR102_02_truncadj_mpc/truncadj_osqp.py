#!/usr/bin/env python3
"""
TruncAdj-MPC: 2-Bit Active-Set Reverse-Sweep Adjoints for Truncated OSQP/ADMM QP & MPC Layers.

All differentiation arms share the EXACT SAME batched GPU Cholesky factorization and
exact same forward OSQP/ADMM arithmetic (strict float32 with allow_tf32=False for timing/memory/learning,
and float64 support for 1e-14 analytical exactness verification).

Arms implemented:
  1. unrolled_exact       : Exact PyTorch autograd unrolling through all K steps (O(K B (n+m)) float tape)
  2. sqrtk_checkpoint     : Exact PyTorch sqrt(K) gradient checkpointing (recomputes forward L L^T solves)
  3. custom_float_tape    : Hand-written reverse-sweep reusing L L^T, storing FP32 float tape v^(k) (4 B/constr/step)
  4. custom_bool_mask     : Hand-written reverse-sweep reusing L L^T, storing 2x bool masks (2 B/constr/step)
  5. truncadj_2bit        : OURS - Zero-float-tape 2-bit packed active-set reverse-sweep (0.25 B/constr/step)
  6. truncadj_softback    : Ablation - Exact hard forward projection + smooth boundary band in backward
  7. jfb_r                : Last-r float unrolling from detached K-r warm start (JFB-r, arXiv:2608.00217)
  8. ddn_kkt_implicit     : Converged reduced active-set KKT implicit differentiation at final iterate z^(K)
  9. altdiff_fp_ift       : Fixed-point OSQP implicit diff (Alt-Diff / Neumann-style) on frozen final mask m^(K)
 10. smoothed_turbompc    : Forward log-barrier smoothed ADMM (SmoothedTurboMPC-style, mu > 0) + IFT / exact grad
 11. straight_through     : Straight-Through / Stop-Grad projection (Pinet-style bypass of K-step loop)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class OSQPParams:
    K: int = 20
    sigma: float = 1e-4
    rho: float = 1.0
    alpha: float = 1.6
    eps_kkt: float = 1e-5


def _matvec_A(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute A @ x for shared A (m, n) or batched A (B, m, n), x (B, n) -> (B, m)."""
    if A.ndim == 2:
        return F.linear(x, A)  # x @ A.T
    return torch.bmm(A, x.unsqueeze(-1)).squeeze(-1)


def _matvec_AT(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Compute A^T @ v for shared A (m, n) or batched A (B, m, n), v (B, m) -> (B, n)."""
    if A.ndim == 2:
        return torch.mm(v, A)  # v @ A
    return torch.bmm(A.transpose(1, 2), v.unsqueeze(-1)).squeeze(-1)


def _chol_solve(L: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve (L L^T) x = rhs for shared L (n, n) or batched L (B, n, n), rhs (B, n) -> (B, n)."""
    if L.ndim == 2:
        return torch.cholesky_solve(rhs.transpose(0, 1), L, upper=False).transpose(0, 1)
    return torch.cholesky_solve(rhs.unsqueeze(-1), L, upper=False).squeeze(-1)


def factorize_osqp(
    P: torch.Tensor,
    A: torch.Tensor,
    sigma: float,
    rho: torch.Tensor,
) -> torch.Tensor:
    """Precompute Cholesky factor L of M = P + sigma*I + A^T diag(rho) A.
    Supports shared (n, n) / (m, n) or batched (B, n, n) / (B, m, n).
    rho: scalar tensor or (m,) tensor.
    """
    n = P.shape[-1]
    eye = torch.eye(n, dtype=P.dtype, device=P.device)
    if A.ndim == 2:
        # P: (n, n), A: (m, n)
        if rho.ndim == 0:
            At_rho_A = rho * (A.T @ A)
        else:
            At_rho_A = (A * rho.unsqueeze(-1)).T @ A
        M = P + sigma * eye + At_rho_A
        M = 0.5 * (M + M.T)
        return torch.linalg.cholesky(M)
    else:
        # P: (B, n, n), A: (B, m, n)
        if rho.ndim == 0:
            At_rho_A = rho * torch.bmm(A.transpose(1, 2), A)
        else:
            At_rho_A = torch.bmm(A.transpose(1, 2), A * rho.view(1, -1, 1))
        M = P + sigma * eye.unsqueeze(0) + At_rho_A
        M = 0.5 * (M + M.transpose(1, 2))
        return torch.linalg.cholesky(M)


def _normalize_rho(rho_in, m: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(rho_in, torch.Tensor):
        rho = rho_in.to(dtype=dtype, device=device)
    else:
        rho = torch.tensor(float(rho_in), dtype=dtype, device=device)
    if rho.ndim == 1:
        assert rho.shape[0] == m
        rho_b = rho.unsqueeze(0)
        inv_rho_b = (1.0 / rho).unsqueeze(0)
    else:
        rho_b = rho
        inv_rho_b = 1.0 / rho
    return rho_b, inv_rho_b


def _osqp_step_autograd(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    q: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    sigma: float,
    rho_b: torch.Tensor,
    inv_rho_b: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single exact OSQP/ADMM step with deterministic tie-breaking matching TruncAdj 2-bit mask."""
    rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
    x_new = _chol_solve(L, rhs)
    Ax = _matvec_A(A, x_new)
    z_tilde = alpha * Ax + (1.0 - alpha) * w
    v = z_tilde + y * inv_rho_b
    # Deterministic subgradient rule: v <= l -> l (code 1), v > l & v >= u -> u (code 2), else v (code 0).
    # Handles equality constraints l == u with exact dw/dv = 0!
    is_lower = v <= l
    is_upper = (~is_lower) & (v >= u)
    w_new = torch.where(is_lower, l, torch.where(is_upper, u, v))
    y_new = y + rho_b * (z_tilde - w_new)
    return x_new, w_new, y_new


def _init_states(q: torch.Tensor, l: torch.Tensor, x0=None, w0=None, y0=None):
    x = torch.zeros_like(q) if x0 is None else x0
    w = torch.zeros_like(l) if w0 is None else w0
    y = torch.zeros_like(l) if y0 is None else y0
    return x, w, y


# ---------------------------------------------------------------------------
# 1. Exact Unrolled Autograd
# ---------------------------------------------------------------------------
def solve_unrolled_exact(
    q: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    K: int,
    sigma: float = 1e-4,
    rho=1.0,
    alpha: float = 1.6,
    x0: Optional[torch.Tensor] = None,
    w0: Optional[torch.Tensor] = None,
    y0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    x, w, y = _init_states(q, l, x0, w0, y0)
    for _ in range(K):
        x, w, y = _osqp_step_autograd(x, w, y, q, l, u, A, L, sigma, rho_b, inv_rho_b, alpha)
    return x, w, y


# ---------------------------------------------------------------------------
# 2. Exact Unrolled + sqrt(K) Gradient Checkpointing
# ---------------------------------------------------------------------------
def solve_sqrtk_checkpoint(
    q: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    K: int,
    sigma: float = 1e-4,
    rho=1.0,
    alpha: float = 1.6,
    x0: Optional[torch.Tensor] = None,
    w0: Optional[torch.Tensor] = None,
    y0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    x, w, y = _init_states(q, l, x0, w0, y0)
    chunk = max(1, int(math.ceil(math.sqrt(K))))

    def run_chunk(x_c, w_c, y_c, q_c, l_c, u_c, n_steps: int):
        for _ in range(n_steps):
            x_c, w_c, y_c = _osqp_step_autograd(
                x_c, w_c, y_c, q_c, l_c, u_c, A, L, sigma, rho_b, inv_rho_b, alpha
            )
        return x_c, w_c, y_c

    rem = K
    while rem > 0:
        step_cnt = min(chunk, rem)
        x, w, y = checkpoint(
            run_chunk, x, w, y, q, l, u, step_cnt, use_reentrant=False
        )
        rem -= step_cnt
    return x, w, y


# ---------------------------------------------------------------------------
# 3. OURS: TruncAdj-2Bit (Zero-Float-Tape 2-Bit Packed Reverse Sweep)
# ---------------------------------------------------------------------------
class _TruncAdj2BitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, r_window, sigma, rho_b, inv_rho_b, alpha, x0, w0, y0):
        B, m = l.shape
        r_win = K if (r_window is None or r_window >= K) else int(r_window)
        start_rec = K - r_win
        n_chunks = (r_win + 3) // 4
        packed = torch.empty((n_chunks, B, m), dtype=torch.uint8, device=q.device)

        x, w, y = _init_states(q, l, x0, w0, y0)
        buf = None
        with torch.no_grad():
            for k in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b

                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)

                if k >= start_rec:
                    rk = k - start_rec
                    slot = rk & 3
                    code = is_lower.to(torch.uint8) | (is_upper.to(torch.uint8) << 1)
                    if slot == 0:
                        buf = code
                    else:
                        buf = buf | (code << (2 * slot))
                    if slot == 3 or rk == r_win - 1:
                        packed[rk >> 2] = buf

        ctx.save_for_backward(packed, A, L, rho_b, inv_rho_b)
        ctx.r_win = r_win
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        ctx.need_x0 = (x0 is not None) and ctx.needs_input_grad[11]
        ctx.need_w0 = (w0 is not None) and ctx.needs_input_grad[12]
        ctx.need_y0 = (y0 is not None) and ctx.needs_input_grad[13]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        packed, A, L, rho_b, inv_rho_b = ctx.saved_tensors
        r_win = ctx.r_win
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = packed.shape[1], packed.shape[2]
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        gx = torch.zeros((B, n), dtype=dtype, device=device) if gx is None else gx.clone()
        gw = torch.zeros((B, m), dtype=dtype, device=device) if gw is None else gw.clone()
        gy = torch.zeros((B, m), dtype=dtype, device=device) if gy is None else gy.clone()

        gq = torch.zeros((B, n), dtype=dtype, device=device) if ctx.need_q else None
        gl = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_l else None
        gu = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_u else None
        zero_m = torch.zeros((), dtype=dtype, device=device)

        with torch.no_grad():
            for rk in range(r_win - 1, -1, -1):
                slot = rk & 3
                code = (packed[rk >> 2] >> (2 * slot)) & 3
                w_eff = gw - rho_b * gy

                if gl is not None:
                    gl.add_(torch.where(code == 1, w_eff, zero_m))
                if gu is not None:
                    gu.add_(torch.where(code == 2, w_eff, zero_m))

                gv = torch.where(code == 0, w_eff, zero_m)
                gz_tilde = rho_b * gy + gv
                gy_mid = gy + inv_rho_b * gv

                gx_eff = gx + alpha * _matvec_AT(A, gz_tilde)
                s_bar = _chol_solve(L, gx_eff)

                if gq is not None:
                    gq.sub_(s_bar)

                gx = sigma * s_bar
                p = _matvec_A(A, s_bar)
                gw = (1.0 - alpha) * gz_tilde + rho_b * p
                gy = gy_mid - p

        gx0 = gx if ctx.need_x0 else None
        gw0 = gw if ctx.need_w0 else None
        gy0 = gy if ctx.need_y0 else None
        return gq, gl, gu, None, None, None, None, None, None, None, None, gx0, gw0, gy0


def solve_truncadj_2bit(
    q: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    K: int,
    sigma: float = 1e-4,
    rho=1.0,
    alpha: float = 1.6,
    r_window: Optional[int] = None,
    x0: Optional[torch.Tensor] = None,
    w0: Optional[torch.Tensor] = None,
    y0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _TruncAdj2BitFn.apply(q, l, u, A, L, K, r_window, sigma, rho_b, inv_rho_b, alpha, x0, w0, y0)


# ---------------------------------------------------------------------------
# 4a. POISON BASELINE #1a: Custom-Backward Float-Tape (reuses L L^T, saves FP32 v^(k))
# ---------------------------------------------------------------------------
class _CustomFloatTapeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha, full_state_tape):
        B, m = l.shape
        n = q.shape[1]
        v_tape = torch.empty((K, B, m), dtype=q.dtype, device=q.device)
        if full_state_tape:
            x_tape = torch.empty((K, B, n), dtype=q.dtype, device=q.device)
            w_tape = torch.empty((K, B, m), dtype=q.dtype, device=q.device)
            y_tape = torch.empty((K, B, m), dtype=q.dtype, device=q.device)
        else:
            x_tape = w_tape = y_tape = None

        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for k in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b
                v_tape[k] = v

                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)
                if full_state_tape:
                    x_tape[k] = x
                    w_tape[k] = w
                    y_tape[k] = y

        if full_state_tape:
            ctx.save_for_backward(v_tape, l, u, A, L, rho_b, inv_rho_b, x_tape, w_tape, y_tape)
        else:
            ctx.save_for_backward(v_tape, l, u, A, L, rho_b, inv_rho_b)
        ctx.K = K
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        saved = ctx.saved_tensors
        v_tape, l, u, A, L, rho_b, inv_rho_b = saved[:7]
        K = ctx.K
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = l.shape
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        gx = torch.zeros((B, n), dtype=dtype, device=device) if gx is None else gx.clone()
        gw = torch.zeros((B, m), dtype=dtype, device=device) if gw is None else gw.clone()
        gy = torch.zeros((B, m), dtype=dtype, device=device) if gy is None else gy.clone()

        gq = torch.zeros((B, n), dtype=dtype, device=device) if ctx.need_q else None
        gl = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_l else None
        gu = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_u else None
        zero_m = torch.zeros((), dtype=dtype, device=device)

        with torch.no_grad():
            for k in range(K - 1, -1, -1):
                v = v_tape[k]
                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                is_int = (~is_lower) & (~is_upper)
                w_eff = gw - rho_b * gy

                if gl is not None:
                    gl.add_(torch.where(is_lower, w_eff, zero_m))
                if gu is not None:
                    gu.add_(torch.where(is_upper, w_eff, zero_m))

                gv = torch.where(is_int, w_eff, zero_m)
                gz_tilde = rho_b * gy + gv
                gy_mid = gy + inv_rho_b * gv

                gx_eff = gx + alpha * _matvec_AT(A, gz_tilde)
                s_bar = _chol_solve(L, gx_eff)

                if gq is not None:
                    gq.sub_(s_bar)

                gx = sigma * s_bar
                p = _matvec_A(A, s_bar)
                gw = (1.0 - alpha) * gz_tilde + rho_b * p
                gy = gy_mid - p

        return gq, gl, gu, None, None, None, None, None, None, None, None


def solve_custom_float_tape(
    q, l, u, A, L, K, sigma=1e-4, rho=1.0, alpha=1.6, full_state_tape: bool = False
):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _CustomFloatTapeFn.apply(q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha, full_state_tape)


# ---------------------------------------------------------------------------
# 4b. POISON BASELINE #1b: Custom-Backward Bool-Mask (reuses L L^T, saves 2x bool masks)
# ---------------------------------------------------------------------------
class _CustomBoolMaskFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha):
        B, m = l.shape
        low_tape = torch.empty((K, B, m), dtype=torch.bool, device=q.device)
        upp_tape = torch.empty((K, B, m), dtype=torch.bool, device=q.device)

        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for k in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b

                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                low_tape[k] = is_lower
                upp_tape[k] = is_upper
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)

        ctx.save_for_backward(low_tape, upp_tape, A, L, rho_b, inv_rho_b)
        ctx.K = K
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        low_tape, upp_tape, A, L, rho_b, inv_rho_b = ctx.saved_tensors
        K = ctx.K
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = low_tape.shape[1], low_tape.shape[2]
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        gx = torch.zeros((B, n), dtype=dtype, device=device) if gx is None else gx.clone()
        gw = torch.zeros((B, m), dtype=dtype, device=device) if gw is None else gw.clone()
        gy = torch.zeros((B, m), dtype=dtype, device=device) if gy is None else gy.clone()

        gq = torch.zeros((B, n), dtype=dtype, device=device) if ctx.need_q else None
        gl = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_l else None
        gu = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_u else None
        zero_m = torch.zeros((), dtype=dtype, device=device)

        with torch.no_grad():
            for k in range(K - 1, -1, -1):
                is_lower = low_tape[k]
                is_upper = upp_tape[k]
                is_int = (~is_lower) & (~is_upper)
                w_eff = gw - rho_b * gy

                if gl is not None:
                    gl.add_(torch.where(is_lower, w_eff, zero_m))
                if gu is not None:
                    gu.add_(torch.where(is_upper, w_eff, zero_m))

                gv = torch.where(is_int, w_eff, zero_m)
                gz_tilde = rho_b * gy + gv
                gy_mid = gy + inv_rho_b * gv

                gx_eff = gx + alpha * _matvec_AT(A, gz_tilde)
                s_bar = _chol_solve(L, gx_eff)

                if gq is not None:
                    gq.sub_(s_bar)

                gx = sigma * s_bar
                p = _matvec_A(A, s_bar)
                gw = (1.0 - alpha) * gz_tilde + rho_b * p
                gy = gy_mid - p

        return gq, gl, gu, None, None, None, None, None, None, None


def solve_custom_bool_mask(q, l, u, A, L, K, sigma=1e-4, rho=1.0, alpha=1.6):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _CustomBoolMaskFn.apply(q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha)


# ---------------------------------------------------------------------------
# 4c. DE-CONFOUNDING KILLER BASELINE: Veto1f_HandWritten_uint8
#     Identical hand-written cached-L reverse sweep, storing 1 uint8 byte/constr/step
#     with ZERO 2-bit bit-packing/unpacking overhead!
# ---------------------------------------------------------------------------
class _HandWrittenUint8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha):
        B, m = l.shape
        code_tape = torch.empty((K, B, m), dtype=torch.uint8, device=q.device)

        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for k in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b

                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                code_tape[k] = is_lower.to(torch.uint8) | (is_upper.to(torch.uint8) << 1)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)

        ctx.save_for_backward(code_tape, A, L, rho_b, inv_rho_b)
        ctx.K = K
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        code_tape, A, L, rho_b, inv_rho_b = ctx.saved_tensors
        K = ctx.K
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = code_tape.shape[1], code_tape.shape[2]
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        gx = torch.zeros((B, n), dtype=dtype, device=device) if gx is None else gx.clone()
        gw = torch.zeros((B, m), dtype=dtype, device=device) if gw is None else gw.clone()
        gy = torch.zeros((B, m), dtype=dtype, device=device) if gy is None else gy.clone()

        gq = torch.zeros((B, n), dtype=dtype, device=device) if ctx.need_q else None
        gl = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_l else None
        gu = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_u else None
        zero_m = torch.zeros((), dtype=dtype, device=device)

        with torch.no_grad():
            for k in range(K - 1, -1, -1):
                code = code_tape[k]
                w_eff = gw - rho_b * gy

                if gl is not None:
                    gl.add_(torch.where(code == 1, w_eff, zero_m))
                if gu is not None:
                    gu.add_(torch.where(code == 2, w_eff, zero_m))

                gv = torch.where(code == 0, w_eff, zero_m)
                gz_tilde = rho_b * gy + gv
                gy_mid = gy + inv_rho_b * gv

                gx_eff = gx + alpha * _matvec_AT(A, gz_tilde)
                s_bar = _chol_solve(L, gx_eff)

                if gq is not None:
                    gq.sub_(s_bar)

                gx = sigma * s_bar
                p = _matvec_A(A, s_bar)
                gw = (1.0 - alpha) * gz_tilde + rho_b * p
                gy = gy_mid - p

        return gq, gl, gu, None, None, None, None, None, None, None


def solve_handwritten_uint8(q, l, u, A, L, K, sigma=1e-4, rho=1.0, alpha=1.6):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _HandWrittenUint8Fn.apply(q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha)


# ---------------------------------------------------------------------------
# 4d. MODERN BASELINE: BPQP (NeurIPS 2024, arXiv:2411.19285)
#     Decoupled auxiliary sensitivity QP solved via ADMM reusing the SAME cached Cholesky L!
#     Zero tape memory (O(1) vs K), zero O((n+m)^3) dense KKT factorization!
# ---------------------------------------------------------------------------
class _BPQPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, K_bpqp, sigma, rho_b, inv_rho_b, alpha):
        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for _ in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b
                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)
        ctx.save_for_backward(is_lower, is_upper, A, L, rho_b, inv_rho_b)
        ctx.K_bpqp = K_bpqp
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        """BPQP auxiliary QP:
          min_d  0.5 d^T P d - gx^T d   s.t.  (A d)_i = 0 for i in active_set(K), free otherwise.
        Solved with K_bpqp OSQP iterations reusing the exact same forward Cholesky factor L!
        Primal solution d* gives grad_q = -d*; dual solution lam* gives grad_l, grad_u on active rows.
        """
        is_lower, is_upper, A, L, rho_b, inv_rho_b = ctx.saved_tensors
        K_bpqp = ctx.K_bpqp
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = is_lower.shape
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        if gx is None:
            gx = torch.zeros((B, n), dtype=dtype, device=device)
        is_active = is_lower | is_upper
        if gw is not None:
            gx = gx + _matvec_AT(A, torch.where(~is_active, gw, torch.zeros_like(gw)))

        q_aux = -gx
        d = torch.zeros((B, n), dtype=dtype, device=device)
        w_aux = torch.zeros((B, m), dtype=dtype, device=device)
        lam = torch.zeros((B, m), dtype=dtype, device=device)
        zero_m = torch.zeros((), dtype=dtype, device=device)

        with torch.no_grad():
            for _ in range(K_bpqp):
                rhs = -q_aux + sigma * d + _matvec_AT(A, rho_b * w_aux - lam)
                d = _chol_solve(L, rhs)
                Ad = _matvec_A(A, d)
                z_tilde = alpha * Ad + (1.0 - alpha) * w_aux
                v = z_tilde + lam * inv_rho_b
                # Projection onto {w_i = 0 if active, free otherwise}
                w_aux = torch.where(is_active, zero_m, v)
                lam = lam + rho_b * (z_tilde - w_aux)

        gq = -d if ctx.need_q else None
        # KKT sign: P d + A^T lam = gx, A_act d = 0 -> s_nu = lam
        gl = None
        gu = None
        if ctx.need_l:
            gl = torch.where(is_lower, lam, zero_m)
            if gw is not None:
                gl = gl + torch.where(is_lower, gw, zero_m)
        if ctx.need_u:
            gu = torch.where(is_upper, lam, zero_m)
            if gw is not None:
                gu = gu + torch.where(is_upper, gw, zero_m)
        return gq, gl, gu, None, None, None, None, None, None, None, None


def solve_bpqp(q, l, u, A, L, K, K_bpqp=None, sigma=1e-4, rho=1.0, alpha=1.6):
    if K_bpqp is None:
        K_bpqp = K
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _BPQPFn.apply(q, l, u, A, L, K, K_bpqp, sigma, rho_b, inv_rho_b, alpha)


# ---------------------------------------------------------------------------
# 4e. Veto1h_SPO+: Convex SPO+ Surrogate Loss (Elmachtoub & Grigas 2022)
#     Zero backward solver passes! Uses one forward OSQP solve on (2*q_hat - q_true).
# ---------------------------------------------------------------------------
class _SPOPlusLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_hat, q_true, z_star, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha):
        with torch.no_grad():
            q_spo = 2.0 * q_hat - q_true
            x_spo, _, _ = _init_states(q_spo, l)
            w_spo = torch.zeros_like(l)
            y_spo = torch.zeros_like(l)
            for _ in range(K):
                rhs = -q_spo + sigma * x_spo + _matvec_AT(A, rho_b * w_spo - y_spo)
                x_spo = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x_spo)
                z_tilde = alpha * Ax + (1.0 - alpha) * w_spo
                v = z_tilde + y_spo * inv_rho_b
                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w_spo = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y_spo = y_spo + rho_b * (z_tilde - w_spo)
            # Surrogate value (for logging): -(2*q_hat - q_true)^T x_spo + 2*q_hat^T z_star - q_true^T z_star
            loss_vec = -(q_spo * x_spo).sum(dim=-1) + (q_spo * z_star).sum(dim=-1)
        ctx.save_for_backward(z_star, x_spo)
        return loss_vec.mean()

    @staticmethod
    def backward(ctx, grad_out):
        z_star, x_spo = ctx.saved_tensors
        B = z_star.shape[0]
        # Exact SPO+ subgradient wrt q_hat: 2 * (z_star - x_spo) / B
        gq = grad_out * (2.0 / B) * (z_star - x_spo)
        return gq, None, None, None, None, None, None, None, None, None, None, None


def spo_plus_loss(q_hat, q_true, z_star, l, u, A, L, K, sigma=1e-4, rho=1.0, alpha=1.6):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q_hat.dtype, q_hat.device)
    return _SPOPlusLossFn.apply(q_hat, q_true, z_star, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha)


# ---------------------------------------------------------------------------
# 5. JFB-r: Detached K-r steps + Exact Float Unrolling of final r steps
# ---------------------------------------------------------------------------
def solve_jfb_r(
    q: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    K: int,
    r: int = 5,
    sigma: float = 1e-4,
    rho=1.0,
    alpha: float = 1.6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    r_eff = min(max(1, int(r)), K)
    n_det = K - r_eff
    x, w, y = _init_states(q, l)
    if n_det > 0:
        with torch.no_grad():
            for _ in range(n_det):
                x, w, y = _osqp_step_autograd(x, w, y, q, l, u, A, L, sigma, rho_b, inv_rho_b, alpha)
        x, w, y = x.detach(), w.detach(), y.detach()
    for _ in range(r_eff):
        x, w, y = _osqp_step_autograd(x, w, y, q, l, u, A, L, sigma, rho_b, inv_rho_b, alpha)
    return x, w, y


# ---------------------------------------------------------------------------
# 6a. DDN / OptNet / dQP Converged Active-Set KKT Implicit Differentiation
# ---------------------------------------------------------------------------
class _DDNKKTImplicitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, P, A, L, K, sigma, rho_b, inv_rho_b, alpha, eps_kkt):
        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for _ in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b
                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)
        ctx.save_for_backward(is_lower, is_upper, P, A)
        ctx.eps_kkt = eps_kkt
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        is_lower, is_upper, P, A = ctx.saved_tensors
        B, m = is_lower.shape
        n = P.shape[-1]
        dtype, device = P.dtype, P.device
        eps = ctx.eps_kkt

        if gx is None:
            gx = torch.zeros((B, n), dtype=dtype, device=device)
        # If loss also depends on w, propagate through w = A x on interior / bounds on active
        if gw is not None:
            is_int = (~is_lower) & (~is_upper)
            gx = gx + _matvec_AT(A, torch.where(is_int, gw, torch.zeros_like(gw)))

        active = (is_lower | is_upper).to(dtype)  # (B, m)
        P_b = P.unsqueeze(0).expand(B, n, n) if P.ndim == 2 else P
        A_b = A.unsqueeze(0).expand(B, m, n) if A.ndim == 2 else A

        # Build batched symmetric saddle-point KKT system:
        # [ P + eps I,         A^T diag(d)            ] [ s_x  ]   [ gx ]
        # [ diag(d) A,  -diag(1-d) - eps diag(d)      ] [ s_nu ] = [  0 ]
        Kmat = torch.zeros((B, n + m, n + m), dtype=dtype, device=device)
        idx_n = torch.arange(n, device=device)
        idx_m = torch.arange(m, device=device)
        Kmat[:, :n, :n] = P_b
        Kmat[:, idx_n, idx_n] += eps
        A_act = A_b * active.unsqueeze(-1)
        Kmat[:, n:, :n] = A_act
        Kmat[:, :n, n:] = A_act.transpose(1, 2)
        diag_bot = -(1.0 - active) - eps * active
        Kmat[:, n + idx_m, n + idx_m] = diag_bot

        rhs = torch.zeros((B, n + m, 1), dtype=dtype, device=device)
        rhs[:, :n, 0] = gx

        sol = torch.linalg.solve(Kmat, rhs).squeeze(-1)
        s_x = sol[:, :n]
        s_nu = sol[:, n:]

        gq = -s_x if ctx.need_q else None
        gl = None
        gu = None
        if ctx.need_l:
            gl = torch.where(is_lower, s_nu, torch.zeros_like(s_nu))
            if gw is not None:
                gl = gl + torch.where(is_lower, gw, torch.zeros_like(gw))
        if ctx.need_u:
            gu = torch.where(is_upper, s_nu, torch.zeros_like(s_nu))
            if gw is not None:
                gu = gu + torch.where(is_upper, gw, torch.zeros_like(gw))

        return gq, gl, gu, None, None, None, None, None, None, None, None, None


def solve_ddn_kkt_implicit(
    q, l, u, P, A, L, K, sigma=1e-4, rho=1.0, alpha=1.6, eps_kkt=1e-5
):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _DDNKKTImplicitFn.apply(q, l, u, P, A, L, K, sigma, rho_b, inv_rho_b, alpha, eps_kkt)


# ---------------------------------------------------------------------------
# 6b. Alt-Diff / Fixed-Point OSQP IFT (frozen final mask m^(K), K_ift adjoint steps)
# ---------------------------------------------------------------------------
class _AltDiffFixedPointIFTFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, K_ift, sigma, rho_b, inv_rho_b, alpha):
        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for _ in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b
                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)
        ctx.save_for_backward(is_lower, is_upper, A, L, rho_b, inv_rho_b)
        ctx.K_ift = K_ift
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        """Frozen-active-set fixed-point adjoint (Alt-Diff / Neumann series for (I - J(m^K)^T)^{-1})."""
        is_lower, is_upper, A, L, rho_b, inv_rho_b = ctx.saved_tensors
        K_ift = ctx.K_ift
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = is_lower.shape
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        gx = torch.zeros((B, n), dtype=dtype, device=device) if gx is None else gx.clone()
        gw = torch.zeros((B, m), dtype=dtype, device=device) if gw is None else gw.clone()
        gy = torch.zeros((B, m), dtype=dtype, device=device) if gy is None else gy.clone()

        gq = torch.zeros((B, n), dtype=dtype, device=device) if ctx.need_q else None
        gl = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_l else None
        gu = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_u else None
        zero_m = torch.zeros((), dtype=dtype, device=device)
        is_int = (~is_lower) & (~is_upper)

        with torch.no_grad():
            for _ in range(K_ift):
                w_eff = gw - rho_b * gy
                if gl is not None:
                    gl.add_(torch.where(is_lower, w_eff, zero_m))
                if gu is not None:
                    gu.add_(torch.where(is_upper, w_eff, zero_m))
                gv = torch.where(is_int, w_eff, zero_m)
                gz_tilde = rho_b * gy + gv
                gy_mid = gy + inv_rho_b * gv

                gx_eff = gx + alpha * _matvec_AT(A, gz_tilde)
                s_bar = _chol_solve(L, gx_eff)

                if gq is not None:
                    gq.sub_(s_bar)

                gx = sigma * s_bar
                p = _matvec_A(A, s_bar)
                gw = (1.0 - alpha) * gz_tilde + rho_b * p
                gy = gy_mid - p

        return gq, gl, gu, None, None, None, None, None, None, None, None


def solve_altdiff_fp_ift(q, l, u, A, L, K, K_ift=None, sigma=1e-4, rho=1.0, alpha=1.6):
    if K_ift is None:
        K_ift = max(K, 80)
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _AltDiffFixedPointIFTFn.apply(q, l, u, A, L, K, K_ift, sigma, rho_b, inv_rho_b, alpha)


# ---------------------------------------------------------------------------
# 7. SmoothedTurboMPC-style Forward Log-Barrier ADMM (mu > 0)
# ---------------------------------------------------------------------------
def _log_barrier_prox_box(
    v: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    rho_b: torch.Tensor,
    mu: float,
    n_newton: int = 8,
) -> torch.Tensor:
    """Exact proximal operator of box log-barrier:
      argmin_{l < w < u} 0.5*rho*(w - v)^2 - mu*log(w - l) - mu*log(u - w)
    For equality constraints (u - l <= 1e-7), preserves exact w = l.
    For inequality constraints (u - l > 1e-7), safeguarded Newton converges to machine precision.
    """
    span = u - l
    is_eq = span <= 1e-7
    safe_span = torch.where(is_eq, torch.ones_like(span), span)
    eps_margin = torch.clamp(safe_span * 1e-4, max=1e-4)
    lo_safe = l + eps_margin
    hi_safe = u - eps_margin

    # Warm initialization strictly inside (l, u)
    w = torch.clamp(v, min=lo_safe, max=hi_safe)
    # If very close to boundary, pull slightly inward using 1-sided analytic formula
    inv_rho_mu = mu / rho_b
    for _ in range(n_newton):
        dl = torch.clamp(w - l, min=1e-9)
        du = torch.clamp(u - w, min=1e-9)
        # g(w) = rho*(w - v) - mu/dl + mu/du = 0
        g = rho_b * (w - v) - mu / dl + mu / du
        gp = rho_b + mu / (dl * dl) + mu / (du * du)
        step = g / gp
        w_next = w - step
        # Fraction-to-the-boundary safeguard to keep strictly inside (l, u)
        w_next = torch.where(w_next <= l, 0.5 * (w + l), w_next)
        w_next = torch.where(w_next >= u, 0.5 * (w + u), w_next)
        w = w_next
    return torch.where(is_eq, l, w)


class _SmoothedLogBarrierProxFn(torch.autograd.Function):
    """Exact IFT through the scalar log-barrier proximal operator (for exact smoothed unrolling / backward)."""
    @staticmethod
    def forward(ctx, v, l, u, rho_b, mu):
        with torch.no_grad():
            w = _log_barrier_prox_box(v, l, u, rho_b, mu)
        ctx.save_for_backward(w, l, u, rho_b)
        ctx.mu = mu
        return w

    @staticmethod
    def backward(ctx, gw):
        w, l, u, rho_b = ctx.saved_tensors
        mu = ctx.mu
        is_eq = (u - l) <= 1e-7
        dl = torch.clamp(w - l, min=1e-9)
        du = torch.clamp(u - w, min=1e-9)
        c_l = mu / (dl * dl)
        c_u = mu / (du * du)
        denom = rho_b + c_l + c_u
        dw_dv = torch.where(is_eq, torch.zeros_like(denom), rho_b / denom)
        dw_dl = torch.where(is_eq, torch.ones_like(denom), c_l / denom)
        dw_du = torch.where(is_eq, torch.zeros_like(denom), c_u / denom)
        gv = gw * dw_dv if ctx.needs_input_grad[0] else None
        gl = gw * dw_dl if ctx.needs_input_grad[1] else None
        gu = gw * dw_du if ctx.needs_input_grad[2] else None
        return gv, gl, gu, None, None


class _SmoothedTurboMPCImplicitFn(torch.autograd.Function):
    """SmoothedTurboMPC-style: forward log-barrier ADMM + converged smoothed KKT implicit differentiation."""
    @staticmethod
    def forward(ctx, q, l, u, P, A, L, K, mu, sigma, rho_b, inv_rho_b, alpha, eps_kkt):
        x, w, y = _init_states(q, l)
        with torch.no_grad():
            for _ in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b
                w = _log_barrier_prox_box(v, l, u, rho_b, mu)
                y = y + rho_b * (z_tilde - w)
        ctx.save_for_backward(w, l, u, P, A)
        ctx.mu = mu
        ctx.eps_kkt = eps_kkt
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        w, l, u, P, A = ctx.saved_tensors
        mu = ctx.mu
        eps = ctx.eps_kkt
        B, m = w.shape
        n = P.shape[-1]
        dtype, device = P.dtype, P.device

        if gx is None:
            gx = torch.zeros((B, n), dtype=dtype, device=device)
        if gw is not None:
            gx = gx + _matvec_AT(A, gw)

        is_eq = (u - l) <= 1e-7
        dl = torch.clamp(w - l, min=1e-7)
        du = torch.clamp(u - w, min=1e-7)
        # Barrier Hessian wrt w: H_b = mu*(1/dl^2 + 1/du^2) for ineq; exact eq handled via KKT multiplier
        H_b = mu * (1.0 / (dl * dl) + 1.0 / (du * du))
        H_b = torch.clamp(H_b, max=1e6)

        P_b = P.unsqueeze(0).expand(B, n, n) if P.ndim == 2 else P
        A_b = A.unsqueeze(0).expand(B, m, n) if A.ndim == 2 else A

        # Combine smoothed inequality barrier Hessian H_b into P_eff = P + A_ineq^T H_b A_ineq,
        # and keep exact equality constraints as saddle-point rows!
        ineq_w = torch.where(is_eq, torch.zeros_like(H_b), H_b)
        P_eff = P_b + torch.bmm(A_b.transpose(1, 2), A_b * ineq_w.unsqueeze(-1))

        eq_mask = is_eq.to(dtype)
        Kmat = torch.zeros((B, n + m, n + m), dtype=dtype, device=device)
        idx_n = torch.arange(n, device=device)
        idx_m = torch.arange(m, device=device)
        Kmat[:, :n, :n] = P_eff
        Kmat[:, idx_n, idx_n] += eps
        A_eq = A_b * eq_mask.unsqueeze(-1)
        Kmat[:, n:, :n] = A_eq
        Kmat[:, :n, n:] = A_eq.transpose(1, 2)
        Kmat[:, n + idx_m, n + idx_m] = -(1.0 - eq_mask) - eps * eq_mask

        rhs = torch.zeros((B, n + m, 1), dtype=dtype, device=device)
        rhs[:, :n, 0] = gx
        sol = torch.linalg.solve(Kmat, rhs).squeeze(-1)
        s_x = sol[:, :n]
        s_nu = sol[:, n:]

        gq = -s_x if ctx.need_q else None
        # Sensitivity wrt l, u:
        # d/dw [ -mu/(w-l) + mu/(u-w) ] wrt l is -mu/(w-l)^2, wrt u is -mu/(u-w)^2
        As = _matvec_A(A, s_x)
        gl = None
        gu = None
        if ctx.need_l:
            gl_ineq = (mu / (dl * dl)) * As
            gl = torch.where(is_eq, s_nu, gl_ineq)
        if ctx.need_u:
            gu_ineq = (mu / (du * du)) * As
            gu = torch.where(is_eq, torch.zeros_like(s_nu), gu_ineq)
        return gq, gl, gu, None, None, None, None, None, None, None, None, None, None


def solve_smoothed_turbompc(
    q, l, u, P, A, L, K, mu=1e-2, sigma=1e-4, rho=1.0, alpha=1.6, eps_kkt=1e-5, unroll_backward: bool = False
):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    if not unroll_backward:
        return _SmoothedTurboMPCImplicitFn.apply(q, l, u, P, A, L, K, mu, sigma, rho_b, inv_rho_b, alpha, eps_kkt)
    x, w, y = _init_states(q, l)
    for _ in range(K):
        rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
        x = _chol_solve(L, rhs)
        Ax = _matvec_A(A, x)
        z_tilde = alpha * Ax + (1.0 - alpha) * w
        v = z_tilde + y * inv_rho_b
        w = _SmoothedLogBarrierProxFn.apply(v, l, u, rho_b, mu)
        y = y + rho_b * (z_tilde - w)
    return x, w, y


# ---------------------------------------------------------------------------
# 8. POISON BASELINE #2: Straight-Through / Stop-Grad Projection (Pinet-style)
# ---------------------------------------------------------------------------
def solve_straight_through(
    q: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    P: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    K: int,
    sigma: float = 1e-4,
    rho=1.0,
    alpha: float = 1.6,
    L_P: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward executes exact K-step OSQP; backward uses Straight-Through unconstrained QP step
    (skips K-step active-set coupling, Pinet/STE style).
    """
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    with torch.no_grad():
        x_k, w_k, y_k = _init_states(q, l)
        for _ in range(K):
            rhs = -q + sigma * x_k + _matvec_AT(A, rho_b * w_k - y_k)
            x_k = _chol_solve(L, rhs)
            Ax = _matvec_A(A, x_k)
            z_tilde = alpha * Ax + (1.0 - alpha) * w_k
            v = z_tilde + y_k * inv_rho_b
            is_lower = v <= l
            is_upper = (~is_lower) & (v >= u)
            w_k = torch.where(is_lower, l, torch.where(is_upper, u, v))
            y_k = y_k + rho_b * (z_tilde - w_k)

    # Differentiable surrogate bypassing K-step loop: unconstrained optimum x_unc = -(P + sigma I)^{-1} q
    if L_P is None:
        n = P.shape[-1]
        eye = torch.eye(n, dtype=P.dtype, device=P.device)
        P_reg = P + sigma * (eye if P.ndim == 2 else eye.unsqueeze(0))
        L_P = torch.linalg.cholesky(0.5 * (P_reg + P_reg.transpose(-2, -1)))
    x_unc = _chol_solve(L_P, -q)
    # Straight-through for x, plus direct active-bound pass-through for l, u on w
    x_out = x_unc + (x_k - x_unc).detach()
    w_surr = torch.where(is_lower, l, torch.where(is_upper, u, _matvec_A(A, x_unc)))
    w_out = w_surr + (w_k - w_surr).detach()
    return x_out, w_out, y_k


# ---------------------------------------------------------------------------
# 9. Ablation: TruncAdj-SoftBack (Exact hard forward, smooth boundary band in backward)
# ---------------------------------------------------------------------------
class _TruncAdjSoftBackFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha, band_eps):
        """Stores 4-bit quantized boundary indicator (still zero float tape):
        0: strictly interior, 1: strictly lower, 2: strictly upper,
        3: lower boundary band (half-weight interior/lower), 4: upper boundary band.
        Forward remains 100% exact unsmoothed hard box projection (zero forward barrier bias!).
        """
        B, m = l.shape
        n_chunks = (K + 1) // 2  # 4-bit per step -> 2 steps per byte
        packed = torch.empty((n_chunks, B, m), dtype=torch.uint8, device=q.device)

        x, w, y = _init_states(q, l)
        buf = None
        with torch.no_grad():
            for k in range(K):
                rhs = -q + sigma * x + _matvec_AT(A, rho_b * w - y)
                x = _chol_solve(L, rhs)
                Ax = _matvec_A(A, x)
                z_tilde = alpha * Ax + (1.0 - alpha) * w
                v = z_tilde + y * inv_rho_b

                is_eq = (u - l) <= 1e-7
                is_lower = v <= l
                is_upper = (~is_lower) & (v >= u)
                w = torch.where(is_lower, l, torch.where(is_upper, u, v))
                y = y + rho_b * (z_tilde - w)

                near_l = (~is_eq) & (torch.abs(v - l) < band_eps)
                near_u = (~is_eq) & (~near_l) & (torch.abs(v - u) < band_eps)
                code = torch.where(
                    near_l,
                    torch.tensor(3, dtype=torch.uint8, device=q.device),
                    torch.where(
                        near_u,
                        torch.tensor(4, dtype=torch.uint8, device=q.device),
                        is_lower.to(torch.uint8) | (is_upper.to(torch.uint8) << 1),
                    ),
                )
                slot = k & 1
                if slot == 0:
                    buf = code
                else:
                    buf = buf | (code << 4)
                if slot == 1 or k == K - 1:
                    packed[k >> 1] = buf

        ctx.save_for_backward(packed, A, L, rho_b, inv_rho_b)
        ctx.K = K
        ctx.sigma = sigma
        ctx.alpha = alpha
        ctx.need_q = ctx.needs_input_grad[0]
        ctx.need_l = ctx.needs_input_grad[1]
        ctx.need_u = ctx.needs_input_grad[2]
        return x, w, y

    @staticmethod
    def backward(ctx, gx, gw, gy):
        packed, A, L, rho_b, inv_rho_b = ctx.saved_tensors
        K = ctx.K
        sigma = ctx.sigma
        alpha = ctx.alpha

        B, m = packed.shape[1], packed.shape[2]
        n = L.shape[-1]
        dtype, device = L.dtype, L.device

        gx = torch.zeros((B, n), dtype=dtype, device=device) if gx is None else gx.clone()
        gw = torch.zeros((B, m), dtype=dtype, device=device) if gw is None else gw.clone()
        gy = torch.zeros((B, m), dtype=dtype, device=device) if gy is None else gy.clone()

        gq = torch.zeros((B, n), dtype=dtype, device=device) if ctx.need_q else None
        gl = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_l else None
        gu = torch.zeros((B, m), dtype=dtype, device=device) if ctx.need_u else None

        with torch.no_grad():
            for k in range(K - 1, -1, -1):
                slot = k & 1
                code = (packed[k >> 1] >> (4 * slot)) & 0xF
                w_eff = gw - rho_b * gy

                w_int = (code == 0).to(dtype) + 0.5 * ((code == 3) | (code == 4)).to(dtype)
                w_low = (code == 1).to(dtype) + 0.5 * (code == 3).to(dtype)
                w_upp = (code == 2).to(dtype) + 0.5 * (code == 4).to(dtype)

                if gl is not None:
                    gl.add_(w_eff * w_low)
                if gu is not None:
                    gu.add_(w_eff * w_upp)

                gv = w_eff * w_int
                gz_tilde = rho_b * gy + gv
                gy_mid = gy + inv_rho_b * gv

                gx_eff = gx + alpha * _matvec_AT(A, gz_tilde)
                s_bar = _chol_solve(L, gx_eff)

                if gq is not None:
                    gq.sub_(s_bar)

                gx = sigma * s_bar
                p = _matvec_A(A, s_bar)
                gw = (1.0 - alpha) * gz_tilde + rho_b * p
                gy = gy_mid - p

        return gq, gl, gu, None, None, None, None, None, None, None, None


def solve_truncadj_softback(q, l, u, A, L, K, sigma=1e-4, rho=1.0, alpha=1.6, band_eps=1e-2):
    rho_b, inv_rho_b = _normalize_rho(rho, l.shape[-1], q.dtype, q.device)
    return _TruncAdjSoftBackFn.apply(q, l, u, A, L, K, sigma, rho_b, inv_rho_b, alpha, band_eps)


# ---------------------------------------------------------------------------
# Diagnostics: Primal / Dual Feasibility & Optimality Gap
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_qp_diagnostics(
    x: torch.Tensor,
    P: torch.Tensor,
    q: torch.Tensor,
    A: torch.Tensor,
    l: torch.Tensor,
    u: torch.Tensor,
    x_star: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    feas_tol: float = 1e-4,
) -> dict:
    """Compute hard constraint violation, primal splitting residual ||Ax - w||_inf, and objective gap."""
    Ax = _matvec_A(A, x)
    viol_low = torch.clamp(l - Ax, min=0.0)
    viol_upp = torch.clamp(Ax - u, min=0.0)
    viol = torch.maximum(viol_low, viol_upp)
    per_sample_max_viol = viol.max(dim=-1).values
    max_viol = per_sample_max_viol.mean().item()
    worst_viol = per_sample_max_viol.max().item()
    mean_viol = viol.mean().item()
    viol_rate = (per_sample_max_viol > feas_tol).to(torch.float32).mean().item()

    if P.ndim == 2:
        Px = F.linear(x, P)
    else:
        Px = torch.bmm(P, x.unsqueeze(-1)).squeeze(-1)
    obj = 0.5 * (x * Px).sum(dim=-1) + (q * x).sum(dim=-1)

    out = {
        "max_constraint_viol": float(max_viol),
        "worst_constraint_viol": float(worst_viol),
        "mean_constraint_viol": float(mean_viol),
        "hard_viol_rate_gt_1e4": float(viol_rate),
        "mean_objective": float(obj.mean().item()),
    }
    if w is not None:
        split_res = (Ax - w).abs().max(dim=-1).values
        out["primal_split_res_inf_mean"] = float(split_res.mean().item())
        out["primal_split_res_inf_max"] = float(split_res.max().item())
    if x_star is not None:
        if P.ndim == 2:
            Px_s = F.linear(x_star, P)
        else:
            Px_s = torch.bmm(P, x_star.unsqueeze(-1)).squeeze(-1)
        obj_s = 0.5 * (x_star * Px_s).sum(dim=-1) + (q * x_star).sum(dim=-1)
        rel_gap = ((obj - obj_s).abs() / (obj_s.abs() + 1e-6)).mean().item()
        rel_x_err = (torch.norm(x - x_star, dim=-1) / (torch.norm(x_star, dim=-1) + 1e-8)).mean().item()
        out["rel_obj_gap"] = float(rel_gap)
        out["rel_primal_err"] = float(rel_x_err)
    return out
