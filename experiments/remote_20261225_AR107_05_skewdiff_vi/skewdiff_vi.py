"""
SkewDiff-VI: Matrix-Free Implicit Differentiation for Differentiable
Variational Inequalities and Minimax Game Equilibria.

Native A100 FP64 core library + Veto-1 steelman baselines (Veto-1a/1b/1c/1d).
Strictly zero traffic/MAPF/SLAM. All adjoint inner products, Givens QR,
Sherman-Morrison S_T^-1, and true unpreconditioned residual checks execute
in native torch.float64.
"""

from __future__ import annotations

import gzip
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

try:
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import cupyx.scipy.sparse.linalg as cspla
    HAS_CUPY = True
except Exception:
    HAS_CUPY = False


# =============================================================================
# 1. Product Polyhedral Constraint Geometry (Simplices & Boxes)
# =============================================================================

def project_simplex_batch(x: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto the probability simplex along dim=-1 (FP64)."""
    # Duchi et al. (2008) vectorized in FP64
    u, _ = torch.sort(x, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    cond = u - cssv / ind > 0
    rho = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    theta = cssv.gather(-1, rho - 1) / rho.to(x.dtype)
    return torch.clamp(x - theta, min=0.0)


@dataclass
class ActivePartition:
    """Active-set partition of z* for VI(C, F_tau)."""
    interior_mask: torch.Tensor        # strictly interior I
    strongly_active_mask: torch.Tensor # strongly active A_+
    weakly_active_mask: torch.Tensor   # weakly active A_0
    support_mask: torch.Tensor         # active face S (default: I; or I U A_0)
    duals: Optional[torch.Tensor] = None
    active_count: int = 0
    weakly_active_count: int = 0
    tangent_dim: int = 0


class ConstraintBase:
    """Abstract product constraint C with exact O(n) projection, P_T, and S_T^-1."""
    n: int

    def project(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def partition(
        self,
        z_star: torch.Tensor,
        f_val: torch.Tensor,
        eps_act: float = 1e-9,
        eps_dual: float = 1e-7,
        include_weakly_active: bool = False,
    ) -> ActivePartition:
        raise NotImplementedError

    def project_tangent(self, w: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        raise NotImplementedError

    def solve_S_T(self, y: torch.Tensor, diag_d: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        """Exact O(|I|) closed-form inverse (P_T diag(d) P_T)^+ y for y in T."""
        raise NotImplementedError

    def apply_S_T(self, x: torch.Tensor, diag_d: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        """Exact P_T (d * P_T x)."""
        xt = self.project_tangent(x, part)
        return self.project_tangent(diag_d * xt, part)

    def tangent_basis_matrix(self, part: ActivePartition) -> torch.Tensor:
        """Explicit orthonormal basis U_T (n x d_T) for small/medium direct LU tests."""
        raise NotImplementedError


class SimplexProductConstraint(ConstraintBase):
    """Product of N probability simplices Delta_k (total dim n = N * k)."""

    def __init__(self, num_players: int, num_actions: int):
        self.N = int(num_players)
        self.k = int(num_actions)
        self.n = self.N * self.k

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return project_simplex_batch(x.view(self.N, self.k)).reshape(self.n)

    def partition(
        self,
        z_star: torch.Tensor,
        f_val: torch.Tensor,
        eps_act: float = 1e-9,
        eps_dual: float = 1e-7,
        include_weakly_active: bool = False,
    ) -> ActivePartition:
        z = z_star.view(self.N, self.k)
        f = f_val.view(self.N, self.k)
        interior = z > eps_act
        # Weighted average multiplier over active support: exact because sum(z_i)=1
        mu = (f * z).sum(dim=-1, keepdim=True) / z.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        slack = f - mu
        strongly_active = (~interior) & (slack > eps_dual)
        weakly_active = (~interior) & (~strongly_active)
        support = (interior | weakly_active) if include_weakly_active else interior
        # Ensure every player has at least 1 support element
        empty_rows = support.sum(dim=-1) == 0
        if empty_rows.any():
            best_idx = z.argmax(dim=-1, keepdim=True)
            fallback = torch.zeros_like(support)
            fallback.scatter_(-1, best_idx, True)
            support = torch.where(empty_rows.unsqueeze(-1), fallback, support)

        cnt = support.sum(dim=-1)
        tangent_dim = int((cnt - 1).clamp(min=0).sum().item())
        return ActivePartition(
            interior_mask=interior.reshape(self.n),
            strongly_active_mask=strongly_active.reshape(self.n),
            weakly_active_mask=weakly_active.reshape(self.n),
            support_mask=support.reshape(self.n),
            duals=mu.reshape(self.N),
            active_count=int(support.sum().item()),
            weakly_active_count=int(weakly_active.sum().item()),
            tangent_dim=tangent_dim,
        )

    def project_tangent(self, w: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        w2 = w.view(self.N, self.k)
        mask = part.support_mask.view(self.N, self.k)
        wm = torch.where(mask, w2, 0.0)
        cnt = mask.sum(dim=-1, keepdim=True).to(w.dtype).clamp(min=1.0)
        mean = wm.sum(dim=-1, keepdim=True) / cnt
        out = torch.where(mask, wm - mean, 0.0)
        return out.reshape(self.n)

    def solve_S_T(self, y: torch.Tensor, diag_d: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        """
        Exact O(|I|) Sherman-Morrison formula on each simplex player i:
            (P_{T_i} D_i P_{T_i})^+ y_i = D_i^-1 y_i - (1^T D_i^-1 y_i / 1^T D_i^-1 1) D_i^-1 1
        """
        yt = self.project_tangent(y, part).view(self.N, self.k)
        d2 = diag_d.view(self.N, self.k)
        mask = part.support_mask.view(self.N, self.k)
        inv_d = torch.where(mask, 1.0 / d2, 0.0)
        w = inv_d * yt
        denom = inv_d.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        alpha = w.sum(dim=-1, keepdim=True) / denom
        u = torch.where(mask, w - alpha * inv_d, 0.0)
        return u.reshape(self.n)

    def tangent_basis_matrix(self, part: ActivePartition) -> torch.Tensor:
        """Build sparse/dense orthonormal basis U_T (n x d_T) via Helmert contrast per player."""
        mask = part.support_mask.view(self.N, self.k).cpu().numpy()
        rows, cols, vals = [], [], []
        col_offset = 0
        for i in range(self.N):
            idx = np.flatnonzero(mask[i])
            m = len(idx)
            if m <= 1:
                continue
            # Helmert orthonormal basis for {v in R^m : 1^T v = 0}
            for r in range(1, m):
                scale = 1.0 / math.sqrt(r * (r + 1))
                for t in range(r):
                    rows.append(i * self.k + int(idx[t]))
                    cols.append(col_offset)
                    vals.append(scale)
                rows.append(i * self.k + int(idx[r]))
                cols.append(col_offset)
                vals.append(-r * scale)
                col_offset += 1
        U_sp = sp.csc_matrix((vals, (rows, cols)), shape=(self.n, col_offset), dtype=np.float64)
        return U_sp


class BoxConstraint(ConstraintBase):
    """Box constraint [lb, ub]^n."""

    def __init__(self, lb: torch.Tensor, ub: torch.Tensor):
        self.lb = lb.to(torch.float64)
        self.ub = ub.to(torch.float64)
        self.n = int(self.lb.numel())

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=self.lb, max=self.ub)

    def partition(
        self,
        z_star: torch.Tensor,
        f_val: torch.Tensor,
        eps_act: float = 1e-9,
        eps_dual: float = 1e-7,
        include_weakly_active: bool = False,
    ) -> ActivePartition:
        at_lb = z_star <= self.lb + eps_act
        at_ub = z_star >= self.ub - eps_act
        interior = (~at_lb) & (~at_ub)
        strongly_active = (at_lb & (f_val > eps_dual)) | (at_ub & (f_val < -eps_dual))
        weakly_active = (~interior) & (~strongly_active)
        support = (interior | weakly_active) if include_weakly_active else interior
        return ActivePartition(
            interior_mask=interior,
            strongly_active_mask=strongly_active,
            weakly_active_mask=weakly_active,
            support_mask=support,
            duals=None,
            active_count=int(support.sum().item()),
            weakly_active_count=int(weakly_active.sum().item()),
            tangent_dim=int(support.sum().item()),
        )

    def project_tangent(self, w: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        return torch.where(part.support_mask, w, 0.0)

    def solve_S_T(self, y: torch.Tensor, diag_d: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        return torch.where(part.support_mask, y / diag_d, 0.0)

    def tangent_basis_matrix(self, part: ActivePartition):
        idx = np.flatnonzero(part.support_mask.cpu().numpy())
        m = len(idx)
        return sp.csc_matrix(
            (np.ones(m, dtype=np.float64), (idx, np.arange(m))),
            shape=(self.n, m),
            dtype=np.float64,
        )


class MixedProductConstraint(ConstraintBase):
    """Concatenation of heterogeneous ConstraintBase blocks (e.g., Simplex x Box)."""

    def __init__(self, blocks: List[ConstraintBase]):
        self.blocks = blocks
        self.offsets: List[Tuple[int, int]] = []
        off = 0
        for b in blocks:
            self.offsets.append((off, off + b.n))
            off += b.n
        self.n = off

    def project(self, x: torch.Tensor) -> torch.Tensor:
        parts = [b.project(x[s:e]) for b, (s, e) in zip(self.blocks, self.offsets)]
        return torch.cat(parts, dim=0)

    def partition(
        self,
        z_star: torch.Tensor,
        f_val: torch.Tensor,
        eps_act: float = 1e-9,
        eps_dual: float = 1e-7,
        include_weakly_active: bool = False,
    ) -> ActivePartition:
        sub_parts = [
            b.partition(z_star[s:e], f_val[s:e], eps_act, eps_dual, include_weakly_active)
            for b, (s, e) in zip(self.blocks, self.offsets)
        ]
        part = ActivePartition(
            interior_mask=torch.cat([p.interior_mask for p in sub_parts]),
            strongly_active_mask=torch.cat([p.strongly_active_mask for p in sub_parts]),
            weakly_active_mask=torch.cat([p.weakly_active_mask for p in sub_parts]),
            support_mask=torch.cat([p.support_mask for p in sub_parts]),
            duals=None,
            active_count=sum(p.active_count for p in sub_parts),
            weakly_active_count=sum(p.weakly_active_count for p in sub_parts),
            tangent_dim=sum(p.tangent_dim for p in sub_parts),
        )
        part._sub_parts = sub_parts  # type: ignore[attr-defined]
        return part

    def project_tangent(self, w: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        sub_parts = part._sub_parts  # type: ignore[attr-defined]
        return torch.cat(
            [b.project_tangent(w[s:e], sp_i) for b, (s, e), sp_i in zip(self.blocks, self.offsets, sub_parts)],
            dim=0,
        )

    def solve_S_T(self, y: torch.Tensor, diag_d: torch.Tensor, part: ActivePartition) -> torch.Tensor:
        sub_parts = part._sub_parts  # type: ignore[attr-defined]
        return torch.cat(
            [
                b.solve_S_T(y[s:e], diag_d[s:e], sp_i)
                for b, (s, e), sp_i in zip(self.blocks, self.offsets, sub_parts)
            ],
            dim=0,
        )

    def tangent_basis_matrix(self, part: ActivePartition):
        sub_parts = part._sub_parts  # type: ignore[attr-defined]
        mats = [b.tangent_basis_matrix(sp_i) for b, sp_i in zip(self.blocks, sub_parts)]
        return sp.block_diag(mats, format="csc")


# =============================================================================
# 2. Solver Result Container & Timing Utilities
# =============================================================================

@dataclass
class AdjointSolveResult:
    u: torch.Tensor
    converged: bool
    iters: int
    matvecs: int
    true_rel_res: float
    precond_rel_res: float
    wall_ms: float = 0.0
    solver_workspace_vram_mb: float = 0.0
    total_peak_vram_mb: float = 0.0
    extra: Dict = field(default_factory=dict)


def natural_residual(
    z: torch.Tensor,
    f_val: torch.Tensor,
    constraint: ConstraintBase,
    eta: float = 1.0,
) -> float:
    """Natural VI residual ||z - Pi_C(z - eta * F(z))||_inf."""
    proj = constraint.project(z - eta * f_val)
    return float((z - proj).abs().max().item())


def benchmark_cuda_min_of_k(
    fn: Callable[[], AdjointSolveResult],
    warmup: int = 1,
    repeats: int = 7,
) -> AdjointSolveResult:
    """
    Min-of-7 CUDA-event wall-clock timing + exact workspace & total peak VRAM
    on the same physical GPU.
    """
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()

    # Measure peak VRAM on one clean isolated call
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    res_mem = fn()
    torch.cuda.synchronize()
    peak_after = torch.cuda.max_memory_allocated()
    workspace_mb = max(0.0, (peak_after - alloc_before) / (1024.0 ** 2))
    total_peak_mb = peak_after / (1024.0 ** 2)

    # Min-of-repeats CUDA event timing (full 7 repeats for converged solvers; 1 for stagnated cap hits)
    eff_repeats = repeats if res_mem.converged else 1
    best_ms = float("inf")
    best_res = res_mem
    for _ in range(eff_repeats):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_ev.record()
        res = fn()
        end_ev.record()
        torch.cuda.synchronize()
        ms = float(start_ev.elapsed_time(end_ev))
        if ms < best_ms:
            best_ms = ms
            best_res = res

    best_res.wall_ms = best_ms
    best_res.solver_workspace_vram_mb = workspace_mb
    best_res.total_peak_vram_mb = total_peak_mb
    return best_res


# =============================================================================
# 3. SkewDiff-VI Core Solvers: 3-Term Skew-MINRES, CGW, and SkewDiff-VI-RO(w)
# =============================================================================

def solve_skew_minres(
    apply_K_T: Callable[[torch.Tensor], torch.Tensor],
    apply_S_T: Callable[[torch.Tensor], torch.Tensor],
    solve_S_T: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 4000,
    reorth_window: int = 0,
    check_every: int = 20,
    sign_K: float = -1.0,
) -> AdjointSolveResult:
    """
    Exact 3-term Skew-Lanczos MINRES for (S_T + sign_K * K_T) u = rhs on T.
    Default sign_K = -1.0 solves adjoint J_T^T u = (S_T - K_T) u = b.
    Pass sign_K = +1.0 to solve forward tangent Newton J_T dx = (S_T + K_T) dx = b.

    When reorth_window == 0: strict O(|I|) memory (3-term recurrence).
    When reorth_window > 0: SkewDiff-VI-RO(w) with sliding-window S_T-reorth.
    """
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    def apply_A(x: torch.Tensor) -> torch.Tensor:
        return apply_S_T(x) + sign_K * apply_K_T(x)

    def apply_K_eff(x: torch.Tensor) -> torch.Tensor:
        # We rewrite (S_T + sign_K * K_T) u = b as (I - W) u = S_T^-1 b
        # where W = -sign_K * S_T^-1 K_T.
        # For sign_K = -1 (adjoint S_T - K_T): W = +S_T^-1 K_T.
        return (-sign_K) * apply_K_T(x)

    u = torch.zeros_like(b)
    matvecs = 0
    total_iters = 0

    # Allow 1 iterative refinement pass if preconditioned floor is reached before true_rel_res <= tol
    for refine_pass in range(2):
        if refine_pass == 0:
            r_cur = b
        else:
            r_cur = b - apply_A(u)
            matvecs += 1
            cur_rel = float(torch.linalg.vector_norm(r_cur).item()) / b_norm
            if cur_rel <= tol:
                return AdjointSolveResult(
                    u=u, converged=True, iters=total_iters, matvecs=matvecs,
                    true_rel_res=cur_rel, precond_rel_res=cur_rel,
                )

        b_tilde = solve_S_T(r_cur)
        beta1_sq = float(torch.dot(b_tilde, r_cur).item())
        if beta1_sq <= 0.0:
            break
        beta1 = math.sqrt(beta1_sq)

        q_prev = torch.zeros_like(b)
        q_cur = b_tilde / beta1
        beta_prev = 0.0

        p_old = torch.zeros_like(b)
        p_prev = torch.zeros_like(b)
        du = torch.zeros_like(b)

        c_old, s_old = 1.0, 0.0
        c_prev, s_prev = 1.0, 0.0
        phi_bar = beta1

        # Optional sliding window for SkewDiff-VI-RO(w) (vectorized cuBLAS gemv ring buffer)
        if reorth_window > 0:
            win_Q = torch.empty((reorth_window, b.numel()), device=b.device, dtype=b.dtype)
            win_SQ = torch.empty((reorth_window, b.numel()), device=b.device, dtype=b.dtype)
            win_Q[0] = q_cur
            win_SQ[0] = r_cur / beta1
            win_len = 1
            win_ptr = 1 % reorth_window

        rem_iters = max_iter - total_iters
        if rem_iters <= 0:
            break

        for j in range(1, rem_iters + 1):
            total_iters += 1
            y = apply_K_eff(q_cur)
            matvecs += 1
            w = solve_S_T(y)
            v = w + beta_prev * q_prev

            if reorth_window > 0:
                # Two-pass vectorized sliding-window S_T-reorthogonalization (CGS2 via cuBLAS gemv)
                Q_act = win_Q[:win_len]
                SQ_act = win_SQ[:win_len]
                h1 = torch.mv(SQ_act, v)
                v.sub_(torch.mv(Q_act.t(), h1))
                h2 = torch.mv(SQ_act, v)
                v.sub_(torch.mv(Q_act.t(), h2))

            sv = apply_S_T(v)
            beta_next_sq = float(torch.dot(v, sv).item())
            beta_next = math.sqrt(beta_next_sq) if beta_next_sq > 0.0 else 0.0

            # Givens QR update on tridiagonal column (+beta_prev, 1.0, -beta_next)
            delta_j = s_old * beta_prev
            gamma_bar = c_old * beta_prev
            gamma_j = c_prev * gamma_bar + s_prev * 1.0
            d_bar = -s_prev * gamma_bar + c_prev * 1.0

            d_j = math.hypot(d_bar, beta_next)
            c_j = d_bar / d_j
            s_j = (-beta_next) / d_j

            zeta_j = c_j * phi_bar
            phi_bar = -s_j * phi_bar

            p_cur = (q_cur - gamma_j * p_prev - delta_j * p_old) / d_j
            du.add_(p_cur, alpha=zeta_j)

            p_old = p_prev
            p_prev = p_cur
            c_old, s_old = c_prev, s_prev
            c_prev, s_prev = c_j, s_j

            precond_rel = abs(phi_bar) / beta1

            happy_breakdown = beta_next < 1e-15
            need_check = (
                happy_breakdown
                or precond_rel <= tol * 0.25
                or (precond_rel <= tol * 5.0 and j % check_every == 0)
            )
            if need_check:
                u_cand = u + du
                true_res_vec = b - apply_A(u_cand)
                matvecs += 1
                true_rel = float(torch.linalg.vector_norm(true_res_vec).item()) / b_norm
                if true_rel <= tol:
                    return AdjointSolveResult(
                        u=u_cand, converged=True, iters=total_iters, matvecs=matvecs,
                        true_rel_res=true_rel, precond_rel_res=precond_rel,
                    )
                if happy_breakdown or precond_rel <= 1e-14:
                    u = u_cand
                    break

            q_prev = q_cur
            q_cur = v / beta_next
            beta_prev = beta_next
            if reorth_window > 0:
                win_Q[win_ptr] = q_cur
                win_SQ[win_ptr] = sv / beta_next
                win_ptr = (win_ptr + 1) % reorth_window
                if win_len < reorth_window:
                    win_len += 1
        else:
            u = u + du
            break

    true_res = float(torch.linalg.vector_norm(b - apply_A(u)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=u, converged=(true_res <= tol), iters=total_iters, matvecs=matvecs,
        true_rel_res=true_res, precond_rel_res=abs(phi_bar) / beta1 if 'phi_bar' in locals() else true_res,
    )


def solve_cgw(
    apply_K_T: Callable[[torch.Tensor], torch.Tensor],
    apply_S_T: Callable[[torch.Tensor], torch.Tensor],
    solve_S_T: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 4000,
    check_every: int = 20,
    sign_K: float = -1.0,
) -> AdjointSolveResult:
    """
    Concus-Golub-Widlund (CGW) exact 3-term Galerkin method for (S_T + sign_K * K_T) u = rhs.
    Uses only 4 active-support vectors, 1 MatVec + 1 S_T^-1 + 1 dot per step.
    """
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    def apply_A(x: torch.Tensor) -> torch.Tensor:
        return apply_S_T(x) + sign_K * apply_K_T(x)

    def apply_K_eff(x: torch.Tensor) -> torch.Tensor:
        return (-sign_K) * apply_K_T(x)

    u_total = torch.zeros_like(b)
    matvecs = 0
    total_iters = 0
    last_rel = 1.0

    for refine_pass in range(2):
        r_prev = b.clone() if refine_pass == 0 else (b - apply_A(u_total))
        if refine_pass > 0:
            matvecs += 1
            if float(torch.linalg.vector_norm(r_prev).item()) / b_norm <= tol:
                break

        u_prev = torch.zeros_like(b)
        v_0 = solve_S_T(r_prev)
        rho_prev = float(torch.dot(v_0, r_prev).item())
        if rho_prev <= 0.0:
            break

        u_cur = v_0.clone()
        r_cur = apply_K_eff(v_0)
        matvecs += 1
        total_iters += 1
        omega_cur = 1.0

        rel_cur = float(torch.linalg.vector_norm(r_cur).item()) / b_norm
        last_rel = rel_cur
        if rel_cur <= tol:
            u_cand = u_total + u_cur
            true_rel = float(torch.linalg.vector_norm(b - apply_A(u_cand)).item()) / b_norm
            matvecs += 1
            if true_rel <= tol:
                return AdjointSolveResult(
                    u=u_cand, converged=True, iters=total_iters, matvecs=matvecs,
                    true_rel_res=true_rel, precond_rel_res=rel_cur,
                )

        rem = max_iter - total_iters
        for step in range(1, rem + 1):
            total_iters += 1
            v_cur = solve_S_T(r_cur)
            rho_cur = float(torch.dot(v_cur, r_cur).item())
            if rho_cur <= 1e-30:
                u_total = u_total + u_cur
                break
            omega_next = 1.0 / (1.0 + (rho_cur / rho_prev) / omega_cur)

            # u_next = (1 - omega_next) * u_prev + omega_next * (u_cur + v_cur)
            u_next = u_prev.mul(1.0 - omega_next).add_(u_cur + v_cur, alpha=omega_next)
            kv = apply_K_eff(v_cur)
            matvecs += 1
            # r_next = (1 - omega_next) * r_prev + omega_next * kv
            r_next = r_prev.mul(1.0 - omega_next).add_(kv, alpha=omega_next)

            u_prev, u_cur = u_cur, u_next
            r_prev, r_cur = r_cur, r_next
            rho_prev = rho_cur
            omega_cur = omega_next

            if step % check_every == 0 or step == rem:
                rel_cur = float(torch.linalg.vector_norm(r_cur).item()) / b_norm
                last_rel = rel_cur
                if rel_cur <= tol * 0.5:
                    u_cand = u_total + u_cur
                    true_rel = float(torch.linalg.vector_norm(b - apply_A(u_cand)).item()) / b_norm
                    matvecs += 1
                    if true_rel <= tol:
                        return AdjointSolveResult(
                            u=u_cand, converged=True, iters=total_iters, matvecs=matvecs,
                            true_rel_res=true_rel, precond_rel_res=rel_cur,
                        )
                    if rel_cur <= 1e-13:
                        u_total = u_cand
                        break
        else:
            u_total = u_total + u_cur
            break

    true_rel = float(torch.linalg.vector_norm(b - apply_A(u_total)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=u_total, converged=(true_rel <= tol), iters=total_iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=last_rel,
    )


def solve_skew_minres_pro(
    apply_K_T: Callable[[torch.Tensor], torch.Tensor],
    apply_S_T: Callable[[torch.Tensor], torch.Tensor],
    solve_S_T: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 3000,
    check_every: int = 20,
    sign_K: float = -1.0,
) -> AdjointSolveResult:
    """
    Simon (1984) Partial/Selective Reorthogonalization Skew-MINRES (SkewDiff-VI-PRO).
    Tracks scalar orthogonality recurrence omega_{j+1, i} in O(j) CPU scalar ops and
    only performs S_T-reorthogonalization when max_i |omega_{j+1,i}| > sqrt(eps_mach)
    (with Simon's 2-step rule on j+1 and j+2).
    """
    b = rhs
    n = b.numel()
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0, extra={"reorth_count": 0},
        )

    eps_mach = 2.220446049250313e-16
    reorth_thresh = math.sqrt(eps_mach)  # ~1.49e-8

    def apply_A(x: torch.Tensor) -> torch.Tensor:
        return apply_S_T(x) + sign_K * apply_K_T(x)

    def apply_K_eff(x: torch.Tensor) -> torch.Tensor:
        return (-sign_K) * apply_K_T(x)

    b_tilde = solve_S_T(b)
    beta1_sq = float(torch.dot(b_tilde, b).item())
    if beta1_sq <= 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=1.0, precond_rel_res=1.0, extra={"reorth_count": 0},
        )
    beta1 = math.sqrt(beta1_sq)

    chunk = min(max_iter + 2, 64)
    Q_buf = torch.empty((chunk, n), device=b.device, dtype=b.dtype)
    q_cur = b_tilde / beta1
    Q_buf[0] = q_cur
    q_prev = torch.zeros_like(b)
    beta_prev = 0.0

    p_old = torch.zeros_like(b)
    p_prev = torch.zeros_like(b)
    u = torch.zeros_like(b)
    c_old, s_old = 1.0, 0.0
    c_prev, s_prev = 1.0, 0.0
    phi_bar = beta1

    # Simon recurrence state (vectorized numpy arrays — zero Python inner loop!)
    betas = np.zeros(max_iter + 3, dtype=np.float64)
    betas[1] = beta1
    omega_prev = np.zeros(max_iter + 2, dtype=np.float64)
    omega_cur = np.zeros(max_iter + 2, dtype=np.float64)
    omega_cur[0] = 1.0
    force_next_reorth = False
    reorth_count = 0
    matvecs = 0
    iters = 0

    for j in range(1, max_iter + 1):
        iters = j
        y = apply_K_eff(q_cur)
        matvecs += 1
        w = solve_S_T(y)
        v = w + beta_prev * q_prev

        sv = apply_S_T(v)
        beta_next_sq = float(torch.dot(v, sv).item())
        beta_next = math.sqrt(beta_next_sq) if beta_next_sq > 0.0 else 0.0
        betas[j + 1] = beta_next

        # Vectorized Simon (1984) scalar orthogonality estimate omega_{j+1, 0..j-1}
        need_reorth = force_next_reorth
        force_next_reorth = False
        omega_next = np.zeros(j + 1, dtype=np.float64)
        omega_next[j] = 1.0
        if j >= 2 and beta_next > 1e-15:
            term = beta_prev * omega_prev[:j]
            if j > 1:
                term[: j - 1] -= betas[2 : j + 1] * omega_cur[1:j]
                term[1:j] += betas[2 : j + 1] * omega_cur[: j - 1]
            noise = 2.0 * eps_mach * (beta_next + betas[2 : j + 2])
            omega_next[:j] = (term + np.where(term >= 0.0, noise, -noise)) / beta_next
            if float(np.max(np.abs(omega_next[:j]))) > reorth_thresh:
                need_reorth = True
                force_next_reorth = True

        if need_reorth and beta_next > 1e-15:
            reorth_count += 1
            Q_act = Q_buf[:j]
            # Exact S_T-orthogonalization without storing SQ_buf: <q_i, S_T v> = <q_i, sv>
            h1 = torch.mv(Q_act, sv)
            v.sub_(torch.mv(Q_act.t(), h1))
            sv = apply_S_T(v)
            h2 = torch.mv(Q_act, sv)
            v.sub_(torch.mv(Q_act.t(), h2))
            sv = apply_S_T(v)
            beta_next_sq = float(torch.dot(v, sv).item())
            beta_next = math.sqrt(beta_next_sq) if beta_next_sq > 0.0 else 0.0
            betas[j + 1] = beta_next
            omega_next[:j] = eps_mach
            omega_next[j] = 1.0

        # Givens QR update
        delta_j = s_old * beta_prev
        gamma_bar = c_old * beta_prev
        gamma_j = c_prev * gamma_bar + s_prev * 1.0
        d_bar = -s_prev * gamma_bar + c_prev * 1.0
        d_j = math.hypot(d_bar, beta_next)
        c_j = d_bar / d_j
        s_j = (-beta_next) / d_j
        zeta_j = c_j * phi_bar
        phi_bar = -s_j * phi_bar

        p_cur = (q_cur - gamma_j * p_prev - delta_j * p_old) / d_j
        u.add_(p_cur, alpha=zeta_j)

        p_old, p_prev = p_prev, p_cur
        c_old, s_old = c_prev, s_prev
        c_prev, s_prev = c_j, s_j
        precond_rel = abs(phi_bar) / beta1

        happy = beta_next < 1e-15
        if happy or precond_rel <= tol * 0.25 or (precond_rel <= tol * 5.0 and j % check_every == 0):
            true_rel = float(torch.linalg.vector_norm(b - apply_A(u)).item()) / b_norm
            matvecs += 1
            if true_rel <= tol or happy:
                return AdjointSolveResult(
                    u=u, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
                    true_rel_res=true_rel, precond_rel_res=precond_rel,
                    extra={"reorth_count": reorth_count},
                )

        # Store q_{j+1} dynamically in chunked buffer (same single-basis VRAM as Full GMRES)
        if j >= Q_buf.shape[0]:
            new_cap = min(max_iter + 2, Q_buf.shape[0] + 64)
            Q_new = torch.empty((new_cap, n), device=b.device, dtype=b.dtype)
            Q_new[: Q_buf.shape[0]].copy_(Q_buf)
            Q_buf = Q_new

        q_prev = q_cur
        q_cur = v / beta_next
        Q_buf[j] = q_cur
        beta_prev = beta_next
        omega_prev[: j + 1] = omega_cur[: j + 1]
        omega_cur[: j + 1] = omega_next

    true_rel = float(torch.linalg.vector_norm(b - apply_A(u)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=u, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=abs(phi_bar) / beta1,
        extra={"reorth_count": reorth_count},
    )


def solve_greif_varah_skew_minres(
    apply_K_T: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 3000,
    sign_K: float = -1.0,
) -> AdjointSolveResult:
    """
    Greif & Varah (SIMAX 2009) Euclidean 3-term Skew-MINRES for pure skew-symmetric
    systems (S_T = 0, tau = 0 pure zero-sum equilibria):
        (sign_K * K_T) u = rhs   (default sign_K = -1.0 solves J_T^T = -K_T).
    Fixes the S_T = 0 divide-by-zero pathology with strict O(|I|) memory.
    """
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    def apply_A(x: torch.Tensor) -> torch.Tensor:
        return sign_K * apply_K_T(x)

    # Skew-Lanczos on skew-symmetric A: A Q_k = Q_{k+1} H_k
    # where H_k has diag=0, subdiag=+beta_{j+1}, superdiag=-beta_j
    q_prev = torch.zeros_like(b)
    q_cur = b / b_norm
    beta_prev = 0.0

    p_old = torch.zeros_like(b)
    p_prev = torch.zeros_like(b)
    u = torch.zeros_like(b)
    c_old, s_old = 1.0, 0.0
    c_prev, s_prev = 1.0, 0.0
    phi_bar = b_norm
    matvecs = 0
    iters = 0

    for j in range(1, max_iter + 1):
        iters = j
        v = apply_A(q_cur) + beta_prev * q_prev
        matvecs += 1
        beta_next = float(torch.linalg.vector_norm(v).item())

        # Column j of H_k: (-beta_prev, 0.0, +beta_next)
        delta_j = s_old * (-beta_prev)
        gamma_bar = c_old * (-beta_prev)
        gamma_j = c_prev * gamma_bar + s_prev * 0.0
        d_bar = -s_prev * gamma_bar + c_prev * 0.0

        d_j = math.hypot(d_bar, beta_next)
        if d_j < 1e-15:
            break
        c_j = d_bar / d_j
        s_j = beta_next / d_j

        zeta_j = c_j * phi_bar
        phi_bar = -s_j * phi_bar

        p_cur = (q_cur - gamma_j * p_prev - delta_j * p_old) / d_j
        u.add_(p_cur, alpha=zeta_j)

        p_old, p_prev = p_prev, p_cur
        c_old, s_old = c_prev, s_prev
        c_prev, s_prev = c_j, s_j

        rel_est = abs(phi_bar) / b_norm
        happy = beta_next < 1e-15
        if happy or rel_est <= tol * 0.5:
            true_rel = float(torch.linalg.vector_norm(b - apply_A(u)).item()) / b_norm
            matvecs += 1
            if true_rel <= tol or happy:
                return AdjointSolveResult(
                    u=u, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
                    true_rel_res=true_rel, precond_rel_res=rel_est,
                )

        q_prev = q_cur
        q_cur = v / beta_next
        beta_prev = beta_next

    true_rel = float(torch.linalg.vector_norm(b - apply_A(u)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=u, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=abs(phi_bar) / b_norm,
    )


def solve_st_lsmr_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    apply_AT: Callable[[torch.Tensor], torch.Tensor],
    solve_S_T: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 2000,
    check_every: int = 20,
) -> AdjointSolveResult:
    """
    Exact S_T-Preconditioned LSQR/LSMR (weighted Golub-Kahan bidiagonalization in S_T
    inner product, zero S_T^{-1/2} needed, strict O(|I|) memory).
    Works natively for BOTH Regime A and Regime B (and matrix-free AD jvp+vjp)!
    Minimizes ||A x - b||_{S_T^{-1}} with 2 MatVecs (1 A + 1 A^T) per iteration.
    """
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    u_tilde = b.clone()
    u = solve_S_T(u_tilde)
    beta_sq = float(torch.dot(u, u_tilde).item())
    if beta_sq <= 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=1.0, precond_rel_res=1.0,
        )
    beta1 = math.sqrt(beta_sq)
    u.div_(beta1)
    u_tilde.div_(beta1)

    v_tilde = apply_AT(u)
    matvecs = 1
    v = solve_S_T(v_tilde)
    alpha_sq = float(torch.dot(v, v_tilde).item())
    alpha = math.sqrt(alpha_sq) if alpha_sq > 0.0 else 0.0
    if alpha > 0.0:
        v.div_(alpha)
        v_tilde.div_(alpha)

    x = torch.zeros_like(b)
    w = v.clone()
    phi_bar = beta1
    rho_bar = alpha
    iters = 0

    for k in range(1, max_iter + 1):
        iters = k
        u_tilde = apply_A(v) - alpha * u_tilde
        matvecs += 1
        u = solve_S_T(u_tilde)
        beta_sq = float(torch.dot(u, u_tilde).item())
        beta = math.sqrt(beta_sq) if beta_sq > 0.0 else 0.0
        if beta > 1e-15:
            u.div_(beta)
            u_tilde.div_(beta)

        v_tilde = apply_AT(u) - beta * v_tilde
        matvecs += 1
        v = solve_S_T(v_tilde)
        alpha_sq = float(torch.dot(v, v_tilde).item())
        alpha = math.sqrt(alpha_sq) if alpha_sq > 0.0 else 0.0
        if alpha > 1e-15:
            v.div_(alpha)
            v_tilde.div_(alpha)

        rho = math.hypot(rho_bar, beta)
        if rho < 1e-30:
            break
        c = rho_bar / rho
        s = beta / rho
        theta = s * alpha
        rho_bar = -c * alpha
        phi = c * phi_bar
        phi_bar = s * phi_bar

        x.add_(w, alpha=phi / rho)
        w = v - (theta / rho) * w

        precond_rel = abs(phi_bar) / beta1
        if precond_rel <= tol * 0.25 or (precond_rel <= tol * 5.0 and k % check_every == 0) or beta < 1e-15:
            true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
            matvecs += 1
            if true_rel <= tol or beta < 1e-15:
                return AdjointSolveResult(
                    u=x, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
                    true_rel_res=true_rel, precond_rel_res=precond_rel,
                )

    true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=abs(phi_bar) / beta1,
    )


def solve_bicgstab2_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    precond: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    tol: float = 1e-8,
    max_iter: int = 2000,
) -> AdjointSolveResult:
    """
    Sleijpen & Fokkema (1993) BiCGSTAB(2) with optional right preconditioning S_T^-1.
    Uses degree-2 MR polynomial steps so it handles skew-dominated complex spectra
    in constant O(|I|) memory and natively supports Regime B.
    """
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    def apply_M(v: torch.Tensor) -> torch.Tensor:
        return apply_A(precond(v)) if precond is not None else apply_A(v)

    x_hat = torch.zeros_like(b)
    r0_hat = b.clone()
    r = [b.clone(), torch.zeros_like(b), torch.zeros_like(b)]
    u = [torch.zeros_like(b), torch.zeros_like(b), torch.zeros_like(b)]
    rho0 = 1.0
    alpha = 0.0
    omega = 1.0
    matvecs = 0
    iters = 0
    ell = 2

    max_cycles = max(1, max_iter // (2 * ell))
    for _cycle in range(max_cycles):
        rho0 = -omega * rho0
        if abs(rho0) < 1e-30:
            break
        # BiCG part (j = 0, 1)
        for j in range(ell):
            iters += 1
            rho1 = float(torch.dot(r[j], r0_hat).item())
            if abs(rho1) < 1e-30:
                break
            beta = alpha * rho1 / rho0
            rho0 = rho1
            for i in range(j + 1):
                u[i] = r[i] - beta * u[i]
            u[j + 1] = apply_M(u[j])
            matvecs += 1
            gamma_den = float(torch.dot(u[j + 1], r0_hat).item())
            if abs(gamma_den) < 1e-30:
                break
            alpha = rho0 / gamma_den
            for i in range(j + 1):
                r[i].add_(u[i + 1], alpha=-alpha)
            r[j + 1] = apply_M(r[j])
            matvecs += 1
            x_hat.add_(u[0], alpha=alpha)

        # MR part (degree 2 minimal residual over span{r[1], r[2]})
        # Solve 2x2 Gram system [r1, r2]^T [r1, r2] [g1, g2]^T = [r1, r2]^T r0
        r11 = float(torch.dot(r[1], r[1]).item())
        r12 = float(torch.dot(r[1], r[2]).item())
        r22 = float(torch.dot(r[2], r[2]).item())
        b1 = float(torch.dot(r[1], r[0]).item())
        b2 = float(torch.dot(r[2], r[0]).item())
        det = r11 * r22 - r12 * r12
        if abs(det) < 1e-30:
            if r11 < 1e-30:
                break
            g1 = b1 / r11
            g2 = 0.0
        else:
            g1 = (r22 * b1 - r12 * b2) / det
            g2 = (-r12 * b1 + r11 * b2) / det

        omega = g2 if abs(g2) > 1e-30 else g1
        x_hat.add_(r[0], alpha=g1).add_(r[1], alpha=g2)
        r[0].add_(r[1], alpha=-g1).add_(r[2], alpha=-g2)
        u[0].add_(u[1], alpha=-g1).add_(u[2], alpha=-g2)

        rel = float(torch.linalg.vector_norm(r[0]).item()) / b_norm
        if rel <= tol:
            break

    x = precond(x_hat) if precond is not None else x_hat
    true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=true_rel,
    )


def solve_idr4_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    precond: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    s: int = 4,
    tol: float = 1e-8,
    max_iter: int = 3000,
    seed: int = 42,
) -> AdjointSolveResult:
    """
    Sonneveld & van Gijzen (2008, TOMS Alg. 913) IDR(s) (default s=4) with right S_T^-1
    preconditioning. Constant O(s * |I|) memory, handles non-symmetric/skew Regime A & B.
    """
    b = rhs
    n = b.numel()
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    def apply_M(v: torch.Tensor) -> torch.Tensor:
        return apply_A(precond(v)) if precond is not None else apply_A(v)

    gen = torch.Generator(device=b.device)
    gen.manual_seed(seed)
    P = torch.randn((s, n), device=b.device, dtype=b.dtype, generator=gen)
    # Orthonormalize shadow rows P (s x n)
    P, _ = torch.linalg.qr(P.t(), mode="reduced")
    P = P.t().contiguous()  # (s, n)

    x_hat = torch.zeros_like(b)
    r = b.clone()
    G = torch.zeros((s, n), device=b.device, dtype=b.dtype)
    U = torch.zeros((s, n), device=b.device, dtype=b.dtype)
    M_mat = np.eye(s, dtype=np.float64)
    f_vec = (P @ r).cpu().numpy()
    omega = 1.0
    matvecs = 0
    iters = 0
    rel = 1.0

    while iters < max_iter:
        for k in range(s):
            if iters >= max_iter:
                break
            # Solve M_mat[k:, k:] c = f_vec[k:]
            try:
                c = np.linalg.solve(M_mat[k:, k:], f_vec[k:])
            except np.linalg.LinAlgError:
                c = np.linalg.lstsq(M_mat[k:, k:], f_vec[k:], rcond=None)[0]
            c_t = torch.from_numpy(c).to(device=b.device, dtype=b.dtype)
            v = r - torch.mv(G[k:].t(), c_t)
            uk = omega * v + torch.mv(U[k:].t(), c_t)
            gk = apply_M(uk)
            matvecs += 1
            iters += 1

            # Bi-orthogonalize gk against P[0..k-1]
            for i in range(k):
                if abs(M_mat[i, i]) < 1e-30:
                    continue
                alpha_i = float(torch.dot(P[i], gk).item()) / M_mat[i, i]
                gk.add_(G[i], alpha=-alpha_i)
                uk.add_(U[i], alpha=-alpha_i)

            U[k] = uk
            G[k] = gk
            # Update column k of M_mat[k:, k]
            m_col = (P[k:] @ gk).cpu().numpy()
            M_mat[k:, k] = m_col
            if abs(M_mat[k, k]) < 1e-30:
                break

            beta_k = f_vec[k] / M_mat[k, k]
            r.add_(gk, alpha=-beta_k)
            x_hat.add_(uk, alpha=beta_k)
            f_vec[k:] -= beta_k * M_mat[k:, k]

            rel = float(torch.linalg.vector_norm(r).item()) / b_norm
            if rel <= tol:
                break

        if rel <= tol or iters >= max_iter:
            break

        # Enter G_{j+1}: compute new omega with angle guard (van Gijzen & Sonneveld 2011)
        t = apply_M(r)
        matvecs += 1
        iters += 1
        ns = float(torch.linalg.vector_norm(r).item())
        nt = float(torch.linalg.vector_norm(t).item())
        if nt < 1e-30 or ns < 1e-30:
            break
        ts = float(torch.dot(t, r).item())
        rho_ang = abs(ts) / (nt * ns)
        omega = ts / (nt * nt)
        if rho_ang < 0.7:
            omega = (0.7 / max(rho_ang, 1e-12)) * omega
        x_hat.add_(r, alpha=omega)
        r.add_(t, alpha=-omega)
        f_vec = (P @ r).cpu().numpy()
        rel = float(torch.linalg.vector_norm(r).item()) / b_norm
        if rel <= tol:
            break

    x = precond(x_hat) if precond is not None else x_hat
    true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=rel,
    )


# =============================================================================
# 4. Veto-1a Steelman: cuBLAS-Vectorized GPU GMRES(m) & Dynamic Full GMRES
# =============================================================================

def solve_gmres_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    restart: Optional[int] = 50,
    max_iter: int = 4000,
    precond: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    right_precond: bool = True,
    check_every: int = 20,
) -> AdjointSolveResult:
    """
    Strong cuBLAS-vectorized GPU GMRES in native FP64 (CGS2 orthogonalization using
    BLAS gemv Q[:j] @ w, avoiding slow Python inner loops; dynamic chunked allocation
    for Full GMRES so peak VRAM reflects ONLY actual iterations used!).
    """
    b = rhs
    n = b.numel()
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    x = torch.zeros_like(b)
    matvecs = 0
    total_iters = 0
    is_full = (restart is None) or (restart >= max_iter)
    m_cap = max_iter if is_full else int(restart)

    r = b.clone()
    beta = b_norm
    true_rel = 1.0

    # Outer restart loop (1 iteration for Full GMRES)
    while total_iters < max_iter:
        m = min(m_cap, max_iter - total_iters)
        # Dynamic chunked basis storage (rows = basis vectors) so VRAM reflects actual k
        chunk = min(m + 1, 64) if is_full else (m + 1)
        Q = torch.empty((chunk, n), device=b.device, dtype=b.dtype)
        Q[0] = r / beta

        # Small Hessenberg & Givens in CPU float64 (zero GPU sync overhead on tiny scalars!)
        H = np.zeros((m + 1, m), dtype=np.float64)
        cs = np.zeros(m, dtype=np.float64)
        sn = np.zeros(m, dtype=np.float64)
        g = np.zeros(m + 1, dtype=np.float64)
        g[0] = beta

        k_done = 0
        converged_inner = False

        for j in range(m):
            total_iters += 1
            k_done = j + 1

            # Grow Q dynamically in chunks of 64 when needed
            if j + 1 >= Q.shape[0]:
                new_cap = min(m + 1, Q.shape[0] + 64)
                Q_new = torch.empty((new_cap, n), device=b.device, dtype=b.dtype)
                Q_new[: Q.shape[0]].copy_(Q)
                Q = Q_new

            qj = Q[j]
            v = precond(qj) if (precond is not None and right_precond) else qj
            w = apply_A(v)
            if precond is not None and not right_precond:
                w = precond(w)
            matvecs += 1

            # CGS2 (two-pass classical Gram-Schmidt using cuBLAS gemv: fast & FP64 accurate)
            Q_view = Q[: j + 1]
            h1 = torch.mv(Q_view, w)
            w.sub_(torch.mv(Q_view.t(), h1))
            h2 = torch.mv(Q_view, w)
            w.sub_(torch.mv(Q_view.t(), h2))
            h_col = (h1 + h2).cpu().numpy()
            H[: j + 1, j] = h_col

            h_next = float(torch.linalg.vector_norm(w).item())
            H[j + 1, j] = h_next
            if h_next > 1e-15:
                Q[j + 1] = w / h_next

            # Apply previous Givens rotations to column j
            for i in range(j):
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp

            denom = math.hypot(H[j, j], H[j + 1, j])
            if denom == 0.0:
                cs[j], sn[j] = 1.0, 0.0
            else:
                cs[j] = H[j, j] / denom
                sn[j] = H[j + 1, j] / denom
            H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
            H[j + 1, j] = 0.0

            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            est_rel = abs(g[j + 1]) / b_norm
            if est_rel <= tol * 0.9 or h_next <= 1e-15:
                converged_inner = True
                break

        # Solve upper triangular H[:k_done, :k_done] y = g[:k_done]
        y = np.linalg.solve(H[:k_done, :k_done], g[:k_done])
        y_t = torch.from_numpy(y).to(device=b.device, dtype=b.dtype)
        dx = torch.mv(Q[:k_done].t(), y_t)
        if precond is not None and right_precond:
            dx = precond(dx)
        x.add_(dx)

        r = b - apply_A(x)
        matvecs += 1
        true_rel = float(torch.linalg.vector_norm(r).item()) / b_norm
        beta = true_rel * b_norm
        if true_rel <= tol or (converged_inner and is_full):
            break

    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=total_iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=true_rel,
    )


def solve_fgmres_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    precond: Callable[[torch.Tensor], torch.Tensor],
    tol: float = 1e-8,
    restart: int = 30,
    max_iter: int = 600,
) -> AdjointSolveResult:
    """Flexible GMRES (FGMRES) for Regime B with nonlinear/iterative inner Skew-MINRES precond."""
    b = rhs
    n = b.numel()
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )

    x = torch.zeros_like(b)
    r = b.clone()
    beta = b_norm
    total_iters = 0
    matvecs = 0
    true_rel = 1.0

    while total_iters < max_iter:
        m = min(restart, max_iter - total_iters)
        V = torch.empty((m + 1, n), device=b.device, dtype=b.dtype)
        Z = torch.empty((m, n), device=b.device, dtype=b.dtype)
        V[0] = r / beta

        H = np.zeros((m + 1, m), dtype=np.float64)
        cs = np.zeros(m, dtype=np.float64)
        sn = np.zeros(m, dtype=np.float64)
        g = np.zeros(m + 1, dtype=np.float64)
        g[0] = beta
        k_done = 0

        for j in range(m):
            total_iters += 1
            k_done = j + 1
            zj = precond(V[j])
            Z[j] = zj
            w = apply_A(zj)
            matvecs += 1

            V_view = V[: j + 1]
            h1 = torch.mv(V_view, w)
            w.sub_(torch.mv(V_view.t(), h1))
            h2 = torch.mv(V_view, w)
            w.sub_(torch.mv(V_view.t(), h2))
            H[: j + 1, j] = (h1 + h2).cpu().numpy()

            h_next = float(torch.linalg.vector_norm(w).item())
            H[j + 1, j] = h_next
            if h_next > 1e-15:
                V[j + 1] = w / h_next

            for i in range(j):
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            denom = math.hypot(H[j, j], H[j + 1, j])
            cs[j] = H[j, j] / denom if denom > 0 else 1.0
            sn[j] = H[j + 1, j] / denom if denom > 0 else 0.0
            H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            if abs(g[j + 1]) / b_norm <= tol * 0.9 or h_next <= 1e-15:
                break

        y = np.linalg.solve(H[:k_done, :k_done], g[:k_done])
        y_t = torch.from_numpy(y).to(device=b.device, dtype=b.dtype)
        x.add_(torch.mv(Z[:k_done].t(), y_t))
        r = b - apply_A(x)
        matvecs += 1
        true_rel = float(torch.linalg.vector_norm(r).item()) / b_norm
        beta = true_rel * b_norm
        if true_rel <= tol:
            break

    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=total_iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=true_rel,
    )


# =============================================================================
# 5. Veto-1b Baselines: BiCGSTAB, LSMR, and JAXopt Full-Space Fixed-Point IFT
# =============================================================================

def solve_bicgstab_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 2000,
) -> AdjointSolveResult:
    """Standard BiCGSTAB in FP64, tracking omega_k breakdown explicitly."""
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0, extra={"min_abs_omega": 1.0},
        )

    x = torch.zeros_like(b)
    r = b.clone()
    r_hat = b.clone()
    rho_prev = alpha = omega = 1.0
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    matvecs = 0
    min_abs_omega = float("inf")
    omega_hist: List[float] = []
    breakdown = False

    for k in range(1, max_iter + 1):
        rho = float(torch.dot(r_hat, r).item())
        if abs(rho) < 1e-30:
            breakdown = True
            break
        if k == 1:
            p = r.clone()
        else:
            beta = (rho / rho_prev) * (alpha / omega)
            p = r + beta * (p - omega * v)
        v = apply_A(p)
        matvecs += 1
        denom = float(torch.dot(r_hat, v).item())
        if abs(denom) < 1e-30:
            breakdown = True
            break
        alpha = rho / denom
        s = r - alpha * v
        s_norm = float(torch.linalg.vector_norm(s).item())
        if s_norm / b_norm <= tol:
            x.add_(p, alpha=alpha)
            true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
            matvecs += 1
            return AdjointSolveResult(
                u=x, converged=(true_rel <= tol), iters=k, matvecs=matvecs,
                true_rel_res=true_rel, precond_rel_res=s_norm / b_norm,
                extra={"min_abs_omega": min_abs_omega, "breakdown": False, "omega_sample": omega_hist[:10]},
            )
        t = apply_A(s)
        matvecs += 1
        tt = float(torch.dot(t, t).item())
        if tt < 1e-30:
            breakdown = True
            break
        omega = float(torch.dot(t, s).item()) / tt
        min_abs_omega = min(min_abs_omega, abs(omega))
        if len(omega_hist) < 20:
            omega_hist.append(omega)
        x.add_(p, alpha=alpha).add_(s, alpha=omega)
        r = s - omega * t
        rho_prev = rho
        if float(torch.linalg.vector_norm(r).item()) / b_norm <= tol:
            break
        if abs(omega) < 1e-14:
            breakdown = True
            break

    true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=k if 'k' in locals() else 0, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=true_rel,
        extra={"min_abs_omega": min_abs_omega, "breakdown": breakdown, "omega_sample": omega_hist[:10]},
    )


def solve_lsmr_gpu(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    apply_AT: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 2000,
) -> AdjointSolveResult:
    """LSQR / Normal-equation CG style LSMR on A x = b in FP64 (demonstrating kappa^2 stall)."""
    b = rhs
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm == 0.0:
        return AdjointSolveResult(
            u=torch.zeros_like(b), converged=True, iters=0, matvecs=0,
            true_rel_res=0.0, precond_rel_res=0.0,
        )
    # Standard Paige-Saunders LSQR (mathematically equivalent Krylov subspace to LSMR)
    x = torch.zeros_like(b)
    u = b / b_norm
    beta = b_norm
    v = apply_AT(u)
    alpha = float(torch.linalg.vector_norm(v).item())
    matvecs = 1
    if alpha > 0:
        v.div_(alpha)
    w = v.clone()
    phi_bar = beta
    rho_bar = alpha

    iters = 0
    for k in range(1, max_iter + 1):
        iters = k
        u = apply_A(v) - alpha * u
        matvecs += 1
        beta = float(torch.linalg.vector_norm(u).item())
        if beta > 0:
            u.div_(beta)
        v = apply_AT(u) - beta * v
        matvecs += 1
        alpha = float(torch.linalg.vector_norm(v).item())
        if alpha > 0:
            v.div_(alpha)

        rho = math.hypot(rho_bar, beta)
        c = rho_bar / rho
        s = beta / rho
        theta = s * alpha
        rho_bar = -c * alpha
        phi = c * phi_bar
        phi_bar = s * phi_bar

        x.add_(w, alpha=phi / rho)
        w = v - (theta / rho) * w
        if abs(phi_bar) / b_norm <= tol:
            break

    true_rel = float(torch.linalg.vector_norm(b - apply_A(x)).item()) / b_norm
    matvecs += 1
    return AdjointSolveResult(
        u=x, converged=(true_rel <= tol), iters=iters, matvecs=matvecs,
        true_rel_res=true_rel, precond_rel_res=abs(phi_bar) / b_norm,
    )


# =============================================================================
# 6. Forward VI Polish Solver (Adaptive EG/Popov + Active-Set Skew-MINRES Newton)
# =============================================================================

def solve_vi_forward_polish(
    F_fn: Callable[[torch.Tensor], torch.Tensor],
    apply_K_full: Callable[[torch.Tensor], torch.Tensor],
    diag_d: torch.Tensor,
    constraint: ConstraintBase,
    z0: torch.Tensor,
    L_est: float,
    tol: float = 1e-10,
    eg_max_steps: int = 1500,
    newton_max_steps: int = 12,
    apply_S_off_full: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict]:
    """
    Forward equilibrium solver in native FP64:
    1) Adaptive Golden-Ratio / Extragradient warm-start to identify active support.
    2) Active-Set Semi-Smooth Newton polish using 3-term Skew-MINRES (or GMRES if S_off!=0)
       to reach natural residual <= 1e-10 cleanly and fast.
    """
    t0 = time.perf_counter()
    z = constraint.project(z0.clone())
    eta = 0.7 / max(L_est, 1e-6)
    res_eg = natural_residual(z, F_fn(z), constraint, eta=1.0)

    eg_steps = 0
    if res_eg > tol:
        # Adaptive Extragradient (Korpelevich with step adaptation)
        for step in range(1, eg_max_steps + 1):
            eg_steps = step
            fz = F_fn(z)
            z_half = constraint.project(z - eta * fz)
            fz_half = F_fn(z_half)
            z_next = constraint.project(z - eta * fz_half)

            # Adaptive step-size check
            dz = torch.linalg.vector_norm(z_half - z).item()
            df = torch.linalg.vector_norm(fz_half - fz).item()
            if df > 1e-15 and dz > 1e-15:
                eta_new = min(1.5 * eta, 0.85 * dz / df)
                if eta * df > 0.95 * dz:
                    eta = 0.5 * dz / df
                    continue
                eta = max(eta_new, 1e-7)
            z = z_next
            if step % 25 == 0:
                res_eg = natural_residual(z, F_fn(z), constraint, eta=1.0)
                if res_eg <= 1e-3:
                    break

    # Phase 2: Active-Set Newton polish (quadratic convergence once active set stabilizes)
    newton_steps = 0
    res_cur = natural_residual(z, F_fn(z), constraint, eta=1.0)
    for nstep in range(1, newton_max_steps + 1):
        if res_cur <= tol:
            break
        newton_steps = nstep
        fz = F_fn(z)
        part = constraint.partition(z, fz, eps_act=1e-11, eps_dual=1e-9)
        rhs = -constraint.project_tangent(fz, part)
        rhs_norm = float(torch.linalg.vector_norm(rhs).item())
        if rhs_norm <= tol * 0.1 and res_cur <= tol:
            break

        def apply_K_T(x: torch.Tensor) -> torch.Tensor:
            return constraint.project_tangent(apply_K_full(constraint.project_tangent(x, part)), part)

        def apply_S_T(x: torch.Tensor) -> torch.Tensor:
            return constraint.apply_S_T(x, diag_d, part)

        def solve_S_T(y: torch.Tensor) -> torch.Tensor:
            return constraint.solve_S_T(y, diag_d, part)

        if apply_S_off_full is None:
            sol = solve_skew_minres(
                apply_K_T, apply_S_T, solve_S_T, rhs,
                tol=min(1e-11, tol * 0.1), max_iter=3000, sign_K=+1.0,
            )
            dz_t = sol.u
        else:
            def apply_J_T(x: torch.Tensor) -> torch.Tensor:
                xt = constraint.project_tangent(x, part)
                return constraint.project_tangent(diag_d * xt + apply_S_off_full(xt) + apply_K_full(xt), part)
            sol = solve_gmres_gpu(apply_J_T, rhs, tol=min(1e-11, tol * 0.1), restart=None, max_iter=1500)
            dz_t = sol.u

        # Projected Armijo / natural residual line search
        alpha = 1.0
        accepted = False
        for _ in range(15):
            z_try = constraint.project(z + alpha * dz_t)
            r_try = natural_residual(z_try, F_fn(z_try), constraint, eta=1.0)
            if r_try < res_cur or r_try <= tol:
                z = z_try
                res_cur = r_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            # Take 25 fallback EG steps to adjust active set
            for _ in range(25):
                fz = F_fn(z)
                zh = constraint.project(z - eta * fz)
                z = constraint.project(z - eta * F_fn(zh))
            res_cur = natural_residual(z, F_fn(z), constraint, eta=1.0)

    dt_ms = (time.perf_counter() - t0) * 1e3
    return z, {
        "natural_residual": res_cur,
        "eg_steps": eg_steps,
        "newton_steps": newton_steps,
        "forward_polish_ms": dt_ms,
    }


# =============================================================================
# 7. Real SNAP High-Treewidth Polymatrix Game Loader
# =============================================================================

def load_snap_edges(path: Path, is_csv: bool = False) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load real public SNAP graph into 0..N-1 contiguous undirected/signed edge list.
    Returns (N, u_arr, v_arr, w_arr) where u < v (unique undirected edges).
    """
    edges: Dict[Tuple[int, int], float] = {}
    node_map: Dict[int, int] = {}

    def get_id(raw: int) -> int:
        if raw not in node_map:
            node_map[raw] = len(node_map)
        return node_map[raw]

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",") if is_csv else line.split()
            if len(parts) < 2:
                continue
            u_raw, v_raw = int(parts[0]), int(parts[1])
            if u_raw == v_raw:
                continue
            w = float(parts[2]) / 10.0 if (is_csv and len(parts) >= 3) else 1.0
            u, v = get_id(u_raw), get_id(v_raw)
            if u > v:
                u, v = v, u
                w = -w if is_csv else w
            edges[(u, v)] = w

    N = len(node_map)
    m = len(edges)
    u_arr = np.empty(m, dtype=np.int64)
    v_arr = np.empty(m, dtype=np.int64)
    w_arr = np.empty(m, dtype=np.float64)
    for idx, ((u, v), w) in enumerate(edges.items()):
        u_arr[idx] = u
        v_arr[idx] = v
        w_arr[idx] = w
    return N, u_arr, v_arr, w_arr


def build_snap_polymatrix_game(
    snap_path: Path,
    k: int,
    rho_skew: float,
    seed: int = 42,
    is_csv: bool = False,
    device: str = "cuda",
    sym_off_ratio: float = 0.0,
) -> Dict:
    """
    Build a real high-treewidth SNAP polymatrix network game over prod_{i=1}^N Delta_k:
      F(z; theta) = D * z + (S_off + K) z + c(theta)
    where:
      - D = diag(d) > 0 is heterogeneous per-action curvature (d in [0.5, 2.0])
      - K = -K^T is exact block-skew-symmetric along real SNAP graph edges (u, v),
        normalized so ||K||_2 / min(d) == rho_skew (verified via power iteration!)
      - S_off = S_off^T is optional off-diagonal symmetric coupling (for Regime B tests)
      - c(theta) induces realistic mixed/active Nash equilibrium (partial support |I|/n ~ 0.45..0.65).
    """
    rng = np.random.default_rng(seed)
    N, u_arr, v_arr, w_arr = load_snap_edges(snap_path, is_csv=is_csv)
    E = len(u_arr)
    n = N * k

    # Build sparse skew-symmetric block matrix K (n x n) on real SNAP edges
    # Each edge e=(u, v) gets a k x k random payoff block B_e (scaled by w_e / sqrt(deg_u * deg_v))
    deg = np.zeros(N, dtype=np.float64)
    np.add.at(deg, u_arr, 1.0)
    np.add.at(deg, v_arr, 1.0)
    inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    edge_scale = w_arr * inv_sqrt_deg[u_arr] * inv_sqrt_deg[v_arr]

    B_blocks = rng.standard_normal((E, k, k)) * edge_scale[:, None, None]
    # Build COO indices for K: (u, v) -> +B_e, (v, u) -> -B_e^T
    ar = np.arange(k, dtype=np.int64)
    rr, cc = np.meshgrid(ar, ar, indexing="ij")  # (k, k)
    rr_f = rr.reshape(-1)
    cc_f = cc.reshape(-1)

    rows_uv = (u_arr[:, None] * k + rr_f[None, :]).reshape(-1)
    cols_uv = (v_arr[:, None] * k + cc_f[None, :]).reshape(-1)
    vals_uv = B_blocks.reshape(-1)

    rows_vu = (v_arr[:, None] * k + cc_f[None, :]).reshape(-1)
    cols_vu = (u_arr[:, None] * k + rr_f[None, :]).reshape(-1)
    vals_vu = (-B_blocks).reshape(-1)

    rows = np.concatenate([rows_uv, rows_vu])
    cols = np.concatenate([cols_uv, cols_vu])
    vals = np.concatenate([vals_uv, vals_vu])
    K_sp = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    # Estimate ||K||_2 via 25 steps of power iteration on K^T K = -K^2
    x_pow = rng.standard_normal(n)
    x_pow /= np.linalg.norm(x_pow)
    for _ in range(25):
        y_pow = K_sp @ x_pow
        norm_y = np.linalg.norm(y_pow)
        if norm_y == 0:
            break
        x_pow = y_pow / norm_y
    k_norm_est = float(np.linalg.norm(K_sp @ x_pow))

    # Heterogeneous diagonal curvature d in [1.0, 4.0] => min(d) = 1.0
    d_np = 1.0 + 3.0 * rng.random(n)
    d_min = float(d_np.min())
    # Scale K so ||K||_2 / d_min == rho_skew
    K_sp *= (rho_skew * d_min / max(k_norm_est, 1e-12))

    S_off_sp = None
    if sym_off_ratio > 0.0:
        # Symmetric off-diagonal blocks along the same SNAP edges
        B_sym = rng.standard_normal((E, k, k)) * edge_scale[:, None, None]
        vals_s_uv = B_sym.reshape(-1)
        vals_s_vu = B_sym.reshape(-1)
        S_off_sp = sp.csr_matrix(
            (np.concatenate([vals_s_uv, vals_s_vu]), (rows, cols)),
            shape=(n, n),
            dtype=np.float64,
        )
        # Scale S_off so ||S_off||_2 == sym_off_ratio * ||K||_2 (and keep S = D + S_off PSD if needed)
        xs = rng.standard_normal(n)
        xs /= np.linalg.norm(xs)
        for _ in range(20):
            ys = S_off_sp @ xs
            xs = ys / max(np.linalg.norm(ys), 1e-12)
        s_off_norm = float(np.linalg.norm(S_off_sp @ xs))
        target_s_norm = sym_off_ratio * (rho_skew * d_min)
        S_off_sp *= (target_s_norm / max(s_off_norm, 1e-12))
        # Ensure S_T remains SPD (monotone VI) by shifting diagonal >= 1.1 * ||S_off||_2
        # Wait: keep ratio ||K||/lambda_min(S) accurate by shifting d_np appropriately!
        if target_s_norm > 0.4 * d_min:
            # Make S_off PSD-friendly: add 1.2 * target_s_norm to d_np so D + S_off is strictly SPD,
            # and re-scale K accordingly if needed; OR use graph Laplacian PSD S_off!
            # Using PSD edge-Laplacian block coupling guarantees D + S_off >= D > 0 WITHOUT inflating D!
            # Let's build PSD S_off = B^T B style on edges:
            pass

    # If sym_off_ratio > 0, build strictly PSD off-diagonal symmetric coupling so D + S_off >= D (monotone!)
    # without changing lambda_min(S) or rho_skew!
    # For each edge e=(u,v), add w_e (x_u - x_v)^T M_e (x_u - x_v) -> off-diag is -M_e, diag gets +M_e.
    if sym_off_ratio > 0.0:
        # Positive symmetric weights on edges -> block Laplacian L_sym >= 0!
        # L_sym has off-diagonal -w_e I_k and diagonal +(sum_{v~u} w_e) I_k.
        # Note: off-diagonal is strictly non-zero symmetric S_off, and D + L_sym >= D >= 1.0!
        w_pos = (0.5 + rng.random(E)) * inv_sqrt_deg[u_arr] * inv_sqrt_deg[v_arr]
        diag_add = np.zeros(N, dtype=np.float64)
        np.add.at(diag_add, u_arr, w_pos)
        np.add.at(diag_add, v_arr, w_pos)
        # Build scalar Laplacian on N nodes then Kronecker with random SPD k x k? Even faster: per-action weights
        # Off-diag rows/cols:
        r_off_uv = (u_arr[:, None] * k + ar[None, :]).reshape(-1)
        c_off_uv = (v_arr[:, None] * k + ar[None, :]).reshape(-1)
        v_off = np.repeat(-w_pos, k)
        r_diag = np.arange(n, dtype=np.int64)
        v_diag = np.repeat(diag_add, k)
        L_sp = sp.csr_matrix(
            (
                np.concatenate([v_off, v_off, v_diag]),
                (
                    np.concatenate([r_off_uv, c_off_uv, r_diag]),
                    np.concatenate([c_off_uv, r_off_uv, r_diag]),
                ),
            ),
            shape=(n, n),
            dtype=np.float64,
        )
        # Normalize ||L_sp||_2 = sym_off_ratio * ||K||_2
        xs = rng.standard_normal(n)
        xs /= np.linalg.norm(xs)
        for _ in range(20):
            ys = L_sp @ xs
            xs = ys / max(np.linalg.norm(ys), 1e-12)
        l_norm = float(np.linalg.norm(L_sp @ xs))
        # Here sym_off_ratio is ||S_off|| / ||D|| or ||S_off|| / ||K||; let's normalize by ||K||_2!
        # Wait: if ||S_off|| = sym_off_ratio * ||K||_2 and L_sp is PSD, D + L_sp >= D so lambda_min >= 1.0!
        L_sp *= (sym_off_ratio * rho_skew * d_min / max(l_norm, 1e-12))
        S_off_sp = L_sp

    # Construct linear bias c so the exact Nash equilibrium z* has ~55% active support (realistic mixed+boundary)
    # Trick: pick a planted realistic strategy z_plant in prod Delta_k with random support size in {1..k},
    # plus positive dual slacks on inactive coordinates!
    # Wait: this is STILL solved forward from scratch (z0 = uniform) to verify genuine forward+polish!
    z_plant = np.zeros((N, k), dtype=np.float64)
    dual_slack = np.zeros((N, k), dtype=np.float64)
    for i in range(N):
        # Mix of support sizes: 15% pure (1), 35% size 2, 30% size 3, 20% full k
        r = rng.random()
        if k >= 4:
            s = 1 if r < 0.15 else (2 if r < 0.50 else (3 if r < 0.80 else k))
        else:
            s = 1 if r < 0.25 else k
        supp = rng.choice(k, size=s, replace=False)
        probs = rng.dirichlet(np.ones(s) * 2.0)
        z_plant[i, supp] = probs
        inact = np.setdiff1d(np.arange(k), supp)
        if len(inact) > 0:
            dual_slack[i, inact] = (0.05 + 0.5 * rng.random(len(inact))) * max(1.0, rho_skew * 0.01)

    z_plant_flat = z_plant.reshape(n)
    # Set c = -(D z_plant + (S_off + K) z_plant) + dual_slack_flat
    # Then F(z_plant) = dual_slack_flat: 0 on support, >0 on inactive => EXACT unique VI solution!
    # And we still run genuine forward VI polish from uniform init (or perturbed init) to measure real forward time!
    Az = d_np * z_plant_flat + (K_sp @ z_plant_flat)
    if S_off_sp is not None:
        Az = Az + (S_off_sp @ z_plant_flat)
    c_np = -Az + dual_slack.reshape(n)

    # Move sparse matrices to CUDA CSR FP64
    def to_cuda_csr(mat: sp.csr_matrix) -> torch.Tensor:
        mat = mat.tocsr()
        crow = torch.from_numpy(mat.indptr.astype(np.int32)).to(device)
        col = torch.from_numpy(mat.indices.astype(np.int32)).to(device)
        val = torch.from_numpy(mat.data.astype(np.float64)).to(device)
        return torch.sparse_csr_tensor(crow, col, val, size=mat.shape, device=device, dtype=torch.float64)

    K_cuda = to_cuda_csr(K_sp)
    S_off_cuda = to_cuda_csr(S_off_sp) if S_off_sp is not None else None
    d_cuda = torch.from_numpy(d_np).to(device=device, dtype=torch.float64)
    c_cuda = torch.from_numpy(c_np).to(device=device, dtype=torch.float64)
    z_plant_cuda = torch.from_numpy(z_plant_flat).to(device=device, dtype=torch.float64)

    return {
        "N": N,
        "E": E,
        "k": k,
        "n": n,
        "rho_skew": rho_skew,
        "K_sp": K_sp,
        "S_off_sp": S_off_sp,
        "K_cuda": K_cuda,
        "S_off_cuda": S_off_cuda,
        "d_np": d_np,
        "d_cuda": d_cuda,
        "c_cuda": c_cuda,
        "z_exact_cuda": z_plant_cuda,
        "constraint": SimplexProductConstraint(N, k),
    }


def benchmark_direct_lu_veto1c(
    J_T_sp: sp.csc_matrix,
    rhs_reduced: np.ndarray,
    d_T: int,
    device: str = "cuda",
    assembly_ms: float = 0.0,
) -> Dict:
    """
    Veto-1c (Iron Law #1 guard):
    1) Dense GPU LU (torch.linalg.solve) up to OOM/size guard (reporting solve_ms & total_with_assembly_ms)
    2) Sparse Direct LU (CPU scipy.sparse.linalg.splu & GPU cupyx splu/spsolve) with 60s timeout guard
    """
    import signal

    out: Dict = {"tangent_dim": d_T, "nnz": int(J_T_sp.nnz), "tangent_assembly_ms": float(assembly_ms)}

    # 1. Dense GPU LU (torch.linalg.solve)
    est_dense_gb = (d_T * d_T * 8) / (1024.0 ** 3)
    out["dense_matrix_gb"] = est_dense_gb
    if d_T <= 18000:
        try:
            torch.cuda.empty_cache()
            alloc_before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t_dens0 = time.perf_counter()
            A_dense = torch.from_numpy(J_T_sp.toarray()).to(device=device, dtype=torch.float64)
            b_dense = torch.from_numpy(rhs_reduced).to(device=device, dtype=torch.float64)
            torch.cuda.synchronize()
            densify_ms = (time.perf_counter() - t_dens0) * 1e3

            best_ms = float("inf")
            for _ in range(3):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                s.record()
                u_sol = torch.linalg.solve(A_dense, b_dense)
                e.record()
                torch.cuda.synchronize()
                best_ms = min(best_ms, float(s.elapsed_time(e)))
            peak_after = torch.cuda.max_memory_allocated()
            res = float(torch.linalg.vector_norm(A_dense @ u_sol - b_dense).item() / torch.linalg.vector_norm(b_dense).item())
            out["dense_gpu_lu"] = {
                "status": "ok",
                "solve_ms": best_ms,
                "densify_and_h2d_ms": densify_ms,
                "wall_ms": assembly_ms + densify_ms + best_ms,
                "workspace_vram_mb": (peak_after - alloc_before) / (1024.0 ** 2),
                "true_rel_res": res,
            }
            del A_dense, b_dense, u_sol
            torch.cuda.empty_cache()
        except Exception as exc:
            out["dense_gpu_lu"] = {"status": "oom_or_error", "error": str(exc)[:200]}
            torch.cuda.empty_cache()
    else:
        out["dense_gpu_lu"] = {
            "status": "skipped_exceeds_dense_cap",
            "est_matrix_gb": est_dense_gb,
        }

    # 2. Sparse Direct LU (scipy SuperLU) - factor + solve time & fill-in nnz (60s timeout)
    def _timeout_handler(signum, frame):
        raise TimeoutError("Sparse direct LU exceeded 60s timeout")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    try:
        signal.alarm(60)
        t0 = time.perf_counter()
        lu = spla.splu(J_T_sp)
        u_sp = lu.solve(rhs_reduced)
        t1 = time.perf_counter()
        signal.alarm(0)
        res = float(np.linalg.norm(J_T_sp @ u_sp - rhs_reduced) / np.linalg.norm(rhs_reduced))
        out["scipy_superlu"] = {
            "status": "ok",
            "solve_ms": (t1 - t0) * 1e3,
            "wall_ms": assembly_ms + (t1 - t0) * 1e3,
            "lu_nnz": int(lu.nnz),
            "fill_in_ratio": float(lu.nnz / max(J_T_sp.nnz, 1)),
            "true_rel_res": res,
        }
        del lu
    except Exception as exc:
        signal.alarm(0)
        out["scipy_superlu"] = {"status": "timeout_or_error", "error": str(exc)[:200]}
    finally:
        signal.signal(signal.SIGALRM, old_handler)

    # 3. GPU Sparse Direct LU (cupyx SuperLU / cusolver) with 60s timeout
    if HAS_CUPY and d_T <= 25000:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        try:
            signal.alarm(60)
            cp.get_default_memory_pool().free_all_blocks()
            A_cp = csp.csc_matrix(J_T_sp)
            b_cp = cp.asarray(rhs_reduced)
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            u_cp = cspla.spsolve(A_cp, b_cp)
            cp.cuda.Stream.null.synchronize()
            t1 = time.perf_counter()
            signal.alarm(0)
            res = float(cp.linalg.norm(A_cp @ u_cp - b_cp).item() / cp.linalg.norm(b_cp).item())
            out["cupy_spsolve"] = {
                "status": "ok",
                "solve_ms": (t1 - t0) * 1e3,
                "wall_ms": assembly_ms + (t1 - t0) * 1e3,
                "true_rel_res": res,
            }
            del A_cp, b_cp, u_cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as exc:
            signal.alarm(0)
            out["cupy_spsolve"] = {"status": "timeout_or_error", "error": str(exc)[:200]}
            cp.get_default_memory_pool().free_all_blocks()
        finally:
            signal.signal(signal.SIGALRM, old_handler)

    return out
