"""QBM-DiffSDP: Active-Face Quotient-Manifold Implicit Differentiation Core.

Strictly FP64 outer SDP forward (matrix-free GPU BM-ALM), thin-SVD active-rank
compression, active-face Newton-KKT polish, matrix-free Lanczos dual-slack
global optimality certificate + rank-1 saddle escape, and strictly symmetric
3-block active-face quotient-manifold implicit differentiation (with exact
QR/SVD active-face decoupling and SPD-preconditioned MINRES).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# Isometric symmetric vectorization (svec / smat)
# ---------------------------------------------------------------------------

def svec_indices(r: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.triu_indices(r, r, offset=0, device=device)
    rows, cols = idx[0], idx[1]
    scale = torch.where(rows == cols, torch.ones_like(rows, dtype=torch.float64),
                        torch.full_like(rows, math.sqrt(2.0), dtype=torch.float64))
    return rows, cols, scale


def svec(M: torch.Tensor) -> torch.Tensor:
    """Isometric svec: <svec(A), svec(B)> == tr(A^T B) for symmetric A, B."""
    r = M.shape[0]
    rows, cols, scale = svec_indices(r, M.device)
    return M[rows, cols] * scale


def smat(v: torch.Tensor, r: int) -> torch.Tensor:
    """Inverse of svec."""
    rows, cols, scale = svec_indices(r, v.device)
    M = torch.zeros((r, r), dtype=v.dtype, device=v.device)
    vals = v / scale
    M[rows, cols] = vals
    M[cols, rows] = vals
    return M


# ---------------------------------------------------------------------------
# Matrix-free Structured SDP Representation
# ---------------------------------------------------------------------------

class StructuredSDP:
    """Matrix-free FP64 GPU representation of:
        min_{X >= 0} <C, X>   s.t.  A(X) = b

    Supports:
      - Sparse symmetric cost matrix C (stored as symmetric CSR/COO + diagonal)
      - Unit-diagonal constraints X_ii = b_diag[i]  (i = 0..n-1)
      - Sparse pairwise constraints X_{p_k, q_k} = b_pair[k]
        with A_k = 0.5 * (e_p e_q^T + e_q e_p^T)
      - Rank-2 symmetric balance/fairness constraints:
        A_k = 0.5 * (u_k v_k^T + v_k u_k^T), <A_k, X> = u_k^T X v_k = b_lr[k]
    All operators run in O((nnz(C) + k_pair + n*k_lr) * r) with ZERO n x n dense arrays.
    """

    def __init__(
        self,
        n: int,
        c_row: torch.Tensor,
        c_col: torch.Tensor,
        c_val: torch.Tensor,
        c_diag: Optional[torch.Tensor] = None,
        unit_diag: bool = True,
        b_diag: Optional[torch.Tensor] = None,
        pair_i: Optional[torch.Tensor] = None,
        pair_j: Optional[torch.Tensor] = None,
        b_pair: Optional[torch.Tensor] = None,
        lr_u: Optional[torch.Tensor] = None,  # (k_lr, n)
        lr_v: Optional[torch.Tensor] = None,  # (k_lr, n)
        b_lr: Optional[torch.Tensor] = None,  # (k_lr,)
        Q_null: Optional[torch.Tensor] = None,  # (n, g) orthonormal basis of forbidden subspace F (V = P_F V_tilde)
        device: Optional[torch.device] = None,
    ):
        self.n = int(n)
        self.device = device if device is not None else c_val.device
        self.dtype = torch.float64

        # Store symmetric sparse C (both (i,j) and (j,i) for off-diagonals if needed)
        self.c_row = c_row.to(device=self.device, dtype=torch.long)
        self.c_col = c_col.to(device=self.device, dtype=torch.long)
        self.c_val = c_val.to(device=self.device, dtype=self.dtype)
        self.c_diag = (
            torch.zeros(self.n, dtype=self.dtype, device=self.device)
            if c_diag is None
            else c_diag.to(device=self.device, dtype=self.dtype)
        )

        # Build torch sparse CSR for ultra-fast C @ V on GPU
        self._rebuild_c_sparse()

        # Constraints
        self.unit_diag = bool(unit_diag)
        self.m_diag = self.n if self.unit_diag else 0
        if self.unit_diag:
            self.b_diag = (
                torch.ones(self.n, dtype=self.dtype, device=self.device)
                if b_diag is None
                else b_diag.to(device=self.device, dtype=self.dtype)
            )
        else:
            self.b_diag = torch.empty(0, dtype=self.dtype, device=self.device)

        if pair_i is not None and len(pair_i) > 0:
            self.pair_i = pair_i.to(device=self.device, dtype=torch.long)
            self.pair_j = pair_j.to(device=self.device, dtype=torch.long)
            self.b_pair = b_pair.to(device=self.device, dtype=self.dtype)
            self.m_pair = int(self.pair_i.numel())
        else:
            self.pair_i = torch.empty(0, dtype=torch.long, device=self.device)
            self.pair_j = torch.empty(0, dtype=torch.long, device=self.device)
            self.b_pair = torch.empty(0, dtype=self.dtype, device=self.device)
            self.m_pair = 0

        if lr_u is not None and lr_u.numel() > 0:
            self.lr_u = lr_u.to(device=self.device, dtype=self.dtype)
            self.lr_v = lr_v.to(device=self.device, dtype=self.dtype)
            self.b_lr = b_lr.to(device=self.device, dtype=self.dtype)
            self.m_lr = int(self.lr_u.shape[0])
        else:
            self.lr_u = torch.empty((0, self.n), dtype=self.dtype, device=self.device)
            self.lr_v = torch.empty((0, self.n), dtype=self.dtype, device=self.device)
            self.b_lr = torch.empty(0, dtype=self.dtype, device=self.device)
            self.m_lr = 0

        self.m = self.m_diag + self.m_pair + self.m_lr
        self.b = torch.cat([self.b_diag, self.b_pair, self.b_lr], dim=0)
        # Optional nullspace factorization projector P_F = I - Q_null Q_null^T (External Review P0 #1 for Suite 2)
        self.Q_null = (
            None
            if Q_null is None or Q_null.numel() == 0
            else Q_null.to(device=self.device, dtype=self.dtype).contiguous()
        )

    def P_null(self, Z: torch.Tensor) -> torch.Tensor:
        """Project columns of Z onto ker(Q_null^T) in O(n g r) with zero n x n allocation."""
        if self.Q_null is None:
            return Z
        if Z.ndim == 1:
            return Z - self.Q_null @ (self.Q_null.T @ Z)
        return Z - self.Q_null @ (self.Q_null.T @ Z)

    def _rebuild_c_sparse(self) -> None:
        if self.c_row.numel() > 0:
            # Diagonal contribution from sparse entries (if any)
            mask_diag = self.c_row == self.c_col
            self._c_sparse_diag = torch.zeros(self.n, dtype=self.dtype, device=self.device)
            if mask_diag.any():
                self._c_sparse_diag.index_add_(0, self.c_row[mask_diag], self.c_val[mask_diag])
        else:
            self._c_sparse_diag = torch.zeros(self.n, dtype=self.dtype, device=self.device)

    def clone_with_C(self, c_val: torch.Tensor, c_diag: Optional[torch.Tensor] = None,
                     b: Optional[torch.Tensor] = None) -> "StructuredSDP":
        b_diag = self.b_diag
        b_pair = self.b_pair
        b_lr = self.b_lr
        if b is not None:
            b_diag = b[: self.m_diag]
            b_pair = b[self.m_diag : self.m_diag + self.m_pair]
            b_lr = b[self.m_diag + self.m_pair :]
        return StructuredSDP(
            n=self.n,
            c_row=self.c_row,
            c_col=self.c_col,
            c_val=c_val,
            c_diag=self.c_diag if c_diag is None else c_diag,
            unit_diag=self.unit_diag,
            b_diag=b_diag,
            pair_i=self.pair_i if self.m_pair > 0 else None,
            pair_j=self.pair_j if self.m_pair > 0 else None,
            b_pair=b_pair if self.m_pair > 0 else None,
            lr_u=self.lr_u if self.m_lr > 0 else None,
            lr_v=self.lr_v if self.m_lr > 0 else None,
            b_lr=b_lr if self.m_lr > 0 else None,
            Q_null=self.Q_null,
            device=self.device,
        )

    # --- Matrix-free cost C operations ---
    def C_matmul(self, V: torch.Tensor) -> torch.Tensor:
        """Compute C @ V for V of shape (n, r) or (n,) using fast GPU index_add_ (CUDAGraph-safe)."""
        squeeze = V.ndim == 1
        V2 = V.unsqueeze(1) if squeeze else V
        out = self.c_diag.unsqueeze(1) * V2
        if self.c_row.numel() > 0:
            out.index_add_(0, self.c_row, self.c_val.unsqueeze(1) * V2[self.c_col])
        return out.squeeze(1) if squeeze else out

    def C_dense(self) -> torch.Tensor:
        """Dense C (ONLY for small n <= 1000 baseline verification)."""
        C = torch.diag(self.c_diag)
        if self.c_row.numel() > 0:
            C.index_put_((self.c_row, self.c_col), self.c_val, accumulate=True)
        return C

    # --- Matrix-free constraint A and adjoint A* operations ---
    def A_VVt(self, V: torch.Tensor) -> torch.Tensor:
        """Compute A(V V^T) in R^m for V of shape (n, r)."""
        parts = []
        if self.unit_diag:
            parts.append((V * V).sum(dim=1))
        if self.m_pair > 0:
            parts.append((V[self.pair_i] * V[self.pair_j]).sum(dim=1))
        if self.m_lr > 0:
            uV = self.lr_u @ V  # (m_lr, r)
            vV = self.lr_v @ V  # (m_lr, r)
            parts.append((uV * vV).sum(dim=1))
        return torch.cat(parts, dim=0)

    def A_UVt_sym(self, U: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Compute A(U W^T + W U^T) in R^m for U, W of shape (n, r)."""
        parts = []
        if self.unit_diag:
            parts.append(2.0 * (U * W).sum(dim=1))
        if self.m_pair > 0:
            val = (U[self.pair_i] * W[self.pair_j] + W[self.pair_i] * U[self.pair_j]).sum(dim=1)
            parts.append(val)
        if self.m_lr > 0:
            uU = self.lr_u @ U
            vW = self.lr_v @ W
            uW = self.lr_u @ W
            vU = self.lr_v @ U
            parts.append((uU * vW + uW * vU).sum(dim=1))
        return torch.cat(parts, dim=0)

    def A_UMUt(self, U: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        """Compute A(U M U^T) in R^m for U (n, r) and symmetric M (r, r)."""
        UM = U @ M
        parts = []
        if self.unit_diag:
            parts.append((UM * U).sum(dim=1))
        if self.m_pair > 0:
            parts.append((UM[self.pair_i] * U[self.pair_j]).sum(dim=1))
        if self.m_lr > 0:
            uU = self.lr_u @ U
            vU = self.lr_v @ U
            parts.append(((uU @ M) * vU).sum(dim=1))
        return torch.cat(parts, dim=0)

    def A_dense_mat(self, X: torch.Tensor) -> torch.Tensor:
        """Compute A(X) for dense symmetric X (ONLY for small-n baselines)."""
        parts = []
        if self.unit_diag:
            parts.append(torch.diagonal(X))
        if self.m_pair > 0:
            parts.append(X[self.pair_i, self.pair_j])
        if self.m_lr > 0:
            # u_k^T X v_k
            parts.append(((self.lr_u @ X) * self.lr_v).sum(dim=1))
        return torch.cat(parts, dim=0)

    def AT_y_dense(self, y: torch.Tensor) -> torch.Tensor:
        """Dense A*(y) in S^n (ONLY for small-n baselines)."""
        out = torch.zeros((self.n, self.n), dtype=self.dtype, device=self.device)
        idx = 0
        if self.unit_diag:
            out.diagonal().add_(y[: self.m_diag])
            idx += self.m_diag
        if self.m_pair > 0:
            yp = y[idx : idx + self.m_pair]
            out.index_put_((self.pair_i, self.pair_j), 0.5 * yp, accumulate=True)
            out.index_put_((self.pair_j, self.pair_i), 0.5 * yp, accumulate=True)
            idx += self.m_pair
        if self.m_lr > 0:
            yl = y[idx:]
            # sum_k yl_k * 0.5 * (u_k v_k^T + v_k u_k^T)
            wu = self.lr_u * (0.5 * yl).unsqueeze(1)
            out = out + wu.T @ self.lr_v + self.lr_v.T @ wu
        return out

    def AT_y_V(self, y: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """Compute A*(y) @ V in O((n + m_pair + n*m_lr) * r)."""
        squeeze = V.ndim == 1
        V2 = V.unsqueeze(1) if squeeze else V
        out = torch.zeros_like(V2)
        idx = 0
        if self.unit_diag:
            out = out + y[: self.m_diag].unsqueeze(1) * V2
            idx += self.m_diag
        if self.m_pair > 0:
            yp = (0.5 * y[idx : idx + self.m_pair]).unsqueeze(1)
            out.index_add_(0, self.pair_i, yp * V2[self.pair_j])
            out.index_add_(0, self.pair_j, yp * V2[self.pair_i])
            idx += self.m_pair
        if self.m_lr > 0:
            yl = (0.5 * y[idx:]).unsqueeze(1)  # (m_lr, 1)
            vV = self.lr_v @ V2  # (m_lr, r)
            uV = self.lr_u @ V2  # (m_lr, r)
            out = out + self.lr_u.T @ (yl * vV) + self.lr_v.T @ (yl * uV)
        return out.squeeze(1) if squeeze else out

    def S_V(self, y: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """Compute S @ V = P_F (C - A*(y)) P_F V (equals (C - A*(y)) V when Q_null is None)."""
        Vp = self.P_null(V)
        out = self.C_matmul(Vp) - self.AT_y_V(y, Vp)
        return self.P_null(out)

    def diag_S(self, y: torch.Tensor) -> torch.Tensor:
        """Exact diagonal of S = C - A*(y) in O(n + m_lr * n)."""
        d = self.c_diag + self._c_sparse_diag
        idx = 0
        if self.unit_diag:
            d = d - y[: self.m_diag]
            idx += self.m_diag
        if self.m_pair > 0:
            # pair_i != pair_j normally, handle diagonal pairs if any
            same = self.pair_i == self.pair_j
            if same.any():
                d = d.clone()
                d.index_add_(0, self.pair_i[same], -y[idx : idx + self.m_pair][same])
            idx += self.m_pair
        if self.m_lr > 0:
            yl = y[idx:]
            d = d - (yl.unsqueeze(1) * (self.lr_u * self.lr_v)).sum(dim=0)
        return d

    def assemble_JM(self, U: torch.Tensor) -> torch.Tensor:
        """Assemble exact m x d_M active-face Jacobian J_M in svec basis in O(m r*^2)."""
        r = U.shape[1]
        rows, cols, scale = svec_indices(r, self.device)
        d_M = rows.numel()
        JM = torch.empty((self.m, d_M), dtype=self.dtype, device=self.device)
        idx = 0
        if self.unit_diag:
            # (U M U^T)_{ii} = sum_{a<=b} (scale_{ab} * U_{ia} U_{ib}) * svec(M)_{ab}
            # Wait: for off-diag a<b, M_{ab} appears twice: 2 U_{ia} U_{ib} M_{ab} = sqrt(2) U_{ia} U_{ib} * (sqrt(2) M_{ab})!
            JM[: self.m_diag] = U[:, rows] * U[:, cols] * scale.unsqueeze(0)
            idx += self.m_diag
        if self.m_pair > 0:
            Ui = U[self.pair_i]  # (m_pair, r)
            Uj = U[self.pair_j]
            # For a==b: Ui_a Uj_a * M_aa
            # For a<b: (Ui_a Uj_b + Ui_b Uj_a) M_ab = ((Ui_a Uj_b + Ui_b Uj_a)/sqrt(2)) * (sqrt(2) M_ab)
            # Notice scale = 1 for a==b, sqrt(2) for a<b => 0.5*(Ui_a Uj_b + Ui_b Uj_a)*scale!
            # Check a==b: 0.5*(2 Ui_a Uj_a)*1 = Ui_a Uj_a.
            # Check a<b: 0.5*(Ui_a Uj_b + Ui_b Uj_a)*sqrt(2) = (Ui_a Uj_b + Ui_b Uj_a)/sqrt(2). EXACT!
            JM[idx : idx + self.m_pair] = (
                0.5 * (Ui[:, rows] * Uj[:, cols] + Ui[:, cols] * Uj[:, rows]) * scale.unsqueeze(0)
            )
            idx += self.m_pair
        if self.m_lr > 0:
            uU = self.lr_u @ U  # (m_lr, r)
            vU = self.lr_v @ U  # (m_lr, r)
            JM[idx:] = (
                0.5 * (uU[:, rows] * vU[:, cols] + uU[:, cols] * vU[:, rows]) * scale.unsqueeze(0)
            )
        return JM

    def approx_schur_diag(
        self, U: torch.Tensor, Sigma: torch.Tensor, inv_d_perp: torch.Tensor
    ) -> torch.Tensor:
        """Positive diagonal approximation of J_perp D_perp^{-1} J_perp^* for SPD preconditioning."""
        US = U * Sigma.unsqueeze(0)  # (n, r*)
        row_norm2 = (US * US).sum(dim=1)  # (n,)
        parts = []
        if self.unit_diag:
            parts.append(4.0 * inv_d_perp * row_norm2)
        if self.m_pair > 0:
            parts.append(
                inv_d_perp[self.pair_i] * row_norm2[self.pair_j]
                + inv_d_perp[self.pair_j] * row_norm2[self.pair_i]
            )
        if self.m_lr > 0:
            # J_perp^*(e_k) = P_perp (u_k (v_k^T U Sigma) + v_k (u_k^T U Sigma))
            vUS = self.lr_v @ US  # (m_lr, r*)
            uUS = self.lr_u @ US  # (m_lr, r*)
            u_norm2 = (self.lr_u * self.lr_u * inv_d_perp.unsqueeze(0)).sum(dim=1)
            v_norm2 = (self.lr_v * self.lr_v * inv_d_perp.unsqueeze(0)).sum(dim=1)
            uv_dot = (self.lr_u * self.lr_v * inv_d_perp.unsqueeze(0)).sum(dim=1)
            val = (
                u_norm2 * (vUS * vUS).sum(dim=1)
                + v_norm2 * (uUS * uUS).sum(dim=1)
                + 2.0 * uv_dot * (vUS * uUS).sum(dim=1)
            )
            parts.append(val.clamp_min(1e-8))
        return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Matrix-free Deflated Lanczos for lambda_min(S_perp) & global optimality
# ---------------------------------------------------------------------------

def estimate_spectral_norm(matvec, n: int, device: torch.device, iters: int = 8) -> float:
    gen = torch.Generator(device=device)
    gen.manual_seed(17)
    v = torch.randn(n, dtype=torch.float64, device=device, generator=gen)
    v = v / v.norm().clamp_min(1e-30)
    est = 1.0
    for _ in range(iters):
        w = matvec(v)
        est = float(w.norm().item())
        if est < 1e-14:
            return 1.0
        v = w / est
    return est


def lanczos_min_eig(
    matvec,
    n: int,
    device: torch.device,
    k: int = 30,
    U_orth: Optional[torch.Tensor] = None,
    seed: int = 0,
    deflation_shift: Optional[float] = None,
) -> Tuple[float, torch.Tensor]:
    """Matrix-free Deflated Lanczos with full reorthogonalization in FP64.
    Per external review P0 #2: when U_orth is provided (n, r*), runs strictly on
    the deflated operator S_def = P_perp S* P_perp + alpha U U^T (alpha > ||S*||_2)
    projected to col(U)^perp so Lanczos NEVER stalls in the r*-dim zero eigenspace col(U).
    Returns (lambda_min, v_min) with ||v_min||_2 = 1.
    """
    eff_dim = n - (U_orth.shape[1] if U_orth is not None else 0)
    k_eff = min(k, max(1, eff_dim))

    if U_orth is not None and U_orth.shape[1] > 0:
        alpha_shift = (
            deflation_shift
            if deflation_shift is not None
            else max(2.0 * estimate_spectral_norm(matvec, n, device, iters=6), 10.0)
        )

        def op(vec: torch.Tensor) -> torch.Tensor:
            vp = vec - U_orth @ (U_orth.T @ vec)
            sv = matvec(vp)
            sv_p = sv - U_orth @ (U_orth.T @ sv)
            return sv_p + alpha_shift * (U_orth @ (U_orth.T @ vec))
    else:
        op = matvec

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    q = torch.randn(n, dtype=torch.float64, device=device, generator=gen)
    if U_orth is not None and U_orth.shape[1] > 0:
        q = q - U_orth @ (U_orth.T @ q)
        q = q - U_orth @ (U_orth.T @ q)
    q = q / q.norm().clamp_min(1e-30)

    Q = torch.empty((n, k_eff), dtype=torch.float64, device=device)
    alphas = torch.zeros(k_eff, dtype=torch.float64, device=device)
    betas = torch.zeros(k_eff, dtype=torch.float64, device=device)

    actual_k = 0
    for j in range(k_eff):
        Q[:, j] = q
        w = op(q)
        if U_orth is not None and U_orth.shape[1] > 0:
            w = w - U_orth @ (U_orth.T @ w)
        alpha = torch.dot(q, w)
        alphas[j] = alpha
        w = w - alpha * q
        if j > 0:
            w = w - betas[j - 1] * Q[:, j - 1]
        # Full two-pass CGS reorthogonalization for FP64 orthogonality
        Qj = Q[:, : j + 1]
        w = w - Qj @ (Qj.T @ w)
        w = w - Qj @ (Qj.T @ w)
        if U_orth is not None and U_orth.shape[1] > 0:
            w = w - U_orth @ (U_orth.T @ w)
        beta = w.norm()
        actual_k = j + 1
        if beta < 1e-13 or j + 1 == k_eff:
            break
        betas[j] = beta
        q = w / beta

    T = torch.diag(alphas[:actual_k])
    if actual_k > 1:
        off = betas[: actual_k - 1]
        idx = torch.arange(actual_k - 1, device=device)
        T[idx, idx + 1] = off
        T[idx + 1, idx] = off
    eigvals, eigvecs = torch.linalg.eigh(T)
    lam_min = float(eigvals[0].item())
    v_min = Q[:, :actual_k] @ eigvecs[:, 0]
    if U_orth is not None and U_orth.shape[1] > 0:
        v_min = v_min - U_orth @ (U_orth.T @ v_min)
    v_min = v_min / v_min.norm().clamp_min(1e-30)
    return lam_min, v_min


# ---------------------------------------------------------------------------
# Preconditioned MINRES (Paige-Saunders) in FP64 on GPU
# ---------------------------------------------------------------------------

def preconditioned_minres(
    matvec,
    rhs: torch.Tensor,
    precond=None,
    tol: float = 1e-11,
    max_iter: int = 1000,
    x0: Optional[torch.Tensor] = None,
    check_every: int = 20,
    time_limit_s: Optional[float] = None,
    use_cuda_graph: bool = True,
) -> Tuple[torch.Tensor, Dict]:
    """Zero-sync GPU FP64 Preconditioned MINRES (Paige-Saunders) with optional CUDAGraph capture.
    Used identically across QBM-DiffSDP, Veto-1a, Veto-1a+ (Bellon), and dOPT-MF for 100% G8/G12 parity.
    """
    dtype = rhs.dtype
    device = rhs.device
    if precond is None:
        precond = lambda v: v

    t_start = time.perf_counter() if time_limit_s is not None else 0.0
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r1 = rhs - matvec(x) if x0 is not None else rhs.clone()
    y = precond(r1)
    beta1_sq = float(torch.dot(r1, y).item())
    if beta1_sq <= 0.0:
        return x, {"iters": 0, "rel_res": 0.0, "converged": True, "timed_out": False}
    beta1_f = math.sqrt(beta1_sq)
    rhs_norm = float(rhs.norm().item())
    if rhs_norm < 1e-30:
        return x, {"iters": 0, "rel_res": 0.0, "converged": True, "timed_out": False}

    zero = torch.zeros((), dtype=dtype, device=device)
    one = torch.ones((), dtype=dtype, device=device)
    eps_floor = torch.tensor(1e-30, dtype=dtype, device=device)

    oldb = zero.clone()
    beta = torch.tensor(beta1_f, dtype=dtype, device=device)
    dbar = zero.clone()
    epsln = zero.clone()
    phibar = beta.clone()
    r2 = r1.clone()
    w = torch.zeros_like(rhs)
    w2 = torch.zeros_like(rhs)
    cs = -one.clone()
    sn = zero.clone()

    def step_body(first_step: bool = False) -> None:
        inv_beta = one / torch.maximum(beta, eps_floor)
        v = y * inv_beta
        mv = matvec(v)
        if not first_step:
            mv = mv - (beta / torch.maximum(oldb, eps_floor)) * r1
        alfa = torch.dot(v, mv)
        mv = mv - (alfa * inv_beta) * r2
        r1.copy_(r2)
        r2.copy_(mv)
        y.copy_(precond(r2))
        oldb.copy_(beta)
        beta.copy_(torch.sqrt(torch.clamp(torch.dot(r2, y), min=0.0)))

        oldeps = epsln.clone()
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln.copy_(sn * beta)
        dbar.copy_(-cs * beta)

        gamma = torch.maximum(torch.hypot(gbar, beta), eps_floor)
        cs.copy_(gbar / gamma)
        sn.copy_(beta / gamma)
        phi = cs * phibar
        phibar.copy_(sn * phibar)

        w_new = (v - oldeps * w2 - delta * w) / gamma
        w2.copy_(w)
        w.copy_(w_new)
        x.copy_(x + phi * w)

    # Iteration 1 (always eager since it skips the r1 term)
    iters = 1
    converged = False
    timed_out = False
    step_body(first_step=True)
    if float(phibar.item()) / beta1_f <= tol or float(beta.item()) < 1e-28:
        true_res = float((rhs - matvec(x)).norm().item() / rhs_norm)
        if true_res <= tol * 5.0 or float(beta.item()) < 1e-28:
            return x, {"iters": 1, "rel_res": true_res, "converged": True, "timed_out": False}

    # Capture it >= 2 step in a CUDAGraph when running on CUDA!
    cg = None
    if use_cuda_graph and device.type == "cuda" and max_iter >= 10:
        try:
            # Backup state after iter 1 before warmup/capture
            state_tensors = [x, r1, r2, y, w, w2, oldb, beta, dbar, epsln, phibar, cs, sn]
            backups = [t.clone() for t in state_tensors]
            s_cap = torch.cuda.Stream(device=device)
            s_cap.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s_cap):
                for _ in range(2):
                    step_body(first_step=False)
            torch.cuda.current_stream(device=device).wait_stream(s_cap)
            # Restore exact iter-1 state and capture!
            for t, b in zip(state_tensors, backups):
                t.copy_(b)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                step_body(first_step=False)
            # Restore iter-1 state (capture does not execute, but restore defensively)
            for t, b in zip(state_tensors, backups):
                t.copy_(b)
            del backups
        except Exception:
            cg = None

    for it in range(2, max_iter + 1):
        iters = it
        if cg is not None:
            cg.replay()
        else:
            step_body(first_step=False)

        if (it % check_every == 0) or (it == max_iter):
            phibar_f = float(phibar.item())
            beta_f = float(beta.item())
            if phibar_f / beta1_f <= tol or beta_f < 1e-28:
                true_res = float((rhs - matvec(x)).norm().item() / rhs_norm)
                if true_res <= tol * 5.0 or beta_f < 1e-28:
                    converged = True
                    break
            if time_limit_s is not None and (time.perf_counter() - t_start) > time_limit_s:
                timed_out = True
                break

    final_res = float((rhs - matvec(x)).norm().item() / max(rhs_norm, 1e-30))
    return x, {
        "iters": iters,
        "rel_res": final_res,
        "converged": converged or final_res <= tol * 10.0,
        "timed_out": timed_out,
    }


# ---------------------------------------------------------------------------
# Active-Face Quotient-Manifold 3-Block KKT Operator & Solver
# ---------------------------------------------------------------------------

class ActiveFaceKKT:
    """Strictly symmetric 3-block active-face KKT operator:
        [ 2 S_perp      0      -J_perp^* ] [ W_perp ]   [ r_perp ]
        [    0          0      -J_M^*    ] [ W_M    ] = [ r_M    ]
        [ -J_perp     -J_M         0     ] [ W_y    ]   [ r_y    ]
    with exact QR/SVD decoupling of J_M and SPD-preconditioned MINRES on (W_perp, W_{y,perp}).
    """

    def __init__(
        self,
        sdp: StructuredSDP,
        U: torch.Tensor,      # (n, r*) orthonormal
        Sigma: torch.Tensor,  # (r*,) > 0
        y: torch.Tensor,      # (m,)
        delta_perp_thresh: float = 1e-6,
        delta_perp_val: float = 1e-6,
        lanczos_steps: int = 25,
        check_lanczos: bool = True,
        lam_min_S_perp: Optional[float] = None,
    ):
        self.sdp = sdp
        self.U = U
        self.Sigma = Sigma
        self.y = y
        self.n, self.r = U.shape
        self.m = sdp.m
        self.d_M = self.r * (self.r + 1) // 2
        self.US = U * Sigma.unsqueeze(0)  # (n, r*)

        # 1. Assemble tiny m x d_M active-face Jacobian J_M & QR-accelerated thin SVD
        self.JM = sdp.assemble_JM(U)  # (m, d_M)
        if self.d_M > 0:
            if self.m >= self.d_M:
                Q_qr, R_qr = torch.linalg.qr(self.JM, mode="reduced")
                U_r, sm, Vmt = torch.linalg.svd(R_qr, full_matrices=False)
                Qm = Q_qr @ U_r
            else:
                Qm, sm, Vmt = torch.linalg.svd(self.JM, full_matrices=False)
            self.s_JM = sm
            self.sigma_min_JM = float(sm[-1].item()) if sm.numel() > 0 else 0.0
            self.sigma_max_JM = float(sm[0].item()) if sm.numel() > 0 else 0.0
            tol_deg = 1e-10 * max(self.sigma_max_JM, 1.0)
            self.rank_JM = int((sm > tol_deg).sum().item())
            self.Q_M = Qm[:, : self.rank_JM]
            self.s_M_act = sm[: self.rank_JM]
            self.Vt_M = Vmt[: self.rank_JM, :]
        else:
            self.s_JM = torch.empty(0, dtype=torch.float64, device=sdp.device)
            self.sigma_min_JM = 0.0
            self.sigma_max_JM = 0.0
            self.rank_JM = 0
            self.Q_M = torch.empty((self.m, 0), dtype=torch.float64, device=sdp.device)
            self.s_M_act = torch.empty(0, dtype=torch.float64, device=sdp.device)
            self.Vt_M = torch.empty((0, 0), dtype=torch.float64, device=sdp.device)

        self.U_block = (
            U if sdp.Q_null is None else torch.cat([U, sdp.Q_null], dim=1).contiguous()
        )
        # 2. Reuse cached forward lam_min(S_perp) (A4 fix: zero redundant Lanczos in backward!)
        # Only run deflated Lanczos if caller did not supply cached lam_min_S_perp and check_lanczos=True.
        self.delta_perp = 0.0
        self.delta_perp_triggered = False
        self.lam_min_S_perp = float("nan")
        if lam_min_S_perp is not None and math.isfinite(lam_min_S_perp):
            self.lam_min_S_perp = float(lam_min_S_perp)
            if self.lam_min_S_perp < delta_perp_thresh:
                self.delta_perp = float(delta_perp_thresh - self.lam_min_S_perp)
                self.delta_perp_triggered = True
        elif check_lanczos:
            lam_perp, _ = lanczos_min_eig(
                lambda v: sdp.S_V(y, v),
                self.n,
                sdp.device,
                k=lanczos_steps,
                U_orth=self.U_block,
                seed=7,
            )
            self.lam_min_S_perp = lam_perp
            if lam_perp < delta_perp_thresh:
                self.delta_perp = float(delta_perp_thresh - lam_perp)
                self.delta_perp_triggered = True

        # 3. Precompute SPD diagonal preconditioner blocks
        d_S = 2.0 * sdp.diag_S(y) + self.delta_perp
        pos_vals = d_S[d_S > 0]
        floor_S = float(pos_vals.median().item()) * 1e-3 if pos_vals.numel() > 0 else 1.0
        floor_S = max(floor_S, 1e-4)
        self.d_perp = d_S.clamp_min(floor_S)
        self.inv_d_perp = 1.0 / self.d_perp

        h_y = sdp.approx_schur_diag(U, Sigma, self.inv_d_perp)
        med_hy = float(h_y.median().item()) if h_y.numel() > 0 else 1.0
        self.inv_h_y = 1.0 / h_y.clamp_min(max(med_hy * 1e-4, 1e-6))

    def P_perp(self, Z: torch.Tensor) -> torch.Tensor:
        return Z - self.U_block @ (self.U_block.T @ Z)

    def P_QM_perp(self, v: torch.Tensor) -> torch.Tensor:
        if self.rank_JM == 0:
            return v
        return v - self.Q_M @ (self.Q_M.T @ v)

    def S_perp_apply(self, W_perp: torch.Tensor) -> torch.Tensor:
        Z = self.P_perp(W_perp)
        out = 2.0 * self.sdp.S_V(self.y, Z)
        if self.delta_perp > 0.0:
            out = out + self.delta_perp * Z
        return self.P_perp(out)

    def J_perp(self, W_perp: torch.Tensor) -> torch.Tensor:
        return self.sdp.A_UVt_sym(self.P_perp(W_perp), self.US)

    def J_perp_T(self, wy: torch.Tensor) -> torch.Tensor:
        return self.P_perp(2.0 * self.sdp.AT_y_V(wy, self.US))

    def apply_3block(
        self, W_perp: torch.Tensor, W_M_svec: torch.Tensor, W_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 3-block active-face KKT matvec."""
        Wp = self.P_perp(W_perp)
        out_perp = self.S_perp_apply(Wp) - self.J_perp_T(W_y)
        out_M = -(self.JM.T @ W_y)
        out_y = -self.J_perp(Wp) - (self.JM @ W_M_svec)
        return out_perp, out_M, out_y

    def check_symmetry(self, n_trials: int = 8, seed: int = 123) -> float:
        """Explicitly verify exact self-adjointness of the 3-block operator (< 1e-12)."""
        gen = torch.Generator(device=self.sdp.device)
        gen.manual_seed(seed)
        max_rel_err = 0.0
        for _ in range(n_trials):
            a_p = self.P_perp(torch.randn((self.n, self.r), dtype=torch.float64, device=self.sdp.device, generator=gen))
            a_m = torch.randn(self.d_M, dtype=torch.float64, device=self.sdp.device, generator=gen)
            a_y = torch.randn(self.m, dtype=torch.float64, device=self.sdp.device, generator=gen)

            b_p = self.P_perp(torch.randn((self.n, self.r), dtype=torch.float64, device=self.sdp.device, generator=gen))
            b_m = torch.randn(self.d_M, dtype=torch.float64, device=self.sdp.device, generator=gen)
            b_y = torch.randn(self.m, dtype=torch.float64, device=self.sdp.device, generator=gen)

            Ka_p, Ka_m, Ka_y = self.apply_3block(a_p, a_m, a_y)
            Kb_p, Kb_m, Kb_y = self.apply_3block(b_p, b_m, b_y)

            lhs = (Ka_p * b_p).sum() + torch.dot(Ka_m, b_m) + torch.dot(Ka_y, b_y)
            rhs = (a_p * Kb_p).sum() + torch.dot(a_m, Kb_m) + torch.dot(a_y, Kb_y)
            denom = (
                math.sqrt(float((a_p * a_p).sum() + (a_m * a_m).sum() + (a_y * a_y).sum()))
                * math.sqrt(float((Kb_p * Kb_p).sum() + (Kb_m * Kb_m).sum() + (Kb_y * Kb_y).sum()))
                + 1e-30
            )
            err = abs(float((lhs - rhs).item())) / denom
            max_rel_err = max(max_rel_err, err)
        return max_rel_err

    def solve(
        self,
        r_perp: torch.Tensor,
        r_M_svec: torch.Tensor,
        r_y: torch.Tensor,
        tol: float = 1e-11,
        max_iter: int = 1000,
        use_precond: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """Solve the 3-block active-face KKT system via exact QR/SVD decoupling of J_M
        + SPD-preconditioned MINRES on (W_perp, W_{y,perp}).
        """
        r_perp = self.P_perp(r_perp)

        # Step 1: Exact closed-form W_{y,parallel} in col(Q_M) from -J_M^T W_y = r_M
        if self.rank_JM > 0:
            # J_M^T W_y = V_M diag(s_M) Q_M^T W_y = -r_M  => Q_M^T W_y = -diag(s_M)^{-1} V_M^T r_M
            coeff_y = -(self.Vt_M @ r_M_svec) / self.s_M_act
            W_y_par = self.Q_M @ coeff_y
        else:
            W_y_par = torch.zeros(self.m, dtype=torch.float64, device=self.sdp.device)

        # Step 2: Reduced strictly symmetric 2-block system on U_perp x col(Q_M)^perp
        rhs_perp = self.P_perp(r_perp + self.J_perp_T(W_y_par))
        rhs_y_perp = self.P_QM_perp(r_y)

        nr = self.n * self.r

        def pack(wp: torch.Tensor, wy: torch.Tensor) -> torch.Tensor:
            return torch.cat([wp.reshape(-1), wy], dim=0)

        def unpack(vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return vec[:nr].reshape(self.n, self.r), vec[nr:]

        def matvec_red(vec: torch.Tensor) -> torch.Tensor:
            wp, wy = unpack(vec)
            # Single-pass S_perp(wp) - J_perp^T(wy) with ONE P_perp projection (v is already in U_perp)
            sv = self.sdp.S_V(self.y, wp)
            if self.delta_perp > 0.0:
                sv = sv + (0.5 * self.delta_perp) * wp
            op = 2.0 * (sv - self.sdp.AT_y_V(wy, self.US))
            op = self.P_perp(op)
            oy = -self.P_QM_perp(self.sdp.A_UVt_sym(wp, self.US))
            return pack(op, oy)

        if use_precond:
            def precond_red(vec: torch.Tensor) -> torch.Tensor:
                wp, wy = unpack(vec)
                wp = self.P_perp(self.inv_d_perp.unsqueeze(1) * wp)
                wy = self.P_QM_perp(self.inv_h_y * wy)
                return pack(wp, wy)
        else:
            precond_red = None

        rhs_vec = pack(rhs_perp, rhs_y_perp)
        sol_vec, info = preconditioned_minres(
            matvec_red, rhs_vec, precond=precond_red, tol=tol, max_iter=max_iter
        )
        W_perp, W_y_perp = unpack(sol_vec)
        W_perp = self.P_perp(W_perp)
        W_y_perp = self.P_QM_perp(W_y_perp)
        W_y = W_y_par + W_y_perp

        # Step 3: Exact closed-form W_M from -Q_M^T J_perp W_perp - Q_M^T J_M W_M = Q_M^T r_y
        if self.rank_JM > 0:
            rem_y = -(self.Q_M.T @ (r_y + self.J_perp(W_perp)))
            W_M_svec = self.Vt_M.T @ (rem_y / self.s_M_act)
        else:
            W_M_svec = torch.zeros(self.d_M, dtype=torch.float64, device=self.sdp.device)

        # Verify full 3-block KKT residual
        rp_chk, rm_chk, ry_chk = self.apply_3block(W_perp, W_M_svec, W_y)
        res_num = math.sqrt(
            float(
                ((rp_chk - r_perp) ** 2).sum()
                + ((rm_chk - r_M_svec) ** 2).sum()
                + ((ry_chk - r_y) ** 2).sum()
            )
        )
        res_den = math.sqrt(
            float((r_perp ** 2).sum() + (r_M_svec ** 2).sum() + (r_y ** 2).sum())
        ) + 1e-30
        info["full_3block_rel_res"] = res_num / res_den
        info["sigma_min_JM"] = self.sigma_min_JM
        info["lam_min_S_perp"] = self.lam_min_S_perp
        info["delta_perp_triggered"] = self.delta_perp_triggered
        info["delta_perp"] = self.delta_perp
        return W_perp, W_M_svec, W_y, info


# ---------------------------------------------------------------------------
# GPU FP64 Forward BM-ALM + Thin-SVD Compression + Active-Face Newton Polish
# + Lanczos Certificate + Rank-1 Saddle Escape
# ---------------------------------------------------------------------------

def _alm_constraint_weights(sdp: StructuredSDP) -> torch.Tensor:
    """Per-constraint diagonal scaling for BM-ALM penalty so global low-rank constraints
    (e.g. (1/n) 1^T X 1 = gamma = O(n)) have O(1) Hessian stiffness matching unit-diagonal rows.
    Does NOT alter the SDP feasible set A(X) = b.
    """
    w = torch.ones(sdp.m, dtype=sdp.dtype, device=sdp.device)
    if sdp.m_lr > 0:
        start = sdp.m_diag + sdp.m_pair
        b_lr = sdp.b[start:]
        # ||J_bal(V)||_F^2 ~ 4 * max(1, |b_k|) => scale penalty by 1 / max(1, |b_k|)
        w[start:] = 1.0 / b_lr.abs().clamp_min(1.0)
    return w


def _lbfgs_minimize_alm(
    sdp: StructuredSDP,
    V0: torch.Tensor,
    y: torch.Tensor,
    rho: float,
    w_alm: Optional[torch.Tensor] = None,
    max_iters: int = 80,
    grad_tol: float = 1e-7,
    history: int = 10,
) -> Tuple[torch.Tensor, int]:
    """Fast GPU FP64 L-BFGS inner solver for the BM-ALM subproblem."""
    V = V0.clone()
    rho_vec = (rho * w_alm) if w_alm is not None else None

    def obj_and_grad(V_cur: torch.Tensor) -> Tuple[float, torch.Tensor]:
        Vp = sdp.P_null(V_cur)
        CV = sdp.C_matmul(Vp)
        viol = sdp.A_VVt(Vp) - sdp.b
        if rho_vec is not None:
            r_viol = rho_vec * viol
            y_eff = y - r_viol
            pen = 0.5 * torch.dot(viol, r_viol)
        else:
            y_eff = y - rho * viol
            pen = 0.5 * rho * torch.dot(viol, viol)
        AT_V = sdp.AT_y_V(y_eff, Vp)
        grad = 2.0 * sdp.P_null(CV - AT_V)
        f = float((Vp * CV).sum() - torch.dot(y, viol) + pen)
        return f, grad

    f, g = obj_and_grad(V)
    s_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    rho_list: List[float] = []

    it_used = 0
    for it in range(max_iters):
        it_used = it + 1
        gnorm = float(g.norm().item())
        if gnorm <= grad_tol * max(1.0, float(V.norm().item())):
            break

        # Two-loop L-BFGS recursion
        q = g.clone()
        alphas = []
        for s_k, y_k, r_k in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = r_k * float((s_k * q).sum().item())
            alphas.append(a)
            q = q - a * y_k
        if s_list:
            sy = float((s_list[-1] * y_list[-1]).sum().item())
            yy = float((y_list[-1] * y_list[-1]).sum().item())
            gamma = sy / max(yy, 1e-30)
            r_dir = gamma * q
        else:
            r_dir = q / max(gnorm, 1.0)
        for s_k, y_k, r_k, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            b = r_k * float((y_k * r_dir).sum().item())
            r_dir = r_dir + s_k * (a - b)
        d = -r_dir
        dg = float((d * g).sum().item())
        if dg >= 0.0:
            d = -g
            dg = -gnorm * gnorm
            s_list.clear()
            y_list.clear()
            rho_list.clear()

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        for _ in range(20):
            V_try = V + step * d
            f_try, g_try = obj_and_grad(V_try)
            if math.isfinite(f_try) and f_try <= f + 1e-4 * step * dg:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s_vec = V_try - V
        y_vec = g_try - g
        sy = float((s_vec * y_vec).sum().item())
        if sy > 1e-16 * float(s_vec.norm().item() * y_vec.norm().item()):
            if len(s_list) >= history:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(s_vec)
            y_list.append(y_vec)
            rho_list.append(1.0 / sy)
        V, f, g = V_try, f_try, g_try

    return V, it_used


def active_rank_newton_polish(
    sdp: StructuredSDP,
    U: torch.Tensor,
    Sigma: torch.Tensor,
    y: torch.Tensor,
    max_steps: int = 10,
    target_tol: float = 1e-11,
    minres_tol: float = 1e-12,
    minres_max_iter: int = 800,
    allow_rank_drop: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """Rank-adaptive active-face Newton-KKT polish driving ||S* U||_F <= 1e-10
    and ||A(X)-b||_inf <= 1e-10 via quadratic Newton steps reusing ActiveFaceKKT.
    Automatically handles face rank drop when a vanishing singular mode tries
    to cross the PSD boundary (lambda_min(Sigma^2 + dM) <= 0).
    """
    U_cur, S_cur, y_cur = U.clone(), Sigma.clone(), y.clone()
    steps_done = 0
    rank_drops = 0

    def kkt_residuals(U_c, S_c, y_c):
        V_c = U_c * S_c.unsqueeze(0)
        SV = sdp.S_V(y_c, V_c)  # S U Sigma
        SU = sdp.S_V(y_c, U_c)
        prim = sdp.A_VVt(V_c) - sdp.b
        r_perp = -2.0 * (SV - U_c @ (U_c.T @ SV))
        UtSU = U_c.T @ SU
        UtSU = 0.5 * (UtSU + UtSU.T)
        r_M = -svec(UtSU)
        # Linearized primal feasibility: A(X + dX) = b => -J_perp(d_perp) - J_M(d_M) = +prim
        r_y = prim
        merit = float((r_perp * r_perp).sum().item() + (r_M * r_M).sum().item() + (r_y * r_y).sum().item())
        return r_perp, r_M, r_y, float(SU.norm().item()), float(prim.abs().max().item()), merit

    r_perp, r_M, r_y, su_norm, prim_inf, merit = kkt_residuals(U_cur, S_cur, y_cur)
    init_su = su_norm
    init_prim = prim_inf

    for step_idx in range(max_steps):
        if su_norm <= target_tol and prim_inf <= target_tol:
            break
        kkt = ActiveFaceKKT(
            sdp, U_cur, S_cur, y_cur,
            delta_perp_thresh=1e-7, delta_perp_val=1e-7,
            lanczos_steps=16, check_lanczos=(step_idx == 0 or su_norm > 1e-3),
        )
        cur_tol = min(minres_tol, max(1e-13, 1e-3 * math.sqrt(merit) / max(1.0, float(S_cur.norm().item()))))
        eff_max_iter = max(minres_max_iter, min(2500, sdp.n))
        d_perp, d_M_svec, d_y, kkt_inf = kkt.solve(
            r_perp, r_M, r_y, tol=cur_tol, max_iter=eff_max_iter, use_precond=True
        )
        d_M = smat(d_M_svec, U_cur.shape[1])

        S2 = torch.diag(S_cur * S_cur)
        # Check if full Newton step wants to drop a genuinely vanishing mode across the PSD boundary!
        M_full = 0.5 * ((S2 + d_M) + (S2 + d_M).T)
        ev_full, ec_full = torch.linalg.eigh(M_full)
        if (
            allow_rank_drop
            and U_cur.shape[1] > 1
            and kkt_inf.get("full_3block_rel_res", 1.0) < 1e-3
            and float(ev_full[0].item()) <= 0.0
        ):
            pos_mask = ev_full > 1e-6 * float(ev_full[-1].item())
            r_new = max(1, int(pos_mask.sum().item()))
            # Try full drop first; if too aggressive, also try single-mode tail drop (r_cur - 1)
            candidates = []
            if r_new < U_cur.shape[1]:
                ev_p = ev_full[pos_mask]
                ec_p = ec_full[:, pos_mask]
                B_drop = ec_p * torch.sqrt(ev_p).unsqueeze(0)
                V_drop = sdp.P_null(
                    U_cur @ B_drop + (d_perp * S_cur.unsqueeze(0)) @ (ec_p / torch.sqrt(ev_p).unsqueeze(0))
                )
                U_d, S_d, _ = torch.linalg.svd(V_drop, full_matrices=False)
                candidates.append((U_d, S_d, y_cur + d_y))
                candidates.append((U_cur[:, :r_new].contiguous(), S_cur[:r_new].contiguous(), y_cur))
            if U_cur.shape[1] - 1 > r_new:
                # Gentler single-mode drop of the smallest singular value
                r_one = U_cur.shape[1] - 1
                candidates.append((U_cur[:, :r_one].contiguous(), S_cur[:r_one].contiguous(), y_cur))

            best_cand = None
            best_m = float("inf")
            best_prim = float("inf")
            for Uc, Sc, yc in candidates:
                rpc, rmc, ryc, suc, primc, mc = kkt_residuals(Uc, Sc, yc)
                if mc < best_m:
                    best_m = mc
                    best_prim = primc
                    best_cand = (Uc, Sc, yc, rpc, rmc, ryc, suc, primc, mc)

            small_tail = float(S_cur[-1].item()) < 0.25 * float(S_cur[0].item())
            if best_cand is not None and (
                (best_m < merit * 4.0 and best_prim < max(2e-2, prim_inf * 30.0))
                or (small_tail and best_prim < 5e-2)
            ):
                U_cur, S_cur, y_cur, r_perp, r_M, r_y, su_norm, prim_inf, merit = best_cand
                rank_drops += 1
                steps_done = step_idx + 1
                continue

        # Standard backtracking line search with second-order exact PSD retraction
        alpha = 1.0
        accepted = False
        for _ in range(18):
            M_new = S2 + alpha * d_M
            M_new = 0.5 * (M_new + M_new.T)
            evals, evecs = torch.linalg.eigh(M_new)
            if float(evals[0].item()) <= 1e-14 * float(evals[-1].item()):
                alpha *= 0.5
                continue
            sqrt_evals = torch.sqrt(evals)
            B = (evecs * sqrt_evals.unsqueeze(0)) @ evecs.T
            B_inv = (evecs * (1.0 / sqrt_evals).unsqueeze(0)) @ evecs.T
            V_try = sdp.P_null(U_cur @ B + alpha * (d_perp * S_cur.unsqueeze(0)) @ B_inv)
            y_try = y_cur + alpha * d_y
            U_try, S_try, _ = torch.linalg.svd(V_try, full_matrices=False)
            rp_t, rm_t, ry_t, su_t, prim_t, merit_t = kkt_residuals(U_try, S_try, y_try)
            if merit_t < merit * (1.0 - 1e-4 * alpha) or (su_t <= target_tol and prim_t <= target_tol):
                U_cur, S_cur, y_cur = U_try, S_try, y_try
                r_perp, r_M, r_y, su_norm, prim_inf, merit = rp_t, rm_t, ry_t, su_t, prim_t, merit_t
                accepted = True
                steps_done = step_idx + 1
                break
            alpha *= 0.5
        if not accepted:
            break

    return U_cur, S_cur, y_cur, {
        "polish_steps": steps_done,
        "rank_drops": rank_drops,
        "init_SU_norm": init_su,
        "final_SU_norm": su_norm,
        "init_prim_inf": init_prim,
        "final_prim_inf": prim_inf,
    }


@dataclass
class ForwardResult:
    V_over: torch.Tensor         # Overparameterized factor before compression (n, r)
    U: torch.Tensor              # Active-rank orthonormal factor (n, r*)
    Sigma: torch.Tensor          # Active singular values (r*,)
    y: torch.Tensor              # Dual multipliers (m,)
    r_star: int
    lam_min_S: float
    lam_min_S_perp: float
    SU_norm: float
    prim_inf: float
    saddle_escapes: int
    timings_ms: Dict[str, float] = field(default_factory=dict)
    polish_info: Dict = field(default_factory=dict)


def solve_qbm_forward(
    sdp: StructuredSDP,
    r_init: int,
    seed: int = 42,
    alm_outer: int = 25,
    alm_inner: int = 60,
    alm_tol: float = 1e-5,
    rank_tol: float = 1e-3,
    do_polish: bool = True,
    polish_steps: int = 8,
    polish_tol: float = 1e-11,
    lanczos_steps: int = 30,
    saddle_tol: float = 1e-5,
    max_escapes: int = 3,
    V_warm: Optional[torch.Tensor] = None,
    y_warm: Optional[torch.Tensor] = None,
) -> ForwardResult:
    """Full QBM-DiffSDP forward pipeline:
    BM-ALM (GPU FP64) -> thin SVD active-rank compression -> FP64 active-rank polish
    -> Lanczos dual-slack certificate -> (if needed) rank-1 saddle escape!
    """
    dev = sdp.device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    if V_warm is not None:
        V = sdp.P_null(V_warm.clone().to(dtype=torch.float64, device=dev))
    else:
        V = sdp.P_null(torch.randn((sdp.n, r_init), dtype=torch.float64, device=dev, generator=gen))
        if sdp.unit_diag:
            norms = V.norm(dim=1, keepdim=True).clamp_min(1e-12)
            V = sdp.P_null(V * (torch.sqrt(sdp.b_diag.clamp_min(1e-6)).unsqueeze(1) / norms))
        else:
            V = V / math.sqrt(r_init)

    y = (
        torch.zeros(sdp.m, dtype=torch.float64, device=dev)
        if y_warm is None
        else y_warm.clone().to(dtype=torch.float64, device=dev)
    )

    t_alm_ms = 0.0
    t_svd_ms = 0.0
    t_polish_ms = 0.0
    t_lanczos_ms = 0.0
    saddle_escapes = 0
    V_over_saved = V.clone()
    polish_info: Dict = {}

    w_alm = _alm_constraint_weights(sdp)
    for escape_round in range(max_escapes + 1):
        # 1. BM-ALM (diagonally balanced penalty across diag/pair/low-rank constraints)
        sync()
        t0 = time.perf_counter()
        rho = 2.0
        prev_viol = float("inf")
        for outer in range(alm_outer):
            inner_tol = max(1e-9, alm_tol * (0.1 if outer > 3 else 0.5))
            V, _ = _lbfgs_minimize_alm(sdp, V, y, rho, w_alm=w_alm, max_iters=alm_inner, grad_tol=inner_tol)
            viol = sdp.A_VVt(V) - sdp.b
            v_inf = float(viol.abs().max().item())
            v_norm = float((w_alm.sqrt() * viol).norm().item())
            y = y - (rho * w_alm) * viol
            SV_norm = float(sdp.S_V(y, V).norm().item()) / max(1.0, float(V.norm().item()))
            if v_inf <= alm_tol and SV_norm <= alm_tol * 5.0:
                break
            if v_norm > 0.5 * prev_viol:
                rho = min(rho * 2.0, 500.0)
            prev_viol = v_norm
        sync()
        t_alm_ms += (time.perf_counter() - t0) * 1000.0
        V_over_saved = V.clone()

        # 2. Primal-Dual Active-Rank Thin SVD Compression O(n r^2) (External Review P0 #2)
        sync()
        t0 = time.perf_counter()
        V = sdp.P_null(V)
        U_full, S_full, _ = torch.linalg.svd(V, full_matrices=False)
        SU_full = sdp.S_V(y, U_full)
        q_ray = (U_full * SU_full).sum(dim=0)  # u_i^T S* u_i
        s2 = S_full * S_full
        s2_max = float(s2[0].item()) if s2.numel() > 0 else 1.0
        pd_ratio = s2 / (s2 + q_ray.clamp_min(0.0) + 1e-30)
        keep = (s2 > (rank_tol * rank_tol) * s2_max) & (pd_ratio > 0.1)
        r_star = max(1, int(keep.sum().item()))
        # Enforce Pataki bound r*(r*+1)/2 <= m
        while r_star > 1 and (r_star * (r_star + 1) // 2) > sdp.m:
            r_star -= 1
        U = U_full[:, :r_star].contiguous()
        Sigma = S_full[:r_star].contiguous()
        sync()
        t_svd_ms += (time.perf_counter() - t0) * 1000.0

        # 3. FP64 Rank-Adaptive Active-Face Newton-KKT Polish
        if do_polish:
            sync()
            t0 = time.perf_counter()
            U, Sigma, y, polish_info = active_rank_newton_polish(
                sdp, U, Sigma, y, max_steps=polish_steps, target_tol=polish_tol, allow_rank_drop=True
            )
            r_star = U.shape[1]
            sync()
            t_polish_ms += (time.perf_counter() - t0) * 1000.0
            # A3 safeguard: up to 2 warm-started BM-ALM + polish refinement passes when not yet < 1e-9
            for ref_round in range(2):
                if (polish_info["final_SU_norm"] <= max(1e-9, polish_tol * 10.0)
                    and polish_info["final_prim_inf"] <= max(1e-9, polish_tol * 10.0)):
                    break
                sync()
                t0_ref = time.perf_counter()
                V_ref = U * Sigma.unsqueeze(0)
                rho_r = 10.0 * (2.0 ** ref_round)
                prev_vr = float("inf")
                for _ in range(max(20, alm_outer // 2)):
                    V_ref, _ = _lbfgs_minimize_alm(
                        sdp, V_ref, y, rho_r, w_alm=w_alm, max_iters=max(100, alm_inner), grad_tol=1e-9
                    )
                    viol_r = sdp.A_VVt(V_ref) - sdp.b
                    v_inf_r = float(viol_r.abs().max().item())
                    v_norm_r = float((w_alm.sqrt() * viol_r).norm().item())
                    y = y - (rho_r * w_alm) * viol_r
                    sv_r = float(sdp.S_V(y, V_ref).norm().item()) / max(1.0, float(V_ref.norm().item()))
                    if v_inf_r <= 1e-6 and sv_r <= 1e-5:
                        break
                    if v_norm_r > 0.5 * prev_vr:
                        rho_r = min(rho_r * 2.0, 4000.0)
                    prev_vr = v_norm_r
                U_r, S_r, _ = torch.linalg.svd(sdp.P_null(V_ref), full_matrices=False)
                SU_r = sdp.S_V(y, U_r)
                qr_r = (U_r * SU_r).sum(dim=0)
                s2_r = S_r * S_r
                pdr_r = s2_r / (s2_r + qr_r.clamp_min(0.0) + 1e-30)
                rt_eff = rank_tol * (3.0 if ref_round == 1 else 1.5)
                keep_r = (s2_r > (rt_eff * rt_eff) * float(s2_r[0].item())) & (pdr_r > 0.1)
                rr = max(1, int(keep_r.sum().item()))
                if rr < U_r.shape[1]:
                    # Re-equilibrate at the truncated rank so Newton polish starts strictly feasible!
                    V_tr = (U_r[:, :rr] * S_r[:rr].unsqueeze(0)).contiguous()
                    for _ in range(10):
                        V_tr, _ = _lbfgs_minimize_alm(
                            sdp, V_tr, y, rho_r, w_alm=w_alm, max_iters=80, grad_tol=1e-9
                        )
                        viol_tr = sdp.A_VVt(V_tr) - sdp.b
                        y = y - (rho_r * w_alm) * viol_tr
                        if float(viol_tr.abs().max().item()) <= 1e-6:
                            break
                    U, Sigma, _ = torch.linalg.svd(sdp.P_null(V_tr), full_matrices=False)
                else:
                    U, Sigma = U_r.contiguous(), S_r.contiguous()
                sync()
                t_alm_ms += (time.perf_counter() - t0_ref) * 1000.0

                sync()
                t0_p2 = time.perf_counter()
                U, Sigma, y, polish_info = active_rank_newton_polish(
                    sdp, U, Sigma, y, max_steps=max(16, polish_steps), target_tol=polish_tol, allow_rank_drop=True
                )
                r_star = U.shape[1]
                sync()
                t_polish_ms += (time.perf_counter() - t0_p2) * 1000.0
        else:
            su_n = float(sdp.S_V(y, U).norm().item())
            pr_n = float((sdp.A_VVt(U * Sigma.unsqueeze(0)) - sdp.b).abs().max().item())
            polish_info = {"polish_steps": 0, "rank_drops": 0, "final_SU_norm": su_n, "final_prim_inf": pr_n}

        # 4. Deflated Matrix-Free Lanczos Dual-Slack Certificate (External Review P0 #2)
        # Runs strictly on S_def = P_perp S* P_perp + alpha U_block U_block^T so it NEVER stalls in col([U, Q_null])!
        sync()
        t0 = time.perf_counter()
        U_orth_lanc = U if sdp.Q_null is None else torch.cat([U, sdp.Q_null], dim=1).contiguous()
        lam_min_S_perp, u_min = lanczos_min_eig(
            lambda v: sdp.S_V(y, v), sdp.n, dev, k=lanczos_steps, U_orth=U_orth_lanc, seed=31 + escape_round
        )
        # Global lambda_min(S*) combines active-face complementarity (u^T S* u) and S_perp spectrum
        UtSU = U.T @ sdp.S_V(y, U)
        UtSU_eigs = torch.linalg.eigvalsh(0.5 * (UtSU + UtSU.T))
        lam_min_S = min(lam_min_S_perp, float(UtSU_eigs[0].item()))
        sync()
        t_lanczos_ms += (time.perf_counter() - t0) * 1000.0

        # 5. Rank-1 Saddle Escape if negative dual-slack direction found in col(U)^perp!
        if lam_min_S_perp < -saddle_tol and escape_round < max_escapes:
            saddle_escapes += 1
            eta = max(0.05, min(0.5, math.sqrt(abs(lam_min_S_perp))))
            V = torch.cat([U * Sigma.unsqueeze(0), eta * u_min.unsqueeze(1)], dim=1)
            continue
        break

    SU_norm = float(sdp.S_V(y, U).norm().item())
    prim_inf = float((sdp.A_VVt(U * Sigma.unsqueeze(0)) - sdp.b).abs().max().item())

    return ForwardResult(
        V_over=V_over_saved,
        U=U,
        Sigma=Sigma,
        y=y,
        r_star=U.shape[1],
        lam_min_S=lam_min_S,
        lam_min_S_perp=lam_min_S_perp,
        SU_norm=SU_norm,
        prim_inf=prim_inf,
        saddle_escapes=saddle_escapes,
        timings_ms={
            "bm_alm_ms": t_alm_ms,
            "thin_svd_ms": t_svd_ms,
            "polish_ms": t_polish_ms,
            "lanczos_ms": t_lanczos_ms,
            "forward_total_ms": t_alm_ms + t_svd_ms + t_polish_ms + t_lanczos_ms,
        },
        polish_info=polish_info,
    )


# ---------------------------------------------------------------------------
# QBM-DiffSDP Matrix-Free Backward (Exact VJP)
# ---------------------------------------------------------------------------

def qbm_diffsdp_backward(
    sdp: StructuredSDP,
    U: torch.Tensor,
    Sigma: torch.Tensor,
    y: torch.Tensor,
    G_X_U: torch.Tensor,    # G_X @ U  shape (n, r*)
    U_GX_U: torch.Tensor,   # U^T G_X U  shape (r*, r*) symmetric
    tol: float = 1e-11,
    max_iter: int = 1000,
    use_precond: bool = True,
    check_lanczos: bool = False,
    lam_min_S_perp: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """Compute exact VJP factors (W_perp, W_M, W_y) such that:
        dL/dC = -(U W_M U^T + W_perp Sigma U^T + U Sigma W_perp^T)
        dL/db = -W_y
    Zero n x n dense matrices allocated!
    A4 fix: pass lam_min_S_perp from ForwardResult to reuse the forward deflated Lanczos
    certificate with ZERO duplicate Lanczos calls during backward.
    """
    dev = sdp.device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()
    kkt = ActiveFaceKKT(
        sdp, U, Sigma, y,
        delta_perp_thresh=1e-6, delta_perp_val=1e-6,
        lanczos_steps=25, check_lanczos=check_lanczos,
        lam_min_S_perp=lam_min_S_perp,
    )
    r_perp = 2.0 * kkt.P_perp(G_X_U * Sigma.unsqueeze(0))
    U_GX_U_sym = 0.5 * (U_GX_U + U_GX_U.T)
    r_M_svec = svec(U_GX_U_sym)
    r_y = torch.zeros(sdp.m, dtype=torch.float64, device=dev)

    W_perp, W_M_svec, W_y, info = kkt.solve(
        r_perp, r_M_svec, r_y, tol=tol, max_iter=max_iter, use_precond=use_precond
    )
    W_M = smat(W_M_svec, U.shape[1])
    sync()
    info["backward_ms"] = (time.perf_counter() - t0) * 1000.0
    return W_perp, W_M, W_y, info


def factorized_grad_C_entries(
    U: torch.Tensor,
    Sigma: torch.Tensor,
    W_perp: torch.Tensor,
    W_M: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> torch.Tensor:
    """Evaluate -(U W_M U^T + W_perp Sigma U^T + U Sigma W_perp^T)_{row, col} in O(|E| r*)."""
    UM = U @ W_M
    US = U * Sigma.unsqueeze(0)
    term1 = (UM[rows] * U[cols]).sum(dim=1)
    term2 = (W_perp[rows] * US[cols]).sum(dim=1)
    term3 = (US[rows] * W_perp[cols]).sum(dim=1)
    return -(term1 + term2 + term3)


def factorized_grad_C_dense(
    U: torch.Tensor,
    Sigma: torch.Tensor,
    W_perp: torch.Tensor,
    W_M: torch.Tensor,
) -> torch.Tensor:
    """Dense dL/dC (ONLY for small-n verification)."""
    US = U * Sigma.unsqueeze(0)
    return -(U @ W_M @ U.T + W_perp @ US.T + US @ W_perp.T)
