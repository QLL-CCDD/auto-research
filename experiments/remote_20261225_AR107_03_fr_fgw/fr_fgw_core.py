"""
FR-FGW: Fisher-Rao Implicit Differentiation and Spectral Woodbury Solvers
for Differentiable Gromov-Wasserstein & Fused Gromov-Wasserstein Optimal Transport.

Strict numerical discipline (AR107-03):
- Outer bipartite-Laplacian Schur Cholesky (S_P + eta_S * I), Woodbury Gram solve,
  and Fisher-Rao CG/MINRES / Raw-Space GMRES run in torch.float64.
- Matrix-free contracted Woodbury avoids O(r * n * m) tensor materialization.
- Explicit energy convention:
    E_eps(P) = (1 - alpha) <C, P>
             + (alpha / 2) sum_{i,j,k,l} (D_X[i,k] - D_Y[j,l])^2 P[i,j] P[k,l]
             + eps * sum_{i,j} P[i,j] (log P[i,j] - 1)
  so grad_P E_data(P) = M(P) = (1 - alpha) C + alpha (D_X^2 a 1^T + 1 b^T D_Y^2 - 2 D_X P D_Y).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# Energy & Marginal Cost M(P)
# ---------------------------------------------------------------------------

def compute_fgw_const_terms(
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (row_const, col_const, scalar_const) for squared loss (D_X - D_Y)^2."""
    dx2_a = (D_X * D_X) @ a  # (n,)
    dy2_b = (D_Y * D_Y) @ b  # (m,)
    scalar_const = torch.dot(dx2_a, a) + torch.dot(dy2_b, b)
    return dx2_a, dy2_b, scalar_const


def compute_M_of_P(
    P: torch.Tensor,
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    dx2_a: Optional[torch.Tensor] = None,
    dy2_b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    M(P) = (1 - alpha) C + alpha * (D_X^2 a 1^T + 1 b^T D_Y^2 - 2 D_X P D_Y).
    Supports non-symmetric D_X, D_Y via symmetrized quadratic term -(D_X P D_Y^T + D_X^T P D_Y).
    """
    if dx2_a is None or dy2_b is None:
        dx2_a, dy2_b, _ = compute_fgw_const_terms(D_X, D_Y, a, b)
    quad = D_X @ P @ D_Y.T + D_X.T @ P @ D_Y  # equals 2 D_X P D_Y for symmetric D_X, D_Y
    M = alpha * (dx2_a[:, None] + dy2_b[None, :] - quad)
    if C is not None and alpha < 1.0:
        M = M + (1.0 - alpha) * C
    return M


def compute_fgw_energy(
    P: torch.Tensor,
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    scalar_const: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    E_eps(P) = (1-alpha)<C, P> + (alpha/2)[<D_X^2 a, a> + <D_Y^2 b, b> - 2<D_X P D_Y^T, P>]
               + eps * sum P (log P - 1).
    """
    if scalar_const is None:
        _, _, scalar_const = compute_fgw_const_terms(D_X, D_Y, a, b)
    quad_inner = torch.sum((D_X @ P @ D_Y.T) * P)
    e_gw = 0.5 * alpha * (scalar_const - 2.0 * quad_inner)
    e_lin = (1.0 - alpha) * torch.sum(C * P) if (C is not None and alpha < 1.0) else P.new_zeros(())
    P_safe = torch.clamp(P, min=1e-300)
    e_ent = eps * torch.sum(P * (torch.log(P_safe) - 1.0))
    return e_lin + e_gw + e_ent


# ---------------------------------------------------------------------------
# Log-Domain Sinkhorn Solver
# ---------------------------------------------------------------------------

def sinkhorn_log_domain(
    M: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float,
    tol: float = 1e-11,
    max_iter: int = 2000,
    u_init: Optional[torch.Tensor] = None,
    v_init: Optional[torch.Tensor] = None,
    check_every: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """
    Numerically stable log-domain Sinkhorn solver for:
        min_{P in U(a,b)} <M, P> + eps * sum P (log P - 1).
    Returns (P, u, v, n_iters, marginal_err), where f = eps*u, g = eps*v.
    """
    log_a = torch.log(a)
    log_b = torch.log(b)
    K_log = -M / eps

    u = torch.zeros_like(a) if u_init is None else u_init.clone()
    v = torch.zeros_like(b) if v_init is None else v_init.clone()

    # Check marginal error only every check_every iterations to avoid GPU-CPU sync stalls
    marg_err = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        u = log_a - torch.logsumexp(K_log + v[None, :], dim=1)
        v = log_b - torch.logsumexp(K_log + u[:, None], dim=0)
        if it % check_every == 0 or it == max_iter:
            log_P = K_log + u[:, None] + v[None, :]
            P = torch.exp(log_P)
            err_r = torch.max(torch.abs(P.sum(dim=1) - a))
            err_c = torch.max(torch.abs(P.sum(dim=0) - b))
            marg_err = max(err_r.item(), err_c.item())
            if marg_err <= tol:
                return P, u, v, it, marg_err

    log_P = K_log + u[:, None] + v[None, :]
    P = torch.exp(log_P)
    err_r = torch.max(torch.abs(P.sum(dim=1) - a)).item()
    err_c = torch.max(torch.abs(P.sum(dim=0) - b)).item()
    marg_err = max(err_r, err_c)
    return P, u, v, it, marg_err


# ---------------------------------------------------------------------------
# Fisher-Rao Tangent Projector & Self-Adjoint Operator H_FR
# ---------------------------------------------------------------------------

class FisherRaoProjector:
    """
    Exact orthogonal projector Pi_T onto T_W = ker(B) on U(a, b) in Fisher-Rao coordinates.

    Default (use_normalized_laplacian=True):
      Uses the dimensionless normalized bipartite Laplacian + isometric rank-1 gauge fix:
        K = D_a^{-1/2} P D_b^{-1/2},
        hat_S_P = I_m - K^T K + sqrt(b) sqrt(b)^T   (spectrum strictly in (0, 1]),
        (S_P^{full})^+ t = D_b^{-1/2} hat_S_P^{-1} D_b^{-1/2} t   (exact on 1^T t = 0).
      Eliminates the O(m) scale collapse & column-deletion asymmetry of naive S_P + 1e-10 I,
      preserving ~1e6x better dynamic range as n grows and eps -> 0.
      Automatically eliminates the larger dimension so Schur size is min(n, m).

    Legacy (use_normalized_laplacian=False):
      Kept solely for Stage-0a ablation demonstrating the conditioning failure of unnormalized S_P + 1e-10 I.
    """

    def __init__(
        self,
        P: torch.Tensor,
        eta_s: float = 1e-12,
        compute_cond: bool = False,
        use_normalized_laplacian: bool = True,
    ) -> None:
        assert P.dtype == torch.float64, "FisherRaoProjector must run in torch.float64"
        self.P = P
        self.n, self.m = P.shape
        self.S = torch.sqrt(torch.clamp(P, min=0.0))
        self.a = P.sum(dim=1)
        self.b = P.sum(dim=0)
        self.eta_s = eta_s
        self.use_normalized_laplacian = use_normalized_laplacian
        self.transpose_schur = self.n < self.m

        self.inv_a = 1.0 / self.a
        self.inv_b = 1.0 / self.b
        self.sqrt_a = torch.sqrt(self.a)
        self.sqrt_b = torch.sqrt(self.b)
        self.inv_sqrt_a = 1.0 / self.sqrt_a
        self.inv_sqrt_b = 1.0 / self.sqrt_b

        self.kappa_S_P: Optional[float] = None
        self.lambda_min_S_P: Optional[float] = None

        if use_normalized_laplacian:
            # Dimensionless K = D_a^{-1/2} P D_b^{-1/2}, singular values in [0, 1]
            K = (self.inv_sqrt_a[:, None] * P) * self.inv_sqrt_b[None, :]
            if not self.transpose_schur:
                # m x m normalized Laplacian + rank-1 isometric gauge fix sqrt(b) sqrt(b)^T
                hat_S = torch.eye(self.m, dtype=P.dtype, device=P.device) - (K.T @ K) + torch.outer(self.sqrt_b, self.sqrt_b)
                hat_S = 0.5 * (hat_S + hat_S.T)
                self.dim_schur = self.m
            else:
                # n x n normalized Laplacian + rank-1 isometric gauge fix sqrt(a) sqrt(a)^T
                hat_S = torch.eye(self.n, dtype=P.dtype, device=P.device) - (K @ K.T) + torch.outer(self.sqrt_a, self.sqrt_a)
                hat_S = 0.5 * (hat_S + hat_S.T)
                self.dim_schur = self.n

            if compute_cond and self.dim_schur > 0:
                evals = torch.linalg.eigvalsh(hat_S)
                lmin = evals[0].item()
                lmax = evals[-1].item()
                self.lambda_min_S_P = lmin
                self.kappa_S_P = lmax / max(lmin, 1e-30)

            eye = torch.eye(self.dim_schur, dtype=P.dtype, device=P.device)
            reg = eta_s
            for _ in range(6):
                try:
                    self.L_S = torch.linalg.cholesky(hat_S + reg * eye)
                    self.effective_eta_s = reg
                    break
                except RuntimeError:
                    reg = max(reg * 100.0, 1e-14)
            else:
                raise RuntimeError("Cholesky of normalized hat_S_P failed even after regularization escalation")
            self.P_sub = P
        else:
            # Legacy unnormalized column-deleted S_P + eta_s I (for ablation only)
            if not self.transpose_schur:
                P_sub = P[:, :-1]
                S_P = torch.diag(self.b[:-1]) - (P_sub.T * self.inv_a[None, :]) @ P_sub
            else:
                P_sub = P[:-1, :]
                S_P = torch.diag(self.a[:-1]) - (P_sub * self.inv_b[None, :]) @ P_sub.T
            S_P = 0.5 * (S_P + S_P.T)
            self.P_sub = P_sub
            self.dim_schur = S_P.shape[0]
            if compute_cond and self.dim_schur > 0:
                evals = torch.linalg.eigvalsh(S_P)
                self.lambda_min_S_P = evals[0].item()
                self.kappa_S_P = evals[-1].item() / max(evals[0].item(), 1e-30)
            if self.dim_schur > 0:
                eye = torch.eye(self.dim_schur, dtype=P.dtype, device=P.device)
                reg = eta_s
                for _ in range(6):
                    try:
                        self.L_S = torch.linalg.cholesky(S_P + reg * eye)
                        self.effective_eta_s = reg
                        break
                    except RuntimeError:
                        reg *= 100.0
                else:
                    raise RuntimeError("Cholesky of legacy S_P failed")
            else:
                self.L_S = None
                self.effective_eta_s = eta_s

    def solve_BBT(self, r: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Solve (B B^*) [u; v] = [r; c] where 1^T r = 1^T c.
        Supports 1D vectors (n,), (m,) or batched 2D (n, k), (m, k).
        """
        is_1d = r.ndim == 1
        if is_1d:
            r = r[:, None]
            c = c[:, None]

        if self.use_normalized_laplacian:
            if not self.transpose_schur:
                inv_a_r = self.inv_a[:, None] * r  # (n, k)
                t = c - self.P.T @ inv_a_r         # (m, k), 1^T t = 0
                t_tilde = self.inv_sqrt_b[:, None] * t
                v_tilde = torch.cholesky_solve(t_tilde, self.L_S)
                v = self.inv_sqrt_b[:, None] * v_tilde
                u = self.inv_a[:, None] * (r - self.P @ v)
            else:
                inv_b_c = self.inv_b[:, None] * c  # (m, k)
                t = r - self.P @ inv_b_c           # (n, k), 1^T t = 0
                t_tilde = self.inv_sqrt_a[:, None] * t
                u_tilde = torch.cholesky_solve(t_tilde, self.L_S)
                u = self.inv_sqrt_a[:, None] * u_tilde
                v = self.inv_b[:, None] * (c - self.P.T @ u)
        else:
            if not self.transpose_schur:
                inv_a_r = self.inv_a[:, None] * r
                rhs_v = c[:-1, :] - self.P_sub.T @ inv_a_r
                v_sub = torch.cholesky_solve(rhs_v, self.L_S) if self.dim_schur > 0 else rhs_v
                v = torch.zeros((self.m, r.shape[1]), dtype=r.dtype, device=r.device)
                if self.dim_schur > 0:
                    v[:-1, :] = v_sub
                u = self.inv_a[:, None] * (r - self.P_sub @ v_sub) if self.dim_schur > 0 else inv_a_r
            else:
                inv_b_c = self.inv_b[:, None] * c
                rhs_u = r[:-1, :] - self.P_sub @ inv_b_c
                u_sub = torch.cholesky_solve(rhs_u, self.L_S) if self.dim_schur > 0 else rhs_u
                u = torch.zeros((self.n, r.shape[1]), dtype=r.dtype, device=r.device)
                if self.dim_schur > 0:
                    u[:-1, :] = u_sub
                v = self.inv_b[:, None] * (c - self.P_sub.T @ u_sub) if self.dim_schur > 0 else inv_b_c

        if is_1d:
            return u[:, 0], v[:, 0]
        return u, v

    def project(self, Z: torch.Tensor) -> torch.Tensor:
        """Compute Pi_T[Z] = Z - B^* (B B^*)^{-1} B[Z]."""
        SZ = self.S * Z
        r = SZ.sum(dim=1)  # (n,)
        c = SZ.sum(dim=0)  # (m,)
        u, v = self.solve_BBT(r, c)
        return Z - self.S * (u[:, None] + v[None, :])

    def J_sinkhorn(self, delta_M: torch.Tensor, eps: float) -> torch.Tensor:
        """Exact linear Sinkhorn differential: J_Sinkhorn[dM] = -(1/eps) S * Pi_T[S * dM]."""
        return -(1.0 / eps) * (self.S * self.project(self.S * delta_M))


class FisherRaoHessianOperator:
    """
    Self-adjoint Fisher-Rao Hessian operator:
        H_FR[W] = W - (alpha / eps) * Pi_T[ S * Q_sym[S * Pi_T[W]] ]
    where Q_sym[V] = D_X V D_Y^T + D_X^T V D_Y (= 2 D_X V D_Y for symmetric D_X, D_Y).

    Optionally uses exact low-rank matvec when D_X = c_X 1^T + 1 c_X^T + U_X diag(sig_X) U_X^T
    and D_Y = c_Y 1^T + 1 c_Y^T + U_Y diag(sig_Y) U_Y^T (for fair Veto-1a-LR comparison!).
    """

    def __init__(
        self,
        proj: FisherRaoProjector,
        D_X: Optional[torch.Tensor],
        D_Y: Optional[torch.Tensor],
        alpha: float,
        eps: float,
        symmetric_D: bool = True,
        low_rank_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        self.proj = proj
        self.D_X = D_X
        self.D_Y = D_Y
        self.alpha = alpha
        self.eps = eps
        self.symmetric_D = symmetric_D
        self.low_rank_factors = low_rank_factors  # (U_X, sig_X, U_Y, sig_Y)
        self.matvec_count = 0

    def apply_Q(self, V: torch.Tensor) -> torch.Tensor:
        """Apply Q_sym[V] = 2 D_X V D_Y (or symmetrized for directed graphs)."""
        if self.low_rank_factors is not None:
            # Valid whenever V in ker(row/col sums), i.e., V = S * Pi_T[W]
            U_X, sig_X, U_Y, sig_Y = self.low_rank_factors
            # 2 * (U_X diag(sig_X) U_X^T) V (U_Y diag(sig_Y) U_Y^T)
            core = (U_X.T @ V) @ U_Y  # (r_X, r_Y)
            core = (2.0 * sig_X[:, None] * sig_Y[None, :]) * core
            return (U_X @ core) @ U_Y.T
        if self.symmetric_D:
            return 2.0 * ((self.D_X @ V) @ self.D_Y)
        return (self.D_X @ V) @ self.D_Y.T + (self.D_X.T @ V) @ self.D_Y

    def apply(self, W: torch.Tensor, project_input: bool = False) -> torch.Tensor:
        self.matvec_count += 1
        W_t = self.proj.project(W) if project_input else W
        if self.alpha == 0.0:
            return W_t
        S = self.proj.S
        V = S * W_t
        QV = self.apply_Q(V)
        return W_t - (self.alpha / self.eps) * self.proj.project(S * QV)


# ---------------------------------------------------------------------------
# Matrix-Free Contracted Woodbury Solver & Spectral-Woodbury Preconditioner
# ---------------------------------------------------------------------------

class ContractedWoodburySolver:
    """
    Exact r x r Woodbury solver / preconditioner for:
        H_r_op[W] = W - sum_{a,b} d_{ab} Psi_{ab} <Psi_{ab}, W>,
    where Psi_{ab} = Pi_T[ S * (u_{X,a} u_{Y,b}^T) ], d_{ab} = (2*alpha/eps) * sig_{X,a} * sig_{Y,b}.

    Uses the exact orthogonal-projection Gram identity:
        G_Psi = <Z_p, Z_q> - <B[Z_p], (B B^*)^{-1} B[Z_q]>
    requiring ZERO O(r * n * m) tensor allocation!
    """

    def __init__(
        self,
        proj: FisherRaoProjector,
        U_X: torch.Tensor,
        sig_X: torch.Tensor,
        U_Y: torch.Tensor,
        sig_Y: torch.Tensor,
        alpha: float,
        eps: float,
        curvature_floor: Optional[float] = None,
        for_spd_precond: bool = False,
        spd_floor: float = 0.05,
    ) -> None:
        self.proj = proj
        self.U_X = U_X  # (n, r_X)
        self.U_Y = U_Y  # (m, r_Y)
        self.r_X = U_X.shape[1]
        self.r_Y = U_Y.shape[1]
        self.r = self.r_X * self.r_Y
        self.alpha = alpha
        self.eps = eps

        P = proj.P
        d_vec = (2.0 * alpha / eps) * (sig_X[:, None] * sig_Y[None, :]).reshape(self.r)

        # 1. Unprojected Gram: G0[(a,b),(a',b')] = sum_{i,j} P_ij (u_{X,ai} u_{X,a'i}) (u_{Y,bj} u_{Y,b'j})
        # Khatri-Rao products: (n, r_X^2) and (m, r_Y^2)
        UX2 = (U_X[:, :, None] * U_X[:, None, :]).reshape(proj.n, self.r_X * self.r_X)
        UY2 = (U_Y[:, :, None] * U_Y[:, None, :]).reshape(proj.m, self.r_Y * self.r_Y)
        # Contract smaller side first
        if proj.n * (self.r_Y * self.r_Y) <= proj.m * (self.r_X * self.r_X):
            G0_4d = (UX2.T @ (P @ UY2)).reshape(self.r_X, self.r_X, self.r_Y, self.r_Y)
        else:
            G0_4d = ((UX2.T @ P) @ UY2).reshape(self.r_X, self.r_X, self.r_Y, self.r_Y)
        G0 = G0_4d.permute(0, 2, 1, 3).reshape(self.r, self.r)

        # 2. Projected-out Gram: <B[Z_p], (B B^*)^{-1} B[Z_q]>
        # R_full[i, a, b] = u_{X,ai} * (P u_{Y,b})_i
        # C_full[j, a, b] = u_{Y,bj} * (P^T u_{X,a})_j
        P_UY = P @ U_Y        # (n, r_Y)
        PT_UX = P.T @ U_X     # (m, r_X)
        R_full = (U_X[:, :, None] * P_UY[:, None, :]).reshape(proj.n, self.r)
        C_full = (U_Y[:, None, :] * PT_UX[:, :, None]).reshape(proj.m, self.r)

        if proj.use_normalized_laplacian:
            if not proj.transpose_schur:
                inv_a_R = proj.inv_a[:, None] * R_full
                T = C_full - proj.P.T @ inv_a_R          # (m, r), 1^T T = 0
                T_tilde = proj.inv_sqrt_b[:, None] * T
                V_tilde = torch.cholesky_solve(T_tilde, proj.L_S)
                G_proj = R_full.T @ inv_a_R + T_tilde.T @ V_tilde
            else:
                inv_b_C = proj.inv_b[:, None] * C_full
                T = R_full - proj.P @ inv_b_C            # (n, r), 1^T T = 0
                T_tilde = proj.inv_sqrt_a[:, None] * T
                U_tilde = torch.cholesky_solve(T_tilde, proj.L_S)
                G_proj = C_full.T @ inv_b_C + T_tilde.T @ U_tilde
        else:
            if not proj.transpose_schur:
                R_mat = R_full
                C_mat = C_full[:-1, :]
                inv_a_R = proj.inv_a[:, None] * R_mat
                T = C_mat - proj.P_sub.T @ inv_a_R
                if proj.dim_schur > 0:
                    V_C = torch.cholesky_solve(T, proj.L_S)
                    G_proj = R_mat.T @ inv_a_R + T.T @ V_C
                else:
                    G_proj = R_mat.T @ inv_a_R
            else:
                R_mat = R_full[:-1, :]
                C_mat = C_full
                inv_b_C = proj.inv_b[:, None] * C_mat
                T = R_mat - proj.P_sub @ inv_b_C
                if proj.dim_schur > 0:
                    V_R = torch.cholesky_solve(T, proj.L_S)
                    G_proj = C_mat.T @ inv_b_C + T.T @ V_R
                else:
                    G_proj = C_mat.T @ inv_b_C

        G_Psi = 0.5 * ((G0 - G_proj) + (G0 - G_proj).T)

        # 3. Spectral factorization of G_Psi to handle any rank deficiency & extract exact eigenvalues of H_r
        evals_G, evecs_G = torch.linalg.eigh(G_Psi)
        g_max = max(evals_G[-1].item(), 1e-30)
        keep = evals_G > (1e-13 * g_max)
        self.eff_rank = int(keep.sum().item())

        if self.eff_rank == 0:
            self.K_mat = torch.zeros((self.r, self.r), dtype=P.dtype, device=P.device)
            self.H_evals = torch.ones(1, dtype=P.dtype, device=P.device)
            self.lambda_min_H = 1.0
            self.n_floored = 0
            return

        lg = evals_G[keep]          # (r',)
        Qg = evecs_G[:, keep]       # (r, r')
        sqrt_lg = torch.sqrt(lg)
        inv_sqrt_lg = 1.0 / sqrt_lg

        # Orthonormal basis representation: H_{r'} = I - (lg^{1/2} Qg^T) diag(d) (Qg lg^{1/2})
        # Let A = Qg * sqrt_lg[None, :] (r, r')
        A = Qg * sqrt_lg[None, :]
        H_rp = torch.eye(self.eff_rank, dtype=P.dtype, device=P.device) - (A.T * d_vec[None, :]) @ A
        H_rp = 0.5 * (H_rp + H_rp.T)

        mu, V_H = torch.linalg.eigh(H_rp)
        self.H_evals = mu
        self.lambda_min_H = mu[0].item()

        # Construct K_mat such that H^{-1}[b] = b + Psi @ K_mat @ (Psi^* b)
        # In orthonormal basis U_orth = Psi @ B where B = Qg * inv_sqrt_lg[None, :]:
        # H^{-1}[b] = b + U_orth V_H diag(1/mu_eff - 1) V_H^T U_orth^* b
        #           = b + Psi [ B V_H diag(1/mu_eff - 1) V_H^T B^T ] Psi^* b
        # Wait: verify! If H_rp is invertible, let's check:
        # (I - Psi D Psi^*)(I + Psi K Psi^*) = I + Psi (K - D - D G K) Psi^*
        # With B = Qg diag(lg^{-1/2}), G B = Qg diag(lg^{1/2}) = A, B^T G B = I.
        # And H_rp = I - A^T D A.
        # K = B (H_rp^{-1} - I) B^T => K - D - D G K = B H_rp^{-1} B^T - B B^T - D - D A (H_rp^{-1} - I) B^T.
        # Wait: D doesn't lie purely in range(B) if G is rank-deficient, BUT Psi @ (anything in ker(G)) = 0!
        # Let's check directly on range(Psi): U_orth = Psi B satisfies U_orth^* U_orth = I,
        # and Psi = U_orth A^T (since Psi - U_orth A^T has Gram G - G B A^T - A B^T G + A I A^T = G - A A^T = 0!).
        # Therefore Psi D Psi^* = U_orth (A^T D A) U_orth^*!
        # Thus (I - Psi D Psi^*)^{-1} = I + U_orth (H_rp^{-1} - I) U_orth^*
        #                             = I + Psi (B (H_rp^{-1} - I) B^T) Psi^*! EXACT!

        if for_spd_precond:
            # For PMINRES, preconditioner must be SPD: use max(|mu|, spd_floor)
            mu_eff = torch.clamp(torch.abs(mu), min=spd_floor)
            self.n_floored = int((torch.abs(mu) < spd_floor).sum().item())
        elif curvature_floor is not None:
            # Mode-selective curvature flooring: only floor eigenvalues <= tau
            mu_eff = torch.clamp(mu, min=curvature_floor)
            self.n_floored = int((mu < curvature_floor).sum().item())
        else:
            # Exact inverse (guard exact 0 only at machine precision)
            near_zero = torch.abs(mu) < 1e-14
            mu_eff = torch.where(near_zero, torch.sign(mu + 1e-30) * 1e-14, mu)
            self.n_floored = int(near_zero.sum().item())

        coeff = (1.0 / mu_eff) - 1.0  # (r',)
        BV = (Qg * inv_sqrt_lg[None, :]) @ V_H  # (r, r')
        self.K_mat = (BV * coeff[None, :]) @ BV.T  # (r, r)

        # Save eigenvectors for negative curvature saddle escape if needed
        self._BV = BV  # (r, r'), column k gives Psi @ BV[:, k] as unit eigenvector for mu[k]

    def apply(self, b: torch.Tensor) -> torch.Tensor:
        """Apply H_r^{-1}[b] for b in T_W (exact closed-form if full-rank matches D_X, D_Y)."""
        if self.eff_rank == 0:
            return b
        S = self.proj.S
        # Psi^* b = U_X^T (S * b) U_Y, flattened to (r,)
        proj_b = (self.U_X.T @ (S * b)) @ self.U_Y  # (r_X, r_Y)
        w = (self.K_mat @ proj_b.reshape(self.r)).reshape(self.r_X, self.r_Y)
        # Psi w = Pi_T[ S * (U_X @ w @ U_Y^T) ]
        recon = (self.U_X @ w) @ self.U_Y.T
        return b + self.proj.project(S * recon)

    def min_eigenvector(self) -> Tuple[float, torch.Tensor]:
        """Return (lambda_min, unit tangent eigenvector W_min in T_W)."""
        if self.eff_rank == 0:
            return 1.0, torch.zeros_like(self.proj.P)
        w = self._BV[:, 0].reshape(self.r_X, self.r_Y)
        S = self.proj.S
        vec = self.proj.project(S * ((self.U_X @ w) @ self.U_Y.T))
        nrm = torch.linalg.norm(vec)
        if nrm > 1e-30:
            vec = vec / nrm
        return self.lambda_min_H, vec


def spectral_top_r_double_centered(
    D: torch.Tensor,
    r: int,
    method: str = "eigh",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract top-r eigenmodes (by |lambda|) of doubly-centered symmetric D:
        D_c = J D J, where J = I - (1/n) 1 1^T.
    Because shift terms c 1^T + 1 c^T vanish under Pi_T,
    D = D_c + c 1^T + 1 c^T has identical action on ker(Pi_T)!
    Returns (U, sig) with U: (n, r_eff), sig: (r_eff,).
    """
    n = D.shape[0]
    r_eff = min(r, n - 1)
    if r_eff <= 0:
        return D.new_zeros((n, 0)), D.new_zeros((0,))
    row_mean = D.mean(dim=1, keepdim=True)
    col_mean = D.mean(dim=0, keepdim=True)
    tot_mean = D.mean()
    D_c = D - row_mean - col_mean + tot_mean
    D_c = 0.5 * (D_c + D_c.T)

    if method == "eigh" or r_eff >= n // 3:
        evals, evecs = torch.linalg.eigh(D_c)
        idx = torch.argsort(torch.abs(evals), descending=True)[:r_eff]
        return evecs[:, idx], evals[idx]
    else:
        # Randomized symmetric subspace iteration (fast O(n^2 r) on GPU!)
        oversample = min(r_eff + 8, n)
        gen = torch.Generator(device=D.device)
        gen.manual_seed(0)
        Omega = torch.randn((n, oversample), dtype=D.dtype, device=D.device, generator=gen)
        Y = D_c @ Omega
        Q, _ = torch.linalg.qr(Y)
        # 2 power iterations for sharp spectral accuracy
        for _ in range(2):
            Q, _ = torch.linalg.qr(D_c @ Q)
        B = Q.T @ (D_c @ Q)
        B = 0.5 * (B + B.T)
        evals, V = torch.linalg.eigh(B)
        idx = torch.argsort(torch.abs(evals), descending=True)[:r_eff]
        return Q @ V[:, idx], evals[idx]


# ---------------------------------------------------------------------------
# Krylov Solvers in FP64 on GPU: PCG, PMINRES, and Raw-Space GMRES(m)
# ---------------------------------------------------------------------------

@dataclass
class KrylovResult:
    x: torch.Tensor
    iters: int
    rel_res: float
    converged: bool
    negative_curvature: bool = False
    rayleigh_min_seen: float = float("inf")
    solver_used: str = ""


def solve_pcg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    precond: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    tol: float = 1e-10,
    max_iter: int = 300,
    neg_curv_tol: float = 1e-12,
) -> KrylovResult:
    """Matrix-free Preconditioned Conjugate Gradient on GPU in FP64 with negative-curvature circuit breaker."""
    b_norm = torch.linalg.norm(b).item()
    if b_norm == 0.0:
        return KrylovResult(torch.zeros_like(b), 0, 0.0, True, False, 1.0, "pcg")

    x = torch.zeros_like(b)
    r = b.clone()
    z = precond(r) if precond is not None else r
    p = z.clone()
    rz = torch.sum(r * z).item()
    rayleigh_min = float("inf")

    for it in range(1, max_iter + 1):
        Ap = matvec(p)
        pAp = torch.sum(p * Ap).item()
        pp = torch.sum(p * p).item()
        if pp > 0.0:
            rayleigh_min = min(rayleigh_min, pAp / pp)
        if pAp <= neg_curv_tol * max(pp, 1e-30):
            # Indefinite / negative curvature detected -> trip circuit breaker for PMINRES!
            rel_res = torch.linalg.norm(r).item() / b_norm
            return KrylovResult(x, it, rel_res, False, True, rayleigh_min, "pcg_neg_curv")

        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rel_res = torch.linalg.norm(r).item() / b_norm
        if rel_res <= tol:
            return KrylovResult(x, it, rel_res, True, False, rayleigh_min, "pcg")

        z = precond(r) if precond is not None else r
        rz_new = torch.sum(r * z).item()
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    rel_res = torch.linalg.norm(r).item() / b_norm
    return KrylovResult(x, max_iter, rel_res, rel_res <= tol, False, rayleigh_min, "pcg")


def solve_pminres(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    precond: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    tol: float = 1e-10,
    max_iter: int = 300,
) -> KrylovResult:
    """
    Matrix-free Preconditioned MINRES (Paige & Saunders 1975) for symmetric indefinite systems.
    Requires precond M to be SPD.
    """
    b_norm = torch.linalg.norm(b).item()
    if b_norm == 0.0:
        return KrylovResult(torch.zeros_like(b), 0, 0.0, True, False, 1.0, "pminres")

    x = torch.zeros_like(b)
    v_prev = torch.zeros_like(b)
    v_curr = b.clone()
    z_curr = precond(v_curr) if precond is not None else v_curr.clone()
    beta1_sq = torch.sum(v_curr * z_curr).item()
    if beta1_sq <= 0.0:
        return KrylovResult(x, 0, 1.0, False, True, 0.0, "pminres_bad_precond")
    beta1 = math.sqrt(beta1_sq)
    beta_curr = beta1
    beta_prev = 0.0

    # Normalize initial Lanczos vectors
    v_curr = v_curr / beta1
    z_curr = z_curr / beta1

    w_prev2 = torch.zeros_like(b)
    w_prev1 = torch.zeros_like(b)

    c_prev = 1.0
    s_prev = 0.0
    c_prev2 = 1.0
    s_prev2 = 0.0
    eta = beta1
    rayleigh_min = float("inf")
    rel_res = 1.0

    for it in range(1, max_iter + 1):
        # Lanczos step: Az = A z_curr
        Az = matvec(z_curr)
        alpha = torch.sum(z_curr * Az).item()
        zz = torch.sum(z_curr * z_curr).item()
        if zz > 0.0:
            rayleigh_min = min(rayleigh_min, alpha / zz)

        v_next = Az - alpha * v_curr - beta_prev * v_prev
        z_next = precond(v_next) if precond is not None else v_next
        beta_next_sq = torch.sum(v_next * z_next).item()
        beta_next = math.sqrt(max(beta_next_sq, 0.0))

        # Apply previous two Givens rotations to column it of T_k:
        # [beta_prev_rot, delta, gamma_bar]
        # Before rotation: subdiag = beta_prev, diag = alpha, next_subdiag = beta_next
        delta1 = s_prev2 * beta_prev
        delta2 = c_prev2 * beta_prev
        # Wait: let's use the exact standard Givens recurrence:
        # Old row k-2 gets eps_k = s_{k-2} * beta_{k-1}
        # Old row k-1 gets delta_k = c_{k-2} * c_{k-1} * beta_{k-1} + s_{k-1} * alpha_k
        # Diag row k gets gamma_bar = -c_{k-2} * s_{k-1} * beta_{k-1} + c_{k-1} * alpha_k
        eps_k = s_prev2 * beta_prev
        delta_bar = c_prev2 * beta_prev
        delta_k = c_prev * delta_bar + s_prev * alpha
        gamma_bar = -s_prev * delta_bar + c_prev * alpha

        # Compute new Givens rotation to eliminate beta_next
        gamma = math.hypot(gamma_bar, beta_next)
        if gamma < 1e-30:
            break
        c_curr = gamma_bar / gamma
        s_curr = beta_next / gamma

        # Update solution x
        w_curr = (z_curr - eps_k * w_prev2 - delta_k * w_prev1) / gamma
        x = x + (c_curr * eta) * w_curr
        eta = -s_curr * eta

        # Check true residual periodically or when M-norm estimate is small
        est_rel = abs(eta) / beta1
        if est_rel <= tol * 0.5 or it % 10 == 0 or it == max_iter:
            true_r = b - matvec(x)
            rel_res = torch.linalg.norm(true_r).item() / b_norm
            if rel_res <= tol:
                return KrylovResult(x, it, rel_res, True, rayleigh_min < 0.0, rayleigh_min, "pminres")

        if beta_next < 1e-30:
            true_r = b - matvec(x)
            rel_res = torch.linalg.norm(true_r).item() / b_norm
            return KrylovResult(x, it, rel_res, rel_res <= tol, rayleigh_min < 0.0, rayleigh_min, "pminres")

        # Shift variables
        v_prev = v_curr
        v_curr = v_next / beta_next
        z_curr = z_next / beta_next
        beta_prev = beta_next
        w_prev2 = w_prev1
        w_prev1 = w_curr
        c_prev2, s_prev2 = c_prev, s_prev
        c_prev, s_prev = c_curr, s_curr

    true_r = b - matvec(x)
    rel_res = torch.linalg.norm(true_r).item() / b_norm
    return KrylovResult(x, max_iter, rel_res, rel_res <= tol, rayleigh_min < 0.0, rayleigh_min, "pminres")


def solve_gmres(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    tol: float = 1e-10,
    restart: int = 30,
    max_iter: int = 300,
) -> KrylovResult:
    """
    GPU-native FP64 Restarted GMRES(m) with Modified Gram-Schmidt and Givens rotations.
    Used for Veto-1b (Raw-Space non-symmetric coupled fixed-point IFT).
    """
    b_norm = torch.linalg.norm(b).item()
    if b_norm == 0.0:
        return KrylovResult(torch.zeros_like(b), 0, 0.0, True, False, 1.0, "gmres")

    x = torch.zeros_like(b)
    shape = b.shape
    total_iters = 0
    r = b.clone()
    r_norm = b_norm

    while total_iters < max_iter:
        m_step = min(restart, max_iter - total_iters)
        # Pre-allocate flattened orthonormal basis matrix V_mat (m_step+1, N) for fast GPU BLAS MGS!
        N_dim = b.numel()
        V_mat = torch.zeros((m_step + 1, N_dim), dtype=b.dtype, device=b.device)
        V_mat[0] = (r / r_norm).reshape(-1)
        H = torch.zeros((m_step + 1, m_step), dtype=b.dtype, device=b.device)
        cs = torch.zeros(m_step, dtype=b.dtype, device=b.device)
        sn = torch.zeros(m_step, dtype=b.dtype, device=b.device)
        e1 = torch.zeros(m_step + 1, dtype=b.dtype, device=b.device)
        e1[0] = r_norm

        k_done = 0
        for j in range(m_step):
            w = matvec(V_mat[j].reshape(shape)).reshape(-1)
            total_iters += 1
            k_done = j + 1

            # Vectorized BLAS Classical Gram-Schmidt with 1 re-orthogonalization (DGKS, fast & FP64 accurate)
            V_prev = V_mat[:j + 1]  # (j+1, N)
            h1 = V_prev @ w         # (j+1,)
            w = w - h1 @ V_prev
            h2 = V_prev @ w
            w = w - h2 @ V_prev
            H[:j + 1, j] = h1 + h2

            h_next = torch.linalg.norm(w)
            H[j + 1, j] = h_next
            h_next_val = h_next.item()
            if h_next_val > 1e-30:
                V_mat[j + 1] = w / h_next

            # Apply previous Givens rotations to column j (CPU scalar loop on tiny j<=30)
            for i in range(j):
                temp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = temp

            denom = math.hypot(H[j, j].item(), H[j + 1, j].item())
            if denom < 1e-30:
                cs[j] = 1.0
                sn[j] = 0.0
            else:
                cs[j] = H[j, j] / denom
                sn[j] = H[j + 1, j] / denom
            H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
            H[j + 1, j] = 0.0

            temp_e = cs[j] * e1[j]
            e1[j + 1] = -sn[j] * e1[j]
            e1[j] = temp_e

            rel_res = abs(e1[j + 1].item()) / b_norm
            if rel_res <= tol or h_next_val < 1e-30:
                break

        H_sub = H[:k_done, :k_done]
        rhs = e1[:k_done]
        y = torch.linalg.solve_triangular(H_sub, rhs[:, None], upper=True)[:, 0]
        x = x + (y @ V_mat[:k_done]).reshape(shape)

        r = b - matvec(x)
        r_norm = torch.linalg.norm(r).item()
        rel_res = r_norm / b_norm
        if rel_res <= tol:
            return KrylovResult(x, total_iters, rel_res, True, False, 1.0, "gmres")

    return KrylovResult(x, total_iters, r_norm / b_norm, r_norm / b_norm <= tol, False, 1.0, "gmres")


# ---------------------------------------------------------------------------
# High-Level Backward Adjoint Solvers (All Arms on Identical Footing)
# ---------------------------------------------------------------------------

@dataclass
class BackwardSolveResult:
    Lambda: torch.Tensor
    setup_ms: float
    solve_ms: float
    total_ms: float
    iters: int
    rel_res: float
    converged: bool
    kappa_S_P: Optional[float]
    lambda_min_H: Optional[float]
    negative_curvature: bool
    solver_tag: str
    extra: Dict = field(default_factory=dict)


def solve_backward_fr_woodbury_exact(
    P_star: torch.Tensor,
    G_P: torch.Tensor,
    U_X: torch.Tensor,
    sig_X: torch.Tensor,
    U_Y: torch.Tensor,
    sig_Y: torch.Tensor,
    alpha: float,
    eps: float,
    eta_s: float = 1e-12,
    curvature_floor: Optional[float] = None,
    compute_cond: bool = False,
    use_normalized_laplacian: bool = True,
) -> BackwardSolveResult:
    """FR-FGW Case A: Exact closed-form r x r Woodbury adjoint (0 outer Krylov steps)."""
    dev = P_star.device
    _sync(dev)
    t0 = time.perf_counter()

    proj = FisherRaoProjector(
        P_star, eta_s=eta_s, compute_cond=compute_cond,
        use_normalized_laplacian=use_normalized_laplacian,
    )
    wb = ContractedWoodburySolver(
        proj, U_X, sig_X, U_Y, sig_Y, alpha=alpha, eps=eps,
        curvature_floor=curvature_floor, for_spd_precond=False,
    )
    _sync(dev)
    t1 = time.perf_counter()

    rhs = -(1.0 / eps) * proj.project(proj.S * G_P)
    V = wb.apply(rhs)
    Lambda = proj.S * V

    _sync(dev)
    t2 = time.perf_counter()

    # Optional residual verification outside timing? Wait: exact closed form has residual ~1e-14.
    # Let's compute linear residual using low-rank H_FR ONLY in diagnostic callers or here outside timer.
    op = FisherRaoHessianOperator(
        proj, None, None, alpha=alpha, eps=eps,
        low_rank_factors=(U_X, sig_X, U_Y, sig_Y),
    )
    rhs_norm = torch.linalg.norm(rhs).item()
    res = torch.linalg.norm(op.apply(V) - rhs).item() / max(rhs_norm, 1e-30)

    return BackwardSolveResult(
        Lambda=Lambda,
        setup_ms=(t1 - t0) * 1000.0,
        solve_ms=(t2 - t1) * 1000.0,
        total_ms=(t2 - t0) * 1000.0,
        iters=0,
        rel_res=res,
        converged=True,
        kappa_S_P=proj.kappa_S_P,
        lambda_min_H=wb.lambda_min_H,
        negative_curvature=(wb.lambda_min_H <= 0.0),
        solver_tag="fr_fgw_woodbury_exact",
        extra={"r": wb.r, "eff_rank": wb.eff_rank, "n_floored": wb.n_floored},
    )


def solve_backward_fr_spectral_woodbury(
    P_star: torch.Tensor,
    G_P: torch.Tensor,
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    alpha: float,
    eps: float,
    r_X: int = 4,
    r_Y: int = 4,
    eig_method: str = "rsvd",
    tol: float = 1e-10,
    max_iter: int = 300,
    eta_s: float = 1e-12,
    compute_cond: bool = False,
    use_normalized_laplacian: bool = True,
) -> BackwardSolveResult:
    """FR-FGW Case B: Spectral-Woodbury Preconditioned Fisher-Rao CG/MINRES for full-rank metrics."""
    dev = P_star.device
    _sync(dev)
    t0 = time.perf_counter()

    proj = FisherRaoProjector(
        P_star, eta_s=eta_s, compute_cond=compute_cond,
        use_normalized_laplacian=use_normalized_laplacian,
    )
    U_X, sig_X = spectral_top_r_double_centered(D_X, r_X, method=eig_method)
    U_Y, sig_Y = spectral_top_r_double_centered(D_Y, r_Y, method=eig_method)
    wb = ContractedWoodburySolver(
        proj, U_X, sig_X, U_Y, sig_Y, alpha=alpha, eps=eps,
        for_spd_precond=True, spd_floor=0.05,
    )
    op = FisherRaoHessianOperator(proj, D_X, D_Y, alpha=alpha, eps=eps, symmetric_D=True)

    _sync(dev)
    t1 = time.perf_counter()

    rhs = -(1.0 / eps) * proj.project(proj.S * G_P)
    # Try PCG first if preconditioner sees positive spectrum; fallback to PMINRES if indefinite
    if wb.lambda_min_H > 0.02:
        res = solve_pcg(op.apply, rhs, precond=wb.apply, tol=tol, max_iter=max_iter)
        if res.negative_curvature:
            res = solve_pminres(op.apply, rhs, precond=wb.apply, tol=tol, max_iter=max_iter)
    else:
        res = solve_pminres(op.apply, rhs, precond=wb.apply, tol=tol, max_iter=max_iter)

    Lambda = proj.S * res.x

    _sync(dev)
    t2 = time.perf_counter()

    return BackwardSolveResult(
        Lambda=Lambda,
        setup_ms=(t1 - t0) * 1000.0,
        solve_ms=(t2 - t1) * 1000.0,
        total_ms=(t2 - t0) * 1000.0,
        iters=res.iters,
        rel_res=res.rel_res,
        converged=res.converged,
        kappa_S_P=proj.kappa_S_P,
        lambda_min_H=min(wb.lambda_min_H, res.rayleigh_min_seen),
        negative_curvature=res.negative_curvature or (wb.lambda_min_H <= 0.0),
        solver_tag=f"fr_fgw_spec_wb_r{r_X}x{r_Y}_{res.solver_used}",
        extra={"r_X": r_X, "r_Y": r_Y, "r": r_X * r_Y, "wb_lmin": wb.lambda_min_H},
    )


def solve_backward_veto1a_fr_cg(
    P_star: torch.Tensor,
    G_P: torch.Tensor,
    D_X: Optional[torch.Tensor],
    D_Y: Optional[torch.Tensor],
    alpha: float,
    eps: float,
    low_rank_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    tol: float = 1e-10,
    max_iter: int = 300,
    eta_s: float = 1e-12,
    compute_cond: bool = False,
) -> BackwardSolveResult:
    """Veto-1a: Unpreconditioned Fisher-Rao CG/MINRES (r=0, same H_FR and S_P Cholesky)."""
    dev = P_star.device
    _sync(dev)
    t0 = time.perf_counter()

    proj = FisherRaoProjector(P_star, eta_s=eta_s, compute_cond=compute_cond)
    op = FisherRaoHessianOperator(
        proj, D_X, D_Y, alpha=alpha, eps=eps, symmetric_D=True,
        low_rank_factors=low_rank_factors,
    )

    _sync(dev)
    t1 = time.perf_counter()

    rhs = -(1.0 / eps) * proj.project(proj.S * G_P)
    res = solve_pcg(op.apply, rhs, precond=None, tol=tol, max_iter=max_iter)
    if res.negative_curvature:
        res = solve_pminres(op.apply, rhs, precond=None, tol=tol, max_iter=max_iter)
    Lambda = proj.S * res.x

    _sync(dev)
    t2 = time.perf_counter()

    tag = "veto1a_fr_cg_lr" if low_rank_factors is not None else "veto1a_fr_cg_dense"
    return BackwardSolveResult(
        Lambda=Lambda,
        setup_ms=(t1 - t0) * 1000.0,
        solve_ms=(t2 - t1) * 1000.0,
        total_ms=(t2 - t0) * 1000.0,
        iters=res.iters,
        rel_res=res.rel_res,
        converged=res.converged,
        kappa_S_P=proj.kappa_S_P,
        lambda_min_H=res.rayleigh_min_seen,
        negative_curvature=res.negative_curvature,
        solver_tag=f"{tag}_{res.solver_used}",
    )


def solve_backward_veto1b_raw_gmres(
    P_star: torch.Tensor,
    G_P: torch.Tensor,
    D_X: Optional[torch.Tensor],
    D_Y: Optional[torch.Tensor],
    alpha: float,
    eps: float,
    low_rank_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    tol: float = 1e-10,
    restart: int = 30,
    max_iter: int = 300,
    eta_s: float = 1e-12,
    compute_cond: bool = False,
) -> BackwardSolveResult:
    """
    Veto-1b: Raw-Space non-symmetric matrix-free GMRES(m) on coupled fixed-point IFT:
        (I + alpha * J_Sinkhorn o Q)[Lambda] = J_Sinkhorn[G_P].
    Uses exact same S_P Cholesky for J_Sinkhorn (fair steelman baseline).
    """
    dev = P_star.device
    _sync(dev)
    t0 = time.perf_counter()

    proj = FisherRaoProjector(P_star, eta_s=eta_s, compute_cond=compute_cond)

    def apply_Q(V: torch.Tensor) -> torch.Tensor:
        if low_rank_factors is not None:
            U_X, sig_X, U_Y, sig_Y = low_rank_factors
            core = (U_X.T @ V) @ U_Y
            core = (2.0 * sig_X[:, None] * sig_Y[None, :]) * core
            return (U_X @ core) @ U_Y.T
        return 2.0 * ((D_X @ V) @ D_Y)

    def raw_matvec(L: torch.Tensor) -> torch.Tensor:
        if alpha == 0.0:
            return L
        return L + alpha * proj.J_sinkhorn(apply_Q(L), eps)

    _sync(dev)
    t1 = time.perf_counter()

    rhs = proj.J_sinkhorn(G_P, eps)
    res = solve_gmres(raw_matvec, rhs, tol=tol, restart=restart, max_iter=max_iter)
    Lambda = res.x

    _sync(dev)
    t2 = time.perf_counter()

    return BackwardSolveResult(
        Lambda=Lambda,
        setup_ms=(t1 - t0) * 1000.0,
        solve_ms=(t2 - t1) * 1000.0,
        total_ms=(t2 - t0) * 1000.0,
        iters=res.iters,
        rel_res=res.rel_res,
        converged=res.converged,
        kappa_S_P=proj.kappa_S_P,
        lambda_min_H=None,
        negative_curvature=False,
        solver_tag="veto1b_raw_gmres",
    )


def solve_backward_veto1c_1step_jfb(
    P_star: torch.Tensor,
    G_P: torch.Tensor,
    eps: float,
    eta_s: float = 1e-12,
) -> BackwardSolveResult:
    """
    Veto-1c: 1-step outer JFB (inner linear Sinkhorn IFT only, dropping quadratic feedback).
    Sets Lambda_jfb1 = J_Sinkhorn[G_P] = -(1/eps) S * Pi_T[S * G_P].
    - Note: TorchGW (_loop.py) detaches outer quadratic cost M(P_prev) entirely so grad wrt D_X, D_Y = 0
      (only grad_C = (1-alpha)*Lambda_jfb1 survives; identically 0 when alpha=1).
    - Stronger 1-step JFB (veto1c_jfb1) differentiates M(P_star.detach(); theta) using Lambda_jfb1,
      corresponding to the 0-th order Neumann truncation (I - (alpha/eps) Pi_T M Pi_T)^{-1} ~ I.
    We evaluate BOTH variants explicitly in Stage-0a.
    """
    dev = P_star.device
    _sync(dev)
    t0 = time.perf_counter()

    proj = FisherRaoProjector(P_star, eta_s=eta_s, compute_cond=False)
    _sync(dev)
    t1 = time.perf_counter()

    Lambda = proj.J_sinkhorn(G_P, eps)
    _sync(dev)
    t2 = time.perf_counter()

    return BackwardSolveResult(
        Lambda=Lambda,
        setup_ms=(t1 - t0) * 1000.0,
        solve_ms=(t2 - t1) * 1000.0,
        total_ms=(t2 - t0) * 1000.0,
        iters=0,
        rel_res=float("nan"),
        converged=True,
        kappa_S_P=None,
        lambda_min_H=None,
        negative_curvature=False,
        solver_tag="veto1c_1step_jfb",
    )


# ---------------------------------------------------------------------------
# Forward Entropic FGW Solvers (Sinkhorn-GW, AA-GW, A-KL-BAPG, Birkhoff-Newton-CG)
# ---------------------------------------------------------------------------

@dataclass
class ForwardResult:
    P: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    energy: float
    outer_iters: int
    kkt_res: float
    wall_ms: float
    energy_trace: List[float]
    saddle_escapes: int = 0
    converged: bool = False


def compute_kkt_residual(
    P: torch.Tensor,
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    proj: Optional[FisherRaoProjector] = None,
) -> float:
    """Fisher-Rao tangent gradient norm || Pi_T[ S * (M(P) + eps log P) ] ||_F."""
    if proj is None:
        proj = FisherRaoProjector(P, eta_s=1e-12, compute_cond=False)
    M = compute_M_of_P(P, C, D_X, D_Y, a, b, alpha)
    log_P = torch.log(torch.clamp(P, min=1e-300))
    grad_full = M + eps * log_P
    g_fr = proj.project(proj.S * grad_full)
    return torch.linalg.norm(g_fr).item()


def solve_fgw_forward(
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    mode: str = "sinkhorn",
    max_outer: int = 200,
    tol_outer: float = 1e-11,
    sinkhorn_tol: float = 1e-11,
    sinkhorn_max_iter: int = 2000,
    P_init: Optional[torch.Tensor] = None,
    aa_m: int = 5,
    bapg_rho: Optional[float] = None,
    bn_escape_tol: float = 1e-5,
) -> ForwardResult:
    """
    Forward entropic FGW solver supporting 4 modes on identical energy E_eps(P):
      - "sinkhorn": Standard damped Mirror-Descent / Sinkhorn-GW with Armijo safeguard
      - "aa": Safeguarded Anderson Acceleration on M(P) (Veto-1e)
      - "bapg": Bregman Alternating Projected Gradient / A-KL-BAPG (Veto-1e)
      - "birkhoff_newton": Safeguarded Birkhoff-Newton-CG + negative-curvature escape
    """
    dev = D_X.device
    _sync(dev)
    t0 = time.perf_counter()

    dx2_a, dy2_b, scalar_const = compute_fgw_const_terms(D_X, D_Y, a, b)
    P = (a[:, None] * b[None, :]).clone() if P_init is None else P_init.clone()
    u: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None

    e_curr = compute_fgw_energy(P, C, D_X, D_Y, a, b, alpha, eps, scalar_const).item()
    trace = [e_curr]
    saddle_escapes = 0
    converged = False

    # State for Anderson Acceleration
    aa_hist_x: List[torch.Tensor] = []
    aa_hist_f: List[torch.Tensor] = []

    # State for BAPG: proximal step size rho (effective entropy eps_eff = eps + rho)
    rho = (0.5 * eps) if bapg_rho is None else bapg_rho

    for it in range(1, max_outer + 1):
        M = compute_M_of_P(P, C, D_X, D_Y, a, b, alpha, dx2_a, dy2_b)

        if mode == "bapg":
            # Proximal KL step: min <M - rho log P_k, Q> + (eps + rho) <Q, log Q - 1>
            log_P = torch.log(torch.clamp(P, min=1e-300))
            M_prox = M - rho * log_P
            P_next, u, v, _, _ = sinkhorn_log_domain(
                M_prox, a, b, eps + rho, tol=sinkhorn_tol, max_iter=sinkhorn_max_iter,
                u_init=u, v_init=v,
            )
            e_next = compute_fgw_energy(P_next, C, D_X, D_Y, a, b, alpha, eps, scalar_const).item()
            if e_next <= e_curr + 1e-14:
                diff = torch.max(torch.abs(P_next - P)).item()
                P = P_next
                e_curr = e_next
                rho = max(rho * 0.85, 1e-4 * eps)  # adaptive acceleration
            else:
                rho = rho * 2.0
                diff = 1.0
            trace.append(e_curr)
            if diff <= tol_outer:
                converged = True
                break
            continue

        # Standard Sinkhorn fixed-point proposal G(P) = Sinkhorn_eps(M(P))
        P_fp, u_fp, v_fp, _, _ = sinkhorn_log_domain(
            M, a, b, eps, tol=sinkhorn_tol, max_iter=sinkhorn_max_iter,
            u_init=u, v_init=v,
        )
        e_fp = compute_fgw_energy(P_fp, C, D_X, D_Y, a, b, alpha, eps, scalar_const).item()

        if mode == "aa":
            # Anderson acceleration on log-cost / coupling fixed point g(P) = P_fp - P
            g_vec = (P_fp - P).reshape(-1)
            aa_hist_x.append(P.reshape(-1))
            aa_hist_f.append(g_vec)
            if len(aa_hist_x) > aa_m + 1:
                aa_hist_x.pop(0)
                aa_hist_f.pop(0)

            accepted_aa = False
            if len(aa_hist_f) >= 2:
                k_aa = len(aa_hist_f) - 1
                dF = torch.stack([aa_hist_f[i + 1] - aa_hist_f[i] for i in range(k_aa)], dim=1)
                dX = torch.stack([aa_hist_x[i + 1] - aa_hist_x[i] for i in range(k_aa)], dim=1)
                gram = dF.T @ dF + 1e-12 * torch.eye(k_aa, dtype=P.dtype, device=P.device)
                rhs_aa = dF.T @ aa_hist_f[-1]
                try:
                    gamma_aa = torch.linalg.solve(gram, rhs_aa)
                    x_aa = aa_hist_x[-1] + aa_hist_f[-1] - (dX + dF) @ gamma_aa
                    P_aa = x_aa.reshape_as(P)
                    if torch.min(P_aa).item() > 1e-16:
                        # Project onto U(a,b) via exact Sinkhorn retraction of log P_aa
                        M_aa = -eps * torch.log(torch.clamp(P_aa, min=1e-300))
                        P_aa_proj, u_aa, v_aa, _, _ = sinkhorn_log_domain(
                            M_aa, a, b, eps, tol=sinkhorn_tol, max_iter=500, u_init=u_fp, v_init=v_fp
                        )
                        e_aa = compute_fgw_energy(
                            P_aa_proj, C, D_X, D_Y, a, b, alpha, eps, scalar_const
                        ).item()
                        if e_aa < min(e_curr, e_fp) - 1e-15:
                            diff = torch.max(torch.abs(P_aa_proj - P)).item()
                            P, u, v, e_curr = P_aa_proj, u_aa, v_aa, e_aa
                            accepted_aa = True
                except RuntimeError:
                    pass

            if not accepted_aa:
                # Fallback to safeguarded mirror descent
                if e_fp <= e_curr + 1e-14:
                    diff = torch.max(torch.abs(P_fp - P)).item()
                    P, u, v, e_curr = P_fp, u_fp, v_fp, e_fp
                else:
                    # Damped multiplicative mirror descent line search
                    P, u, v, e_curr, diff = _damped_mirror_step(
                        P, M, u, v, C, D_X, D_Y, a, b, alpha, eps, scalar_const, e_curr, sinkhorn_tol
                    )
            trace.append(e_curr)
            if diff <= tol_outer:
                converged = True
                break
            continue

        if mode == "birkhoff_newton":
            # 1. Check if first-order step is making slow progress or near saddle
            diff_fp = torch.max(torch.abs(P_fp - P)).item()
            proj = FisherRaoProjector(P, eta_s=1e-10, compute_cond=False)
            log_P = torch.log(torch.clamp(P, min=1e-300))
            g_fr = proj.project(proj.S * (M + eps * log_P))
            g_norm = torch.linalg.norm(g_fr).item()

            # Try Birkhoff-Newton / negative-curvature escape when near stationary or slow
            accepted_bn = False
            if it >= 2 and (diff_fp < 1e-2 or e_fp > e_curr - 1e-6):
                op = FisherRaoHessianOperator(proj, D_X, D_Y, alpha=alpha, eps=eps, symmetric_D=True)
                # Solve H_FR[dW] = -(1/eps) g_fr by CG; if negative curvature detected, follow it!
                rhs_bn = -(1.0 / eps) * g_fr
                cg_res = solve_pcg(op.apply, rhs_bn, tol=1e-4, max_iter=40)

                search_dirs: List[Tuple[torch.Tensor, bool]] = []
                if cg_res.negative_curvature:
                    # Explicit negative curvature probe via Lanczos / shifted power iteration on (I - H_FR)
                    # Find eigenvector of largest eigenvalue of (alpha/eps) Pi_T M Pi_T
                    rng = torch.Generator(device=dev)
                    rng.manual_seed(1000 + it)
                    v_nc = proj.project(torch.randn(P.shape, dtype=P.dtype, device=dev, generator=rng))
                    v_nc = v_nc / max(torch.linalg.norm(v_nc).item(), 1e-30)
                    for _ in range(15):
                        # Power iteration on M_op = I - H_FR = (alpha/eps) Pi_T M Pi_T
                        w_nc = v_nc - op.apply(v_nc)
                        nrm = torch.linalg.norm(w_nc).item()
                        if nrm < 1e-30:
                            break
                        v_nc = w_nc / nrm
                    # Ensure descent direction <g_fr, v_nc> <= 0
                    if torch.sum(g_fr * v_nc).item() > 0:
                        v_nc = -v_nc
                    rq = torch.sum(v_nc * op.apply(v_nc)).item()
                    if rq < 0.0:
                        # Also test both signs for exact symmetry breaking when g_fr ~ 0
                        search_dirs.append((v_nc, True))
                        search_dirs.append((-v_nc, True))
                else:
                    if torch.linalg.norm(cg_res.x).item() > 1e-16:
                        search_dirs.append((cg_res.x, False))

                # Also if gradient is tiny (potential symmetric saddle), explicitly check negative curvature!
                if not search_dirs and g_norm < bn_escape_tol:
                    rng = torch.Generator(device=dev)
                    rng.manual_seed(2000 + it)
                    v_nc = proj.project(torch.randn(P.shape, dtype=P.dtype, device=dev, generator=rng))
                    v_nc = v_nc / max(torch.linalg.norm(v_nc).item(), 1e-30)
                    for _ in range(25):
                        w_nc = v_nc - op.apply(v_nc)
                        nrm = torch.linalg.norm(w_nc).item()
                        if nrm < 1e-30:
                            break
                        v_nc = w_nc / nrm
                    rq = torch.sum(v_nc * op.apply(v_nc)).item()
                    if rq < -1e-4:
                        search_dirs.append((v_nc, True))
                        search_dirs.append((-v_nc, True))

                best_e = min(e_curr, e_fp)
                best_state = None
                best_is_nc = False
                for dW, is_nc in search_dirs:
                    # Multiplicative retraction: P_trial = Sinkhorn(P * exp(clamp(eta * dW / S, -5, 5)))
                    inv_S = 1.0 / torch.clamp(proj.S, min=1e-12)
                    raw_log_step = dW * inv_S
                    step_scale = max(torch.max(torch.abs(raw_log_step)).item(), 1e-12)
                    etas = [1.0, 0.5, 0.25, 0.1] if not is_nc else [
                        2.0 / step_scale, 1.0 / step_scale, 0.5 / step_scale, 0.2 / step_scale
                    ]
                    for eta in etas:
                        delta_log = torch.clamp(eta * raw_log_step, min=-5.0, max=5.0)
                        M_ret = -eps * (log_P + delta_log)
                        P_tr, u_tr, v_tr, _, _ = sinkhorn_log_domain(
                            M_ret, a, b, eps, tol=sinkhorn_tol, max_iter=500, u_init=u, v_init=v
                        )
                        e_tr = compute_fgw_energy(
                            P_tr, C, D_X, D_Y, a, b, alpha, eps, scalar_const
                        ).item()
                        if e_tr < best_e - 1e-13:
                            best_e = e_tr
                            best_state = (P_tr, u_tr, v_tr, e_tr)
                            best_is_nc = is_nc
                            break

                if best_state is not None:
                    P_new, u_new, v_new, e_new = best_state
                    diff = torch.max(torch.abs(P_new - P)).item()
                    P, u, v, e_curr = P_new, u_new, v_new, e_new
                    accepted_bn = True
                    if best_is_nc:
                        saddle_escapes += 1

            if not accepted_bn:
                if e_fp <= e_curr + 1e-14:
                    diff = diff_fp
                    P, u, v, e_curr = P_fp, u_fp, v_fp, e_fp
                else:
                    P, u, v, e_curr, diff = _damped_mirror_step(
                        P, M, u, v, C, D_X, D_Y, a, b, alpha, eps, scalar_const, e_curr, sinkhorn_tol
                    )

            trace.append(e_curr)
            if diff <= tol_outer and not accepted_bn:
                # Before declaring convergence at a tiny gradient, verify no negative curvature remains!
                proj_chk = FisherRaoProjector(P, eta_s=1e-10, compute_cond=False)
                op_chk = FisherRaoHessianOperator(proj_chk, D_X, D_Y, alpha=alpha, eps=eps, symmetric_D=True)
                rng = torch.Generator(device=dev)
                rng.manual_seed(9999 + it)
                v_nc = proj_chk.project(torch.randn(P.shape, dtype=P.dtype, device=dev, generator=rng))
                v_nc = v_nc / max(torch.linalg.norm(v_nc).item(), 1e-30)
                for _ in range(25):
                    w_nc = v_nc - op_chk.apply(v_nc)
                    nrm = torch.linalg.norm(w_nc).item()
                    if nrm < 1e-30:
                        break
                    v_nc = w_nc / nrm
                rq = torch.sum(v_nc * op_chk.apply(v_nc)).item()
                if rq < -1e-3:
                    # Perturb along negative curvature and continue!
                    log_P = torch.log(torch.clamp(P, min=1e-300))
                    inv_S = 1.0 / torch.clamp(proj_chk.S, min=1e-12)
                    raw_log = v_nc * inv_S
                    sc = max(torch.max(torch.abs(raw_log)).item(), 1e-12)
                    escaped = False
                    for sgn in (1.0, -1.0):
                        for mag in (1.0, 0.5, 0.2):
                            delta_log = torch.clamp((sgn * mag / sc) * raw_log, min=-5.0, max=5.0)
                            P_tr, u_tr, v_tr, _, _ = sinkhorn_log_domain(
                                -eps * (log_P + delta_log), a, b, eps, tol=sinkhorn_tol, max_iter=500
                            )
                            e_tr = compute_fgw_energy(
                                P_tr, C, D_X, D_Y, a, b, alpha, eps, scalar_const
                            ).item()
                            if e_tr < e_curr - 1e-12:
                                P, u, v, e_curr = P_tr, u_tr, v_tr, e_tr
                                saddle_escapes += 1
                                escaped = True
                                break
                        if escaped:
                            break
                    if escaped:
                        trace[-1] = e_curr
                        continue
                converged = True
                break
            continue

        # Default: mode == "sinkhorn" (Mirror Descent with Armijo line search if needed)
        if e_fp <= e_curr + 1e-14:
            diff = torch.max(torch.abs(P_fp - P)).item()
            P, u, v, e_curr = P_fp, u_fp, v_fp, e_fp
        else:
            P, u, v, e_curr, diff = _damped_mirror_step(
                P, M, u, v, C, D_X, D_Y, a, b, alpha, eps, scalar_const, e_curr, sinkhorn_tol
            )
        trace.append(e_curr)
        if diff <= tol_outer:
            converged = True
            break

    kkt_res = compute_kkt_residual(P, C, D_X, D_Y, a, b, alpha, eps)
    _sync(dev)
    t1 = time.perf_counter()

    return ForwardResult(
        P=P,
        u=u if u is not None else torch.zeros_like(a),
        v=v if v is not None else torch.zeros_like(b),
        energy=e_curr,
        outer_iters=it,
        kkt_res=kkt_res,
        wall_ms=(t1 - t0) * 1000.0,
        energy_trace=trace,
        saddle_escapes=saddle_escapes,
        converged=converged,
    )


def _damped_mirror_step(
    P: torch.Tensor,
    M: torch.Tensor,
    u: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    scalar_const: torch.Tensor,
    e_curr: float,
    sinkhorn_tol: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Entropic mirror descent step: P_new = Sinkhorn_eps(gamma M - (1-gamma) eps log P)."""
    log_P = torch.log(torch.clamp(P, min=1e-300))
    gamma = 0.5
    ls_tol = max(sinkhorn_tol, 1e-8)
    for _ in range(5):
        M_damped = gamma * M - (1.0 - gamma) * eps * log_P
        P_tr, u_tr, v_tr, _, _ = sinkhorn_log_domain(
            M_damped, a, b, eps, tol=ls_tol, max_iter=300, u_init=u, v_init=v, check_every=20
        )
        e_tr = compute_fgw_energy(P_tr, C, D_X, D_Y, a, b, alpha, eps, scalar_const).item()
        if e_tr <= e_curr + 1e-13:
            diff = torch.max(torch.abs(P_tr - P)).item()
            return P_tr, u_tr, v_tr, e_tr, diff
        gamma *= 0.5
    diff = torch.max(torch.abs(P_tr - P)).item()
    return P_tr, u_tr, v_tr, e_tr, diff


def polish_fgw_newton(
    P: torch.Tensor,
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    max_steps: int = 10,
    kkt_tol: float = 1e-13,
) -> Tuple[torch.Tensor, float]:
    """
    Quadratic-convergence Fisher-Rao Newton polish on U(a,b) to drive KKT residual to ~1e-14
    using KKT-norm merit decrease (since energy change O(||g||^2) hits FP64 floor at ||g||~1e-7).
    """
    dx2_a, dy2_b, _ = compute_fgw_const_terms(D_X, D_Y, a, b)
    u_ws: Optional[torch.Tensor] = None
    v_ws: Optional[torch.Tensor] = None

    def eval_kkt(P_in: torch.Tensor) -> Tuple[FisherRaoProjector, torch.Tensor, float]:
        pr = FisherRaoProjector(P_in, eta_s=1e-13, compute_cond=False, use_normalized_laplacian=True)
        M_in = compute_M_of_P(P_in, C, D_X, D_Y, a, b, alpha, dx2_a, dy2_b)
        lp = torch.log(torch.clamp(P_in, min=1e-300))
        gf = pr.project(pr.S * (M_in + eps * lp))
        return pr, gf, torch.linalg.norm(gf).item()

    proj, g_fr, g_norm = eval_kkt(P)
    for _ in range(max_steps):
        if g_norm <= kkt_tol:
            return P, g_norm
        op = FisherRaoHessianOperator(proj, D_X, D_Y, alpha=alpha, eps=eps, symmetric_D=True)
        res = solve_pcg(op.apply, -(1.0 / eps) * g_fr, tol=1e-12, max_iter=100)
        if not res.converged:
            res = solve_pminres(op.apply, -(1.0 / eps) * g_fr, tol=1e-12, max_iter=100)
        dW = res.x
        log_P = torch.log(torch.clamp(P, min=1e-300))
        inv_S = 1.0 / torch.clamp(proj.S, min=1e-15)
        raw_log = dW * inv_S
        accepted = False
        for eta in (1.0, 0.5, 0.25, 0.1):
            delta_log = torch.clamp(eta * raw_log, min=-3.0, max=3.0)
            P_tr, u_tr, v_tr, _, _ = sinkhorn_log_domain(
                -eps * (log_P + delta_log), a, b, eps, tol=1e-14, max_iter=600,
                u_init=u_ws, v_init=v_ws, check_every=10
            )
            proj_tr, g_fr_tr, g_norm_tr = eval_kkt(P_tr)
            if g_norm_tr < g_norm:
                P, proj, g_fr, g_norm = P_tr, proj_tr, g_fr_tr, g_norm_tr
                u_ws, v_ws = u_tr, v_tr
                accepted = True
                break
        if not accepted:
            break
    return P, g_norm


# ---------------------------------------------------------------------------
# Unrolled BPTT (Veto-1d) & Truncated Last-K Outer GW + Inner Implicit Sinkhorn (Veto-1e)
# ---------------------------------------------------------------------------

class _ImplicitSinkhornFn(torch.autograd.Function):
    """
    Exact Implicit Sinkhorn (Eisenberger et al., CVPR 2022, arXiv:2205.06688) for a single linear
    EOT step using our dimensionless normalized bipartite Laplacian projector (zero inner unroll memory).
    """

    @staticmethod
    def forward(ctx, M: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float, tol: float, max_iter: int):
        with torch.no_grad():
            P, _, _, _, _ = sinkhorn_log_domain(M.double(), a.double(), b.double(), eps, tol=tol, max_iter=max_iter)
        ctx.save_for_backward(P)
        ctx.eps = eps
        ctx.orig_dtype = M.dtype
        return P.to(M.dtype)

    @staticmethod
    def backward(ctx, grad_P: torch.Tensor):
        (P,) = ctx.saved_tensors
        proj = FisherRaoProjector(P, eta_s=1e-12, compute_cond=False, use_normalized_laplacian=True)
        grad_M = proj.J_sinkhorn(grad_P.double(), ctx.eps).to(ctx.orig_dtype)
        return grad_M, None, None, None, None, None


def truncated_outer_implicit_sinkhorn(
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    k_outer: int = 5,
    P_init: Optional[torch.Tensor] = None,
    sinkhorn_tol: float = 1e-11,
    sinkhorn_max_iter: int = 1000,
) -> torch.Tensor:
    """
    Veto-1e (Most poisonous truncated baseline from blind review):
    Unrolls ONLY the last K outer GW iterations while differentiating each inner linear Sinkhorn
    step via exact Implicit Sinkhorn (O(K n^2) memory instead of O(K_out K_in n^2)).
    Note: mathematically equivalent to K-term Neumann series truncation of H_FR^{-1}, and requires
    K separate S_P Cholesky factorizations during backward.
    """
    dx2_a = (D_X * D_X) @ a
    dy2_b = (D_Y * D_Y) @ b
    P = (a[:, None] * b[None, :]) if P_init is None else P_init
    for _ in range(k_outer):
        M = alpha * (dx2_a[:, None] + dy2_b[None, :] - 2.0 * (D_X @ P @ D_Y))
        if C is not None and alpha < 1.0:
            M = M + (1.0 - alpha) * C
        P = _ImplicitSinkhornFn.apply(M, a, b, eps, sinkhorn_tol, sinkhorn_max_iter)
    return P


def unrolled_fgw_bptt(
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    eps: float,
    k_outer: int = 20,
    k_inner: int = 20,
    P_init: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Differentiable unrolled Sinkhorn-GW (OTT-JAX/POT style) or truncated last-K outer BPTT
    when initialized from converged P_star.detach().
    """
    log_a = torch.log(a)
    log_b = torch.log(b)
    dx2_a = (D_X * D_X) @ a
    dy2_b = (D_Y * D_Y) @ b
    P = (a[:, None] * b[None, :]) if P_init is None else P_init
    u = torch.zeros_like(a)
    v = torch.zeros_like(b)

    for _ in range(k_outer):
        M = alpha * (dx2_a[:, None] + dy2_b[None, :] - 2.0 * (D_X @ P @ D_Y))
        if C is not None and alpha < 1.0:
            M = M + (1.0 - alpha) * C
        K_log = -M / eps
        for _ in range(k_inner):
            u = log_a - torch.logsumexp(K_log + v[None, :], dim=1)
            v = log_b - torch.logsumexp(K_log + u[:, None], dim=0)
        P = torch.exp(K_log + u[:, None] + v[None, :])
    return P


# ---------------------------------------------------------------------------
# Convenience Helper: Pullback Gradients from Lambda
# ---------------------------------------------------------------------------

def pullback_from_lambda(
    Lambda: torch.Tensor,
    P_star: torch.Tensor,
    C: Optional[torch.Tensor],
    D_X: torch.Tensor,
    D_Y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    detach_quad_for_torchgw: bool = False,
) -> Dict[str, Optional[torch.Tensor]]:
    """
    Compute exact parameter gradients <Lambda, dM(P_star; theta)/dtheta>:
      - grad_C   = (1 - alpha) * Lambda
      - grad_D_X = -2 * alpha * (Lambda @ D_Y.T @ P_star.T)  (or symmetrized)
      - grad_D_Y = -2 * alpha * (P_star.T @ D_X.T @ Lambda)
    Note: Since Lambda 1 = 0 and Lambda^T 1 = 0, D_X^2 a 1^T and 1 b^T D_Y^2 vanish identically!
    If detach_quad_for_torchgw=True, models TorchGW's detached outer coupling (grad_D_X=grad_D_Y=0).
    """
    grad_C = (1.0 - alpha) * Lambda if (C is not None and alpha < 1.0) else (
        torch.zeros_like(C) if C is not None else None
    )
    if detach_quad_for_torchgw or alpha == 0.0:
        grad_D_X = torch.zeros_like(D_X)
        grad_D_Y = torch.zeros_like(D_Y)
    else:
        # For E_data = -alpha <D_X P D_Y^T, P>, M(P) = -alpha (D_X P D_Y^T + D_X^T P D_Y)
        # <Lambda, dM/dD_X> = -alpha * (Lambda D_Y P^T + P D_Y^T Lambda^T)
        # For symmetric D_X, D_Y, grad wrt general matrix D_X is -alpha * (Lambda D_Y P^T + P D_Y Lambda^T)
        # Wait: let's verify!
        # <Lambda, -(dD_X P D_Y^T + dD_X^T P D_Y)>
        # = -tr(Lambda^T dD_X P D_Y^T) - tr(Lambda^T dD_X^T P D_Y)
        # = -tr(P D_Y^T Lambda^T dD_X) - tr(dD_X^T P D_Y Lambda^T)
        # = -<Lambda D_Y P^T + P D_Y^T Lambda^T, dD_X>  (which is automatically symmetric!)
        grad_D_X = -alpha * (Lambda @ D_Y @ P_star.T + P_star @ D_Y.T @ Lambda.T)
        grad_D_Y = -alpha * (P_star.T @ D_X.T @ Lambda + Lambda.T @ D_X @ P_star)
    return {"grad_C": grad_C, "grad_D_X": grad_D_X, "grad_D_Y": grad_D_Y}
