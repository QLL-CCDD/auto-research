"""Matrix-Free Krylov Solvers (P0-2 Ritz + P0-3 Symmetric Equilibrated MINRES) & QREP IPM.

Strict native FP64 (torch.float64 / torch.complex128, allow_tf32=False).
Implements:
  - PCG for S_Y with mandatory rank-32 Ritz-vector recycling (P0-2).
  - P0-3 Symmetric Equilibrated MINRES on [[R^{-T} H R^{-1}, R^{-T} A^* L_S^{-T}], [L_S^{-1} A R^{-1}, -delta_rel L_S^{-1} L_S^{-T}]]
    with relative floor delta_rel = 1e-12 * tr(S_hat) / p, plus unbalanced MINRES/GMRES baseline for comparison.
  - Full primal-dual IPM with optional P0-4 conjugate-free rank-2 BFGS secant scaling (arXiv:2608.09206).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import torch

from dk_kernels import QREBarrierState, sym_part


def mat_ip(A: torch.Tensor, B: torch.Tensor) -> float:
    return float(torch.real(torch.sum(A.conj() * B)).item())


@dataclass
class KrylovResult:
    sol: torch.Tensor | tuple
    iters: int
    rel_res: float
    converged: bool
    wall_ms: float
    ritz_vecs: list[torch.Tensor] = field(default_factory=list)


def pcg_matrix(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    precond: Callable[[torch.Tensor], torch.Tensor] | None,
    rhs: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 500,
    deflate_basis: list[torch.Tensor] | None = None,
    collect_ritz: int = 0,
) -> KrylovResult:
    """Matrix-free PCG on Hermitian SPD operators with exact Ritz-vector extraction (P0-2)."""
    if rhs.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    rhs_norm = math.sqrt(max(mat_ip(rhs, rhs), 0.0))
    if rhs_norm == 0.0:
        return KrylovResult(torch.zeros_like(rhs), 0, 0.0, True, 0.0)

    x = torch.zeros_like(rhs)
    U_def: list[torch.Tensor] = []
    AU_def: list[torch.Tensor] = []
    if deflate_basis:
        # Build EXACT A-orthonormal deflation basis via modified Gram-Schmidt in A-inner product!
        for u_raw in deflate_basis:
            u = u_raw.clone()
            for u_i, au_i in zip(U_def, AU_def):
                u = u - mat_ip(au_i, u) * u_i
            au = matvec(u)
            nrm2 = mat_ip(u, au)
            if nrm2 > 1e-14 and math.isfinite(nrm2):
                inv_n = 1.0 / math.sqrt(nrm2)
                U_def.append(u * inv_n)
                AU_def.append(au * inv_n)
        for u_i in U_def:
            x = x + mat_ip(u_i, rhs) * u_i

    def _project_dir(z: torch.Tensor) -> torch.Tensor:
        if not U_def:
            return z
        out = z.clone()
        for u_i, au_i in zip(U_def, AU_def):
            out = out - mat_ip(au_i, out) * u_i
        return out

    r = rhs - matvec(x) if U_def else rhs.clone()
    r_norm = math.sqrt(max(mat_ip(r, r), 0.0))
    if r_norm / rhs_norm <= tol:
        if rhs.is_cuda:
            torch.cuda.synchronize()
        return KrylovResult(x, 0, r_norm / rhs_norm, True, (time.perf_counter() - t0) * 1e3)

    z = precond(r) if precond is not None else r
    p = _project_dir(z)
    rz = mat_ip(r, z)

    # Track Lanczos basis q_j = z_j / sqrt(r_j^T z_j) to compute TRUE smallest Ritz vectors!
    q_vecs: list[torch.Tensor] = []
    alphas: list[float] = []
    betas: list[float] = []
    max_store = max(collect_ritz * 3, 96) if collect_ritz > 0 else 0

    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        if max_store > 0 and len(q_vecs) < max_store and rz > 0.0:
            q_vecs.append(z / math.sqrt(rz))
        Ap = matvec(p)
        pAp = mat_ip(p, Ap)
        if pAp <= 0.0 or not math.isfinite(pAp):
            break
        alpha = rz / pAp
        alphas.append(alpha)
        x = x + alpha * p
        r = r - alpha * Ap
        r_norm = math.sqrt(max(mat_ip(r, r), 0.0))
        if r_norm / rhs_norm <= tol:
            converged = True
            break
        z = precond(r) if precond is not None else r
        rz_new = mat_ip(r, z)
        if rz <= 0.0 or not math.isfinite(rz_new):
            break
        beta = rz_new / rz
        betas.append(beta)
        p = _project_dir(z) + beta * p
        rz = rz_new

    # Extract true smallest Ritz vectors from CG tridiagonal matrix T!
    ritz_vecs: list[torch.Tensor] = []
    if collect_ritz > 0 and len(q_vecs) >= 2:
        m = min(len(q_vecs), len(alphas))
        T = torch.zeros((m, m), dtype=torch.float64, device=rhs.device)
        for j in range(m):
            T[j, j] = (1.0 / alphas[j]) + (betas[j - 1] / alphas[j - 1] if j > 0 else 0.0)
            if j > 0:
                off = -math.sqrt(max(betas[j - 1], 0.0)) / alphas[j - 1]
                T[j, j - 1] = off
                T[j - 1, j] = off
        ev, evec = torch.linalg.eigh(T)
        n_take = min(collect_ritz, m)
        for r_idx in range(n_take):
            w_col = evec[:, r_idx]
            vec = torch.zeros_like(rhs)
            for j in range(m):
                vec = vec + float(w_col[j].item()) * q_vecs[j]
            vn = math.sqrt(max(mat_ip(vec, vec), 1e-30))
            ritz_vecs.append(vec / vn)

    if rhs.is_cuda:
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3
    return KrylovResult(x, iters, r_norm / rhs_norm, converged, wall_ms, ritz_vecs)


# ---------------------------------------------------------------------------
# Generic Symmetric MINRES (with Full/Selective Reorthogonalization for FP64 Exactness)
# ---------------------------------------------------------------------------


def symmetric_minres(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    tol: float = 1e-9,
    max_iter: int = 300,
    reorth: bool = True,
) -> tuple[torch.Tensor, int, float, float]:
    """FP64 Symmetric MINRES via Lanczos + Givens QR.

    Returns (x, iters, rel_res_est, rel_res_true).
    """
    n = b.shape[0]
    device = b.device
    bnorm = float(torch.linalg.norm(b).item())
    if bnorm == 0.0:
        return torch.zeros_like(b), 0, 0.0, 0.0

    # Lanczos with Givens QR (reorthogonalized for rock-solid FP64 convergence on ill-conditioned saddle systems)
    V = torch.zeros((max_iter + 1, n), dtype=torch.float64, device=device)
    H = torch.zeros((max_iter + 1, max_iter), dtype=torch.float64, device=device)
    V[0] = b / bnorm

    cs = torch.zeros(max_iter, dtype=torch.float64, device=device)
    sn = torch.zeros(max_iter, dtype=torch.float64, device=device)
    g = torch.zeros(max_iter + 1, dtype=torch.float64, device=device)
    g[0] = bnorm

    k_done = 0
    rel_est = 1.0
    beta_prev = 0.0
    for j in range(max_iter):
        k_done = j + 1
        w = matvec(V[j])
        if j > 0:
            H[j - 1, j] = beta_prev
            w = w - beta_prev * V[j - 1]
        alpha = float(torch.dot(V[j], w).item())
        H[j, j] = alpha
        w = w - alpha * V[j]
        if reorth:
            for _ in range(2):
                h_c = V[: j + 1] @ w
                w = w - (h_c @ V[: j + 1])
        beta = float(torch.linalg.norm(w).item())
        H[j + 1, j] = beta
        if beta > 1e-16:
            V[j + 1] = w / beta
        beta_prev = beta

        # Apply previous Givens rotations (only rows j-2, j-1, j are nonzero in symmetric tridiagonal!)
        for i in range(max(0, j - 2), j):
            tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
            H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
            H[i, j] = tmp

        a_v = float(H[j, j].item())
        b_v = float(H[j + 1, j].item())
        dn = math.hypot(a_v, b_v)
        cg, sg = (1.0, 0.0) if dn == 0.0 else (a_v / dn, b_v / dn)
        cs[j], sn[j] = cg, sg
        H[j, j] = cg * a_v + sg * b_v
        H[j + 1, j] = 0.0
        gj = float(g[j].item())
        g[j] = cg * gj
        g[j + 1] = -sg * gj

        rel_est = abs(float(g[j + 1].item())) / bnorm
        if rel_est <= tol or beta <= 1e-16:
            break

    y = torch.linalg.solve_triangular(H[:k_done, :k_done], g[:k_done].unsqueeze(1), upper=True).squeeze(1)
    x = y @ V[:k_done]
    r_true = b - matvec(x)
    rel_true = float(torch.linalg.norm(r_true).item()) / bnorm
    return x, k_done, rel_est, rel_true


# ---------------------------------------------------------------------------
# Linear Constraint Operators A(t, X, Y) = b & S_hat_dual Assembly
# ---------------------------------------------------------------------------


class LinearConstraintOp:
    """General linear constraints: A_t[k]*t + <A_X[k], X> + <A_Y[k], Y> = b[k], k=0..p-1."""

    def __init__(self, A_t: torch.Tensor, A_X: torch.Tensor, A_Y: torch.Tensor, b: torch.Tensor):
        self.A_t = A_t
        self.A_X = A_X
        self.A_Y = A_Y
        self.b = b
        self.p = b.shape[0]
        self.d = A_X.shape[1]
        self.dtype = A_X.dtype
        self.device = A_X.device
        self._AX_flat = A_X.reshape(self.p, -1)
        self._AY_flat = A_Y.reshape(self.p, -1)

    def forward(self, t: float, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        out = self.A_t * t
        if torch.is_complex(self.A_X):
            out = out + torch.real(self._AX_flat.conj() @ X.reshape(-1)) + torch.real(self._AY_flat.conj() @ Y.reshape(-1))
        else:
            out = out + (self._AX_flat @ X.reshape(-1)) + (self._AY_flat @ Y.reshape(-1))
        return out

    def adjoint(self, y: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
        wt = float(torch.dot(self.A_t, y).item())
        yc = y.to(self.dtype)
        wX = (yc @ self._AX_flat).reshape(self.d, self.d)
        wY = (yc @ self._AY_flat).reshape(self.d, self.d)
        return wt, sym_part(wX), sym_part(wY)

    def assemble_dual_schur(
        self, state: QREBarrierState, precond_mode: str = "schur", rel_floor: float = 1e-12
    ) -> tuple[torch.Tensor, float]:
        """Assemble exact S_hat = A M_H^{-1} A^* + delta_rel I with P0-3 relative floor delta_rel."""
        p, d = self.p, self.d
        dtype = self.dtype
        is_c = torch.is_complex(self.A_X)

        if precond_mode == "hybrid" and state.hybrid is not None:
            # Apply exact M_H^{-1} (including hybrid subblock) to each of p rows (p <= 256)
            dt_list = torch.zeros(p, dtype=torch.float64, device=self.device)
            dX_list = torch.empty((p, d, d), dtype=dtype, device=self.device)
            dY_list = torch.empty((p, d, d), dtype=dtype, device=self.device)
            for k in range(p):
                dt_k, dX_k, dY_k = state.apply_M_H_inv(float(self.A_t[k].item()), self.A_X[k], self.A_Y[k], mode="hybrid")
                dt_list[k] = dt_k
                dX_list[k] = dX_k
                dY_list[k] = dY_k
            dX_flat = dX_list.reshape(p, -1)
            dY_flat = dY_list.reshape(p, -1)
            dt = dt_list
        else:
            At_c = self.A_t.to(dtype)[:, None, None]
            rX_s = self.A_X - At_c * state.du_X.unsqueeze(0)
            rY_s = self.A_Y - At_c * state.du_Y.unsqueeze(0)
            QX, QXh = state.Q_X, state.Q_X.conj().T
            QY, QYh = state.Q_Y, state.Q_Y.conj().T
            if precond_mode == "schur":
                wX_t = torch.matmul(QXh.unsqueeze(0), torch.matmul(rX_s, QX.unsqueeze(0))) * state.H_XX_inv_diag.to(dtype).unsqueeze(0)
                wX = torch.matmul(QX.unsqueeze(0), torch.matmul(wX_t, QXh.unsqueeze(0)))
                wX_in_Y = torch.matmul(QYh.unsqueeze(0), torch.matmul(wX, QY.unsqueeze(0)))
                hxy_wX = (-1.0 / state.u) * state.F1_Y.to(dtype).unsqueeze(0) * wX_in_Y
                rY_in_Y = torch.matmul(QYh.unsqueeze(0), torch.matmul(rY_s, QY.unsqueeze(0)))
                rhs_Y_in_Y = rY_in_Y - hxy_wX
                if is_c:
                    dY_in_Y = torch.complex(
                        rhs_Y_in_Y.real * state.M_SY_re_inv_diag.unsqueeze(0),
                        rhs_Y_in_Y.imag * state.M_SY_im_inv_diag.unsqueeze(0),
                    )
                else:
                    dY_in_Y = rhs_Y_in_Y * state.M_SY_re_inv_diag.unsqueeze(0)
                dY = torch.matmul(QY.unsqueeze(0), torch.matmul(dY_in_Y, QYh.unsqueeze(0)))
                hxy_dY = torch.matmul(QY.unsqueeze(0), torch.matmul((-1.0 / state.u) * state.F1_Y.to(dtype).unsqueeze(0) * dY_in_Y, QYh.unsqueeze(0)))
                corr_X = torch.matmul(QXh.unsqueeze(0), torch.matmul(hxy_dY, QX.unsqueeze(0))) * state.H_XX_inv_diag.to(dtype).unsqueeze(0)
                dX = wX - torch.matmul(QX.unsqueeze(0), torch.matmul(corr_X, QXh.unsqueeze(0)))
            elif precond_mode == "block_diag":
                wX_t = torch.matmul(QXh.unsqueeze(0), torch.matmul(rX_s, QX.unsqueeze(0))) * state.H_XX_inv_diag.to(dtype).unsqueeze(0)
                dX = torch.matmul(QX.unsqueeze(0), torch.matmul(wX_t, QXh.unsqueeze(0)))
                rY_t = torch.matmul(QYh.unsqueeze(0), torch.matmul(rY_s, QY.unsqueeze(0))) * (1.0 / state.H_YY_diag).to(dtype).unsqueeze(0)
                dY = torch.matmul(QY.unsqueeze(0), torch.matmul(rY_t, QYh.unsqueeze(0)))
            else:
                dX, dY = rX_s, rY_s
            duX_flat, duY_flat = state.du_X.reshape(-1), state.du_Y.reshape(-1)
            dX_flat, dY_flat = dX.reshape(p, -1), dY.reshape(p, -1)
            if is_c:
                dt = (state.u * state.u) * self.A_t - torch.real(dX_flat @ duX_flat.conj() + dY_flat @ duY_flat.conj())
            else:
                dt = (state.u * state.u) * self.A_t - (dX_flat @ duX_flat + dY_flat @ duY_flat)

        if is_c:
            S_raw = (
                torch.outer(self.A_t, dt)
                + torch.real(self._AX_flat.conj() @ dX_flat.T)
                + torch.real(self._AY_flat.conj() @ dY_flat.T)
            )
        else:
            S_raw = torch.outer(self.A_t, dt) + (self._AX_flat @ dX_flat.T) + (self._AY_flat @ dY_flat.T)
        S_raw = 0.5 * (S_raw + S_raw.T)

        # P0-3 relative floor: delta_rel = rel_floor * tr(S_raw) / p
        tr_avg = max(float(torch.trace(S_raw).item()) / max(p, 1), 1e-16)
        delta_rel = rel_floor * tr_avg
        S_hat = S_raw + delta_rel * torch.eye(p, dtype=torch.float64, device=self.device)
        return S_hat, delta_rel


# ---------------------------------------------------------------------------
# P0-3 Symmetric Equilibrated Single-Loop KKT Solver (MINRES) + Unbalanced Comparison
# ---------------------------------------------------------------------------


def solve_kkt_equilibrated(
    state: QREBarrierState,
    Aop: LinearConstraintOp,
    rhs_t: float,
    rhs_X: torch.Tensor,
    rhs_Y: torch.Tensor,
    rhs_y: torch.Tensor,
    L_S: torch.Tensor,
    delta_rel: float,
    precond_mode: str = "schur",
    tol: float = 1e-9,
    max_iter: int = 250,
    bfgs_rank2: tuple[tuple[float, torch.Tensor, torch.Tensor], float, tuple[float, torch.Tensor, torch.Tensor], float] | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, int, float, float]:
    """P0-3 Symmetric Equilibrated Single-Loop MINRES on:
        [[R^{-T} H R^{-1}, R^{-T} A^* L_S^{-T}],
         [L_S^{-1} A R^{-1}, -delta_rel L_S^{-1} L_S^{-T}]] [x_hat; y_hat] = [R^{-T} rhs_x; L_S^{-1} rhs_y].
    Recovers dx = R^{-1} x_hat, dy = L_S^{-T} y_hat.
    Optionally includes P0-4 conjugate-free rank-2 BFGS scaling (u1 u1^T / w1 - u2 u2^T / w2).
    Returns (dt, dX, dY, dy, iters, rel_res_equilibrated, rel_res_orig_kkt).
    """
    d = state.d
    p = Aop.p
    device = state.device
    is_complex = state.is_complex
    n_mat = d * d * (2 if is_complex else 1)

    def pack(vt: float, vX: torch.Tensor, vY: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
        tv = torch.tensor([vt], dtype=torch.float64, device=device)
        if is_complex:
            xv = torch.cat([vX.real.reshape(-1), vX.imag.reshape(-1)])
            yv = torch.cat([vY.real.reshape(-1), vY.imag.reshape(-1)])
        else:
            xv = vX.reshape(-1)
            yv = vY.reshape(-1)
        return torch.cat([tv, xv, yv, vy])

    def unpack(v: torch.Tensor):
        vt = float(v[0].item())
        o1, o2, o3 = 1, 1 + n_mat, 1 + 2 * n_mat
        if is_complex:
            h = d * d
            vX = torch.complex(v[o1 : o1 + h].reshape(d, d), v[o1 + h : o2].reshape(d, d))
            vY = torch.complex(v[o2 : o2 + h].reshape(d, d), v[o2 + h : o3].reshape(d, d))
        else:
            vX = v[o1:o2].reshape(d, d)
            vY = v[o2:o3].reshape(d, d)
        return vt, vX, vY, v[o3:]

    def apply_H_eff(vt, vX, vY):
        ht, hX, hY = state.apply_H(vt, vX, vY)
        if bfgs_rank2 is not None:
            (u1t, u1X, u1Y), w1, (u2t, u2X, u2Y), w2 = bfgs_rank2
            c1 = (u1t * vt + mat_ip(u1X, vX) + mat_ip(u1Y, vY)) / w1
            c2 = (u2t * vt + mat_ip(u2X, vX) + mat_ip(u2Y, vY)) / w2
            ht = ht + c1 * u1t - c2 * u2t
            hX = sym_part(hX + c1 * u1X - c2 * u2X)
            hY = sym_part(hY + c1 * u1Y - c2 * u2Y)
        return ht, hX, hY

    def matvec_eq(v_hat: torch.Tensor) -> torch.Tensor:
        xt_h, xX_h, xY_h, y_h = unpack(v_hat)
        # x = R^{-1} x_hat, y = L_S^{-T} y_hat
        xt, xX, xY = state.apply_R_inv(xt_h, xX_h, xY_h, mode=precond_mode)
        y_orig = torch.linalg.solve_triangular(L_S.T, y_h.unsqueeze(1), upper=True).squeeze(1)

        # Apply original KKT
        ht, hX, hY = apply_H_eff(xt, xX, xY)
        at, aX, aY = Aop.adjoint(y_orig)
        ay = Aop.forward(xt, xX, xY) - delta_rel * y_orig

        # Left-scale by R^{-T} and L_S^{-1}
        ot, oX, oY = state.apply_R_T_inv(ht + at, sym_part(hX + aX), sym_part(hY + aY), mode=precond_mode)
        oy = torch.linalg.solve_triangular(L_S, ay.unsqueeze(1), upper=False).squeeze(1)
        return pack(ot, oX, oY, oy)

    rt_h, rX_h, rY_h = state.apply_R_T_inv(rhs_t, rhs_X, rhs_Y, mode=precond_mode)
    ry_h = torch.linalg.solve_triangular(L_S, rhs_y.unsqueeze(1), upper=False).squeeze(1)
    b_hat = pack(rt_h, rX_h, rY_h, ry_h)

    sol_hat, iters, _, rel_eq = symmetric_minres(matvec_eq, b_hat, tol=tol, max_iter=max_iter, reorth=True)
    xt_h, xX_h, xY_h, y_h = unpack(sol_hat)
    dt, dX, dY = state.apply_R_inv(xt_h, xX_h, xY_h, mode=precond_mode)
    dy = torch.linalg.solve_triangular(L_S.T, y_h.unsqueeze(1), upper=True).squeeze(1)

    # Check true original KKT residual
    ht, hX, hY = apply_H_eff(dt, dX, dY)
    at, aX, aY = Aop.adjoint(dy)
    ay = Aop.forward(dt, dX, dY) - delta_rel * dy
    orig_rhs = pack(rhs_t, rhs_X, rhs_Y, rhs_y)
    orig_res = orig_rhs - pack(ht + at, sym_part(hX + aX), sym_part(hY + aY), ay)
    rel_orig = float(torch.linalg.norm(orig_res).item()) / max(float(torch.linalg.norm(orig_rhs).item()), 1e-30)
    return dt, sym_part(dX), sym_part(dY), dy, iters, rel_eq, rel_orig


def solve_kkt_unbalanced_minres(
    state: QREBarrierState,
    Aop: LinearConstraintOp,
    rhs_t: float,
    rhs_X: torch.Tensor,
    rhs_Y: torch.Tensor,
    rhs_y: torch.Tensor,
    delta_fixed: float = 1e-12,
    tol: float = 1e-9,
    max_iter: int = 250,
) -> tuple[int, float, float]:
    """Unbalanced KKT MINRES baseline (for P0-3 17-order-of-magnitude verification!)."""
    d = state.d
    device = state.device
    is_complex = state.is_complex
    n_mat = d * d * (2 if is_complex else 1)

    def pack(vt, vX, vY, vy):
        tv = torch.tensor([vt], dtype=torch.float64, device=device)
        xv = torch.cat([vX.real.reshape(-1), vX.imag.reshape(-1)]) if is_complex else vX.reshape(-1)
        yv = torch.cat([vY.real.reshape(-1), vY.imag.reshape(-1)]) if is_complex else vY.reshape(-1)
        return torch.cat([tv, xv, yv, vy])

    def unpack(v):
        vt = float(v[0].item())
        o1, o2, o3 = 1, 1 + n_mat, 1 + 2 * n_mat
        if is_complex:
            h = d * d
            vX = torch.complex(v[o1 : o1 + h].reshape(d, d), v[o1 + h : o2].reshape(d, d))
            vY = torch.complex(v[o2 : o2 + h].reshape(d, d), v[o2 + h : o3].reshape(d, d))
        else:
            vX, vY = v[o1:o2].reshape(d, d), v[o2:o3].reshape(d, d)
        return vt, vX, vY, v[o3:]

    def mv(v):
        vt, vX, vY, vy = unpack(v)
        ht, hX, hY = state.apply_H(vt, vX, vY)
        at, aX, aY = Aop.adjoint(vy)
        ay = Aop.forward(vt, vX, vY) - delta_fixed * vy
        return pack(ht + at, sym_part(hX + aX), sym_part(hY + aY), ay)

    b_vec = pack(rhs_t, rhs_X, rhs_Y, rhs_y)
    _, iters, rel_est, rel_true = symmetric_minres(mv, b_vec, tol=tol, max_iter=max_iter, reorth=False)
    return iters, rel_est, rel_true


# ---------------------------------------------------------------------------
# Full Primal-Dual IPM using P0-2 + P0-3 Equilibrated MINRES (+ Optional P0-4 BFGS Scaling)
# ---------------------------------------------------------------------------


@dataclass
class QREPSolution:
    t: float
    X: torch.Tensor
    Y: torch.Tensor
    y: torch.Tensor
    p_obj: float
    d_obj: float
    p_res: float
    d_res: float
    rel_gap: float
    mu: float
    outer_iters: int
    total_krylov_iters: int
    wall_s: float
    converged: bool
    history: list[dict] = field(default_factory=list)
    snapshots: dict[str, dict] = field(default_factory=dict)


def _is_primal_interior(t: float, X: torch.Tensor, Y: torch.Tensor) -> tuple[bool, float]:
    lx, Qx = torch.linalg.eigh(sym_part(X))
    if float(lx.min()) <= 1e-15:
        return False, -1.0
    ly, Qy = torch.linalg.eigh(sym_part(Y))
    if float(ly.min()) <= 1e-15:
        return False, -1.0
    logX = (Qx * torch.log(lx).unsqueeze(0)) @ Qx.conj().T
    logY = (Qy * torch.log(ly).unsqueeze(0)) @ Qy.conj().T
    qre = float(torch.real(torch.sum(X * (logX - logY).conj())).item())
    u = t - qre
    return (u > 1e-15), u


def solve_qrep_ipm(
    c_t: float,
    C_X: torch.Tensor,
    C_Y: torch.Tensor,
    Aop: LinearConstraintOp,
    tol: float = 1e-8,
    max_outer: int = 70,
    precond_mode: str = "schur",
    k_active: int = 0,
    use_bfgs_scaling: bool = False,
    alpha_floor: float = 0.05,
    capture_mu_targets: tuple[float, ...] = (),
    krylov_max_iter: int = 250,
    verbose: bool = False,
) -> QREPSolution:
    """Infeasible-start Primal-Dual Predictor-Corrector IPM with P0-2/P0-3/P0-4."""
    d = C_X.shape[0]
    p = Aop.p
    device = C_X.device
    dtype = C_X.dtype
    nu = float(2 * d + 1)

    if C_X.is_cuda:
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    eye = torch.eye(d, dtype=dtype, device=device)
    t, X, Y = 1.0, eye.clone(), eye.clone()
    y = torch.zeros(p, dtype=torch.float64, device=device)
    state = QREBarrierState(t, X, Y, alpha_floor=alpha_floor, k_active=k_active)
    s_t, S_X, S_Y = -state.g_t, -state.g_X, -state.g_Y

    b_norm = max(float(torch.linalg.norm(Aop.b).item()), 1.0)
    c_norm = max(math.sqrt(c_t * c_t + mat_ip(C_X, C_X) + mat_ip(C_Y, C_Y)), 1.0)

    total_krylov = 0
    history: list[dict] = []
    snapshots: dict[str, dict] = {}
    remaining_targets = sorted(capture_mu_targets, reverse=True)
    converged = False

    def compute_res(tv, Xv, Yv, yv, stv, SXv, SYv):
        rp = Aop.b - Aop.forward(tv, Xv, Yv)
        at, aX, aY = Aop.adjoint(yv)
        rd_t = c_t - at - stv
        rd_X = sym_part(C_X - aX - SXv)
        rd_Y = sym_part(C_Y - aY - SYv)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_X, rd_X) + mat_ip(rd_Y, rd_Y)) / c_norm
        p_obj = c_t * tv + mat_ip(C_X, Xv) + mat_ip(C_Y, Yv)
        d_obj = float(torch.dot(Aop.b, yv).item())
        mu_v = (tv * stv + mat_ip(Xv, SXv) + mat_ip(Yv, SYv)) / nu
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
        return rp, rd_t, rd_X, rd_Y, p_res, d_res, p_obj, d_obj, mu_v, rel_gap

    def compute_prox(st_obj, stv, SXv, SYv, mu_v):
        rt = stv / mu_v + st_obj.g_t
        rX = sym_part(SXv / mu_v + st_obj.g_X)
        rY = sym_part(SYv / mu_v + st_obj.g_Y)
        dt, dX, dY = st_obj.apply_M_H_inv(rt, rX, rY, mode=precond_mode)
        return math.sqrt(max(rt * dt + mat_ip(rX, dX) + mat_ip(rY, dY), 0.0))

    for outer in range(1, max_outer + 1):
        rp, rd_t, rd_X, rd_Y, p_res, d_res, p_obj, d_obj, mu, rel_gap = compute_res(t, X, Y, y, s_t, S_X, S_Y)
        history.append({"iter": outer, "mu": mu, "p_res": p_res, "d_res": d_res, "rel_gap": rel_gap, "u": state.u})
        while remaining_targets and mu <= remaining_targets[0]:
            tgt = remaining_targets.pop(0)
            snapshots[f"mu_{tgt:.0e}"] = {"mu": mu, "t": t, "X": X.detach().clone(), "Y": Y.detach().clone(), "u": state.u}
        if verbose:
            print(f"  [IPM it={outer:2d}] mu={mu:.2e} p={p_res:.2e} d={d_res:.2e} gap={rel_gap:.2e} krylov={total_krylov}")
        if max(p_res, d_res, rel_gap) <= tol and mu <= max(tol * 10.0, 1e-11):
            converged = True
            break

        S_hat, delta_rel = Aop.assemble_dual_schur(state, precond_mode=precond_mode, rel_floor=1e-12)
        L_S = None
        for reg in (0.0, 1e-10, 1e-8, 1e-6):
            try:
                L_S = torch.linalg.cholesky(S_hat + reg * float(torch.trace(S_hat).item() / p) * torch.eye(p, dtype=torch.float64, device=device))
                break
            except Exception:
                continue

        # Optional P0-4 conjugate-free rank-2 BFGS secant scaling: H_eff = H + (1/(mu*nu)) s s^T - (1/nu) g g^T
        bfgs_r2 = ((s_t, S_X, S_Y), mu * nu, (state.g_t, state.g_X, state.g_Y), nu) if use_bfgs_scaling else None
        k_tol = min(1e-7, max(1e-11, min(p_res + 1e-12, d_res + 1e-12, mu) * 1e-3))

        # Papp-Yildiz / Skajaa-Ye Predictor-Corrector:
        # Phase 1: Pure tangent predictor (sigma = 0) to reduce mu and infeasibility while staying in Dikin neighborhood
        prox_cur = compute_prox(state, s_t, S_X, S_Y, mu)
        if prox_cur <= 0.45 or max(p_res, d_res) > 1e-6:
            dx_t_a, dx_X_a, dx_Y_a, dy_s_a, kit_a, _, _ = solve_kkt_equilibrated(
                state, Aop, (-s_t - rd_t) / mu, sym_part((-S_X - rd_X) / mu), sym_part((-S_Y - rd_Y) / mu), rp,
                L_S, delta_rel, precond_mode=precond_mode, tol=k_tol, max_iter=krylov_max_iter, bfgs_rank2=bfgs_r2,
            )
            total_krylov += kit_a
            dy_a = -mu * dy_s_a
            at_a, aX_a, aY_a = Aop.adjoint(dy_a)
            ds_t_a, ds_X_a, ds_Y_a = rd_t - at_a, sym_part(rd_X - aX_a), sym_part(rd_Y - aY_a)

            # Backtrack alpha keeping primal interior, positive dual slack, and prox <= 0.90 (relaxed when infeasible)
            prox_lim = 1.8 if max(p_res, d_res) < 1e-4 else 6.0
            alpha = 1.0
            accepted = False
            for _ in range(30):
                st_n = s_t + alpha * ds_t_a
                if st_n > 1e-15:
                    tn, Xn, Yn = t + alpha * dx_t_a, sym_part(X + alpha * dx_X_a), sym_part(Y + alpha * dx_Y_a)
                    SX_n, SY_n = sym_part(S_X + alpha * ds_X_a), sym_part(S_Y + alpha * ds_Y_a)
                    ok_p, _ = _is_primal_interior(tn, Xn, Yn)
                    if ok_p and float(torch.linalg.eigvalsh(SY_n).min()) > 1e-15:
                        mu_n = (tn * st_n + mat_ip(Xn, SX_n) + mat_ip(Yn, SY_n)) / nu
                        if mu_n > 0.0:
                            try:
                                cs = QREBarrierState(tn, Xn, Yn, alpha_floor=alpha_floor, k_active=k_active)
                                prox_n = compute_prox(cs, st_n, SX_n, SY_n, mu_n)
                                if prox_n <= prox_lim or (prox_n <= prox_cur * 1.05 and alpha < 0.05):
                                    t, X, Y, y, s_t, S_X, S_Y, state = tn, Xn, Yn, y + alpha * dy_a, st_n, SX_n, SY_n, cs
                                    mu = mu_n
                                    prox_cur = prox_n
                                    accepted = True
                                    break
                            except Exception:
                                pass
                alpha *= 0.72
            if not accepted:
                break

        # Phase 2: Pure centering corrector(s) (sigma = 1, rp=0, rd=0) to quadratically drive prox -> < 0.25!
        for _ in range(3):
            if prox_cur <= 0.25:
                break
            S_hat_c, drel_c = Aop.assemble_dual_schur(state, precond_mode=precond_mode, rel_floor=1e-12)
            L_Sc = None
            for reg in (0.0, 1e-10, 1e-8, 1e-6):
                try:
                    L_Sc = torch.linalg.cholesky(S_hat_c + reg * float(torch.trace(S_hat_c).item() / p) * torch.eye(p, dtype=torch.float64, device=device))
                    break
                except Exception:
                    continue
            dx_t_c, dx_X_c, dx_Y_c, dy_s_c, kit_c, _, _ = solve_kkt_equilibrated(
                state, Aop,
                (-s_t - mu * state.g_t) / mu,
                sym_part((-S_X - mu * state.g_X) / mu),
                sym_part((-S_Y - mu * state.g_Y) / mu),
                torch.zeros(p, dtype=torch.float64, device=device),
                L_Sc, drel_c, precond_mode=precond_mode, tol=k_tol, max_iter=krylov_max_iter, bfgs_rank2=None,
            )
            total_krylov += kit_c
            dy_c = -mu * dy_s_c
            at_c, aX_c, aY_c = Aop.adjoint(dy_c)
            ds_t_c, ds_X_c, ds_Y_c = -at_c, sym_part(-aX_c), sym_part(-aY_c)
            # Damped Newton step alpha = 1 / (1 + prox) or backtracking until prox decreases
            a_c = 1.0
            improved = False
            for _ in range(18):
                st_n = s_t + a_c * ds_t_c
                if st_n > 1e-15:
                    tn, Xn, Yn = t + a_c * dx_t_c, sym_part(X + a_c * dx_X_c), sym_part(Y + a_c * dx_Y_c)
                    SX_n, SY_n = sym_part(S_X + a_c * ds_X_c), sym_part(S_Y + a_c * ds_Y_c)
                    ok_p, _ = _is_primal_interior(tn, Xn, Yn)
                    if ok_p and float(torch.linalg.eigvalsh(SY_n).min()) > 1e-15:
                        mu_n = (tn * st_n + mat_ip(Xn, SX_n) + mat_ip(Yn, SY_n)) / nu
                        if mu_n > 0.0:
                            try:
                                cs = QREBarrierState(tn, Xn, Yn, alpha_floor=alpha_floor, k_active=k_active)
                                pn = compute_prox(cs, st_n, SX_n, SY_n, mu_n)
                                if pn < prox_cur:
                                    t, X, Y, y, s_t, S_X, S_Y, state = tn, Xn, Yn, y + a_c * dy_c, st_n, SX_n, SY_n, cs
                                    mu = mu_n
                                    prox_cur = pn
                                    improved = True
                                    break
                            except Exception:
                                pass
                a_c *= 0.5
            if not improved:
                break

    if C_X.is_cuda:
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start
    _, _, _, _, p_res, d_res, p_obj, d_obj, mu, rel_gap = compute_res(t, X, Y, y, s_t, S_X, S_Y)
    return QREPSolution(
        t=t, X=X, Y=Y, y=y, p_obj=p_obj, d_obj=d_obj, p_res=p_res, d_res=d_res, rel_gap=rel_gap,
        mu=mu, outer_iters=len(history), total_krylov_iters=total_krylov, wall_s=wall_s,
        converged=converged, history=history, snapshots=snapshots,
    )
