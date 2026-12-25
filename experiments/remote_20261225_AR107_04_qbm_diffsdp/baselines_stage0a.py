"""Stage-0a Baselines for AR107-04 (QBM-DiffSDP):
  - Veto-1b: dOPT (arXiv:2609.33828) Ambient EQP Reduction (Dense + Matrix-Free GPU FP64)
  - Veto-1b: DiffCP (arXiv:1904.09043) Minty/HSDE Cone-Projection LSQR (GPU FP64)
  - Veto-1a: Naive Tikhonov-Damped Full-(V, y) MINRES at overparameterized r = 2 r*
  - Veto-1c: 1-Step JFB & K-Step Unrolled BM-ALM (K=1, 10, 20)
  - Exact FP64 Central Finite Differences reference
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch

from qbm_sdp_core import (
    ForwardResult,
    StructuredSDP,
    active_rank_newton_polish,
    preconditioned_minres,
    smat,
    svec,
    svec_indices,
)


# ---------------------------------------------------------------------------
# Helper: GPU FP64 LSQR for non-symmetric DiffCP HSDE system
# ---------------------------------------------------------------------------

def lsqr_gpu(
    matvec,
    rmatvec,
    rhs: torch.Tensor,
    tol: float = 1e-10,
    max_iter: int = 800,
    check_every: int = 20,
    time_limit_s: Optional[float] = None,
    use_cuda_graph: bool = True,
) -> Tuple[torch.Tensor, Dict]:
    """Zero-sync matrix-free FP64 Paige-Saunders LSQR on GPU with optional CUDAGraph capture."""
    dtype = rhs.dtype
    device = rhs.device
    t_start = time.perf_counter() if time_limit_s is not None else 0.0
    u = rhs.clone()
    beta_f = float(u.norm().item())
    if beta_f < 1e-30:
        return torch.zeros_like(rmatvec(rhs)), {"iters": 0, "rel_res": 0.0, "converged": True, "timed_out": False}
    u = u / beta_f
    v = rmatvec(u)
    alpha_f = float(v.norm().item())
    if alpha_f < 1e-30:
        return torch.zeros_like(v), {"iters": 0, "rel_res": 1.0, "converged": False, "timed_out": False}
    v = v / alpha_f

    eps_floor = torch.tensor(1e-30, dtype=dtype, device=device)
    alpha = torch.tensor(alpha_f, dtype=dtype, device=device)
    beta = torch.tensor(beta_f, dtype=dtype, device=device)
    w = v.clone()
    x = torch.zeros_like(v)
    phibar = beta.clone()
    rhobar = alpha.clone()
    rhs_norm = beta_f

    def step_body() -> None:
        u_new = matvec(v) - alpha * u
        beta.copy_(u_new.norm())
        u.copy_(u_new / torch.maximum(beta, eps_floor))
        v_new = rmatvec(u) - beta * v
        alpha.copy_(v_new.norm())
        v.copy_(v_new / torch.maximum(alpha, eps_floor))

        rho = torch.maximum(torch.hypot(rhobar, beta), eps_floor)
        c = rhobar / rho
        s = beta / rho
        theta = s * alpha
        rhobar.copy_(-c * alpha)
        phi = c * phibar
        phibar.copy_(s * phibar)

        x.copy_(x + (phi / rho) * w)
        w.copy_(v - (theta / rho) * w)

    cg = None
    if use_cuda_graph and device.type == "cuda" and max_iter >= 10:
        try:
            state_tensors = [u, v, w, x, alpha, beta, phibar, rhobar]
            backups = [t.clone() for t in state_tensors]
            s_cap = torch.cuda.Stream(device=device)
            s_cap.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s_cap):
                for _ in range(2):
                    step_body()
            torch.cuda.current_stream(device=device).wait_stream(s_cap)
            for t, b in zip(state_tensors, backups):
                t.copy_(b)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                step_body()
            for t, b in zip(state_tensors, backups):
                t.copy_(b)
            del backups
        except Exception:
            cg = None

    iters = 0
    converged = False
    timed_out = False
    for it in range(1, max_iter + 1):
        iters = it
        if cg is not None:
            cg.replay()
        else:
            step_body()

        if (it % check_every == 0) or (it == max_iter):
            if float(phibar.item()) / rhs_norm <= tol:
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
# Veto-1b (1): dOPT (arXiv:2609.33828) Ambient EQP Reduction — Exact Dense
# ---------------------------------------------------------------------------

def dopt_ambient_dense_backward(
    sdp: StructuredSDP,
    X_star: torch.Tensor,
    S_star: torch.Tensor,
    G_X: torch.Tensor,
    rank_tol: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Exact dOPT (arXiv:2609.33828) ambient critical-cone EQP reduction (dense KKT):
        min_{dX in S^n} 0.5 <dX, (X^+ dX S* + S* dX X^+)> + <dC, dX>
        s.t. A(dX) = db,   U_0*^T dX U_0* = 0
    Assembles full O(n^3) eigh, O(n^2) primal svec vars, O((n-r*)^2) nullspace constraints,
    and solves the exact dense KKT system in FP64 on GPU.
    """
    dev = sdp.device
    n = sdp.n
    m = sdp.m
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()

    # 1. Full O(n^3) eigendecomposition of X* to extract U and U_0*
    evals, evecs = torch.linalg.eigh(0.5 * (X_star + X_star.T))
    lam_max = float(evals[-1].item())
    active_mask = evals > rank_tol * max(lam_max, 1e-12)
    r_star = int(active_mask.sum().item())
    n0 = n - r_star
    U_act = evecs[:, active_mask]
    lam_act = evals[active_mask]
    U0 = evecs[:, ~active_mask]  # (n, n - r*)
    X_pinv = (U_act / lam_act.unsqueeze(0)) @ U_act.T

    # 2. svec basis dimensions
    N = n * (n + 1) // 2
    N0 = n0 * (n0 + 1) // 2
    rows_n, cols_n, scale_n = svec_indices(n, dev)
    rows_0, cols_0, scale_0 = svec_indices(n0, dev)

    # Check memory guard before dense allocation (> 64 GiB would OOM A100-80GB)
    total_dim = N + m + N0
    est_bytes = total_dim * total_dim * 8
    if est_bytes > 55 * (1024 ** 3):
        raise MemoryError(
            f"dOPT dense KKT requires {est_bytes / (1024**3):.1f} GiB (dim={total_dim}, n={n}) > 55 GiB guard"
        )

    # 3. Assemble H* in svec(S^n) via column-wise / vectorized basis action
    # Build basis matrices E_p for p = 0..N-1 in batches to avoid huge 3D tensor
    H_mat = torch.zeros((N, N), dtype=torch.float64, device=dev)
    A_mat = torch.zeros((m, N), dtype=torch.float64, device=dev)
    N0_mat = torch.zeros((N0, N), dtype=torch.float64, device=dev)

    # Vectorized assembly of A_mat (m x N)
    # Build (i,j) -> svec index map
    idx_map = torch.full((n, n), -1, dtype=torch.long, device=dev)
    lin = torch.arange(N, device=dev)
    idx_map[rows_n, cols_n] = lin
    idx_map[cols_n, rows_n] = lin

    c_idx = 0
    if sdp.unit_diag:
        diag_p = idx_map[torch.arange(n, device=dev), torch.arange(n, device=dev)]
        A_mat[torch.arange(n, device=dev), diag_p] = 1.0
        c_idx += n
    if sdp.m_pair > 0:
        for k in range(sdp.m_pair):
            pi = int(sdp.pair_i[k].item())
            pj = int(sdp.pair_j[k].item())
            p = int(idx_map[pi, pj].item())
            A_mat[c_idx + k, p] = 1.0 / math.sqrt(2.0) if pi != pj else 1.0
        c_idx += sdp.m_pair
    if sdp.m_lr > 0:
        for k in range(sdp.m_lr):
            Ak = 0.5 * (torch.outer(sdp.lr_u[k], sdp.lr_v[k]) + torch.outer(sdp.lr_v[k], sdp.lr_u[k]))
            A_mat[c_idx + k] = svec(Ak)
        c_idx += sdp.m_lr

    # Batched assembly of H_mat (N x N) and N0_mat (N0 x N)
    batch = min(256, N)
    for start in range(0, N, batch):
        end = min(N, start + batch)
        B = end - start
        r_b = rows_n[start:end]
        c_b = cols_n[start:end]
        s_b = scale_n[start:end]
        # E_p = (e_r e_c^T + e_c e_r^T) / (2 if r==c else sqrt(2))
        E = torch.zeros((B, n, n), dtype=torch.float64, device=dev)
        b_idx = torch.arange(B, device=dev)
        inv_s = 1.0 / s_b  # 1 if r==c, 1/sqrt(2) if r<c
        E[b_idx, r_b, c_b] = inv_s
        E[b_idx, c_b, r_b] = inv_s
        # H*(E) = X_pinv @ E @ S* + S* @ E @ X_pinv
        HE = torch.einsum("ij,bjk,kl->bil", X_pinv, E, S_star)
        HE = HE + HE.transpose(1, 2)
        H_mat[:, start:end] = (HE[:, rows_n, cols_n] * scale_n.unsqueeze(0)).T
        # N0(E) = svec(U0^T E U0)
        U0E = torch.einsum("ia,bij,jb->bab", U0, E, U0) if False else torch.matmul(
            torch.matmul(U0.T.unsqueeze(0), E), U0.unsqueeze(0)
        )
        N0_mat[:, start:end] = (U0E[:, rows_0, cols_0] * scale_0.unsqueeze(0)).T

    # Assemble symmetric KKT matrix:
    # [ H*     -A^T   N0^T ] [ W_X ]   [ svec(G_X) ]
    # [ -A      0      0   ] [ W_y ] = [     0     ]
    # [ N0      0      0   ] [ W_0 ]   [     0     ]
    K = torch.zeros((total_dim, total_dim), dtype=torch.float64, device=dev)
    K[:N, :N] = H_mat
    K[:N, N : N + m] = -A_mat.T
    K[N : N + m, :N] = -A_mat
    K[:N, N + m :] = N0_mat.T
    K[N + m :, :N] = N0_mat

    rhs = torch.zeros(total_dim, dtype=torch.float64, device=dev)
    rhs[:N] = svec(0.5 * (G_X + G_X.T))

    sol = torch.linalg.solve(K, rhs)
    W_X = smat(sol[:N], n)
    W_y = sol[N : N + m]
    dL_dC = -W_X
    dL_db = -W_y

    sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return dL_dC, dL_db, {
        "backward_ms": elapsed_ms,
        "total_kkt_dim": total_dim,
        "N_ambient": N,
        "N0_nullspace": N0,
        "r_star": r_star,
    }


# ---------------------------------------------------------------------------
# Veto-1b (2): dOPT Matrix-Free GPU Steelman (still O(n^3) eigh + O(n^2) space)
# ---------------------------------------------------------------------------

def dopt_ambient_mf_backward(
    sdp: StructuredSDP,
    X_star: torch.Tensor,
    S_star: torch.Tensor,
    G_X: torch.Tensor,
    rank_tol: float = 1e-6,
    tol: float = 1e-10,
    max_iter: int = 800,
    time_limit_s: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Matrix-free GPU steelman of dOPT: eliminates dense KKT assembly via MINRES,
    but still requires full O(n^3) eigh(X*), O(n^2) ambient variables dX in S^n,
    and O((n-r*)^2) explicit nullspace multipliers Lambda_0 in S^{n-r*}.
    """
    dev = sdp.device
    n = sdp.n
    m = sdp.m
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()

    evals, evecs = torch.linalg.eigh(0.5 * (X_star + X_star.T))
    lam_max = float(evals[-1].item())
    active_mask = evals > rank_tol * max(lam_max, 1e-12)
    r_star = int(active_mask.sum().item())
    n0 = n - r_star
    U_act = evecs[:, active_mask]
    lam_act = evals[active_mask]
    U0 = evecs[:, ~active_mask]
    X_pinv = (U_act / lam_act.unsqueeze(0)) @ U_act.T

    rows_n, cols_n, scale_n = svec_indices(n, dev)
    rows_0, cols_0, scale_0 = svec_indices(n0, dev)
    N = rows_n.numel()
    N0 = rows_0.numel()

    def svec_n(M):
        return M[rows_n, cols_n] * scale_n

    def smat_n(v):
        M = torch.zeros((n, n), dtype=torch.float64, device=dev)
        vals = v / scale_n
        M[rows_n, cols_n] = vals
        M[cols_n, rows_n] = vals
        return M

    def svec_0(M):
        return M[rows_0, cols_0] * scale_0

    def smat_0(v):
        M = torch.zeros((n0, n0), dtype=torch.float64, device=dev)
        vals = v / scale_0
        M[rows_0, cols_0] = vals
        M[cols_0, rows_0] = vals
        return M

    def matvec(vec: torch.Tensor) -> torch.Tensor:
        wx = smat_n(vec[:N])
        wy = vec[N : N + m]
        w0 = smat_0(vec[N + m :])
        # H*(wx) - A*(wy) + U0 w0 U0^T
        Hwx = X_pinv @ wx @ S_star
        Hwx = Hwx + Hwx.T
        out_x = Hwx - sdp.AT_y_dense(wy) + U0 @ w0 @ U0.T
        out_y = -sdp.A_dense_mat(wx)
        out_0 = U0.T @ wx @ U0
        return torch.cat([svec_n(out_x), out_y, svec_0(out_0)], dim=0)

    # Basic SPD diagonal preconditioner for dOPT-MF (G8 fairness parity with QBM/Veto-1a/Bellon):
    # Diagonal of H*(E) = X^+ E S* + S* E X^+ in svec(S^n):
    #   diag(i==j): 2 X^+_{ii} S*_{ii}
    #   diag(i<j):  X^+_{ii} S*_{jj} + X^+_{jj} S*_{ii} + 2 X^+_{ij} S*_{ij}
    xp_diag = torch.diagonal(X_pinv)
    s_diag = torch.diagonal(S_star)
    dH_off = (
        xp_diag[rows_n] * s_diag[cols_n]
        + xp_diag[cols_n] * s_diag[rows_n]
        + 2.0 * X_pinv[rows_n, cols_n] * S_star[rows_n, cols_n]
    )
    is_diag_n = rows_n == cols_n
    dH = torch.where(is_diag_n, 2.0 * xp_diag[rows_n] * s_diag[rows_n], dH_off)
    pos_dH = dH[dH > 1e-12]
    floor_H = max(float(pos_dH.median().item()) * 1e-3 if pos_dH.numel() > 0 else 1.0, 1e-4)
    inv_dH = 1.0 / dH.clamp_min(floor_H)
    med_inv_dH = float(inv_dH.median().item()) if inv_dH.numel() > 0 else 1.0
    inv_hy = torch.full((m,), 1.0 / max(med_inv_dH, 1e-6), dtype=torch.float64, device=dev)
    inv_h0 = torch.full((N0,), 1.0 / max(med_inv_dH, 1e-6), dtype=torch.float64, device=dev)
    inv_diag_full = torch.cat([inv_dH, inv_hy, inv_h0], dim=0)

    def precond(vec: torch.Tensor) -> torch.Tensor:
        return inv_diag_full * vec

    rhs = torch.zeros(N + m + N0, dtype=torch.float64, device=dev)
    rhs[:N] = svec_n(0.5 * (G_X + G_X.T))

    sol, info = preconditioned_minres(
        matvec, rhs, precond=precond, tol=tol, max_iter=max_iter, time_limit_s=time_limit_s
    )
    W_X = smat_n(sol[:N])
    W_y = sol[N : N + m]
    sync()
    info["backward_ms"] = (time.perf_counter() - t0) * 1000.0
    info["total_kkt_dim"] = N + m + N0
    return -W_X, -W_y, info


# ---------------------------------------------------------------------------
# Veto-1b (3): DiffCP (arXiv:1904.09043) Minty/HSDE Cone-Projection LSQR
# ---------------------------------------------------------------------------

def diffcp_hsde_backward(
    sdp: StructuredSDP,
    X_star: torch.Tensor,
    S_star: torch.Tensor,
    G_X: torch.Tensor,
    tol: float = 1e-10,
    max_iter: int = 800,
    time_limit_s: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Exact GPU FP64 DiffCP PSD cone-projection derivative (Daleckii-Krein + LSQR):
        Z = X* - S*,  D Pi_+(Z)[H] = Q (Phi o (Q^T H Q)) Q^T
    Requires O(n^3) eigh(X* - S*) and O(n^2) dense Loewner matrix Phi + ambient LSQR.
    """
    dev = sdp.device
    n = sdp.n
    m = sdp.m
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()

    Z = 0.5 * ((X_star - S_star) + (X_star - S_star).T)
    evals, Q = torch.linalg.eigh(Z)
    pos = torch.clamp(evals, min=0.0)
    # Loewner divided-difference matrix Phi_{ij}
    diff_lam = evals.unsqueeze(1) - evals.unsqueeze(0)
    diff_pos = pos.unsqueeze(1) - pos.unsqueeze(0)
    # Handle near-zero denominator cleanly
    Phi = torch.where(
        diff_lam.abs() > 1e-12,
        diff_pos / torch.where(diff_lam.abs() > 1e-12, diff_lam, torch.ones_like(diff_lam)),
        (evals > 0).to(torch.float64).unsqueeze(1).expand(n, n),
    )
    Phi = 0.5 * (Phi + Phi.T)

    rows_n, cols_n, scale_n = svec_indices(n, dev)
    N = rows_n.numel()

    def svec_n(M):
        return M[rows_n, cols_n] * scale_n

    def smat_n(v):
        M = torch.zeros((n, n), dtype=torch.float64, device=dev)
        vals = v / scale_n
        M[rows_n, cols_n] = vals
        M[cols_n, rows_n] = vals
        return M

    def DPi(H: torch.Tensor) -> torch.Tensor:
        QtHQ = Q.T @ H @ Q
        return Q @ (Phi * QtHQ) @ Q.T

    # Adjoint Minty system:
    #   [ DPi o A*    I - DPi ] [ w_y ]   [ DPi(G_X) ]
    #   [    0          -A    ] [ W_S ] = [    0     ]
    # with dL/dC = -W_S,  dL/db = w_y
    def matvec(vec: torch.Tensor) -> torch.Tensor:
        wy = vec[:m]
        WS = smat_n(vec[m:])
        top = DPi(sdp.AT_y_dense(wy)) + (WS - DPi(WS))
        bot = -sdp.A_dense_mat(WS)
        return torch.cat([svec_n(top), bot], dim=0)

    def rmatvec(vec: torch.Tensor) -> torch.Tensor:
        H = smat_n(vec[:N])
        u = vec[N:]
        DPiH = DPi(H)
        out_wy = sdp.A_dense_mat(DPiH)
        out_WS = (H - DPiH) - sdp.AT_y_dense(u)
        return torch.cat([out_wy, svec_n(out_WS)], dim=0)

    GX_sym = 0.5 * (G_X + G_X.T)
    rhs = torch.cat([svec_n(DPi(GX_sym)), torch.zeros(m, dtype=torch.float64, device=dev)], dim=0)

    sol, info = lsqr_gpu(matvec, rmatvec, rhs, tol=tol, max_iter=max_iter, time_limit_s=time_limit_s)
    wy = sol[:m]
    WS = smat_n(sol[m:])
    sync()
    info["backward_ms"] = (time.perf_counter() - t0) * 1000.0
    info["total_kkt_dim"] = m + N
    return -WS, wy, info


# ---------------------------------------------------------------------------
# Veto-1a (Most Poisonous Algorithmic Steelman):
# Naive Tikhonov-Damped Full-(V, y) MINRES at overparameterized r = 2 r*
# ---------------------------------------------------------------------------

def veto1a_tikhonov_full_vy_backward(
    sdp: StructuredSDP,
    V: torch.Tensor,       # (n, r) overparameterized (e.g. r = 2 r*)
    y: torch.Tensor,       # (m,)
    G_X_V: torch.Tensor,   # G_X @ V  (n, r)
    lam_tikh: float = 1e-6,
    tol: float = 1e-10,
    max_iter: int = 1000,
    use_precond: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Naive Tikhonov-damped full-(V, y) MINRES without thin-SVD compression
    or orthonormal (M_dot, Delta_perp) active-face splitting:
        [ 2 S* otimes I_r + lam_tikh I    -J_V^* ] [ W_V ]   [ 2 G_X V ]
        [            -J_V             -lam_y I  ] [ W_y ] = [    0    ]
    dL/dC = -(W_V V^T + V W_V^T),  dL/db = -W_y.
    """
    dev = sdp.device
    n, r = V.shape
    m = sdp.m
    nr = n * r
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()

    # Diagonal Jacobi preconditioner (give Veto-1a strong SPD preconditioning!)
    d_S = 2.0 * sdp.diag_S(y) + lam_tikh
    pos_vals = d_S[d_S > 0]
    floor_S = max(float(pos_vals.median().item()) * 1e-3 if pos_vals.numel() > 0 else 1.0, lam_tikh, 1e-6)
    inv_dV = 1.0 / d_S.clamp_min(floor_S)

    # Approximate Schur diagonal for y block
    row_norm2 = (V * V).sum(dim=1)
    h_parts = []
    if sdp.unit_diag:
        h_parts.append(4.0 * inv_dV * row_norm2)
    if sdp.m_pair > 0:
        h_parts.append(inv_dV[sdp.pair_i] * row_norm2[sdp.pair_j] + inv_dV[sdp.pair_j] * row_norm2[sdp.pair_i])
    if sdp.m_lr > 0:
        uV = sdp.lr_u @ V
        vV = sdp.lr_v @ V
        un2 = (sdp.lr_u * sdp.lr_u * inv_dV.unsqueeze(0)).sum(dim=1)
        vn2 = (sdp.lr_v * sdp.lr_v * inv_dV.unsqueeze(0)).sum(dim=1)
        h_parts.append((un2 * (vV * vV).sum(dim=1) + vn2 * (uV * uV).sum(dim=1)).clamp_min(1e-8))
    h_y = torch.cat(h_parts, dim=0)
    med_hy = float(h_y.median().item()) if h_y.numel() > 0 else 1.0
    inv_hy = 1.0 / h_y.clamp_min(max(med_hy * 1e-4, 1e-6))

    lam_y = 0.0  # Standard primal-only Tikhonov regularization on V block

    def matvec(vec: torch.Tensor) -> torch.Tensor:
        WV = vec[:nr].reshape(n, r)
        Wy = vec[nr:]
        out_V = 2.0 * sdp.S_V(y, WV) + lam_tikh * WV - 2.0 * sdp.AT_y_V(Wy, V)
        out_y = -sdp.A_UVt_sym(WV, V) - lam_y * Wy
        return torch.cat([out_V.reshape(-1), out_y], dim=0)

    if use_precond:
        def precond(vec: torch.Tensor) -> torch.Tensor:
            WV = vec[:nr].reshape(n, r)
            Wy = vec[nr:]
            return torch.cat([(inv_dV.unsqueeze(1) * WV).reshape(-1), inv_hy * Wy], dim=0)
    else:
        precond = None

    rhs = torch.cat([(2.0 * G_X_V).reshape(-1), torch.zeros(m, dtype=torch.float64, device=dev)], dim=0)
    sol, info = preconditioned_minres(matvec, rhs, precond=precond, tol=tol, max_iter=max_iter)
    W_V = sol[:nr].reshape(n, r)
    W_y = sol[nr:]
    sync()
    info["backward_ms"] = (time.perf_counter() - t0) * 1000.0
    info["lam_tikh"] = lam_tikh
    info["r_used"] = r
    return W_V, W_y, info


# ---------------------------------------------------------------------------
# Veto-1a+ (Strongest Quotient Steelman per External Review P0 #3):
# Bellon et al. (SIOPT 2024, arXiv:2210.08387) Horizontal Space Projection
# at compressed active rank r* (V* = U Sigma) + Diagonally Preconditioned MINRES
# ---------------------------------------------------------------------------

def veto1a_plus_bellon_horizontal_backward(
    sdp: StructuredSDP,
    U: torch.Tensor,       # (n, r*) orthonormal active-rank factor
    Sigma: torch.Tensor,   # (r*,) > 0
    y: torch.Tensor,       # (m,)
    G_X_V: torch.Tensor,   # G_X @ V*  (n, r*) where V* = U Sigma
    tol: float = 1e-10,
    max_iter: int = 1500,
    use_precond: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Bellon et al. (SIOPT 2024, arXiv:2210.08387) Horizontal Space Projection Steelman:
    Compresses to active rank r* (V* = U Sigma) and projects onto the horizontal space
        H_{V*} = { H in R^{n x r*} : V*^T H = H^T V* }
    via the exact 3-line Sylvester projection (eliminating O(r*) rotational gauge):
        Omega_{ab} = (V*^T Z - Z^T V*)_{ab} / (sigma_a^2 + sigma_b^2),
        P_H(Z) = Z - V* Omega.
    Solves the symmetric horizontal-space KKT system via diagonally preconditioned MINRES
    WITHOUT orthonormal (M_dot, Delta_perp) coordinate splitting or QR/SVD J_M block decoupling.
    """
    dev = sdp.device
    n, r = U.shape
    m = sdp.m
    nr = n * r
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()

    V = U * Sigma.unsqueeze(0)  # (n, r*)
    s2 = Sigma * Sigma
    denom_sylv = s2.unsqueeze(1) + s2.unsqueeze(0)  # (r*, r*) strictly > 0

    def P_H(Z: torch.Tensor) -> torch.Tensor:
        VtZ = V.T @ Z
        skew = VtZ - VtZ.T
        Omega = skew / denom_sylv
        return Z - V @ Omega

    # Diagonal SPD preconditioner (exact same diagonal heuristic as QBM-DiffSDP, projected to H_{V*})
    d_S = 2.0 * sdp.diag_S(y)
    pos_vals = d_S[d_S > 0]
    floor_S = max(float(pos_vals.median().item()) * 1e-3 if pos_vals.numel() > 0 else 1.0, 1e-4)
    inv_dV = 1.0 / d_S.clamp_min(floor_S)

    h_y = sdp.approx_schur_diag(U, Sigma, inv_dV)
    med_hy = float(h_y.median().item()) if h_y.numel() > 0 else 1.0
    inv_hy = 1.0 / h_y.clamp_min(max(med_hy * 1e-4, 1e-6))

    def matvec(vec: torch.Tensor) -> torch.Tensor:
        WH = P_H(vec[:nr].reshape(n, r))
        Wy = vec[nr:]
        out_H = P_H(2.0 * sdp.S_V(y, WH) - 2.0 * sdp.AT_y_V(Wy, V))
        out_y = -sdp.A_UVt_sym(WH, V)
        return torch.cat([out_H.reshape(-1), out_y], dim=0)

    if use_precond:
        def precond(vec: torch.Tensor) -> torch.Tensor:
            WH = P_H(vec[:nr].reshape(n, r))
            Wy = vec[nr:]
            return torch.cat([P_H(inv_dV.unsqueeze(1) * WH).reshape(-1), inv_hy * Wy], dim=0)
    else:
        precond = None

    rhs_H = P_H(2.0 * G_X_V)
    rhs = torch.cat([rhs_H.reshape(-1), torch.zeros(m, dtype=torch.float64, device=dev)], dim=0)
    sol, info = preconditioned_minres(matvec, rhs, precond=precond, tol=tol, max_iter=max_iter)
    W_H = P_H(sol[:nr].reshape(n, r))
    W_y = sol[nr:]
    sync()
    info["backward_ms"] = (time.perf_counter() - t0) * 1000.0
    info["r_used"] = r
    info["kappa_Sigma"] = float((Sigma[0] / Sigma[-1].clamp_min(1e-30)).item())
    return W_H, W_y, info


def check_primal_dual_nondegeneracy(
    sdp: StructuredSDP,
    U: torch.Tensor,
    Sigma: torch.Tensor,
) -> Dict[str, float]:
    """For small n <= 150, explicitly verify BOTH:
      - Dual nondegeneracy: sigma_min(J_M) > 0 (unique dual y on active face)
      - Primal nondegeneracy: sigma_min([J_perp, J_M]) > 0 (full row rank of tangent constraint Jacobian)
    """
    n, r = U.shape
    JM = sdp.assemble_JM(U)
    s_JM = torch.linalg.svdvals(JM)
    # Build orthonormal basis U_perp (n, n-r) via QR of random / identity complement
    Q_full, _ = torch.linalg.qr(U, mode="complete")
    U_perp = Q_full[:, r:]  # (n, n-r)
    US = U * Sigma.unsqueeze(0)
    # Columns of J_perp in U_perp basis: for each a in [0..n-r-1], b in [0..r-1],
    # Delta_perp = U_perp[:, a] e_b^T => J_perp = A(u_a (US_b)^T + (US_b) u_a^T)
    n_perp = n - r
    cols = []
    for b in range(r):
        us_b = US[:, b : b + 1]  # (n, 1)
        for a in range(n_perp):
            ua = U_perp[:, a : a + 1]
            cols.append(sdp.A_UVt_sym(ua, us_b))
    J_perp_mat = torch.stack(cols, dim=1) if cols else torch.empty((sdp.m, 0), dtype=torch.float64, device=sdp.device)
    J_all = torch.cat([J_perp_mat, JM], dim=1)
    s_all = torch.linalg.svdvals(J_all)
    return {
        "dual_nondeg_sigma_min_JM": float(s_JM[-1].item()) if s_JM.numel() > 0 else 0.0,
        "primal_nondeg_sigma_min_Jall": float(s_all[-1].item()) if s_all.numel() > 0 else 0.0,
        "primal_cond_Jall": float((s_all[0] / s_all[-1].clamp_min(1e-30)).item()) if s_all.numel() > 0 else float("inf"),
    }


# ---------------------------------------------------------------------------
# Veto-1c: 1-Step JFB & K-Step Unrolled BM-ALM (K = 1, 10, 20)
# ---------------------------------------------------------------------------

def veto1c_unrolled_bm_alm_backward(
    sdp: StructuredSDP,
    V_init: torch.Tensor,
    y_init: torch.Tensor,
    loss_of_V_fn,
    K_steps: int = 10,
    rho: float = 10.0,
    step_size: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Differentiable unrolled BM-ALM (K=1 for 1-Step JFB, K=10/20 for short unrolling).
    Even in its most charitable steelman form (warm-started RIGHT AT converged (V*, y*)),
    unrolls K gradient-ALM primal-dual steps with torch.autograd in FP64.
    Returns (grad_c_val, grad_b, info).
    """
    dev = sdp.device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    # Estimate safe Lipschitz step size if not provided
    if step_size is None:
        # Rough operator norm bound via 5 power iterations on S + rho A*A
        v_probe = torch.randn(sdp.n, dtype=torch.float64, device=dev)
        v_probe = v_probe / v_probe.norm()
        L_est = 1.0
        for _ in range(8):
            w = sdp.S_V(y_init, v_probe)
            L_est = float(w.norm().item())
            v_probe = w / max(L_est, 1e-12)
        row_max = float((V_init * V_init).sum(dim=1).max().item())
        step_size = 0.5 / max(2.0 * L_est + 4.0 * rho * row_max, 1.0)

    sync()
    t0 = time.perf_counter()

    c_val_param = sdp.c_val.detach().clone().requires_grad_(True)
    b_param = sdp.b.detach().clone().requires_grad_(True)

    V = V_init.detach().clone()
    y = y_init.detach().clone()

    def C_matmul_diff(V_in: torch.Tensor) -> torch.Tensor:
        out = sdp.c_diag.unsqueeze(1) * V_in
        if sdp.c_row.numel() > 0:
            # Differentiable sparse matmul via index_add_
            contrib = c_val_param.unsqueeze(1) * V_in[sdp.c_col]
            out = out.index_add(0, sdp.c_row, contrib)
        return out

    for _ in range(K_steps):
        Vp = sdp.P_null(V)
        CV = C_matmul_diff(Vp)
        viol = sdp.A_VVt(Vp) - b_param
        y_eff = y - rho * viol
        AT_V = sdp.AT_y_V(y_eff, Vp)
        grad_V = 2.0 * sdp.P_null(CV - AT_V)
        V = sdp.P_null(Vp - step_size * grad_V)
        viol_new = sdp.A_VVt(V) - b_param
        y = y - rho * viol_new

    loss = loss_of_V_fn(V)
    grad_c_val, grad_b = torch.autograd.grad(loss, (c_val_param, b_param))

    sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return grad_c_val.detach(), grad_b.detach(), {
        "backward_ms": elapsed_ms,
        "K_steps": K_steps,
        "rho": rho,
        "step_size": step_size,
    }


# ---------------------------------------------------------------------------
# Exact FP64 Central Finite Differences (Warm-Started Active-Rank Polish)
# ---------------------------------------------------------------------------

def finite_diff_gradient_check(
    sdp: StructuredSDP,
    fwd: ForwardResult,
    loss_of_X_fn,
    edge_pairs: List[Tuple[int, int]],
    b_indices: List[int],
    eps: float = 1e-5,
) -> Dict:
    """Compute exact 4th-order central FP64 finite differences:
        f'(0) = (-f(+2h) + 8 f(+h) - 8 f(-h) + f(-2h)) / (12 h)
    eliminating O(h^2 / lambda_min^2) truncation error to O(h^4) ~ 1e-18 while
    staying far above FP64 polish floor (~1e-15).
    """
    dev = sdp.device

    def solve_perturbed(sdp_p: StructuredSDP) -> torch.Tensor:
        U_p, S_p, y_p, pinfo = active_rank_newton_polish(
            sdp_p, fwd.U, fwd.Sigma, fwd.y, max_steps=10, target_tol=1e-14, minres_tol=1e-14,
            allow_rank_drop=False,
        )
        assert pinfo["final_SU_norm"] < 1e-10 and pinfo["final_prim_inf"] < 1e-10, (
            f"FD polish did not reach 1e-10: {pinfo}"
        )
        V_p = U_p * S_p.unsqueeze(0)
        return V_p @ V_p.T

    def eval_C_pert(i: int, j: int, delta: float) -> float:
        if i == j:
            c_diag_p = sdp.c_diag.clone()
            c_diag_p[i] += delta
            X_p = solve_perturbed(sdp.clone_with_C(sdp.c_val, c_diag=c_diag_p))
        else:
            extra_r = torch.tensor([i, j], dtype=torch.long, device=dev)
            extra_c = torch.tensor([j, i], dtype=torch.long, device=dev)
            row_p = torch.cat([sdp.c_row, extra_r])
            col_p = torch.cat([sdp.c_col, extra_c])
            val_p = torch.cat([sdp.c_val, torch.tensor([delta, delta], dtype=torch.float64, device=dev)])
            sdp_p = StructuredSDP(
                sdp.n, row_p, col_p, val_p, sdp.c_diag, sdp.unit_diag, sdp.b_diag,
                sdp.pair_i if sdp.m_pair > 0 else None,
                sdp.pair_j if sdp.m_pair > 0 else None,
                sdp.b_pair if sdp.m_pair > 0 else None,
                sdp.lr_u if sdp.m_lr > 0 else None,
                sdp.lr_v if sdp.m_lr > 0 else None,
                sdp.b_lr if sdp.m_lr > 0 else None,
                device=dev,
            )
            X_p = solve_perturbed(sdp_p)
        return float(loss_of_X_fn(X_p).item())

    c_grads = {}
    for (i, j) in edge_pairs:
        fp2 = eval_C_pert(i, j, 2.0 * eps)
        fp1 = eval_C_pert(i, j, eps)
        fm1 = eval_C_pert(i, j, -eps)
        fm2 = eval_C_pert(i, j, -2.0 * eps)
        deriv = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * eps)
        c_grads[f"{i},{j}"] = deriv if i == j else (0.5 * deriv)

    b_grads = {}
    for k in b_indices:
        vals = []
        for mult in [2.0, 1.0, -1.0, -2.0]:
            b_p = sdp.b.clone()
            b_p[k] += mult * eps
            X_p = solve_perturbed(sdp.clone_with_C(sdp.c_val, b=b_p))
            vals.append(float(loss_of_X_fn(X_p).item()))
        b_grads[str(k)] = (-vals[0] + 8.0 * vals[1] - 8.0 * vals[2] + vals[3]) / (12.0 * eps)

    return {"c_grads": c_grads, "b_grads": b_grads, "eps": eps, "order": 4}
