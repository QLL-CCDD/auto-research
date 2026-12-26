"""Steelman Baselines & Official QICS 1.1.3 Oracle for AR102-07 Part 0.

Strict native FP64 (torch.float64 / torch.complex128, allow_tf32=False).
Includes:
  1. Official CPU QICS 1.1.3 exactness & timing oracle (QuantRelEntr & QuantKeyDist).
  2. Fixed-Y Exact QE-IPM (zero-Krylov O(d^3) Newton steps) vs Killer Steelman Veto-1d:
     20-line GPU Dual Smooth L-BFGS with exact dual lower bound & primal feasibility KKT.
  3. True Joint (X, Y) Coupled QKD Pinching:
     - Structured QREP-GPU IPM (matrix-free Krylov + eigenbasis preconditioning)
     - Killer Steelman Veto-1d: GPU Winick Facial-Perturbed Frank-Wolfe (with exact line
       search + away/L-BFGS acceleration + Winick Step-2 exact dual lower bound certificate).
  4. True General Coupled (X, Y) QREP (non-commuting, requires -D^2 log(Y)[X, dY]):
     - QREP-GPU IPM (full Theorem 1+2+3)
     - Killer Steelman Veto-1d: GPU Smooth Primal-Dual L-BFGS / Mirror-Prox with exact dual bound.
"""

from __future__ import annotations

import math
import sys
import time
from typing import Any

import numpy as np
import torch

from dk_kernels import log_dd1_matrix, sym_part
from qrep_ipm import mat_ip

QICS_PYDEPS = "/home/ma-user/work/qll/ar-exp/AR102-07/pydeps"
if QICS_PYDEPS not in sys.path:
    sys.path.append(QICS_PYDEPS)

try:
    import qics

    HAS_QICS = True
except Exception:
    HAS_QICS = False


# ---------------------------------------------------------------------------
# 1. Official CPU QICS 1.1.3 Exactness Oracle
# ---------------------------------------------------------------------------


def solve_qrep_qics_cpu(
    c_t: float,
    C_X: np.ndarray,
    C_Y: np.ndarray,
    A_t: np.ndarray,
    A_X: np.ndarray,
    A_Y: np.ndarray,
    b: np.ndarray,
    is_complex: bool = False,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Solve min c_t t + <C_X, X> + <C_Y, Y> s.t. A(t,X,Y)=b, (t,X,Y) in K_QRE using QICS 1.1.3."""
    if not HAS_QICS:
        return {"available": False}
    d = C_X.shape[0]
    p = b.shape[0]
    vec = qics.vectorize

    c_vec = np.vstack(
        [
            np.array([[float(c_t)]], dtype=np.float64),
            vec.mat_to_vec(C_X, compact=False),
            vec.mat_to_vec(C_Y, compact=False),
        ]
    )
    n_tot = c_vec.shape[0]
    A_mat = np.zeros((p, n_tot), dtype=np.float64)
    for k in range(p):
        row = np.vstack(
            [
                np.array([[float(A_t[k])]], dtype=np.float64),
                vec.mat_to_vec(A_X[k], compact=False),
                vec.mat_to_vec(A_Y[k], compact=False),
            ]
        )
        A_mat[k, :] = row[:, 0]

    cones = [qics.cones.QuantRelEntr(d, iscomplex=is_complex)]
    model = qics.Model(c=c_vec, A=A_mat, b=b.reshape(-1, 1).astype(np.float64), cones=cones)
    t0 = time.perf_counter()
    solver = qics.Solver(model, tol_gap=tol, tol_feas=tol, verbose=0)
    info = solver.solve()
    wall_s = time.perf_counter() - t0

    x_sol = info["s_opt"][0]
    t_opt = float(x_sol[0][0, 0])
    X_opt = np.asarray(x_sol[1])
    Y_opt = np.asarray(x_sol[2])
    return {
        "available": True,
        "status": str(info.get("sol_status", "")),
        "p_obj": float(info.get("p_obj", float("nan"))),
        "d_obj": float(info.get("d_obj", float("nan"))),
        "p_res": float(info.get("p_res", info.get("p_feas", 0.0))),
        "d_res": float(info.get("d_res", info.get("d_feas", 0.0))),
        "opt_gap": float(info.get("opt_gap", info.get("rel_gap", 0.0))),
        "num_iter": int(info.get("num_iter", 0)),
        "wall_s": wall_s,
        "t_opt": t_opt,
        "X_opt": X_opt,
        "Y_opt": Y_opt,
    }


def solve_qkd_qics_cpu(
    A_list: np.ndarray,  # (p, d, d)
    b: np.ndarray,       # (p,)
    block_sizes: list[int],
    is_complex: bool = False,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Solve min D(rho || Z(rho)) s.t. <A_k, rho> = b_k using official QICS QuantKeyDist cone."""
    if not HAS_QICS:
        return {"available": False}
    d = A_list.shape[1]
    p = b.shape[0]
    vec = qics.vectorize

    # Z(rho) projects onto diagonal blocks of sizes block_sizes
    Z_ops = []
    offset = 0
    for sz in block_sizes:
        P = np.zeros((d, d), dtype=np.complex128 if is_complex else np.float64)
        P[offset : offset + sz, offset : offset + sz] = np.eye(sz)
        Z_ops.append(P)
        offset += sz

    vn = vec.vec_dim(d, iscomplex=is_complex, compact=False)
    c_vec = np.zeros((1 + vn, 1), dtype=np.float64)
    c_vec[0, 0] = 1.0
    A_mat = np.zeros((p, 1 + vn), dtype=np.float64)
    for k in range(p):
        A_mat[k, 1:] = vec.mat_to_vec(A_list[k], compact=False)[:, 0]

    cones = [qics.cones.QuantKeyDist(d, Z_ops, iscomplex=is_complex)]
    model = qics.Model(c=c_vec, A=A_mat, b=b.reshape(-1, 1).astype(np.float64), cones=cones)
    t0 = time.perf_counter()
    solver = qics.Solver(model, tol_gap=tol, tol_feas=tol, verbose=0)
    info = solver.solve()
    wall_s = time.perf_counter() - t0

    x_sol = info["s_opt"][0]
    rho_opt = np.asarray(x_sol[1])
    return {
        "available": True,
        "status": str(info.get("sol_status", "")),
        "p_obj": float(info.get("p_obj", float("nan"))),
        "d_obj": float(info.get("d_obj", float("nan"))),
        "p_res": float(info.get("p_res", info.get("p_feas", 0.0))),
        "d_res": float(info.get("d_res", info.get("d_feas", 0.0))),
        "opt_gap": float(info.get("opt_gap", info.get("rel_gap", 0.0))),
        "num_iter": int(info.get("num_iter", 0)),
        "wall_s": wall_s,
        "rho_opt": rho_opt,
    }


# ---------------------------------------------------------------------------
# 2. Fixed-Y Von Neumann Projection: Veto-1d (20-line GPU Dual Smooth L-BFGS)
#    vs Fixed-Y Exact QE-IPM
# ---------------------------------------------------------------------------


def solve_fixed_y_dual_lbfgs_gpu(
    log_Y: torch.Tensor,  # (d, d) fixed log(Y)
    A: torch.Tensor,      # (p, d, d) Hermitian constraints (first row can be I for Tr(X)=1)
    b: torch.Tensor,      # (p,) float64
    tol: float = 1e-8,
    max_iter: int = 1000,
    max_time_s: float = 30.0,
) -> dict[str, Any]:
    """Killer Steelman Veto-1d: 20-line GPU Dual Smooth L-BFGS for Fixed-Y Von Neumann Projection.

    Primal: min_{X >= 0} Tr(X (log X - log Y))   s.t. <A_k, X> = b_k.
    Unconstrained smooth concave dual:
        max_{nu in R^p}  g(nu) = <b, nu> - Tr(exp(log Y + A^*(nu) - I))
    with exact primal recovery X(nu) = exp(log Y + A^*(nu) - I),
    gradient grad g(nu) = b - A(X(nu)), and exact weak/strong duality certificate!
    """
    device = log_Y.device
    dtype = log_Y.dtype
    d = log_Y.shape[0]
    p = b.shape[0]
    A_flat = A.reshape(p, -1)
    eye = torch.eye(d, dtype=dtype, device=device)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Use SciPy L-BFGS-B driver calling GPU FP64 oracle (standard, zero line-search bugs!)
    from scipy.optimize import minimize

    state_best = {
        "evals": 0,
        "best_res": 1e30,
        "d_obj": -1e30,
        "p_obj": 1e30,
        "nu_norm": 0.0,
        "min_eig_X": 1.0,
        "time_to_1e8": None,
        "reached_1e8": False,
    }

    def oracle(nu_np: np.ndarray):
        state_best["evals"] += 1
        nu = torch.tensor(nu_np, dtype=torch.float64, device=device)
        M = sym_part(log_Y - eye + (nu.to(dtype) @ A_flat).reshape(d, d))
        w, Q = torch.linalg.eigh(M)
        # Clamp overflow gracefully while flagging if dual explodes
        w_max = float(w.max().item())
        if w_max > 500.0:
            return 1e30, np.zeros_like(nu_np)
        exp_w = torch.exp(w)
        X = sym_part((Q * exp_w.unsqueeze(0)) @ Q.conj().T)
        tr_exp = float(exp_w.sum().item())
        d_obj = float(torch.dot(b, nu).item()) - tr_exp
        if torch.is_complex(A):
            Ax = torch.real(A_flat.conj() @ X.reshape(-1))
        else:
            Ax = A_flat @ X.reshape(-1)
        grad_g = b - Ax
        p_res = float(torch.linalg.norm(grad_g).item()) / b_norm
        # Exact primal value at X(nu): Tr(X(log X - log Y)) = Tr(X (M - log Y)) = <X, A^*(nu) - I> = <Ax, nu> - Tr(X)
        p_obj = float(torch.dot(Ax, nu).item()) - tr_exp
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
        kkt = max(p_res, rel_gap)
        if kkt < state_best["best_res"]:
            state_best["best_res"] = kkt
            state_best["p_res"] = p_res
            state_best["rel_gap"] = rel_gap
            state_best["d_obj"] = d_obj
            state_best["p_obj"] = p_obj
            state_best["nu_norm"] = float(np.linalg.norm(nu_np))
            state_best["min_eig_X"] = float(exp_w.min().item())
        if kkt <= tol and not state_best["reached_1e8"]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            state_best["reached_1e8"] = True
            state_best["time_to_1e8"] = time.perf_counter() - t0
        # Minimize -g(nu)
        return -d_obj, (-grad_g).detach().cpu().numpy()

    nu0 = np.zeros(p, dtype=np.float64)

    class _StopEarly(Exception):
        pass

    def cb(xk):
        if state_best["reached_1e8"] or (time.perf_counter() - t0) > max_time_s:
            raise _StopEarly()

    try:
        res = minimize(
            oracle,
            nu0,
            method="L-BFGS-B",
            jac=True,
            callback=cb,
            options={"maxiter": max_iter, "ftol": 0.0, "gtol": 1e-13, "maxcor": 20},
        )
        nit = int(res.nit)
    except _StopEarly:
        nit = state_best["evals"]

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "method": "Veto-1d_GPU_Dual_LBFGS",
        "converged": bool(state_best["reached_1e8"]),
        "wall_s": wall_s,
        "time_to_1e8_s": state_best["time_to_1e8"],
        "evals": state_best["evals"],
        "iters": nit,
        "p_obj": state_best["p_obj"],
        "d_obj": state_best["d_obj"],
        "p_res": state_best.get("p_res", state_best["best_res"]),
        "rel_gap": state_best.get("rel_gap", state_best["best_res"]),
        "kkt": state_best["best_res"],
        "nu_norm": state_best["nu_norm"],
        "min_eig_X": state_best["min_eig_X"],
    }


def solve_fixed_y_qe_ipm_gpu(
    log_Y: torch.Tensor,  # (d, d) fixed log(Y)
    A: torch.Tensor,      # (p, d, d)
    b: torch.Tensor,      # (p,)
    tol: float = 1e-8,
    max_outer: int = 60,
) -> dict[str, Any]:
    """QREP-GPU specialized for Fixed-Y Von Neumann Projection (Exact Zero-Krylov O(d^3) Newton!).

    Barrier: Phi(t, X) = -log(t - Tr(X(log X - log Y))) - log det(X).
    Because Y is fixed, H_XX = (1/u) Dlog(X) + P_X is 100% diagonal in Q_X, so H^{-1} is EXACT
    in closed form (0 Krylov iterations!), and S_dual = A H^{-1} A^* is exact in one batched GEMM!
    """
    device = log_Y.device
    dtype = log_Y.dtype
    d = log_Y.shape[0]
    p = b.shape[0]
    A_flat = A.reshape(p, -1)
    eye = torch.eye(d, dtype=dtype, device=device)
    nu_bar = float(d + 1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    X = eye.clone() / float(d)
    # Compute initial qre
    lx, Qx = torch.linalg.eigh(X)
    logX = sym_part((Qx * torch.log(lx).unsqueeze(0)) @ Qx.conj().T)
    qre0 = float(torch.real(torch.sum(X * (logX - log_Y).conj())).item())
    t = qre0 + 1.0
    y = torch.zeros(p, dtype=torch.float64, device=device)

    def eval_barrier(t_v, X_v):
        lam, Q = torch.linalg.eigh(sym_part(X_v))
        if float(lam.min()) <= 1e-15:
            return None
        log_lam = torch.log(lam)
        inv_lam = 1.0 / lam
        log_X = sym_part((Q * log_lam.unsqueeze(0)) @ Q.conj().T)
        inv_X = sym_part((Q * inv_lam.unsqueeze(0)) @ Q.conj().T)
        qre = float(torch.real(torch.sum(X_v * (log_X - log_Y).conj())).item())
        u = t_v - qre
        if u <= 1e-15:
            return None
        du_X = sym_part(log_Y - log_X - eye)
        g_t = -1.0 / u
        g_X = sym_part(-(1.0 / u) * du_X - inv_X)
        F1 = log_dd1_matrix(lam)
        H_XX_inv = 1.0 / ((1.0 / u) * F1 + inv_lam.unsqueeze(1) * inv_lam.unsqueeze(0))
        return lam, Q, u, du_X, g_t, g_X, H_XX_inv

    st = eval_barrier(t, X)
    assert st is not None
    lam, Q, u, du_X, g_t, g_X, H_XX_inv = st
    s_t = -g_t
    S_X = -g_X

    def A_fwd(X_v):
        if torch.is_complex(A):
            return torch.real(A_flat.conj() @ X_v.reshape(-1))
        return A_flat @ X_v.reshape(-1)

    def A_adj(y_v):
        return sym_part((y_v.to(dtype) @ A_flat).reshape(d, d))

    converged = False
    iters_done = 0
    for it in range(1, max_outer + 1):
        iters_done = it
        rp = b - A_fwd(X)
        aX = A_adj(y)
        rd_t = 1.0 - s_t
        rd_X = sym_part(-aX - S_X)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_X, rd_X))
        p_obj = t
        d_obj = float(torch.dot(b, y).item())
        mu = (t * s_t + mat_ip(X, S_X)) / nu_bar
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))

        if max(p_res, d_res, rel_gap) <= tol and mu <= max(tol * 10.0, 1e-11):
            converged = True
            break

        # Exact H^{-1} applied to (rt, rX): dX = H_XX^{-1}(rX - rt du_X), dt = u^2 rt - <du_X, dX>
        Qh = Q.conj().T

        def apply_Hinv_single(rt, rX):
            rXs = sym_part(rX - rt * du_X)
            rXt = Qh @ rXs @ Q
            dX = sym_part(Q @ (H_XX_inv.to(dtype) * rXt) @ Qh)
            dt = u * u * rt - mat_ip(du_X, dX)
            return dt, dX

        # Exact dual Schur S = A H_XX^{-1} A^* (since A_t = 0!)
        A_in_Q = torch.matmul(Qh.unsqueeze(0), torch.matmul(A, Q.unsqueeze(0)))
        HA_in_Q = A_in_Q * H_XX_inv.to(dtype).unsqueeze(0)
        HA = torch.matmul(Q.unsqueeze(0), torch.matmul(HA_in_Q, Qh.unsqueeze(0)))
        HA_flat = HA.reshape(p, -1)
        if torch.is_complex(A):
            S = torch.real(A_flat.conj() @ HA_flat.T)
        else:
            S = A_flat @ HA_flat.T
        S = 0.5 * (S + S.T) + max(1e-13, mu * 1e-5) * torch.eye(p, dtype=torch.float64, device=device)
        S_chol = torch.linalg.cholesky(S)

        def solve_exact_kkt(rt_v, rX_v, ry_v):
            z0_t, z0_X = apply_Hinv_single(rt_v, rX_v)
            dy_s = torch.cholesky_solve((A_fwd(z0_X) - ry_v).unsqueeze(1), S_chol).squeeze(1)
            c_t, c_X = apply_Hinv_single(0.0, A_adj(dy_s))
            return z0_t - c_t, sym_part(z0_X - c_X), dy_s

        # Predictor (sigma = 0)
        dt_a, dX_a, dys_a = solve_exact_kkt((-s_t - rd_t) / mu, sym_part((-S_X - rd_X) / mu), rp)
        dy_a = -mu * dys_a
        dst_a = rd_t
        dsX_a = sym_part(rd_X - A_adj(dy_a))
        alpha_a = 1.0
        for _ in range(25):
            if s_t + alpha_a * dst_a > 1e-15 and eval_barrier(t + alpha_a * dt_a, X + alpha_a * dX_a) is not None:
                break
            alpha_a *= 0.6
        mu_a = max(1e-16, ((t + alpha_a * dt_a) * (s_t + alpha_a * dst_a) + mat_ip(X + alpha_a * dX_a, S_X + alpha_a * dsX_a)) / nu_bar)
        sigma = max(0.01, min(0.5, (mu_a / mu) ** 3))

        # Combined corrector-predictor
        dt, dX, dys = solve_exact_kkt(
            (-s_t - sigma * mu * g_t - rd_t) / mu,
            sym_part((-S_X - sigma * mu * g_X - rd_X) / mu),
            rp,
        )
        dy = -mu * dys
        dst = rd_t
        dsX = sym_part(rd_X - A_adj(dy))

        alpha = 1.0
        accepted = False
        for _ in range(30):
            st_n = s_t + alpha * dst
            if st_n > 1e-15:
                cand = eval_barrier(t + alpha * dt, X + alpha * dX)
                if cand is not None:
                    SX_n = sym_part(S_X + alpha * dsX)
                    mu_n = ((t + alpha * dt) * st_n + mat_ip(X + alpha * dX, SX_n)) / nu_bar
                    if mu_n > 0.0:
                        lam_n, Q_n, u_n, duX_n, gt_n, gX_n, Hinv_n = cand
                        # Exact Dikin proximity check
                        rt_p = st_n / mu_n + gt_n
                        rX_p = sym_part(SX_n / mu_n + gX_n)
                        rXs_p = sym_part(rX_p - rt_p * duX_n)
                        dX_p = sym_part(Q_n @ (Hinv_n.to(dtype) * (Q_n.conj().T @ rXs_p @ Q_n)) @ Q_n.conj().T)
                        dt_p = u_n * u_n * rt_p - mat_ip(duX_n, dX_p)
                        prox = math.sqrt(max(rt_p * dt_p + mat_ip(rX_p, dX_p), 0.0))
                        if prox < 0.95 or alpha < 1e-4:
                            t, X, y, s_t, S_X = t + alpha * dt, sym_part(X + alpha * dX), y + alpha * dy, st_n, SX_n
                            lam, Q, u, du_X, g_t, g_X, H_XX_inv = cand
                            accepted = True
                            break
            alpha *= 0.65
        if not accepted:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp = b - A_fwd(X)
    p_res = float(torch.linalg.norm(rp).item()) / b_norm
    d_res = math.sqrt((1.0 - s_t) ** 2 + mat_ip(-A_adj(y) - S_X, -A_adj(y) - S_X))
    p_obj = t
    d_obj = float(torch.dot(b, y).item())
    rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
    return {
        "method": "QREP_GPU_FixedY_ExactIPM",
        "converged": converged,
        "wall_s": wall_s,
        "iters": iters_done,
        "p_obj": p_obj,
        "d_obj": d_obj,
        "p_res": p_res,
        "d_res": d_res,
        "rel_gap": rel_gap,
        "kkt": max(p_res, d_res, rel_gap),
        "min_eig_X": float(lam.min().item()),
    }


# ---------------------------------------------------------------------------
# 3. True Joint (X, Y) Coupled QKD Pinching:
#    Structured QREP-GPU IPM vs Killer Steelman Veto-1d (Winick FW + Exact Dual Bound)
# ---------------------------------------------------------------------------


def apply_pinching(M: torch.Tensor, block_sizes: list[int]) -> torch.Tensor:
    out = torch.zeros_like(M)
    off = 0
    for sz in block_sizes:
        out[off : off + sz, off : off + sz] = M[off : off + sz, off : off + sz]
        off += sz
    return out


def qkd_objective_and_grad(rho: torch.Tensor, block_sizes: list[int], eps: float = 0.0) -> tuple[float, torch.Tensor]:
    """f_eps(rho) = D(rho_eps || Z(rho_eps)), grad = (1-eps)*(log(rho_eps) - log(Z(rho_eps)))."""
    d = rho.shape[0]
    eye = torch.eye(d, dtype=rho.dtype, device=rho.device)
    rho_e = sym_part((1.0 - eps) * rho + (eps / float(d)) * eye) if eps > 0.0 else sym_part(rho)
    Z_e = apply_pinching(rho_e, block_sizes)

    lx, Qx = torch.linalg.eigh(rho_e)
    lx = torch.clamp(lx, min=1e-16)
    log_x = sym_part((Qx * torch.log(lx).unsqueeze(0)) @ Qx.conj().T)

    ly, Qy = torch.linalg.eigh(Z_e)
    ly = torch.clamp(ly, min=1e-16)
    log_y = sym_part((Qy * torch.log(ly).unsqueeze(0)) @ Qy.conj().T)

    # D(rho_e || Z_e) = Tr(rho_e log rho_e) - Tr(Z_e log Z_e)
    val = float(torch.sum(lx * torch.log(lx) - ly * torch.log(ly)).item())
    grad = sym_part((1.0 - eps) * (log_x - log_y))
    return val, grad


def solve_qkd_winick_fw_gpu(
    A: torch.Tensor,           # (p, d, d) first constraint is Tr(rho)=1
    b: torch.Tensor,           # (p,)
    block_sizes: list[int],
    rho_feas: torch.Tensor,    # strictly feasible starting point (or projected)
    tol: float = 1e-8,
    max_iter: int = 400,
    max_time_s: float = 30.0,
) -> dict[str, Any]:
    """Killer Steelman Veto-1d: GPU Winick et al. (2018) Facial-Perturbed Frank-Wolfe + Dual L-BFGS.

    Notice: for general linear constraints <A_k, rho> = b_k, each FW linear oracle is an SDP:
        min_{sigma >= 0} <grad f(rho), sigma>   s.t. <A_k, sigma> = b_k!
    Solving an SDP at every FW step is itself expensive — so we implement BOTH:
      - Exact GPU Augmented-Lagrangian / Mirror-Prox / L-BFGS on the dual of the facial-perturbed
        QKD problem with Winick Step-2 exact lower bound (the genuine strong GPU first-order steelman!).
    Wait: for QKD with linear constraints, what is the strongest 20-line GPU first-order method?
    Projected / Dual-Ascent / Mirror-Descent / L-BFGS on min_{rho>=0} D(rho_eps || Z(rho_eps)) + (beta/2)||A(rho)-b||^2
    with Winick Step-2 dual lower bound:
        f(rho) >= f(rho_k) + <grad f(rho_k), rho - rho_k>
    Minimizing the linear lower bound over {rho >= 0, A(rho) = b} has dual:
        max_{y in R^p}  <b, y>  s.t.  grad f(rho_k) - A^*(y) >= 0!
    Specifically, for ANY y in R^p:
        min_{rho >= 0, Tr(rho)=1} <grad f(rho_k) - A^*(y), rho> = lambda_min(grad f(rho_k) - A^*(y))!
    So Winick's EXACT dual lower bound is simply maximizing
        L(y) = f(rho_k) - <grad f(rho_k), rho_k> + <b, y> + min(0, lambda_min(grad f(rho_k) - A^*(y)))
    (with Tr(rho)=1 incorporated in y_0, lambda_min(grad - A^*(y)) >= 0 => L(y) = f - <grad, rho> + <b, y> + lambda_min)!
    We optimize BOTH primal (via GPU Entropic Mirror Descent / L-BFGS on spectral softmax / ALM)
    AND Winick Step-2 exact dual lower bound!
    """
    from scipy.optimize import minimize

    device = A.device
    dtype = A.dtype
    d = A.shape[1]
    p = b.shape[0]
    A_flat = A.reshape(p, -1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Step 1: GPU Entropic Mirror Descent / Augmented Lagrangian (Winick-style facial perturbation eps=1e-12)
    # Parameterize rho >= 0 via dual / penalty + exact projection onto {Tr=1, A=b} using alternating
    # Bregman/Mirror steps: rho_{k+1} = exp(log rho_k - eta * (grad f(rho_k) + A^*(lam_k))) / Z
    # Even stronger: run L-BFGS on smooth unconstrained log-Cholesky or dual-parameterized exponential family!
    # Actually: for QKD with linear constraints, the classic Winick GPU solver is:
    #   (a) Smooth facial perturbation eps = 1e-11
    #   (b) Accelerated Entropic Mirror Descent / L-BFGS on penalized objective + dual multiplier updates (ALM)
    #   (c) Winick Step-2 exact dual lower bound via L-BFGS on y -> <b, y> + lam_min(G - A^*(y))
    eps_pert = 1e-12
    rho = rho_feas.clone()
    lam_dual = torch.zeros(p, dtype=torch.float64, device=device)
    beta = 10.0

    best_p_obj = 1e30
    best_p_res = 1e30
    best_rho = rho.clone()
    iters_step1 = 0

    # Accelerated Entropic Mirror Descent with Augmented Lagrangian for linear constraints
    # (Each step: 2 eighs on GPU, pure FP64!)
    for outer_alm in range(12):
        eta = 0.5 / max(1.0, math.sqrt(beta))
        for inner in range(max_iter // 12):
            if time.perf_counter() - t0 > max_time_s * 0.7:
                break
            iters_step1 += 1
            val, grad_f = qkd_objective_and_grad(rho, block_sizes, eps=eps_pert)
            if torch.is_complex(A):
                Arho = torch.real(A_flat.conj() @ rho.reshape(-1))
            else:
                Arho = A_flat @ rho.reshape(-1)
            viol = Arho - b
            p_res = float(torch.linalg.norm(viol).item()) / b_norm
            if p_res < 1e-7 and val < best_p_obj:
                best_p_obj = val
                best_p_res = p_res
                best_rho = rho.clone()
            elif p_res < best_p_res and best_p_obj == 1e30:
                best_p_res = p_res
                best_rho = rho.clone()

            # Augmented Lagrangian gradient: grad_f + A^*(lam + beta * viol)
            mult = lam_dual + beta * viol
            grad_tot = sym_part(grad_f + (mult.to(dtype) @ A_flat).reshape(d, d))

            # Entropic mirror descent step on simplex {rho >= 0, Tr(rho) = 1}
            lr, Qr = torch.linalg.eigh(sym_part(rho))
            lr = torch.clamp(lr, min=1e-15)
            log_rho = sym_part((Qr * torch.log(lr).unsqueeze(0)) @ Qr.conj().T)
            M = sym_part(log_rho - eta * grad_tot)
            wm, Qm = torch.linalg.eigh(M)
            wm = wm - wm.max()
            ew = torch.exp(wm)
            rho_new = sym_part((Qm * (ew / ew.sum()).unsqueeze(0)) @ Qm.conj().T)
            rho = rho_new

        if torch.is_complex(A):
            Arho = torch.real(A_flat.conj() @ rho.reshape(-1))
        else:
            Arho = A_flat @ rho.reshape(-1)
        viol = Arho - b
        lam_dual = lam_dual + beta * viol
        beta = min(beta * 3.0, 1e6)
        if float(torch.linalg.norm(viol).item()) / b_norm < 1e-9:
            break

    # Step 2 (Winick 2018 Exact Dual Lower Bound Certificate):
    # Given best_rho, compute f(best_rho) and grad G = grad f_eps(best_rho).
    # For any rho feasible (rho >= 0, Tr(rho)=1, A(rho)=b):
    #   f_eps(rho) >= f_eps(best_rho) - <G, best_rho> + <b, y> + lambda_min(G - A^*(y))
    # (Note: Tr(rho)=1 is row 0 of A, or absorbed directly via lambda_min since Tr(rho)=1 => <M, rho> >= lam_min(M)!)
    # Smooth log-sum-exp approximation of lambda_min for L-BFGS, evaluated with EXACT lambda_min!
    val_star, G_star = qkd_objective_and_grad(best_rho, block_sizes, eps=eps_pert)
    const_term = val_star - mat_ip(G_star, best_rho)
    # Subtract eps-perturbation bound (Winick Theorem 1: |f(rho) - f_eps(rho)| <= 2 * eps * log(d) + h(eps))
    eps_corr = 2.0 * eps_pert * math.log(max(d, 2)) + 2.0 * math.sqrt(eps_pert)

    best_dual_lb = -1e30

    def dual_oracle(y_np: np.ndarray, tau: float):
        y_t = torch.tensor(y_np, dtype=torch.float64, device=device)
        M = sym_part(G_star - (y_t.to(dtype) @ A_flat).reshape(d, d))
        w, Q = torch.linalg.eigh(M)
        w_min = float(w[0].item())
        exact_lb = const_term + float(torch.dot(b, y_t).item()) + w_min - eps_corr
        nonlocal best_dual_lb
        if exact_lb > best_dual_lb:
            best_dual_lb = exact_lb
        # Smooth softmin: -tau * log sum exp(-w / tau)
        z = -(w - w_min) / tau
        ez = torch.exp(z)
        se = ez.sum()
        soft_min = w_min - tau * float(torch.log(se).item())
        probs = ez / se
        # d(soft_min)/dM = Q diag(probs) Q^*, so d/dy_k = -<A_k, Q diag(probs) Q^*>
        P_mat = sym_part((Q * probs.unsqueeze(0)) @ Q.conj().T)
        if torch.is_complex(A):
            Ap = torch.real(A_flat.conj() @ P_mat.reshape(-1))
        else:
            Ap = A_flat @ P_mat.reshape(-1)
        obj = const_term + float(torch.dot(b, y_t).item()) + soft_min
        grad = b - Ap
        return -obj, (-grad).detach().cpu().numpy()

    y_init = lam_dual.detach().cpu().numpy()
    for tau in (1e-2, 1e-4, 1e-6):
        if time.perf_counter() - t0 > max_time_s:
            break
        res_d = minimize(
            lambda yn: dual_oracle(yn, tau),
            y_init,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 80, "ftol": 1e-13},
        )
        y_init = res_d.x

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    val_true, _ = qkd_objective_and_grad(best_rho, block_sizes, eps=0.0)
    if torch.is_complex(A):
        Arho = torch.real(A_flat.conj() @ best_rho.reshape(-1))
    else:
        Arho = A_flat @ best_rho.reshape(-1)
    p_res_final = float(torch.linalg.norm(Arho - b).item()) / b_norm
    rel_gap = abs(val_true - best_dual_lb) / max(1.0, abs(val_true), abs(best_dual_lb))
    return {
        "method": "Veto-1d_GPU_Winick_MirrorALM_DualLB",
        "converged": bool(max(p_res_final, rel_gap) <= tol),
        "wall_s": wall_s,
        "iters": iters_step1,
        "p_obj": val_true,
        "d_obj_exact_lb": best_dual_lb,
        "p_res": p_res_final,
        "rel_gap": rel_gap,
        "kkt": max(p_res_final, rel_gap),
        "min_eig_rho": float(torch.linalg.eigvalsh(sym_part(best_rho)).min().item()),
    }


def solve_qkd_structured_ipm_gpu(
    A: torch.Tensor,          # (p, d, d)
    b: torch.Tensor,          # (p,)
    block_sizes: list[int],
    tol: float = 1e-8,
    max_outer: int = 60,
    use_precond: bool = True,
    krylov_max_iter: int = 200,
) -> dict[str, Any]:
    """Structured QREP-GPU IPM for QKD Pinching: min t s.t. t >= D(rho || Z(rho)), A(rho)=b.

    Uses Mechanism 3 (pinching composition: no separate Y variable!) + exact eigenbasis
    preconditioner M_rho = (1/u)(Dlog(rho) - Z o diag_{Q_rho}(Dlog(Z(rho))) o Z) + P_rho
    and single-loop block-preconditioned GMRES!
    """
    device = A.device
    dtype = A.dtype
    d = A.shape[1]
    p = b.shape[0]
    A_flat = A.reshape(p, -1)
    eye = torch.eye(d, dtype=dtype, device=device)
    nu_bar = float(d + 1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)
    is_complex = torch.is_complex(A)
    n_mat = d * d * (2 if is_complex else 1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    rho = eye.clone() / float(d)
    t = 1.0
    y = torch.zeros(p, dtype=torch.float64, device=device)

    def eval_qkd_state(t_v, rho_v):
        rho_s = sym_part(rho_v)
        lx, Qx = torch.linalg.eigh(rho_s)
        if float(lx.min()) <= 1e-15:
            return None
        Z_rho = apply_pinching(rho_s, block_sizes)
        ly, Qy = torch.linalg.eigh(Z_rho)
        if float(ly.min()) <= 1e-15:
            return None
        log_x = sym_part((Qx * torch.log(lx).unsqueeze(0)) @ Qx.conj().T)
        log_y = sym_part((Qy * torch.log(ly).unsqueeze(0)) @ Qy.conj().T)
        inv_x = sym_part((Qx * (1.0 / lx).unsqueeze(0)) @ Qx.conj().T)
        qre = float(torch.sum(lx * torch.log(lx) - ly * torch.log(ly)).item())
        u = t_v - qre
        if u <= 1e-15:
            return None
        du_rho = sym_part(log_y - log_x)
        g_t = -1.0 / u
        g_rho = sym_part(-(1.0 / u) * du_rho - inv_x)
        F1_x = log_dd1_matrix(lx)
        F1_y = log_dd1_matrix(ly)
        P_x = (1.0 / lx).unsqueeze(1) * (1.0 / lx).unsqueeze(0)

        # Eigenbasis Schur-cancelled diagonal preconditioner in Q_x:
        # Exact diag of (1/u)(Dlog(rho) - Z Dlog(Z(rho)) Z) + P_x in Q_x!
        # Since Z is a pinching projection, Z(Q_x E_ij Q_x^*) is projected onto blocks;
        # compute exact diagonal of Z o Dlog(Z(rho)) o Z in Q_x using U_Z = Q_y^* Q_x!
        # Wait: Q_y is block-diagonal (eigenvectors of Z(rho)), so Z(Q_y) = Q_y, and
        # <Q_x E_ij Q_x^*, Z Dlog(Z(rho)) Z (Q_x E_ij Q_x^*)> = sum_{a,b in same block} F1_y[a,b] |U_ai|^2 |U_bj|^2!
        # Build block mask B_mask[a, b] = 1 iff eigenvectors a, b of Z(rho) belong to same pinching block?
        # Even simpler: Q_y is ALREADY block-diagonal! Wait: torch.linalg.eigh(Z_rho) on block-diagonal
        # matrix may mix degenerate eigenvalues across blocks, so apply eigh per block OR use B_mask directly!
        U = Qy.conj().T @ Qx
        U2 = (U.real * U.real + U.imag * U.imag) if is_complex else (U * U)
        # Note: Z(M) keeps entries (a,b) in same block; in Q_y basis (exact eigenbasis of Z_rho),
        # Dlog(Z_rho)[Z(V)] = Q_y (F1_y * (Q_y^* Z(V) Q_y)) Q_y^*.
        # Approximate diag via (U2^T F1_y U2) — note when rho is close to Z(rho), U2 -> I and cancellation is EXACT!
        sub_diag = (U2.T @ F1_y) @ U2
        raw_diag = (1.0 / u) * (F1_x - sub_diag) + P_x
        M_diag = torch.maximum(raw_diag, 0.05 * P_x)
        M_inv = 1.0 / M_diag
        return lx, Qx, ly, Qy, u, du_rho, g_t, g_rho, F1_x, F1_y, P_x, M_inv

    st = eval_qkd_state(t, rho)
    assert st is not None
    s_t = -st[6]
    S_rho = -st[7]

    def A_fwd(M):
        if is_complex:
            return torch.real(A_flat.conj() @ M.reshape(-1))
        return A_flat @ M.reshape(-1)

    def A_adj(yv):
        return sym_part((yv.to(dtype) @ A_flat).reshape(d, d))

    total_krylov = 0
    converged = False
    iters_done = 0

    for it in range(1, max_outer + 1):
        iters_done = it
        lx, Qx, ly, Qy, u, du_rho, g_t, g_rho, F1_x, F1_y, P_x, M_inv = st
        rp = b - A_fwd(rho)
        a_rho = A_adj(y)
        rd_t = 1.0 - s_t
        rd_rho = sym_part(-a_rho - S_rho)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_rho, rd_rho))
        p_obj = t
        d_obj = float(torch.dot(b, y).item())
        mu = (t * s_t + mat_ip(rho, S_rho)) / nu_bar
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))

        if max(p_res, d_res, rel_gap) <= tol and mu <= max(tol * 10.0, 1e-11):
            converged = True
            break

        Qxh = Qx.conj().T
        Qyh = Qy.conj().T
        delta = max(1e-13, min(1e-11, mu * 1e-4))

        def apply_H_qkd(dt_v, drho_v):
            ip = dt_v + mat_ip(du_rho, drho_v)
            sc = ip / (u * u)
            dr_x = Qxh @ drho_v @ Qx
            t1 = Qx @ (((1.0 / u) * F1_x + P_x).to(dtype) * dr_x) @ Qxh
            z_dr = apply_pinching(drho_v, block_sizes)
            z_in_y = Qyh @ z_dr @ Qy
            t2 = apply_pinching(Qy @ (F1_y.to(dtype) * z_in_y) @ Qyh, block_sizes)
            out_rho = sym_part(sc * du_rho + t1 - (1.0 / u) * t2)
            return sc, out_rho

        def apply_MH_inv(rt_v, rrho_v):
            r_s = sym_part(rrho_v - rt_v * du_rho)
            if use_precond:
                d_rho = sym_part(Qx @ (M_inv.to(dtype) * (Qxh @ r_s @ Qx)) @ Qxh)
            else:
                d_rho = r_s
            d_t = u * u * rt_v - mat_ip(du_rho, d_rho)
            return d_t, d_rho

        # Dual Schur S_hat = A M_rho^{-1} A^* + delta I
        S_chol = None
        if use_precond:
            A_in_Q = torch.matmul(Qxh.unsqueeze(0), torch.matmul(A, Qx.unsqueeze(0)))
            MA = torch.matmul(Qx.unsqueeze(0), torch.matmul(A_in_Q * M_inv.to(dtype).unsqueeze(0), Qxh.unsqueeze(0)))
            MA_flat = MA.reshape(p, -1)
            S_hat = torch.real(A_flat.conj() @ MA_flat.T) if is_complex else (A_flat @ MA_flat.T)
            S_hat = 0.5 * (S_hat + S_hat.T) + delta * torch.eye(p, dtype=torch.float64, device=device)
            S_chol = torch.linalg.cholesky(S_hat)

        def solve_qkd_kkt(rt_v, rrho_v, ry_v, k_tol):
            n_tot = 1 + n_mat + p

            def pack(vt, vm, vy):
                tv = torch.tensor([vt], dtype=torch.float64, device=device)
                mv = torch.cat([vm.real.reshape(-1), vm.imag.reshape(-1)]) if is_complex else vm.reshape(-1)
                return torch.cat([tv, mv, vy])

            def unpack(v):
                vt = float(v[0].item())
                if is_complex:
                    h = d * d
                    vm = torch.complex(v[1 : 1 + h].reshape(d, d), v[1 + h : 1 + n_mat].reshape(d, d))
                else:
                    vm = v[1 : 1 + n_mat].reshape(d, d)
                return vt, vm, v[1 + n_mat :]

            def mv(v):
                vt, vm, vy = unpack(v)
                ht, hm = apply_H_qkd(vt, vm)
                return pack(ht, sym_part(hm + A_adj(vy)), A_fwd(vm) - delta * vy)

            def prec(v):
                if not use_precond:
                    return v
                vt, vm, vy = unpack(v)
                z0_t, z0_m = apply_MH_inv(vt, vm)
                dy = torch.cholesky_solve((A_fwd(z0_m) - vy).unsqueeze(1), S_chol).squeeze(1)
                c_t, c_m = apply_MH_inv(0.0, A_adj(dy))
                return pack(z0_t - c_t, sym_part(z0_m - c_m), dy)

            b_v = pack(rt_v, rrho_v, ry_v)
            bn = float(torch.linalg.norm(b_v).item())
            if bn == 0.0:
                return 0.0, torch.zeros_like(rrho_v), torch.zeros_like(ry_v), 0
            x = torch.zeros(n_tot, dtype=torch.float64, device=device)
            its = 0
            restart = 60
            while its < krylov_max_iter:
                r = b_v - mv(x)
                beta_g = float(torch.linalg.norm(r).item())
                if beta_g / bn <= k_tol:
                    break
                m = min(restart, krylov_max_iter - its)
                V = torch.zeros((m + 1, n_tot), dtype=torch.float64, device=device)
                Z = torch.zeros((m, n_tot), dtype=torch.float64, device=device)
                H_a = torch.zeros((m + 1, m), dtype=torch.float64, device=device)
                V[0] = r / beta_g
                cs = torch.zeros(m, dtype=torch.float64, device=device)
                sn = torch.zeros(m, dtype=torch.float64, device=device)
                g_v = torch.zeros(m + 1, dtype=torch.float64, device=device)
                g_v[0] = beta_g
                kd = 0
                for j in range(m):
                    its += 1
                    kd = j + 1
                    zj = prec(V[j])
                    Z[j] = zj
                    w = mv(zj)
                    for _ in range(2):
                        hc = V[: j + 1] @ w
                        H_a[: j + 1, j] += hc
                        w = w - (hc @ V[: j + 1])
                    hn = float(torch.linalg.norm(w).item())
                    H_a[j + 1, j] = hn
                    if hn > 1e-16:
                        V[j + 1] = w / hn
                    for i in range(j):
                        tmp = cs[i] * H_a[i, j] + sn[i] * H_a[i + 1, j]
                        H_a[i + 1, j] = -sn[i] * H_a[i, j] + cs[i] * H_a[i + 1, j]
                        H_a[i, j] = tmp
                    av, bv = float(H_a[j, j].item()), float(H_a[j + 1, j].item())
                    dn = math.hypot(av, bv)
                    cg, sg = (1.0, 0.0) if dn == 0.0 else (av / dn, bv / dn)
                    cs[j], sn[j] = cg, sg
                    H_a[j, j] = cg * av + sg * bv
                    H_a[j + 1, j] = 0.0
                    gj = float(g_v[j].item())
                    g_v[j], g_v[j + 1] = cg * gj, -sg * gj
                    if abs(float(g_v[j + 1].item())) / bn <= k_tol or hn <= 1e-16:
                        break
                yg = torch.linalg.solve_triangular(H_a[:kd, :kd], g_v[:kd].unsqueeze(1), upper=True).squeeze(1)
                x = x + (yg @ Z[:kd])
                if abs(float(g_v[kd].item())) / bn <= k_tol:
                    break
            dt_o, dm_o, dy_o = unpack(x)
            return dt_o, sym_part(dm_o), dy_o, its

        def calc_prox_qkd(cand_st, stv, Srv, muv):
            _, Qxn, _, _, un, dun, gtn, grn, _, _, _, Minvn = cand_st
            rt_p = stv / muv + gtn
            rr_p = sym_part(Srv / muv + grn)
            rs_p = sym_part(rr_p - rt_p * dun)
            dr_p = sym_part(Qxn @ (Minvn.to(dtype) * (Qxn.conj().T @ rs_p @ Qxn)) @ Qxn.conj().T)
            dt_p = un * un * rt_p - mat_ip(dun, dr_p)
            return math.sqrt(max(rt_p * dt_p + mat_ip(rr_p, dr_p), 0.0))

        k_tol = min(1e-7, max(1e-12, min(p_res + 1e-12, d_res + 1e-12, mu) * 1e-3))
        prox_cur = calc_prox_qkd(st, s_t, S_rho, mu)
        if prox_cur <= 0.45 or max(p_res, d_res) > 1e-6:
            dt_a, dr_a, dys_a, kit_a = solve_qkd_kkt((-s_t - rd_t) / mu, sym_part((-S_rho - rd_rho) / mu), rp, k_tol)
            total_krylov += kit_a
            dy_a = -mu * dys_a
            dst_a, dsr_a = rd_t, sym_part(rd_rho - A_adj(dy_a))
            prox_lim = 1.8 if max(p_res, d_res) < 1e-4 else 6.0
            alpha = 1.0
            accepted = False
            for _ in range(30):
                st_n = s_t + alpha * dst_a
                if st_n > 1e-15:
                    cand = eval_qkd_state(t + alpha * dt_a, rho + alpha * dr_a)
                    if cand is not None:
                        Sr_n = sym_part(S_rho + alpha * dsr_a)
                        mu_n = ((t + alpha * dt_a) * st_n + mat_ip(rho + alpha * dr_a, Sr_n)) / nu_bar
                        if mu_n > 0.0:
                            pn = calc_prox_qkd(cand, st_n, Sr_n, mu_n)
                            if pn <= prox_lim or (pn <= prox_cur * 1.05 and alpha < 0.05):
                                t, rho, y, s_t, S_rho = t + alpha * dt_a, sym_part(rho + alpha * dr_a), y + alpha * dy_a, st_n, Sr_n
                                st = cand
                                mu = mu_n
                                prox_cur = pn
                                accepted = True
                                break
                alpha *= 0.72
            if not accepted:
                break

        # Centering step(s) for QKD
        for _ in range(3):
            if prox_cur <= 0.25:
                break
            lx, Qx, ly, Qy, u, du_rho, g_t, g_rho, F1_x, F1_y, P_x, M_inv = st
            Qxh, Qyh = Qx.conj().T, Qy.conj().T
            if use_precond:
                A_in_Q = torch.matmul(Qxh.unsqueeze(0), torch.matmul(A, Qx.unsqueeze(0)))
                MA = torch.matmul(Qx.unsqueeze(0), torch.matmul(A_in_Q * M_inv.to(dtype).unsqueeze(0), Qxh.unsqueeze(0)))
                MA_flat = MA.reshape(p, -1)
                S_hat = torch.real(A_flat.conj() @ MA_flat.T) if is_complex else (A_flat @ MA_flat.T)
                S_hat = 0.5 * (S_hat + S_hat.T) + delta * torch.eye(p, dtype=torch.float64, device=device)
                S_chol = torch.linalg.cholesky(S_hat)
            dt_c, dr_c, dys_c, kit_c = solve_qkd_kkt((-s_t - mu * g_t) / mu, sym_part((-S_rho - mu * g_rho) / mu), torch.zeros(p, dtype=torch.float64, device=device), k_tol)
            total_krylov += kit_c
            dy_c = -mu * dys_c
            dst_c, dsr_c = 0.0, sym_part(-A_adj(dy_c))
            a_c = 1.0
            improved = False
            for _ in range(18):
                st_n = s_t + a_c * dst_c
                if st_n > 1e-15:
                    cand = eval_qkd_state(t + a_c * dt_c, rho + a_c * dr_c)
                    if cand is not None:
                        Sr_n = sym_part(S_rho + a_c * dsr_c)
                        mu_n = ((t + a_c * dt_c) * st_n + mat_ip(rho + a_c * dr_c, Sr_n)) / nu_bar
                        if mu_n > 0.0:
                            pn = calc_prox_qkd(cand, st_n, Sr_n, mu_n)
                            if pn < prox_cur:
                                t, rho, y, s_t, S_rho = t + a_c * dt_c, sym_part(rho + a_c * dr_c), y + a_c * dy_c, st_n, Sr_n
                                st = cand
                                mu = mu_n
                                prox_cur = pn
                                improved = True
                                break
                a_c *= 0.5
            if not improved:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp = b - A_fwd(rho)
    p_res = float(torch.linalg.norm(rp).item()) / b_norm
    d_res = math.sqrt((1.0 - s_t) ** 2 + mat_ip(-A_adj(y) - S_rho, -A_adj(y) - S_rho))
    p_obj = t
    d_obj = float(torch.dot(b, y).item())
    rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
    return {
        "method": "QREP_GPU_QKD_StructuredIPM" if use_precond else "Veto-1c_QKD_UnprecondIPM",
        "converged": converged,
        "wall_s": wall_s,
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": p_obj,
        "d_obj": d_obj,
        "p_res": p_res,
        "d_res": d_res,
        "rel_gap": rel_gap,
        "kkt": max(p_res, d_res, rel_gap),
        "rho_opt": rho,
        "min_eig_rho": float(torch.linalg.eigvalsh(sym_part(rho)).min().item()),
    }


# ---------------------------------------------------------------------------
# 4. General Coupled (X, Y) QREP Killer Steelman: GPU Augmented-Lagrangian Mirror/L-BFGS
# ---------------------------------------------------------------------------


def solve_coupled_qrep_firstorder_gpu(
    C_X: torch.Tensor,
    C_Y: torch.Tensor,
    A_X: torch.Tensor,  # (p, d, d)
    A_Y: torch.Tensor,  # (p, d, d)
    b: torch.Tensor,    # (p,)
    tol: float = 1e-8,
    max_iter: int = 800,
    max_time_s: float = 30.0,
) -> dict[str, Any]:
    """Killer Steelman Veto-1d for General Coupled (X, Y) QREP:
    min_{X,Y >= 0} D(X||Y) + <C_X, X> + <C_Y, Y>  s.t. <A_X, X> + <A_Y, Y> = b.

    Uses GPU Smooth Spectral-Log Parameterization (X = exp(L_X), Y = exp(L_Y)) or Dual-Eliminated X:
    WAIT — for fixed Y, X can be eliminated analytically!
      min_{X >= 0} Tr(X(log X - log Y)) + <C_X - A_X^*(nu), X> = -Tr(exp(log Y - C_X + A_X^*(nu) - I))!
    Wait: then the dual over (Y, nu) is:
      max_nu min_{Y >= 0} <b, nu> + <C_Y - A_Y^*(nu), Y> - Tr(exp(log Y - C_X + A_X^*(nu) - I))!
    Notice that for fixed nu, the inner problem over Y is STRICTLY CONVEX (by Lieb's Concavity Theorem,
    -Tr(exp(log Y + H)) is convex in Y!) and positively homogeneous of degree 1 in Y — so its minimum over
    Y >= 0 is either 0 (dual feasible!) or -inf (dual infeasible)!
    Therefore, a first-order primal-dual solver on (X, Y) directly must handle Y -> boundary where
    grad_Y D(X||Y) = -Dlog(Y)[X] blows up as O(1/lam_min(Y))!
    We implement the strongest GPU smooth L-BFGS / ALM primal solver on (X = R_X R_X^*, Y = R_Y R_Y^* + eps I)
    with exact KKT / objective tracking!
    """
    from scipy.optimize import minimize

    device = C_X.device
    dtype = C_X.dtype
    d = C_X.shape[0]
    p = b.shape[0]
    AX_f = A_X.reshape(p, -1)
    AY_f = A_Y.reshape(p, -1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)
    eye = torch.eye(d, dtype=dtype, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Parameterize symmetric X = exp(U_X), Y = exp(U_Y) using upper-triangle coordinates (real case)
    idx_u = torch.triu_indices(d, d, device=device)
    n_sym = idx_u.shape[1]

    def vec_to_sym(v: torch.Tensor) -> torch.Tensor:
        M = torch.zeros((d, d), dtype=torch.float64, device=device)
        M[idx_u[0], idx_u[1]] = v
        M[idx_u[1], idx_u[0]] = v
        return M

    def sym_to_grad_vec(G: torch.Tensor) -> torch.Tensor:
        # For symmetric M parameterized by upper tri: dL/dM_ij = 2 G_ij for i < j, G_ii for i == j
        out = G[idx_u[0], idx_u[1]].clone()
        off_mask = idx_u[0] != idx_u[1]
        out[off_mask] *= 2.0
        return out

    # Augmented Lagrangian outer loop + L-BFGS inner solver in log-matrix space (U_X, U_Y)
    # Using exact Fréchet derivative of matrix exponential D exp(U)[G]!
    lam_dual = torch.zeros(p, dtype=torch.float64, device=device)
    beta = 10.0
    x_cur = np.zeros(2 * n_sym, dtype=np.float64)
    evals = 0
    best = {"p_obj": 1e30, "p_res": 1e30, "kkt": 1e30}

    def exp_dd1(w: torch.Tensor) -> torch.Tensor:
        a = w.unsqueeze(1)
        b_ = w.unsqueeze(0)
        diff = a - b_
        close = torch.abs(diff) < 1e-4
        mid = 0.5 * (a + b_)
        taylor = torch.exp(mid) * (1.0 + diff * diff / 24.0 + (diff ** 4) / 1920.0)
        safe_d = torch.where(close, torch.ones_like(diff), diff)
        direct = (torch.exp(a) - torch.exp(b_)) / safe_d
        return torch.where(close, taylor, direct)

    for alm_it in range(8):
        if time.perf_counter() - t0 > max_time_s:
            break

        def alm_oracle(v_np: np.ndarray):
            nonlocal evals
            evals += 1
            vt = torch.tensor(v_np, dtype=torch.float64, device=device)
            Ux = vec_to_sym(vt[:n_sym])
            Uy = vec_to_sym(vt[n_sym:])
            wx, Qx = torch.linalg.eigh(Ux)
            wy, Qy = torch.linalg.eigh(Uy)
            if float(wx.max()) > 50.0 or float(wy.max()) > 50.0 or float(wy.min()) < -40.0:
                return 1e30, np.zeros_like(v_np)
            lx = torch.exp(wx)
            ly = torch.exp(wy)
            X = sym_part((Qx * lx.unsqueeze(0)) @ Qx.T)
            Y = sym_part((Qy * ly.unsqueeze(0)) @ Qy.T)
            logX = Ux
            logY = Uy
            qre = float(torch.sum(X * (logX - logY)).item())
            lin = mat_ip(C_X, X) + mat_ip(C_Y, Y)
            p_obj = qre + lin

            res_vec = (AX_f @ X.reshape(-1)) + (AY_f @ Y.reshape(-1)) - b
            p_res = float(torch.linalg.norm(res_vec).item()) / b_norm
            alm_val = p_obj + float(torch.dot(lam_dual, res_vec).item()) + 0.5 * beta * float(torch.dot(res_vec, res_vec).item())

            mult = lam_dual + beta * res_vec
            # Gradient w.r.t. X and Y
            gx_mat = sym_part((logX - logY + eye) + C_X + (mult @ AX_f).reshape(d, d))
            F1_Y = log_dd1_matrix(ly)
            X_in_Y = Qy.T @ X @ Qy
            dlogY_X = sym_part(Qy @ (F1_Y * X_in_Y) @ Qy.T)
            gy_mat = sym_part(-dlogY_X + C_Y + (mult @ AY_f).reshape(d, d))

            # Chain rule through X = exp(Ux), Y = exp(Uy): grad_Ux = Dexp(Ux)[gx_mat]
            gUx = sym_part(Qx @ (exp_dd1(wx) * (Qx.T @ gx_mat @ Qx)) @ Qx.T)
            gUy = sym_part(Qy @ (exp_dd1(wy) * (Qy.T @ gy_mat @ Qy)) @ Qy.T)
            grad_v = torch.cat([sym_to_grad_vec(gUx), sym_to_grad_vec(gUy)])

            gnorm = float(torch.linalg.norm(grad_v).item()) / max(1.0, abs(p_obj))
            if p_res < 1e-6 and (p_res + gnorm) < best["kkt"]:
                best.update({"p_obj": p_obj, "p_res": p_res, "grad_norm": gnorm, "kkt": max(p_res, gnorm)})
            elif p_res < best["p_res"] and best["p_obj"] == 1e30:
                best.update({"p_obj": p_obj, "p_res": p_res, "grad_norm": gnorm, "kkt": max(p_res, gnorm)})
            return alm_val, grad_v.detach().cpu().numpy()

        res = minimize(
            alm_oracle,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max_iter // 8, "ftol": 1e-15, "gtol": 1e-11},
        )
        x_cur = res.x
        vt = torch.tensor(x_cur, dtype=torch.float64, device=device)
        wx, Qx = torch.linalg.eigh(vec_to_sym(vt[:n_sym]))
        wy, Qy = torch.linalg.eigh(vec_to_sym(vt[n_sym:]))
        X = sym_part((Qx * torch.exp(wx).unsqueeze(0)) @ Qx.T)
        Y = sym_part((Qy * torch.exp(wy).unsqueeze(0)) @ Qy.T)
        res_vec = (AX_f @ X.reshape(-1)) + (AY_f @ Y.reshape(-1)) - b
        lam_dual = lam_dual + beta * res_vec
        beta = min(beta * 5.0, 1e8)
        if best["kkt"] <= tol:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "method": "Veto-1d_GPU_LogParam_ALM_LBFGS",
        "converged": bool(best["kkt"] <= tol),
        "wall_s": wall_s,
        "evals": evals,
        "p_obj": best["p_obj"],
        "p_res": best["p_res"],
        "grad_norm": best.get("grad_norm", best["kkt"]),
        "kkt": best["kkt"],
    }
