#!/usr/bin/env python3
"""
Exact Clarabel FP64 reference solvers for AR107-10 RankOneSDP:
  - Formulation A: Original Atamturk & Gomez (JMLR 2025, arXiv:1901.10334) sdp2
                   with top-left (z_i + z_j) in T_ij.
  - Formulation B: Explicit kink-free w_ij formulation with w_ij <= z_i + z_j (theta_ij)
                   and w_ij <= 1 (nu_ij).
  - sdp1 (OptPersp): Univariate 2x2 perspective + global Shor cone (no 3x3 blocks).
  - diag_persp: Pure separable diagonal perspective relaxation (L0BnB / GPUBnB root bound).
  - primal_l0_heuristic: Warm-started IHT + exact OLS + 1-swap local search for valid k-sparse UB_0.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import clarabel

SQRT2 = math.sqrt(2.0)


def _svec_upper_idx(r: int, c: int) -> int:
    """Column-major upper-triangular index (r <= c) matching Clarabel PSDTriangleConeT."""
    if r > c:
        r, c = c, r
    return c * (c + 1) // 2 + r


def self_test_clarabel_psd_order() -> None:
    """Verify Clarabel PSDTriangleConeT(3) column-major upper-triangle packing with known exact SDP."""
    # min x0 + x1 + x2 s.t. [[1, 0.5, 0.25], [0.5, x0, x1], [0.25, x1, x2]] >= 0
    # Wait: simple exact problem: min t s.t. [[t, 1, 2], [1, 1, 0], [2, 0, 1]] >= 0
    # Schur complement: t >= [1, 2] I^-1 [1, 2]^T = 1 + 4 = 5.0!
    P = sp.csc_matrix((1, 1), dtype=np.float64)
    q = np.array([1.0], dtype=np.float64)
    # s = b - A x, s in PSD(3):
    # entries: (0,0)=t, (0,1)=1*sqrt2, (1,1)=1, (0,2)=2*sqrt2, (1,2)=0, (2,2)=1
    A = sp.csc_matrix(([-1.0], ([0], [0])), shape=(6, 1), dtype=np.float64)
    b = np.array([0.0, 1.0 * SQRT2, 1.0, 2.0 * SQRT2, 0.0, 1.0], dtype=np.float64)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-12
    settings.tol_gap_rel = 1e-12
    settings.tol_feas = 1e-12
    sol = clarabel.DefaultSolver(P, q, A, b, [clarabel.PSDTriangleConeT(3)], settings).solve()
    assert abs(sol.obj_val - 5.0) < 1e-9, f"Clarabel PSD packing check failed: got {sol.obj_val}, expected 5.0"


def solve_clarabel_sdp(
    Q: np.ndarray,
    c: np.ndarray,
    y0: float,
    k: int,
    mu: float = 0.0,
    formulation: str = "sdp2_kinkfree",
    pairs: Optional[List[Tuple[int, int]]] = None,
    tol: float = 1e-10,
    time_limit: float = 300.0,
) -> Dict:
    """
    Solve exact sdp1 / sdp2_orig / sdp2_kinkfree via Clarabel interior-point solver.
    formulation in {'sdp1', 'sdp2_orig', 'sdp2_kinkfree'}.
    """
    t0 = time.perf_counter()
    Q = np.asarray(Q, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64).reshape(-1)
    p = Q.shape[0]
    assert Q.shape == (p, p) and c.shape == (p,)

    if formulation == "sdp1":
        pair_list: List[Tuple[int, int]] = []
    elif pairs is not None:
        pair_list = [(min(i, j), max(i, j)) for (i, j) in pairs if i != j]
    else:
        pair_list = [(i, j) for i in range(p) for j in range(i + 1, p)]
    E = len(pair_list)
    use_w = (formulation == "sdp2_kinkfree") and (E > 0)
    use_u = mu > 0.0

    # Variable layout:
    # beta: [0, p)
    # z:    [p, 2p)
    # u:    [2p, 3p) if use_u
    # B_upper (col-major upper triangle): size p*(p+1)//2
    # w:    size E if use_w
    off_beta = 0
    off_z = p
    off_u = 2 * p
    off_B = 3 * p if use_u else 2 * p
    n_B = p * (p + 1) // 2
    off_w = off_B + n_B
    n_vars = off_w + (E if use_w else 0)

    def B_var(i: int, j: int) -> int:
        return off_B + _svec_upper_idx(i, j)

    # Linear objective q^T x + y0
    q = np.zeros(n_vars, dtype=np.float64)
    q[off_beta : off_beta + p] = -2.0 * c
    if use_u:
        q[off_u : off_u + p] = mu
    for i in range(p):
        q[B_var(i, i)] = Q[i, i]
        for j in range(i + 1, p):
            q[B_var(i, j)] = 2.0 * Q[i, j]

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    b_list: List[float] = []
    cones = []
    row = 0

    def add_row(entries: List[Tuple[int, float]], rhs: float) -> int:
        nonlocal row
        # Constraint: s = rhs - sum(coeff * x) >= 0 (or in cone)
        for col, coeff in entries:
            rows.append(row)
            cols.append(col)
            vals.append(coeff)
        b_list.append(rhs)
        r_idx = row
        row += 1
        return r_idx

    # 1) Nonnegative linear inequalities
    nn_start = row
    # sum(z) <= k  <=>  k - sum(z) >= 0  -> A_row = +1 on z, b = k
    add_row([(off_z + i, 1.0) for i in range(p)], float(k))
    # z_i >= 0  <=>  0 - (-z_i) >= 0
    for i in range(p):
        add_row([(off_z + i, -1.0)], 0.0)
    # z_i <= 1  <=>  1 - z_i >= 0
    for i in range(p):
        add_row([(off_z + i, 1.0)], 1.0)
    if use_u:
        # u_i - beta_i >= 0  <=>  0 - (beta_i - u_i) >= 0
        for i in range(p):
            add_row([(off_beta + i, 1.0), (off_u + i, -1.0)], 0.0)
        # u_i + beta_i >= 0  <=>  0 - (-beta_i - u_i) >= 0
        for i in range(p):
            add_row([(off_beta + i, -1.0), (off_u + i, -1.0)], 0.0)
    theta_row_start = row
    if use_w:
        # w_e <= z_i + z_j  <=>  0 - (w_e - z_i - z_j) >= 0
        for e_idx, (i, j) in enumerate(pair_list):
            add_row([(off_w + e_idx, 1.0), (off_z + i, -1.0), (off_z + j, -1.0)], 0.0)
        # w_e <= 1  <=>  1 - w_e >= 0
        nu_row_start = row
        for e_idx in range(E):
            add_row([(off_w + e_idx, 1.0)], 1.0)
    else:
        nu_row_start = row
    cones.append(clarabel.NonnegativeConeT(row - nn_start))

    # 2) Global Shor cone: [[1, beta^T], [beta, B]] >= 0, dim p+1
    # s = b - A x  =>  to get s = +x, put A = -1, b = 0; to get s = 1, put b = 1.
    # Col 0: (0,0) = 1
    add_row([], 1.0)
    # Col j+1 (j = 0..p-1):
    for j in range(p):
        # (0, j+1) = sqrt(2) * beta_j
        add_row([(off_beta + j, -SQRT2)], 0.0)
        # (i+1, j+1) for i = 0..j
        for i in range(j):
            add_row([(B_var(i, j), -SQRT2)], 0.0)
        add_row([(B_var(j, j), -1.0)], 0.0)
    cones.append(clarabel.PSDTriangleConeT(p + 1))

    # 3) p univariate 2x2 cones S_i = [[z_i, beta_i], [beta_i, B_ii]] >= 0
    s2_row_start = row
    for i in range(p):
        add_row([(off_z + i, -1.0)], 0.0)
        add_row([(off_beta + i, -SQRT2)], 0.0)
        add_row([(B_var(i, i), -1.0)], 0.0)
        cones.append(clarabel.PSDTriangleConeT(2))

    # 4) E pairwise 3x3 cones T_ij >= 0
    t3_row_start = row
    for e_idx, (i, j) in enumerate(pair_list):
        if use_w:
            add_row([(off_w + e_idx, -1.0)], 0.0)
        else:
            add_row([(off_z + i, -1.0), (off_z + j, -1.0)], 0.0)
        add_row([(off_beta + i, -SQRT2)], 0.0)
        add_row([(B_var(i, i), -1.0)], 0.0)
        add_row([(off_beta + j, -SQRT2)], 0.0)
        add_row([(B_var(i, j), -SQRT2)], 0.0)
        add_row([(B_var(j, j), -1.0)], 0.0)
        cones.append(clarabel.PSDTriangleConeT(3))

    A = sp.csc_matrix((vals, (rows, cols)), shape=(row, n_vars), dtype=np.float64)
    P = sp.csc_matrix((n_vars, n_vars), dtype=np.float64)
    b = np.array(b_list, dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.tol_infeas_abs = tol
    settings.tol_infeas_rel = tol
    settings.time_limit = time_limit
    settings.max_iter = 200

    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    elapsed = time.perf_counter() - t0

    x = np.array(sol.x, dtype=np.float64)
    z_dual = np.array(sol.z, dtype=np.float64)
    beta = x[off_beta : off_beta + p]
    z_var = x[off_z : off_z + p]
    B_mat = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        B_mat[i, i] = x[B_var(i, i)]
        for j in range(i + 1, p):
            val = x[B_var(i, j)]
            B_mat[i, j] = val
            B_mat[j, i] = val

    # Extract dual blocks Y_i (p, 2, 2) and W_e (E, 3, 3) and theta_e, nu_e
    Y = np.zeros((p, 2, 2), dtype=np.float64)
    for i in range(p):
        idx = s2_row_start + 3 * i
        Y[i, 0, 0] = z_dual[idx]
        Y[i, 0, 1] = Y[i, 1, 0] = z_dual[idx + 1] / SQRT2
        Y[i, 1, 1] = z_dual[idx + 2]

    W = np.zeros((E, 3, 3), dtype=np.float64)
    for e_idx in range(E):
        idx = t3_row_start + 6 * e_idx
        W[e_idx, 0, 0] = z_dual[idx]
        W[e_idx, 0, 1] = W[e_idx, 1, 0] = z_dual[idx + 1] / SQRT2
        W[e_idx, 1, 1] = z_dual[idx + 2]
        W[e_idx, 0, 2] = W[e_idx, 2, 0] = z_dual[idx + 3] / SQRT2
        W[e_idx, 1, 2] = W[e_idx, 2, 1] = z_dual[idx + 4] / SQRT2
        W[e_idx, 2, 2] = z_dual[idx + 5]

    if use_w:
        theta = z_dual[theta_row_start : theta_row_start + E].copy()
        nu = z_dual[nu_row_start : nu_row_start + E].copy()
    else:
        theta = W[:, 0, 0].copy() if E > 0 else np.zeros(0, dtype=np.float64)
        nu = np.zeros(E, dtype=np.float64)

    if use_u:
        u_pos_start = nn_start + 1 + 2 * p
        xi_pos = z_dual[u_pos_start : u_pos_start + p]
        xi_neg = z_dual[u_pos_start + p : u_pos_start + 2 * p]
        xi = xi_pos - xi_neg
    else:
        xi = np.zeros(p, dtype=np.float64)

    return {
        "status": str(sol.status),
        "obj_val": float(y0 + sol.obj_val),
        "obj_val_dual": float(y0 + sol.obj_val_dual),
        "solve_time_s": float(elapsed),
        "iterations": int(sol.iterations),
        "n_vars": int(n_vars),
        "n_cons": int(row),
        "beta": beta,
        "z": z_var,
        "B": B_mat,
        "Y": Y,
        "W": W,
        "theta": theta,
        "nu": nu,
        "xi": xi,
        "pairs": np.array(pair_list, dtype=np.int32).reshape(-1, 2),
    }


def solve_diagonal_perspective_lb(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    k: int,
    mu: float = 0.0,
) -> Dict:
    """
    Exact separable diagonal perspective relaxation (L0BnB / GPUBnB root bound):
      min_{beta, z in Delta_k} ||y - X beta||_2^2 + lam * sum_i beta_i^2 / z_i + mu ||beta||_1
    When lam == 0 and mu == 0, diagonal perspective collapses to unconstrained OLS:
      min_beta ||y - X beta||_2^2 (0% strengthening over OLS).
    When lam > 0, solved exactly via Fenchel dual (projected gradient / L-BFGS-B in alpha in R^n
    or dual variable a in R^p: max_{alpha} -||alpha||^2/4 + y^T alpha - sum_{r=1}^k g_{(r)}(alpha)
    where g_i(alpha) = max(0, |x_i^T alpha| - mu)^2 / (4*lam)).
    """
    t0 = time.perf_counter()
    n, p = X.shape
    y0 = float(y @ y)
    if lam <= 0.0 and mu <= 0.0:
        # Exact OLS lower bound: min_beta ||y - X beta||^2
        beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta_ols
        return {
            "lb": float(res @ res),
            "solve_time_s": float(time.perf_counter() - t0),
            "note": "lam=0, mu=0: diagonal perspective collapses identically to OLS",
        }
    # Use exact dual via L-BFGS-B on dual residual r = y - X beta (or alpha = 2*(y - X beta)):
    # Primal: min_{beta, z in Delta_k} ||y - X beta||^2 + sum_i (lam * beta_i^2 / z_i + mu |beta_i|)
    # Fenchel dual over alpha in R^n:
    #   max_alpha  2 y^T alpha - ||alpha||^2 - max_{z in Delta_k} sum_i z_i * max(0, 2|x_i^T alpha| - mu)^2 / (4*lam)
    # Wait: verify with 1D example: y=1, X=1, lam=1, mu=0, k=1:
    #   Primal: min (1-b)^2 + b^2 = 1/2 at b=1/2.
    #   Dual: max_a 2a - a^2 - (2a)^2 / 4 = max_a 2a - 2a^2 = 1/2 at a=1/2! EXACT!
    # Exact thin-QR reduction when n > p:
    # Let X = U_X R_X (U_X orthonormal, R_X in R^{p x p}), y_tilde = U_X^T y, y_perp_sq = ||y||^2 - ||y_tilde||^2.
    # By Pythagoras, ||y - X beta||^2 == y_perp_sq + ||y_tilde - R_X beta||^2 identically for all beta!
    # Reduces dual dimension from n (e.g. 52,397 on BlogFeedback) to m = min(n, p) <= p (>200x faster, exact).
    if n > p:
        U_X, R_X = np.linalg.qr(X, mode="reduced")
        y_red = U_X.T @ y
        y_perp_sq = max(0.0, float(y0 - float(y_red @ y_red)))
        X_red = np.ascontiguousarray(R_X, dtype=np.float64)
        y_red = np.ascontiguousarray(y_red, dtype=np.float64)
    else:
        X_red = np.ascontiguousarray(X, dtype=np.float64)
        y_red = np.ascontiguousarray(y, dtype=np.float64)
        y_perp_sq = 0.0

    from scipy.optimize import minimize

    def neg_dual_and_grad(alpha: np.ndarray) -> Tuple[float, np.ndarray]:
        xta = X_red.T @ alpha  # (p,)
        s = np.maximum(0.0, 2.0 * np.abs(xta) - mu)
        g = (s * s) / (4.0 * lam)
        # Top-k sum of g
        if k < p:
            idx = np.argpartition(g, -k)[-k:]
        else:
            idx = np.arange(p)
        topk_sum = float(np.sum(g[idx]))
        dual_val = float(y_perp_sq + 2.0 * (y_red @ alpha) - (alpha @ alpha) - topk_sum)
        # Subgradient w.r.t. alpha
        w_p = np.zeros(p, dtype=np.float64)
        w_p[idx] = (s[idx] / lam) * np.sign(xta[idx])
        grad = 2.0 * y_red - 2.0 * alpha - (X_red @ w_p)
        return -dual_val, -grad

    # Warm start from ridge residual in reduced QR space
    Q = X_red.T @ X_red + lam * np.eye(p)
    beta_r = np.linalg.solve(Q, X_red.T @ y_red)
    alpha0 = y_red - X_red @ beta_r
    res = minimize(
        neg_dual_and_grad,
        alpha0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-13, "gtol": 1e-10},
    )
    # Every alpha gives a 100% valid dual lower bound!
    lb = float(-res.fun)
    return {
        "lb": lb,
        "solve_time_s": float(time.perf_counter() - t0),
        "nit": int(res.nit),
    }


def solve_primal_l0_heuristic(
    Q: np.ndarray,
    c: np.ndarray,
    y0: float,
    k: int,
    mu: float = 0.0,
    beta_hint: Optional[np.ndarray] = None,
    z_hint: Optional[np.ndarray] = None,
    max_swaps: int = 50,
) -> Dict:
    """
    Fast, strong k-sparse primal heuristic:
      - Generates candidate supports from OMP, marginal correlations, ridge, and optional (beta_hint, z_hint)
      - Solves exact OLS (or L1-penalized QP if mu>0) on each k-support
      - Runs 1-swap greedy coordinate local search to polish UB_0
    Returns a 100% feasible k-sparse beta and exact objective UB_0.
    """
    t0 = time.perf_counter()
    p = Q.shape[0]
    k_eff = min(k, p)

    def eval_support(supp: List[int]) -> Tuple[float, np.ndarray]:
        if len(supp) == 0:
            return float(y0), np.zeros(p, dtype=np.float64)
        idx = np.array(supp, dtype=int)
        Qs = Q[np.ix_(idx, idx)]
        cs = c[idx]
        try:
            bs = np.linalg.solve(Qs + 1e-13 * np.eye(len(idx)), cs)
        except np.linalg.LinAlgError:
            bs, *_ = np.linalg.lstsq(Qs, cs, rcond=None)
        if mu > 0.0:
            # Fast coordinate descent polish for L1 on small k-support
            diag = np.maximum(np.diag(Qs), 1e-12)
            for _ in range(30):
                for j_loc in range(len(idx)):
                    r_j = cs[j_loc] - (Qs[j_loc] @ bs - Qs[j_loc, j_loc] * bs[j_loc])
                    v = 2.0 * r_j
                    if v > mu:
                        bs[j_loc] = (v - mu) / (2.0 * diag[j_loc])
                    elif v < -mu:
                        bs[j_loc] = (v + mu) / (2.0 * diag[j_loc])
                    else:
                        bs[j_loc] = 0.0
        obj = float(y0 - 2.0 * (cs @ bs) + (bs @ (Qs @ bs)) + mu * np.sum(np.abs(bs)))
        full = np.zeros(p, dtype=np.float64)
        full[idx] = bs
        return obj, full

    candidates: List[List[int]] = []
    # 1) Greedy Orthogonal Matching Pursuit (OMP)
    supp_omp: List[int] = []
    beta_cur = np.zeros(p, dtype=np.float64)
    in_supp = np.zeros(p, dtype=bool)
    for _ in range(k_eff):
        grad = 2.0 * (Q @ beta_cur - c)
        grad[in_supp] = 0.0
        j_best = int(np.argmax(np.abs(grad)))
        supp_omp.append(j_best)
        in_supp[j_best] = True
        _, beta_cur = eval_support(supp_omp)
    candidates.append(supp_omp)

    # 2) Top-k by |c| / sqrt(diag(Q))
    score_c = np.abs(c) / np.sqrt(np.maximum(np.diag(Q), 1e-12))
    candidates.append(list(np.argsort(-score_c)[:k_eff]))

    # 3) Hints from SDP if provided
    if beta_hint is not None:
        candidates.append(list(np.argsort(-np.abs(beta_hint))[:k_eff]))
    if z_hint is not None:
        candidates.append(list(np.argsort(-z_hint)[:k_eff]))

    best_obj = float("inf")
    best_beta = np.zeros(p, dtype=np.float64)
    best_supp: List[int] = []
    for cand in candidates:
        obj, b = eval_support(cand)
        if obj < best_obj:
            best_obj, best_beta, best_supp = obj, b, list(cand)

    # 1-swap polish using gradient screening (top-20 entering candidates)
    supp_set = set(best_supp)
    for _ in range(max_swaps):
        grad = 2.0 * (Q @ best_beta - c)
        out_idx = [j for j in range(p) if j not in supp_set]
        if not out_idx:
            break
        out_arr = np.array(out_idx, dtype=int)
        top_enter = out_arr[np.argsort(-np.abs(grad[out_arr]))[: min(15, len(out_arr))]]
        # Try dropping weakest 5 support elements
        supp_arr = np.array(best_supp, dtype=int)
        drop_order = supp_arr[np.argsort(np.abs(best_beta[supp_arr]))[: min(5, len(supp_arr))]]
        improved = False
        for d_idx in drop_order:
            base = [j for j in best_supp if j != int(d_idx)]
            for e_idx in top_enter:
                trial = base + [int(e_idx)]
                obj, b = eval_support(trial)
                if obj < best_obj - 1e-11:
                    best_obj, best_beta, best_supp = obj, b, trial
                    supp_set = set(best_supp)
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    # Verify strict k-sparsity & exact objective recomputation
    nnz = int(np.count_nonzero(best_beta))
    assert nnz <= k_eff, f"Primal heuristic violated sparsity: {nnz} > {k_eff}"
    exact_obj = float(y0 - 2.0 * (c @ best_beta) + (best_beta @ (Q @ best_beta)) + mu * np.sum(np.abs(best_beta)))
    return {
        "ub": exact_obj,
        "nnz": nnz,
        "support": sorted(best_supp),
        "beta": best_beta,
        "solve_time_s": float(time.perf_counter() - t0),
    }


def solve_clarabel_cutting_plane(
    Q: np.ndarray,
    c: np.ndarray,
    y0: float,
    k: int,
    mu: float = 0.0,
    max_rounds: int = 5,
    batch_mult: int = 2,
    eps_in: float = 1e-4,
    tol: float = 1e-8,
    time_limit_per_round: float = 60.0,
) -> Dict:
    """
    P1 Steelman (Audit #84): Active-Set Cutting-Plane Clarabel.
    Starts from sdp1 (0 pairs), screens violated 3x3 Schur complements each round,
    adds Top-(batch_mult * p) most-violated pairs into direct sdp2_orig, repeats up to max_rounds.
    """
    t0 = time.perf_counter()
    p = Q.shape[0]
    total_pairs = p * (p - 1) // 2
    active: List[Tuple[int, int]] = []
    active_set = set()
    round_logs = []
    last_sol = None
    B_limit = batch_mult * p

    for rd in range(max_rounds):
        sol = solve_clarabel_sdp(
            Q, c, y0, k, mu=mu,
            formulation="sdp1" if len(active) == 0 else "sdp2_orig",
            pairs=active if len(active) > 0 else None,
            tol=tol, time_limit=time_limit_per_round,
        )
        last_sol = sol
        beta = sol["beta"]
        z = sol["z"]
        B = sol["B"]
        # Screen all pairs via exact 2x2 Schur complement Delta_ij
        iu, ju = np.triu_indices(p, k=1)
        wij = z[iu] + z[ju]
        mask = wij < 1.0 - 1e-8
        iu_m, ju_m, wp = iu[mask], ju[mask], np.maximum(wij[mask], 0.0)
        d11 = wp * B[iu_m, iu_m] - beta[iu_m] ** 2
        d22 = wp * B[ju_m, ju_m] - beta[ju_m] ** 2
        d12 = wp * B[iu_m, ju_m] - beta[iu_m] * beta[ju_m]
        lmin = 0.5 * ((d11 + d22) - np.sqrt((d11 - d22) ** 2 + 4.0 * d12 * d12))
        viol_idx = np.where(lmin < -eps_in)[0]
        added = 0
        if len(viol_idx) > 0:
            order = viol_idx[np.argsort(lmin[viol_idx])]
            for idx_v in order:
                pair = (int(iu_m[idx_v]), int(ju_m[idx_v]))
                if pair not in active_set:
                    active_set.add(pair)
                    active.append(pair)
                    added += 1
                    if added >= B_limit:
                        break
        round_logs.append({
            "round": rd,
            "n_pairs": len(active) - added,
            "obj_val": sol["obj_val"],
            "solve_s": sol["solve_time_s"],
            "status": sol["status"],
            "added": added,
            "min_lmin": float(np.min(lmin)) if len(lmin) > 0 else 0.0,
        })
        if added == 0 or (time.perf_counter() - t0) > time_limit_per_round * 2.5:
            break

    return {
        "status": last_sol["status"] if last_sol else "Failed",
        "obj_val": last_sol["obj_val"] if last_sol else float("nan"),
        "solve_time_s": float(time.perf_counter() - t0),
        "rounds": len(round_logs),
        "final_E_act": len(active),
        "active_pair_frac": float(len(active) / max(total_pairs, 1)),
        "round_logs": round_logs,
        "sol": last_sol,
    }
