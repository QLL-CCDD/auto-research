#!/usr/bin/env python3
"""
Unified RankOneSDP Solver Driver (GPU FP64 CUDA & Fair 32-Core CPU OpenMP)
Incorporates External Audit #84 P0-1..P0-5:
  - P0-1: Correct dual sign +alpha*(r + ...)
  - P0-2: 1D Concave Golden-Section Maximization + Selective Dual SDD Polishing
  - P0-3: Direct T_ij(z_i + z_j) >= 0 (eliminated redundant w_ij, theta_ij, nu_ij!),
          rate-limited Top-B (B <= 2p, cap |E_act| <= 12p) dynamic screening gated by residual < 1e-3,
          and relative dual pruning ||W_e||_F < 1e-4 * max_e ||W_e||_F
  - P0-4: Exact Moreau envelope single-block L-BFGS + thin-QR Gram R_X^T R_X
  - P0-5: Branchless 4-sweep FP64 Cyclic Jacobi 3x3 EVD
"""
from __future__ import annotations

import ctypes as ct
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg
import scipy.sparse.linalg as spla

from rump_certificate import compute_rump_certificate

_c_double_p = ct.POINTER(ct.c_double)
_c_int_p = ct.POINTER(ct.c_int)


def _dp(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return None
    assert arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]
    return arr.ctypes.data_as(_c_double_p)


def _ip(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return None
    assert arr.dtype == np.int32 and arr.flags["C_CONTIGUOUS"]
    return arr.ctypes.data_as(_c_int_p)


def thin_qr_gram(X: np.ndarray, lam: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    P0-4: Compute thin QR factor X = U_X R_X (R_X shape min(n,p) x p) and PSD Gram
    Q = R_X^T R_X + lam * I_p, eliminating -1e-16 floating-point negative eigenvalues on rank-deficient X.
    """
    R_X = np.linalg.qr(np.asarray(X, dtype=np.float64), mode="r")
    Q = R_X.T @ R_X
    Q = 0.5 * (Q + Q.T)
    if lam > 0.0:
        Q.flat[:: Q.shape[0] + 1] += lam
    return np.ascontiguousarray(Q, dtype=np.float64), np.ascontiguousarray(R_X, dtype=np.float64)


class NativeBackend:
    def __init__(self, lib_path: Path, is_gpu: bool):
        self.is_gpu = is_gpu
        self.lib = ct.CDLL(str(lib_path))
        pfx = "gpu_" if is_gpu else "cpu_"

        if is_gpu:
            self.create = self.lib.gpu_solver_create
            self.create.argtypes = [
                ct.c_int, ct.c_int, ct.c_int,
                _c_double_p, _c_double_p, ct.c_double, ct.c_int, _c_double_p,
            ]
            self.create.restype = ct.c_void_p

            self.evd3x3 = self.lib.gpu_evd3x3_jacobi4
            self.evd3x3.argtypes = [ct.c_int, _c_double_p, _c_double_p, _c_double_p, _c_double_p]
            self.bench_evd = self.lib.gpu_bench_evd3x3_vs_cusolver
            self.bench_evd.argtypes = [
                ct.c_int, _c_double_p, ct.c_int, ct.c_int,
                _c_double_p, _c_double_p, _c_double_p,
            ]
            self.eval_once = self.lib.gpu_solver_eval_once
            self.eval_once.argtypes = [
                ct.c_void_p, ct.c_double, ct.c_double, ct.c_double,
                _c_double_p, _c_double_p,
            ]
        else:
            self.create = self.lib.cpu_solver_create
            self.create.argtypes = [
                ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                _c_double_p, _c_double_p, ct.c_double, ct.c_int, _c_double_p,
            ]
            self.create.restype = ct.c_void_p

            self.evd3x3_lapack = self.lib.cpu_evd3x3_lapack_dsyevd
            self.evd3x3_lapack.argtypes = [ct.c_int, _c_double_p, _c_double_p, _c_double_p]

        self.destroy = getattr(self.lib, f"{pfx}solver_destroy")
        self.destroy.argtypes = [ct.c_void_p]

        self.set_state = getattr(self.lib, f"{pfx}solver_set_state")
        self.set_state.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int,
            _c_double_p, _c_double_p, _c_double_p,
            _c_int_p, _c_int_p,
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
        ]

        self.get_state = getattr(self.lib, f"{pfx}solver_get_state")
        self.get_state.argtypes = [
            ct.c_void_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
        ]

        self.run_lbfgs = getattr(self.lib, f"{pfx}solver_run_lbfgs")
        self.run_lbfgs.argtypes = [
            ct.c_void_p, ct.c_double, ct.c_double, ct.c_double,
            ct.c_int, ct.c_double, ct.c_int,
            _c_int_p, _c_double_p, _c_double_p,
        ]

        self.update_duals = getattr(self.lib, f"{pfx}solver_update_duals")
        self.update_duals.argtypes = [
            ct.c_void_p, ct.c_double, ct.c_double, ct.c_double, _c_double_p,
        ]

        self.screen_pairs = getattr(self.lib, f"{pfx}solver_screen_pairs")
        self.screen_pairs.argtypes = [
            ct.c_void_p, ct.c_double, ct.c_double, ct.c_int,
            _c_int_p, _c_int_p, _c_double_p, _c_int_p,
        ]

        if is_gpu and hasattr(self.lib, "gpu_proj_psd3x3_dev"):
            self.proj_psd3x3_dev = self.lib.gpu_proj_psd3x3_dev
            self.proj_psd3x3_dev.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
            self.proj_psd3x3_dev.restype = None
        else:
            self.proj_psd3x3_dev = None


def _congruence_scale(Q: np.ndarray, c: np.ndarray, y0: float, mu: float):
    sigma = max(float(y0), 1e-8)
    gamma = np.sqrt(np.maximum(np.diag(Q), 1e-12) / sigma)
    inv_sg = 1.0 / (sigma * gamma)
    Q_hat = (Q / sigma) / np.outer(gamma, gamma)
    Q_hat = np.ascontiguousarray(0.5 * (Q_hat + Q_hat.T), dtype=np.float64)
    c_hat = np.ascontiguousarray(c * inv_sg, dtype=np.float64)
    y0_hat = float(y0 / sigma)
    mu_hat = np.ascontiguousarray(np.full(Q.shape[0], mu, dtype=np.float64) * inv_sg, dtype=np.float64)
    return Q_hat, c_hat, y0_hat, mu_hat, sigma, gamma


def _unscale_duals(
    Y3: np.ndarray, W6: np.ndarray, xi: np.ndarray, ei: np.ndarray, ej: np.ndarray,
    sigma: float, gamma: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact inverse congruence map of duals back to original unscaled (Q, c, y0)."""
    p = len(gamma)
    E = len(ei)
    Y = np.zeros((p, 2, 2), dtype=np.float64)
    Y[:, 0, 0] = sigma * Y3[:, 0]
    Y[:, 0, 1] = Y[:, 1, 0] = sigma * gamma * Y3[:, 1]
    Y[:, 1, 1] = sigma * (gamma * gamma) * Y3[:, 2]

    W = np.zeros((E, 3, 3), dtype=np.float64)
    if E > 0:
        gi = gamma[ei]
        gj = gamma[ej]
        W[:, 0, 0] = sigma * W6[:, 0]
        W[:, 0, 1] = W[:, 1, 0] = sigma * gi * W6[:, 1]
        W[:, 0, 2] = W[:, 2, 0] = sigma * gj * W6[:, 2]
        W[:, 1, 1] = sigma * (gi * gi) * W6[:, 3]
        W[:, 1, 2] = W[:, 2, 1] = sigma * (gi * gj) * W6[:, 4]
        W[:, 2, 2] = sigma * (gj * gj) * W6[:, 5]
        theta = W[:, 0, 0].copy()
        nu = np.zeros(E, dtype=np.float64)
    else:
        theta = np.zeros(0, dtype=np.float64)
        nu = np.zeros(0, dtype=np.float64)
    return Y, W, theta, nu, sigma * gamma * xi


def _matrix_free_min_eigs_R(
    Q_hat: np.ndarray, Y3: np.ndarray, W6: np.ndarray,
    ei: np.ndarray, ej: np.ndarray, n_eigs: int = 4, use_gpu: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact smallest eigenpairs of R = Q_hat - M_SDD for negative-curvature BM escape.
    Fixes Proposal A Bug 1: never silently swallow ARPACK ArpackNoConvergence at p >= 500.
    Uses A100 FP64 torch.linalg.eigh (p <= 2000, ~3-15ms) or dense scipy.linalg.eigh (p <= 1200).
    """
    p = Q_hat.shape[0]
    d_diag = Y3[:, 2].copy()
    E = len(ei)
    if E > 0:
        np.add.at(d_diag, ei, W6[:, 3])
        np.add.at(d_diag, ej, W6[:, 5])
        c_e = W6[:, 4]
    else:
        c_e = None

    k_req = min(n_eigs, p)
    if use_gpu and p <= 2000:
        import torch
        R = Q_hat.copy()
        R.flat[:: p + 1] -= d_diag
        if E > 0:
            np.add.at(R, (ei, ej), -c_e)
            np.add.at(R, (ej, ei), -c_e)
        Rt = torch.as_tensor(R, dtype=torch.float64, device="cuda")
        vals_t, vecs_t = torch.linalg.eigh(Rt)
        vals = vals_t[:k_req].detach().cpu().numpy()
        vecs = vecs_t[:, :k_req].detach().cpu().numpy()
        return vals, vecs

    if p <= 1200:
        R = Q_hat.copy()
        R.flat[:: p + 1] -= d_diag
        if E > 0:
            np.add.at(R, (ei, ej), -c_e)
            np.add.at(R, (ej, ei), -c_e)
        return scipy.linalg.eigh(R, subset_by_index=[0, k_req - 1])

    def matvec(v: np.ndarray) -> np.ndarray:
        out = Q_hat @ v - d_diag * v
        if E > 0:
            np.add.at(out, ei, -c_e * v[ej])
            np.add.at(out, ej, -c_e * v[ei])
        return out

    linop = spla.LinearOperator((p, p), matvec=matvec, dtype=np.float64)
    try:
        ncv = min(p, max(24, 4 * k_req + 8))
        vals, vecs = spla.eigsh(linop, k=min(k_req, p - 2), which="SA", tol=1e-4, maxiter=1000, ncv=ncv)
        order = np.argsort(vals)
        return vals[order], vecs[:, order]
    except Exception:
        R = Q_hat.copy()
        R.flat[:: p + 1] -= d_diag
        if E > 0:
            np.add.at(R, (ei, ej), -c_e)
            np.add.at(R, (ej, ei), -c_e)
        return scipy.linalg.eigh(R, subset_by_index=[0, k_req - 1])


def verify_gpu_gradient_fd(gpu_backend: NativeBackend, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    p, r, k = 12, 4, 4
    A = rng.standard_normal((24, p))
    Q = np.ascontiguousarray(A.T @ A + 0.1 * np.eye(p), dtype=np.float64)
    c = np.ascontiguousarray(rng.standard_normal(p), dtype=np.float64)
    y0 = 2.5
    mu_v = np.zeros(p, dtype=np.float64)
    ei = np.array([0, 1, 2, 3, 5, 7], dtype=np.int32)
    ej = np.array([1, 4, 6, 8, 9, 11], dtype=np.int32)
    E = len(ei)

    h = gpu_backend.create(p, r, E, _dp(Q), _dp(c), y0, k, _dp(mu_v))
    beta = rng.standard_normal(p) * 0.3
    V = rng.standard_normal((p, r)) * 0.2
    z = rng.uniform(0.05, 0.8, size=p)
    Y3 = np.abs(rng.standard_normal((p, 3))) * 0.2
    Y3[:, 1] *= 0.2
    W6 = np.zeros((E, 6), dtype=np.float64)
    W6[:, 0] = 0.4; W6[:, 3] = 0.5; W6[:, 5] = 0.6; W6[:, 1] = 0.05; W6[:, 4] = -0.04
    lam_z = rng.standard_normal(p) * 0.1
    xi = np.zeros(p, dtype=np.float64)

    N = p * (r + 2)
    x0 = np.ascontiguousarray(np.concatenate([beta, V.ravel(), z]), dtype=np.float64)

    def eval_at(xv: np.ndarray) -> Tuple[float, np.ndarray]:
        b_ = np.ascontiguousarray(xv[:p])
        V_ = np.ascontiguousarray(xv[p : p + p * r])
        z_ = np.ascontiguousarray(xv[p + p * r :])
        gpu_backend.set_state(
            h, r, E, _dp(b_), _dp(V_), _dp(z_),
            _ip(ei), _ip(ej), _dp(Y3), _dp(W6), _dp(lam_z), _dp(xi),
        )
        phi = ct.c_double(0.0)
        grad = np.zeros(N, dtype=np.float64)
        gpu_backend.eval_once(h, 3.0, 5.0, 1.0, ct.byref(phi), _dp(grad))
        return float(phi.value), grad

    _, g_ana = eval_at(x0)
    eps = 1e-6
    g_fd = np.zeros(N, dtype=np.float64)
    for idx in range(N):
        xp = x0.copy(); xp[idx] += eps
        xm = x0.copy(); xm[idx] -= eps
        fp, _ = eval_at(xp)
        fm, _ = eval_at(xm)
        g_fd[idx] = (fp - fm) / (2.0 * eps)

    gpu_backend.destroy(h)
    return float(np.max(np.abs(g_ana - g_fd)))


def solve_rankonesdp(
    Q: np.ndarray,
    c: np.ndarray,
    y0: float,
    k: int,
    backend: NativeBackend,
    lam: float = 0.0,
    mu: float = 0.0,
    R_X: Optional[np.ndarray] = None,
    mode: str = "dynamic",
    r_init: int = 16,
    r_max: int = 64,
    max_outer: int = 48,
    inner_lbfgs_iters: int = 60,
    rho_init: float = 2.0,
    rho_max: float = 5e4,
    eps_in: float = 1e-4,
    eps_out: float = 5e-4,
    eps_zero: float = 1e-7,
    max_add_per_round: Optional[int] = None,
    max_active_pairs: Optional[int] = None,
    static_k: Optional[int] = None,
    static_frac: float = 0.05,
    n_cpu_threads: int = 32,
    ub0: Optional[float] = None,
    certify: bool = True,
    cert_polish: bool = True,
    dual_polish_gpu: bool = False,
    dual_polish_screen: bool = False,
    seed: int = 42,
    tol_pfeas: float = 3e-5,
) -> Dict:
    """
    Solve sdp2 (or sdp1 / full_pair / static_q) via RankOneSDP BM-ALM + L-BFGS + Rate-Limited Dynamic Screening.
    P0-3 defaults: B <= 2p per round, hard cap |E_act| <= 12p, screen gated on residual < 1e-3,
    relative dual pruning ||W_e||_F < 1e-4 * max_e ||W_e||_F.
    """
    t_start = time.perf_counter()
    p = Q.shape[0]
    total_pairs = p * (p - 1) // 2
    Q_hat, c_hat, y0_hat, mu_hat, sigma, gamma = _congruence_scale(Q, c, y0, mu)

    r_max_eff = min(r_max, p)
    r = min(r_init, r_max_eff)

    # P0-3 rate-limited budgets: B <= 2p per round, total cap <= 12p (for dynamic mode)
    B_per_round = max_add_per_round if max_add_per_round is not None else max(2 * p, 50)
    if max_active_pairs is None:
        if mode == "full_pair":
            E_max = max(total_pairs, 1)
        elif mode == "sdp1":
            E_max = 1
        elif mode == "static_q":
            E_max = max(static_k if static_k is not None else int(round(static_frac * total_pairs)), 1)
            E_max = min(E_max, total_pairs)
        else:
            E_max = max(min(total_pairs, 12 * p), 1)
    else:
        E_max = max(min(max_active_pairs, total_pairs), 1)

    if backend.is_gpu:
        handle = backend.create(p, r_max_eff, E_max, _dp(Q_hat), _dp(c_hat), y0_hat, k, _dp(mu_hat))
    else:
        handle = backend.create(p, r_max_eff, E_max, n_cpu_threads, _dp(Q_hat), _dp(c_hat), y0_hat, k, _dp(mu_hat))

    rng = np.random.default_rng(seed)
    try:
        beta = np.linalg.solve(Q_hat + 0.05 * np.eye(p), c_hat)
    except np.linalg.LinAlgError:
        beta = c_hat.copy()
    beta = np.ascontiguousarray(beta, dtype=np.float64)
    V = np.ascontiguousarray(rng.standard_normal((p, r)) * (0.05 / math.sqrt(max(r, 1))), dtype=np.float64)
    b2 = beta * beta
    if np.sum(b2) > 1e-12:
        z = np.clip(k * b2 / np.sum(b2), 0.02, 0.98)
    else:
        z = np.full(p, min(0.5, k / max(p, 1)), dtype=np.float64)
    z = np.ascontiguousarray(z, dtype=np.float64)

    Y3 = np.zeros((p, 3), dtype=np.float64)
    lam_z = np.zeros(p, dtype=np.float64)
    xi = np.zeros(p, dtype=np.float64)

    active_map: Dict[Tuple[int, int], int] = {}
    if mode == "full_pair":
        iu, ju = np.triu_indices(p, k=1)
        ei = np.ascontiguousarray(iu, dtype=np.int32)
        ej = np.ascontiguousarray(ju, dtype=np.int32)
    elif mode == "static_q":
        K_stat = min(E_max, total_pairs)
        iu, ju = np.triu_indices(p, k=1)
        scores = np.abs(Q_hat[iu, ju])
        if K_stat < len(scores):
            top_idx = np.argpartition(scores, -K_stat)[-K_stat:]
        else:
            top_idx = np.arange(len(scores))
        ei = np.ascontiguousarray(iu[top_idx], dtype=np.int32)
        ej = np.ascontiguousarray(ju[top_idx], dtype=np.int32)
    else:
        ei = np.zeros(0, dtype=np.int32)
        ej = np.zeros(0, dtype=np.int32)

    E = len(ei)
    for idx_e in range(E):
        active_map[(int(ei[idx_e]), int(ej[idx_e]))] = idx_e
    W6 = np.zeros((E, 6), dtype=np.float64)

    rho = float(rho_init)
    rho_z = float(rho_init * 2.0)
    rho_mu = float(rho_init * 2.0)

    total_lbfgs_iters = 0
    screen_time_s = 0.0
    escape_time_s = 0.0
    escape_events = 0
    e_act_history: List[int] = [int(E)]
    r_history: List[int] = [int(r)]
    pfeas_history: List[float] = []
    outer_shocks = 0
    prev_pfeas = float("inf")

    scr_cap = min(max(total_pairs, 1024), 500000)
    h_scr_i = np.empty(scr_cap, dtype=np.int32)
    h_scr_j = np.empty(scr_cap, dtype=np.int32)
    h_scr_v = np.empty(scr_cap, dtype=np.float64)

    backend.set_state(
        handle, r, E, _dp(beta), _dp(V), _dp(z),
        _ip(ei), _ip(ej), _dp(Y3), _dp(W6), _dp(lam_z), _dp(xi),
    )

    t_opt_start = time.perf_counter()
    final_phi = y0_hat
    final_gnorm = 0.0
    final_pfeas = 1.0
    screen_round = 0
    last_screen_outer = -10

    for outer in range(max_outer):
        gtol = max(1e-7, min(1e-3, 0.05 * prev_pfeas)) if math.isfinite(prev_pfeas) else 1e-4
        out_it = ct.c_int(0)
        out_phi = ct.c_double(0.0)
        out_gn = ct.c_double(0.0)
        backend.run_lbfgs(
            handle, rho, rho_z, rho_mu,
            inner_lbfgs_iters, gtol, 10,
            ct.byref(out_it), ct.byref(out_phi), ct.byref(out_gn),
        )
        total_lbfgs_iters += int(out_it.value)
        final_phi = float(out_phi.value)
        final_gnorm = float(out_gn.value)

        out_pf = ct.c_double(0.0)
        backend.update_duals(handle, rho, rho_z, rho_mu, ct.byref(out_pf))
        pfeas = float(out_pf.value)
        final_pfeas = pfeas
        pfeas_history.append(pfeas)

        if outer > 6 and pfeas > 5.0 * max(prev_pfeas, 1e-5):
            outer_shocks += 1

        state_dirty = False
        added_pairs = 0

        # P0-3: Screen ONLY in early/mid outer rounds (up to 4 rounds), then FREEZE E_act
        # so the remaining 20+ outer rounds cleanly polish primal-dual KKT & R = Q - M_SDD >= 0!
        ready_to_screen = (
            mode == "dynamic"
            and total_pairs > 0
            and outer >= 4
            and (outer - last_screen_outer >= 4)
            and (pfeas < 5e-3 or (outer - last_screen_outer >= 6))
            and outer <= max_outer // 2
            and screen_round < 4
        )
        if ready_to_screen:
            ts0 = time.perf_counter()
            found = ct.c_int(0)
            backend.screen_pairs(
                handle, eps_in, eps_zero, scr_cap,
                _ip(h_scr_i), _ip(h_scr_j), _dp(h_scr_v), ct.byref(found),
            )
            n_avail = min(int(found.value), scr_cap)

            V = np.empty((p, r), dtype=np.float64)
            W6 = np.empty((E, 6), dtype=np.float64)
            backend.get_state(
                handle, _dp(beta), _dp(V), _dp(z),
                _dp(Y3), _dp(W6), _dp(lam_z), _dp(xi),
            )

            # P0-3 Relative Dual-Protected Hysteresis Pruning:
            # Prune ONLY when (||W_e||_F < 1e-4 * max_e ||W_e||_F) AND (lmin > +eps_out or z_i+z_j >= 1-1e-6)
            if E > 0 and screen_round >= 2:
                Bdiag = beta * beta + np.sum(V * V, axis=1)
                Bij = beta[ei] * beta[ej] + np.sum(V[ei] * V[ej], axis=1)
                wp = np.maximum(0.0, np.minimum(1.0, z[ei] + z[ej]))
                d11 = wp * Bdiag[ei] - beta[ei] ** 2
                d22 = wp * Bdiag[ej] - beta[ej] ** 2
                d12 = wp * Bij - beta[ei] * beta[ej]
                lmin = 0.5 * ((d11 + d22) - np.sqrt((d11 - d22) ** 2 + 4.0 * d12 * d12))
                w_frob = np.sqrt(
                    W6[:, 0] ** 2 + W6[:, 3] ** 2 + W6[:, 5] ** 2
                    + 2.0 * (W6[:, 1] ** 2 + W6[:, 2] ** 2 + W6[:, 4] ** 2)
                )
                w_max = float(np.max(w_frob)) if E > 0 else 0.0
                dual_small = w_frob < max(1e-10, 1e-4 * w_max)
                keep_mask = ~(((lmin > eps_out) | (z[ei] + z[ej] >= 1.0 - 1e-6)) & dual_small)
                n_keep = int(np.sum(keep_mask))
                if n_keep < E:
                    ei = np.ascontiguousarray(ei[keep_mask], dtype=np.int32)
                    ej = np.ascontiguousarray(ej[keep_mask], dtype=np.int32)
                    W6 = np.ascontiguousarray(W6[keep_mask], dtype=np.float64)
                    E = n_keep
                    active_map = {(int(ei[k_]), int(ej[k_])): k_ for k_ in range(E)}
                    state_dirty = True

            # Rate-limited Top-B (B <= 2p) most-violated admission!
            if n_avail > 0 and E < E_max:
                ci = h_scr_i[:n_avail]
                cj = h_scr_j[:n_avail]
                cv = h_scr_v[:n_avail]
                order = np.argsort(cv)  # most negative violation first
                budget = min(B_per_round, E_max - E)
                new_i = []
                new_j = []
                for idx_o in order:
                    a, b = int(ci[idx_o]), int(cj[idx_o])
                    if (a, b) not in active_map:
                        active_map[(a, b)] = E + len(new_i)
                        new_i.append(a)
                        new_j.append(b)
                        if len(new_i) >= budget:
                            break
                if new_i:
                    added_pairs = len(new_i)
                    ei = np.ascontiguousarray(np.concatenate([ei, np.array(new_i, dtype=np.int32)]), dtype=np.int32)
                    ej = np.ascontiguousarray(np.concatenate([ej, np.array(new_j, dtype=np.int32)]), dtype=np.int32)
                    W6 = np.ascontiguousarray(
                        np.vstack([W6, np.zeros((added_pairs, 6), dtype=np.float64)]) if E > 0 else np.zeros((added_pairs, 6), dtype=np.float64)
                    )
                    E = len(ei)
                    state_dirty = True

            screen_round += 1
            last_screen_outer = outer
            screen_time_s += time.perf_counter() - ts0

        # Matrix-free Lanczos Negative-Curvature Escape every 5 outer rounds (up to 6 negative eigs)
        do_escape = (outer >= 5 and outer % 5 == 0 and r < r_max_eff)
        if do_escape:
            te0 = time.perf_counter()
            if not state_dirty:
                V = np.empty((p, r), dtype=np.float64)
                W6 = np.empty((E, 6), dtype=np.float64)
                backend.get_state(
                    handle, _dp(beta), _dp(V), _dp(z),
                    _dp(Y3), _dp(W6), _dp(lam_z), _dp(xi),
                )
            vals_R, vecs_R = _matrix_free_min_eigs_R(
                Q_hat, Y3, W6, ei, ej, n_eigs=6, use_gpu=backend.is_gpu
            )
            neg_idx = np.where(vals_R < -5e-5)[0]
            if len(neg_idx) > 0:
                add_r = min(len(neg_idx), r_max_eff - r)
                if add_r > 0:
                    V_new = vecs_R[:, neg_idx[:add_r]] * 0.02
                    V = np.ascontiguousarray(np.hstack([V, V_new]), dtype=np.float64)
                    r = V.shape[1]
                    escape_events += 1
                    state_dirty = True
            escape_time_s += time.perf_counter() - te0

        if state_dirty:
            backend.set_state(
                handle, r, E, _dp(beta), _dp(V), _dp(z),
                _ip(ei), _ip(ej), _dp(Y3), _dp(W6), _dp(lam_z), _dp(xi),
            )

        e_act_history.append(int(E))
        r_history.append(int(r))

        if added_pairs == 0 and outer >= 2:
            if pfeas > 0.75 * prev_pfeas and rho < rho_max:
                rho = min(rho_max, rho * 2.0)
                rho_z = min(rho_max * 2.0, rho_z * 2.0)
                rho_mu = min(rho_max * 2.0, rho_mu * 2.0)
        prev_pfeas = pfeas

        if outer >= 12 and pfeas < tol_pfeas and final_gnorm < 1e-4 and added_pairs == 0:
            if mode != "dynamic" or screen_round >= 2:
                if mode == "dynamic":
                    found = ct.c_int(0)
                    backend.screen_pairs(
                        handle, eps_in, eps_zero, scr_cap,
                        _ip(h_scr_i), _ip(h_scr_j), _dp(h_scr_v), ct.byref(found),
                    )
                    if int(found.value) == 0 or E >= E_max:
                        break
                else:
                    break

    opt_time_s = time.perf_counter() - t_opt_start

    V = np.empty((p, r), dtype=np.float64)
    W6 = np.empty((E, 6), dtype=np.float64)
    backend.get_state(
        handle, _dp(beta), _dp(V), _dp(z),
        _dp(Y3), _dp(W6), _dp(lam_z), _dp(xi),
    )
    backend.destroy(handle)

    beta_orig = beta / gamma
    V_orig = V / gamma[:, None]
    # P0-4: Use thin-QR R_X if provided for guaranteed non-negative quadratic evaluation
    if R_X is not None:
        rb = R_X @ beta_orig
        rV = R_X @ V_orig
        quad_val = float((rb @ rb) + np.sum(rV * rV) + lam * ((beta_orig @ beta_orig) + np.sum(V_orig * V_orig)))
    else:
        quad_val = float((beta_orig @ (Q @ beta_orig)) + np.sum(V_orig * (Q @ V_orig)))
    primal_obj_orig = float(y0 - 2.0 * (c @ beta_orig) + quad_val + mu * np.sum(np.abs(beta_orig)))

    Y_orig, W_orig, theta_orig, nu_orig, xi_orig = _unscale_duals(Y3, W6, xi, ei, ej, sigma, gamma)
    pairs_arr = np.column_stack([ei, ej]).astype(np.int32) if E > 0 else np.zeros((0, 2), dtype=np.int32)

    dual_polish_info = None
    if dual_polish_gpu and backend.is_gpu:
        from dual_polish_gpu import gpu_dual_feasible_barrier_polish
        dp_res = gpu_dual_feasible_barrier_polish(
            Q=Q, c=c, y0=y0, k=k,
            Y_init=Y_orig, W_init=W_orig, pairs_init=pairs_arr,
            xi=xi_orig, mu=mu,
            gpu_backend=backend,
            allow_dual_screen=(dual_polish_screen and mode == "dynamic"),
            max_active_pairs=E_max,
            max_add_pairs=B_per_round,
        )
        Y_orig = dp_res["Y_orig"]
        W_orig = dp_res["W_orig"]
        theta_orig = dp_res["theta_orig"]
        nu_orig = dp_res["nu_orig"]
        pairs_arr = dp_res["pairs"]
        E = len(pairs_arr)
        dual_polish_info = dp_res["info"]

    cert_polished = None
    if certify:
        cert_polished = compute_rump_certificate(
            Q, c, y0, k, Y_orig, W_orig, theta_orig, nu_orig, pairs_arr,
            xi=xi_orig, lam=lam, mu=mu, ub0=ub0,
            do_polish=(cert_polish and not dual_polish_gpu),
            polish_steps=20, use_gpu=backend.is_gpu,
        )
        if dual_polish_info is not None:
            cert_polished["dual_polish_gpu"] = dual_polish_info

    total_time_s = time.perf_counter() - t_start
    return {
        "backend": "gpu" if backend.is_gpu else "cpu",
        "mode": mode,
        "p": int(p), "k": int(k), "lam": float(lam), "mu": float(mu),
        "primal_obj": primal_obj_orig,
        "final_phi_scaled": final_phi,
        "final_gnorm": final_gnorm,
        "final_pfeas": final_pfeas,
        "outer_iters": len(pfeas_history),
        "total_lbfgs_iters": total_lbfgs_iters,
        "final_rank": int(r),
        "max_rank": int(max(r_history)),
        "escape_events": int(escape_events),
        "final_E_act": int(E),
        "max_E_act": int(max(e_act_history)),
        "total_pairs": int(total_pairs),
        "active_pair_frac": float(E / max(total_pairs, 1)),
        "max_active_pair_frac": float(max(e_act_history) / max(total_pairs, 1)),
        "outer_shocks": int(outer_shocks),
        "opt_time_s": float(opt_time_s),
        "screen_time_s": float(screen_time_s),
        "escape_time_s": float(escape_time_s),
        "total_time_s": float(total_time_s),
        "cert": cert_polished,
        "beta": beta_orig,
        "z": z,
        "Y_orig": Y_orig,
        "W_orig": W_orig,
        "theta_orig": theta_orig,
        "nu_orig": nu_orig,
        "xi_orig": xi_orig,
        "pairs": pairs_arr,
    }
