#!/usr/bin/env python3
"""
GPU Dual-Feasible Log-Det Barrier Spectral Projected Gradient (BB-SPG) Polish
for AR107-10 RankOneSDP (Proposal A).

Directly maximizes the exact concave sdp2 dual in native IEEE-754 FP64 on A100:
    max_{Y_i >= 0, W_e >= 0, R(Y,W) > 0}
        y0 - q^T R^{-1} q - sum_{r=1}^k g_{(r)}
by minimizing the strictly convex smooth barrier surrogate:
    Phi_{mu_bar, tau}(Y, W) = q^T R^{-1} q + h_{k,tau}(g) - mu_bar * logdet(R),
where:
    R = Q - M_SDD(Y, W) > 0          (enforced at EVERY step via FP64 Cholesky line search!)
    q = (c - 0.5*xi) + r_tot(Y, W)   (Audit #84 P0-1 verified '+' sign)
    g_i = s_i + sum_{e ni i} t_e     (Audit #84 P0-3 kink-free T_ij(z_i+z_j) >= 0)
    h_{k,tau}(g) = max_{z in Delta_k} (g^T z - (tau/2)||z||_2^2)

Key properties:
  1. 100% strictly dual-feasible iterates: Y_i in S_+^2, W_e in S_+^3, R = Q - M_SDD > 0.
  2. Exact Frobenius-metric gradient is literally the primal conic tuple:
       G_{Y_i} = [[z_i, x_i], [x_i, b_ii]],   G_{W_e} = [[z_i+z_j, x_i, x_j], [x_i, b_ii, b_ij], [x_j, b_ij, b_jj]],
     where x = R^{-1} q and B_bar = x x^T + mu_bar R^{-1}.
  3. Uses our verified 3.59e-15 branchless 4-sweep FP64 Cyclic Jacobi GPU kernel for
     3x3 PSD projection when gpu_backend.proj_psd3x3_dev is available (zero host copies).
  4. Isotropic cone preconditioning omega = 1/sqrt(k) equalizes curvature across (0,0), (0,1:), (1:,1:).
  5. Optional zero-shock dual-interior active-pair screening (for dynamic mode only, strictly
     within |E_act| <= 12p cap): newly added pairs start at W_e = 0 so R > 0 and D are unchanged.
  6. Final output is still verified by Theorem 1 IEEE-754 FP64 Rump (2006) Cholesky certifier!
"""
from __future__ import annotations

import ctypes as ct
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def _proj_psd2x2_gpu(Y3: torch.Tensor) -> torch.Tensor:
    """Exact closed-form batched 2x2 symmetric PSD projection in FP64 on GPU."""
    # Y3: (p, 3) storing [y00, y01, y11]
    a = Y3[:, 0]
    b = Y3[:, 1]
    d = Y3[:, 2]
    tr = a + d
    diff = a - d
    disc = torch.sqrt(diff * diff + 4.0 * b * b)
    l0 = 0.5 * (tr - disc)
    l1 = 0.5 * (tr + disc)

    # Case 1: l0 >= 0 -> unchanged
    # Case 2: l1 <= 0 -> zero
    # Case 3: l0 < 0 < l1 -> l1 * v1 v1^T
    # Numerically stable top eigenvector v1
    pos_diff = diff >= 0.0
    vx = torch.where(pos_diff, 0.5 * (diff + disc), b)
    vy = torch.where(pos_diff, b, 0.5 * (-diff + disc))
    nrm2 = vx * vx + vy * vy
    # Fallback when b == 0 and a == d (or nrm2 == 0)
    deg = nrm2 <= 1e-300
    vx = torch.where(deg, torch.where(a >= d, torch.ones_like(a), torch.zeros_like(a)), vx)
    vy = torch.where(deg, torch.where(a >= d, torch.zeros_like(a), torch.ones_like(a)), vy)
    inv_nrm = torch.rsqrt(torch.clamp(vx * vx + vy * vy, min=1e-300))
    vx = vx * inv_nrm
    vy = vy * inv_nrm

    p00 = l1 * vx * vx
    p01 = l1 * vx * vy
    p11 = l1 * vy * vy

    zero = torch.zeros_like(a)
    o00 = torch.where(l0 >= 0.0, a, torch.where(l1 <= 0.0, zero, p00))
    o01 = torch.where(l0 >= 0.0, b, torch.where(l1 <= 0.0, zero, p01))
    o11 = torch.where(l0 >= 0.0, d, torch.where(l1 <= 0.0, zero, p11))
    return torch.stack([o00, o01, o11], dim=1)


def _proj_psd3x3_gpu(W6: torch.Tensor, gpu_backend=None) -> torch.Tensor:
    """Batched 3x3 symmetric PSD projection in FP64 on GPU."""
    E = W6.shape[0]
    if E == 0:
        return W6.clone()
    W6c = W6.contiguous()
    if gpu_backend is not None and getattr(gpu_backend, "proj_psd3x3_dev", None) is not None:
        out = torch.empty_like(W6c)
        gpu_backend.proj_psd3x3_dev(int(E), ct.c_void_p(W6c.data_ptr()), ct.c_void_p(out.data_ptr()))
        return out
    # Fallback: exact FP64 torch.linalg.eigh on (E, 3, 3)
    M = torch.empty((E, 3, 3), dtype=torch.float64, device=W6c.device)
    M[:, 0, 0] = W6c[:, 0]
    M[:, 0, 1] = M[:, 1, 0] = W6c[:, 1]
    M[:, 0, 2] = M[:, 2, 0] = W6c[:, 2]
    M[:, 1, 1] = W6c[:, 3]
    M[:, 1, 2] = M[:, 2, 1] = W6c[:, 4]
    M[:, 2, 2] = W6c[:, 5]
    vals, vecs = torch.linalg.eigh(M)
    vals = torch.clamp(vals, min=0.0)
    Mp = (vecs * vals.unsqueeze(1)) @ vecs.transpose(1, 2)
    return torch.stack([Mp[:, 0, 0], Mp[:, 0, 1], Mp[:, 0, 2], Mp[:, 1, 1], Mp[:, 1, 2], Mp[:, 2, 2]], dim=1)


def _smooth_topk_gpu(g: torch.Tensor, k: int, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Moreau-smoothed top-k sum:
        h_{k,tau}(g) = max_{z in [0,1]^p, sum(z) <= k} (g^T z - 0.5*tau*||z||^2)
    Returns (h_val_scalar_tensor, z_star (p,)).
    Gradient w.r.t. g is EXACTLY z_star by Danskin's theorem.
    """
    p = g.shape[0]
    inv_tau = 1.0 / tau
    z0 = torch.clamp(g * inv_tau, 0.0, 1.0)
    if k >= p or float(z0.sum().item()) <= float(k):
        z = z0
    else:
        lo = torch.zeros((), dtype=torch.float64, device=g.device)
        hi = torch.clamp(g.max(), min=0.0)
        # 52 bisection steps -> full IEEE-754 FP64 machine precision in scalar eta
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            s = torch.clamp((g - mid) * inv_tau, 0.0, 1.0).sum()
            cond = s > float(k)
            lo = torch.where(cond, mid, lo)
            hi = torch.where(cond, hi, mid)
        eta = 0.5 * (lo + hi)
        z = torch.clamp((g - eta) * inv_tau, 0.0, 1.0)
    h_val = (g * z).sum() - 0.5 * tau * (z * z).sum()
    return h_val, z


def _exact_topk_sum_gpu(g: torch.Tensor, k: int) -> float:
    p = g.shape[0]
    if k >= p:
        return float(torch.clamp(g, min=0.0).sum().item())
    # Note: z in [0,1]^p, sum(z) <= k -> sum of top-k positive entries of g
    vals, _ = torch.topk(torch.clamp(g, min=0.0), k)
    return float(vals.sum().item())


def _assemble_R_q_g(
    Q_t: torch.Tensor,
    c_t: torch.Tensor,
    Y_tilde: torch.Tensor,
    W_tilde: torch.Tensor,
    ei_t: torch.Tensor,
    ej_t: torch.Tensor,
    flat_ii: torch.Tensor,
    flat_jj: torch.Tensor,
    flat_ij: torch.Tensor,
    flat_ji: torch.Tensor,
    omega: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Assemble R = Q_hat - M_SDD, q = c_hat + r_tot, g = s + sum t_e
    from preconditioned variables Y_tilde, W_tilde where:
        Y = diag(omega, 1) Y_tilde diag(omega, 1)
        W = diag(omega, 1, 1) W_tilde diag(omega, 1, 1).
    """
    p = Q_t.shape[0]
    w2 = omega * omega
    s_y = w2 * Y_tilde[:, 0]
    r_y = omega * Y_tilde[:, 1]
    d_y = Y_tilde[:, 2]

    R = Q_t.clone()
    R.diagonal().sub_(d_y)
    q = c_t + r_y
    g = s_y.clone()

    if W_tilde.shape[0] > 0:
        t_w = w2 * W_tilde[:, 0]
        a_w = omega * W_tilde[:, 1]
        g_w = omega * W_tilde[:, 2]
        d1_w = W_tilde[:, 3]
        b_w = W_tilde[:, 4]
        d2_w = W_tilde[:, 5]

        R_flat = R.view(-1)
        R_flat.scatter_add_(0, flat_ii, -d1_w)
        R_flat.scatter_add_(0, flat_jj, -d2_w)
        R_flat.scatter_add_(0, flat_ij, -b_w)
        R_flat.scatter_add_(0, flat_ji, -b_w)

        q.scatter_add_(0, ei_t, a_w)
        q.scatter_add_(0, ej_t, g_w)
        g.scatter_add_(0, ei_t, t_w)
        g.scatter_add_(0, ej_t, t_w)

    return R, q, g


def _eval_barrier_and_grad(
    Q_t: torch.Tensor,
    c_t: torch.Tensor,
    y0_hat: float,
    k: int,
    Y_tilde: torch.Tensor,
    W_tilde: torch.Tensor,
    ei_t: torch.Tensor,
    ej_t: torch.Tensor,
    flat_ii: torch.Tensor,
    flat_jj: torch.Tensor,
    flat_ij: torch.Tensor,
    flat_ji: torch.Tensor,
    omega: float,
    mu_bar: float,
    tau: float,
    need_grad: bool = True,
):
    """
    Evaluate Phi(Y_tilde, W_tilde) = q^T R^{-1} q + h_{k,tau}(g) - mu_bar * logdet(R)
    and optionally its EXACT Frobenius-metric gradient (GY_tilde, GW_tilde).
    Returns: (feasible, phi_val, exact_dual_D, GY, GW, x, P, z, cache_L_ysol).
    """
    R, q, g = _assemble_R_q_g(
        Q_t, c_t, Y_tilde, W_tilde, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji, omega
    )
    L, info = torch.linalg.cholesky_ex(R)
    if int(info.item()) != 0:
        return False, float("inf"), -float("inf"), None, None, None, None, None, None

    # Solve L y = q
    y_sol = torch.linalg.solve_triangular(L, q.unsqueeze(1), upper=False)
    quad = float((y_sol * y_sol).sum().item())
    if not math.isfinite(quad):
        return False, float("inf"), -float("inf"), None, None, None, None, None, None

    logdet_R = 2.0 * float(torch.log(torch.clamp(L.diagonal(), min=1e-300)).sum().item())
    h_val_t, z = _smooth_topk_gpu(g, k, tau)
    phi_val = quad + float(h_val_t.item()) - mu_bar * logdet_R

    # Exact unsmoothed feasible dual bound D_exact = y0_hat - q^T R^{-1} q - sum_{r=1}^k g_{(r)}
    exact_D = float(y0_hat - quad - _exact_topk_sum_gpu(g, k))

    if not need_grad:
        return True, phi_val, exact_D, None, None, None, None, z, (L, y_sol)

    GY, GW, x, P = _grad_from_cholesky(L, y_sol, z, ei_t, ej_t, W_tilde.shape[0], omega, mu_bar)
    return True, phi_val, exact_D, GY, GW, x, P, z, (L, y_sol)


def _grad_from_cholesky(
    L: torch.Tensor,
    y_sol: torch.Tensor,
    z: torch.Tensor,
    ei_t: torch.Tensor,
    ej_t: torch.Tensor,
    E: int,
    omega: float,
    mu_bar: float,
):
    x = torch.linalg.solve_triangular(L.T, y_sol, upper=True).squeeze(1)
    P = torch.cholesky_inverse(L, upper=False)

    w2 = omega * omega
    b_diag = x * x + mu_bar * P.diagonal()
    GY = torch.stack([w2 * z, omega * x, b_diag], dim=1)

    if E > 0:
        xi_v = x[ei_t]
        xj_v = x[ej_t]
        zi_v = z[ei_t]
        zj_v = z[ej_t]
        bii = b_diag[ei_t]
        bjj = b_diag[ej_t]
        bij = xi_v * xj_v + mu_bar * P[ei_t, ej_t]
        GW = torch.stack([
            w2 * (zi_v + zj_v),
            omega * xi_v,
            omega * xj_v,
            bii,
            bij,
            bjj,
        ], dim=1)
    else:
        GW = torch.empty((0, 6), dtype=torch.float64, device=L.device)
    return GY, GW, x, P


_FROB_W_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _frob_dot(A_Y: torch.Tensor, A_W: torch.Tensor, B_Y: torch.Tensor, B_W: torch.Tensor) -> float:
    """Exact Frobenius inner product on S^2^p x S^3^E packed vectors (cached device weights)."""
    dev = A_Y.device
    ws = _FROB_W_CACHE.get(dev)
    if ws is None:
        ws = (
            torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64, device=dev),
            torch.tensor([1.0, 2.0, 2.0, 1.0, 2.0, 1.0], dtype=torch.float64, device=dev),
        )
        _FROB_W_CACHE[dev] = ws
    wy, ww = ws
    acc = float(((A_Y * B_Y) * wy).sum().item())
    if A_W.shape[0] > 0:
        acc += float(((A_W * B_W) * ww).sum().item())
    return acc


def _tighten_s_t_gpu(Y3_hat: torch.Tensor, W6_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Analytically tighten s_i = r_i^2 / d_i and t_e = u_e^T A_e^{-1} u_e (with safe guard)
    to eliminate any wasted (0,0) slack while strictly preserving PSDness of Y_i, W_e!
    """
    Yt = Y3_hat.clone()
    d = Yt[:, 2]
    r = Yt[:, 1]
    ok_y = d > 1e-13
    s_min = torch.where(ok_y, (r * r) / torch.clamp(d, min=1e-13) * (1.0 + 1e-12) + 1e-15, Yt[:, 0])
    Yt[:, 0] = torch.minimum(Yt[:, 0], s_min)

    Wt = W6_hat.clone()
    if Wt.shape[0] > 0:
        a = Wt[:, 3]
        b = Wt[:, 4]
        c = Wt[:, 5]
        u0 = Wt[:, 1]
        u1 = Wt[:, 2]
        # 2x2 regularized inverse for A_e = [[a, b], [b, c]]
        det = a * c - b * b
        trA = a + c
        ok_w = (a > 1e-13) & (c > 1e-13) & (det > 1e-12 * trA * trA + 1e-26)
        det_s = torch.clamp(det, min=1e-30)
        t_min = (c * u0 * u0 - 2.0 * b * u0 * u1 + a * u1 * u1) / det_s
        t_min = t_min * (1.0 + 1e-11) + 1e-15
        Wt[:, 0] = torch.where(ok_w, torch.minimum(Wt[:, 0], t_min), Wt[:, 0])
    return Yt, Wt


def _dual_screen_pairs_gpu(
    x: torch.Tensor,
    P: torch.Tensor,
    z: torch.Tensor,
    mu_bar: float,
    existing_pairs: np.ndarray,
    max_add: int,
    max_total: int,
    eps_in: float = 1e-4,
) -> Tuple[np.ndarray, int]:
    """
    Zero-shock GPU Schur-complement screening directly from full-rank interior primal
    estimate B_bar = x x^T + mu_bar P and z = Proj_{Delta_k}(g/tau).
    """
    p = x.shape[0]
    E_cur = len(existing_pairs)
    budget = min(max_add, max_total - E_cur)
    if budget <= 0 or p < 2:
        return existing_pairs, 0

    B = torch.outer(x, x) + mu_bar * P
    Bdiag = B.diagonal()
    w = z.unsqueeze(1) + z.unsqueeze(0)  # (p, p)
    # Upper triangular mask with z_i + z_j < 1 - 1e-5
    iu, ju = torch.triu_indices(p, p, offset=1, device=x.device)
    wij = w[iu, ju]
    cand = wij < (1.0 - 1e-5)
    if not bool(cand.any().item()):
        return existing_pairs, 0
    ic = iu[cand]
    jc = ju[cand]
    wc = torch.clamp(wij[cand], min=0.0)
    d11 = wc * Bdiag[ic] - x[ic] * x[ic]
    d22 = wc * Bdiag[jc] - x[jc] * x[jc]
    d12 = wc * B[ic, jc] - x[ic] * x[jc]
    lmin = 0.5 * ((d11 + d22) - torch.sqrt((d11 - d22) ** 2 + 4.0 * d12 * d12))
    viol = lmin < -eps_in
    if not bool(viol.any().item()):
        return existing_pairs, 0

    iv = ic[viol]
    jv = jc[viol]
    lv = lmin[viol]
    # Take most negative violations (up to 4*budget to filter duplicates on CPU)
    k_pick = min(lv.shape[0], max(4 * budget, budget + E_cur))
    vals, idx = torch.topk(lv, k_pick, largest=False)
    iv_np = iv[idx].detach().cpu().numpy()
    jv_np = jv[idx].detach().cpu().numpy()

    exist_set = set((int(a), int(b)) for a, b in existing_pairs) if E_cur > 0 else set()
    new_list = []
    for a, b in zip(iv_np, jv_np):
        key = (int(a), int(b))
        if key not in exist_set:
            exist_set.add(key)
            new_list.append(key)
            if len(new_list) >= budget:
                break
    if not new_list:
        return existing_pairs, 0
    new_arr = np.array(new_list, dtype=np.int32)
    merged = np.vstack([existing_pairs, new_arr]) if E_cur > 0 else new_arr
    return merged, len(new_list)


def verify_dual_polish_grad_fd(gpu_backend=None, seed: int = 42) -> float:
    """
    Pre-flight finite-difference check of the exact Frobenius-metric gradient of
    Phi_{mu_bar, tau}(Y_tilde, W_tilde) on GPU in native IEEE-754 FP64.
    Must return max_err < 1e-8!
    """
    rng = np.random.default_rng(seed)
    p, k = 10, 4
    A = rng.standard_normal((20, p))
    Q = 0.5 * (A.T @ A + A.T @ A) / 20.0 + 0.5 * np.eye(p)
    c = rng.standard_normal(p) * 0.2
    pairs = np.array([[0, 1], [1, 3], [2, 5], [4, 7], [6, 9]], dtype=np.int32)
    E = len(pairs)
    omega = 1.0 / math.sqrt(k)
    mu_bar = 1e-2
    tau = 0.05

    Q_t = torch.as_tensor(Q, dtype=torch.float64, device="cuda")
    c_t = torch.as_tensor(c, dtype=torch.float64, device="cuda")
    ei_t = torch.as_tensor(pairs[:, 0], dtype=torch.long, device="cuda")
    ej_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device="cuda")
    flat_ii = ei_t * p + ei_t
    flat_jj = ej_t * p + ej_t
    flat_ij = ei_t * p + ej_t
    flat_ji = ej_t * p + ei_t

    # Strictly interior PSD test point
    Y_tilde = torch.zeros((p, 3), dtype=torch.float64, device="cuda")
    Y_tilde[:, 0] = 0.2 + 0.05 * torch.as_tensor(rng.random(p), dtype=torch.float64, device="cuda")
    Y_tilde[:, 1] = 0.02 * torch.as_tensor(rng.standard_normal(p), dtype=torch.float64, device="cuda")
    Y_tilde[:, 2] = 0.05 + 0.02 * torch.as_tensor(rng.random(p), dtype=torch.float64, device="cuda")

    W_tilde = torch.zeros((E, 6), dtype=torch.float64, device="cuda")
    W_tilde[:, 0] = 0.1
    W_tilde[:, 1] = 0.01
    W_tilde[:, 2] = -0.015
    W_tilde[:, 3] = 0.04
    W_tilde[:, 4] = 0.005
    W_tilde[:, 5] = 0.045

    ok, phi0, _, GY, GW, _, _, _, _ = _eval_barrier_and_grad(
        Q_t, c_t, 1.0, k, Y_tilde, W_tilde, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
        omega, mu_bar, tau, need_grad=True,
    )
    assert ok, "FD test point was not strictly feasible!"

    eps = 1e-6
    max_err = 0.0
    wy = [1.0, 2.0, 1.0]
    for i in range(p):
        for j in range(3):
            Yp = Y_tilde.clone(); Yp[i, j] += eps
            Ym = Y_tilde.clone(); Ym[i, j] -= eps
            okp, fp, *_ = _eval_barrier_and_grad(
                Q_t, c_t, 1.0, k, Yp, W_tilde, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
                omega, mu_bar, tau, need_grad=False,
            )
            okm, fm, *_ = _eval_barrier_and_grad(
                Q_t, c_t, 1.0, k, Ym, W_tilde, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
                omega, mu_bar, tau, need_grad=False,
            )
            assert okp and okm
            fd = (fp - fm) / (2.0 * eps)
            ana = float(GY[i, j].item()) * wy[j]
            max_err = max(max_err, abs(fd - ana))

    ww = [1.0, 2.0, 2.0, 1.0, 2.0, 1.0]
    for e in range(E):
        for j in range(6):
            Wp = W_tilde.clone(); Wp[e, j] += eps
            Wm = W_tilde.clone(); Wm[e, j] -= eps
            okp, fp, *_ = _eval_barrier_and_grad(
                Q_t, c_t, 1.0, k, Y_tilde, Wp, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
                omega, mu_bar, tau, need_grad=False,
            )
            okm, fm, *_ = _eval_barrier_and_grad(
                Q_t, c_t, 1.0, k, Y_tilde, Wm, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
                omega, mu_bar, tau, need_grad=False,
            )
            assert okp and okm
            fd = (fp - fm) / (2.0 * eps)
            ana = float(GW[e, j].item()) * ww[j]
            max_err = max(max_err, abs(fd - ana))

    return float(max_err)


def gpu_dual_feasible_barrier_polish(
    Q: np.ndarray,
    c: np.ndarray,
    y0: float,
    k: int,
    Y_init: np.ndarray,
    W_init: np.ndarray,
    pairs_init: np.ndarray,
    xi: Optional[np.ndarray] = None,
    mu: float = 0.0,
    gpu_backend=None,
    allow_dual_screen: bool = False,
    max_active_pairs: Optional[int] = None,
    max_add_pairs: Optional[int] = None,
    stages: Optional[Tuple[Tuple[float, float, int], ...]] = None,
) -> Dict:
    """
    GPU Dual-Feasible Log-Det Barrier BB-SPG Polish in native IEEE-754 FP64.
    Always stays strictly inside {Y_i >= 0, W_e >= 0, R = Q - M_SDD > 0}.
    Returns strictly feasible unscaled (Y_orig, W_orig, theta_orig, nu_orig, pairs, info)
    ready for Theorem 1 Rump (2006) FP64 Cholesky certification.
    """
    t0 = time.perf_counter()
    p = Q.shape[0]
    xi_c = np.zeros(p, dtype=np.float64) if xi is None else np.clip(np.asarray(xi, dtype=np.float64), -mu, mu)
    c_eff = np.ascontiguousarray(c - 0.5 * xi_c, dtype=np.float64)

    # Congruence scaling: diag(Q_hat) == 1, y0_hat == 1
    sigma = max(float(y0), 1e-8)
    gamma = np.sqrt(np.maximum(np.diag(Q), 1e-12) / sigma)
    inv_sg = 1.0 / (sigma * gamma)
    Q_hat = (Q / sigma) / np.outer(gamma, gamma)
    Q_hat = np.ascontiguousarray(0.5 * (Q_hat + Q_hat.T), dtype=np.float64)
    c_hat = np.ascontiguousarray(c_eff * inv_sg, dtype=np.float64)
    y0_hat = float(y0 / sigma)

    omega = 1.0 / math.sqrt(max(float(k), 1.0))
    inv_w = 1.0 / omega
    inv_w2 = inv_w * inv_w

    pairs = np.asarray(pairs_init, dtype=np.int32).reshape(-1, 2) if len(pairs_init) > 0 else np.zeros((0, 2), dtype=np.int32)
    E = len(pairs)
    E_cap = max_active_pairs if max_active_pairs is not None else min(p * (p - 1) // 2, 12 * p)
    B_add = max_add_pairs if max_add_pairs is not None else max(2 * p, 50)

    # Forward congruence + omega preconditioning for initial duals
    Y3_init = np.zeros((p, 3), dtype=np.float64)
    Y3_init[:, 0] = (Y_init[:, 0, 0] / sigma) * inv_w2
    Y3_init[:, 1] = (Y_init[:, 0, 1] * inv_sg) * inv_w
    Y3_init[:, 2] = Y_init[:, 1, 1] / (sigma * gamma * gamma)

    if E > 0:
        gi = gamma[pairs[:, 0]]
        gj = gamma[pairs[:, 1]]
        W6_init = np.zeros((E, 6), dtype=np.float64)
        W6_init[:, 0] = (W_init[:, 0, 0] / sigma) * inv_w2
        W6_init[:, 1] = (W_init[:, 0, 1] / (sigma * gi)) * inv_w
        W6_init[:, 2] = (W_init[:, 0, 2] / (sigma * gj)) * inv_w
        W6_init[:, 3] = W_init[:, 1, 1] / (sigma * gi * gi)
        W6_init[:, 4] = W_init[:, 1, 2] / (sigma * gi * gj)
        W6_init[:, 5] = W_init[:, 2, 2] / (sigma * gj * gj)
    else:
        W6_init = np.zeros((0, 6), dtype=np.float64)

    device = torch.device("cuda")
    Q_t = torch.as_tensor(Q_hat, dtype=torch.float64, device=device)
    c_t = torch.as_tensor(c_hat, dtype=torch.float64, device=device)

    def _build_index_tensors(pairs_np: np.ndarray):
        if len(pairs_np) == 0:
            empty = torch.empty((0,), dtype=torch.long, device=device)
            return empty, empty, empty, empty, empty, empty
        ei_ = torch.as_tensor(pairs_np[:, 0], dtype=torch.long, device=device)
        ej_ = torch.as_tensor(pairs_np[:, 1], dtype=torch.long, device=device)
        return ei_, ej_, ei_ * p + ei_, ej_ * p + ej_, ei_ * p + ej_, ej_ * p + ei_

    ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji = _build_index_tensors(pairs)

    Y_t = _proj_psd2x2_gpu(torch.as_tensor(Y3_init, dtype=torch.float64, device=device))
    W_t = _proj_psd3x3_gpu(torch.as_tensor(W6_init, dtype=torch.float64, device=device), gpu_backend)

    # Strictly interior warm-start via radial bisection + exact dual selection
    def _is_R_pd(alpha_s: float) -> Tuple[bool, float]:
        ok, _, d_ex, *_ = _eval_barrier_and_grad(
            Q_t, c_t, y0_hat, k, alpha_s * Y_t, alpha_s * W_t,
            ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
            omega, 1e-6 / p, 1e-3, need_grad=False,
        )
        return ok, d_ex

    ok1, d1 = _is_R_pd(1.0)
    if ok1:
        a_max = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            okm, _ = _is_R_pd(mid)
            if okm:
                lo = mid
            else:
                hi = mid
        a_max = lo

    # Pick best strictly interior starting point along [0, 0.96*a_max]
    best_a0 = 0.0
    ok0, best_D_init = _is_R_pd(0.0)
    if a_max > 1e-4:
        for frac in (0.25, 0.50, 0.75, 0.90, 0.96):
            a_try = frac * a_max
            okt, dt = _is_R_pd(a_try)
            if okt and dt > best_D_init:
                best_D_init = dt
                best_a0 = a_try

    Y_t = best_a0 * Y_t
    W_t = best_a0 * W_t

    best_D_hat = best_D_init
    best_Y_t = Y_t.clone()
    best_W_t = W_t.clone()
    best_pairs = pairs.copy()

    # Homotopy schedule: scale mu_bar by 1/p so total barrier trace term ~ mu_bar * p
    if stages is None:
        if p <= 150:
            stages = (
                (2e-3 / p, 2e-3, 100),
                (3e-4 / p, 4e-4, 120),
                (5e-5 / p, 8e-5, 140),
                (8e-6 / p, 1.5e-5, 160),
                (1e-6 / p, 3e-6, 160),
                (1.5e-7 / p, 6e-7, 140),
            )
        elif p <= 600:
            stages = (
                (2e-3 / p, 2e-3, 80),
                (3e-4 / p, 4e-4, 100),
                (5e-5 / p, 8e-5, 120),
                (8e-6 / p, 1.5e-5, 130),
                (1e-6 / p, 3e-6, 130),
            )
        else:
            stages = (
                (2e-3 / p, 2e-3, 60),
                (3e-4 / p, 4e-4, 80),
                (5e-5 / p, 8e-5, 100),
                (8e-6 / p, 1.5e-5, 110),
                (1e-6 / p, 3e-6, 110),
            )

    total_iters = 0
    total_cholesky = 0
    screen_added = 0
    M_hist = 8

    for st_idx, (mu_bar, tau, max_it) in enumerate(stages):
        ok, phi, exact_D, GY, GW, x_cur, P_cur, z_cur, _ = _eval_barrier_and_grad(
            Q_t, c_t, y0_hat, k, Y_t, W_t, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
            omega, mu_bar, tau, need_grad=True,
        )
        total_cholesky += 1
        if not ok:
            # Should never happen; back off slightly towards 0 if it ever does
            Y_t = 0.95 * Y_t
            W_t = 0.95 * W_t
            ok, phi, exact_D, GY, GW, x_cur, P_cur, z_cur, _ = _eval_barrier_and_grad(
                Q_t, c_t, y0_hat, k, Y_t, W_t, ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
                omega, mu_bar, tau, need_grad=True,
            )
            total_cholesky += 1
            if not ok:
                break

        if exact_D > best_D_hat:
            best_D_hat = exact_D
            best_Y_t = Y_t.clone()
            best_W_t = W_t.clone()
            best_pairs = pairs.copy()

        f_hist = [phi]
        gnorm_F = math.sqrt(max(_frob_dot(GY, GW, GY, GW), 1e-30))
        alpha_spg = min(1.0, 0.5 / max(gnorm_F, 1.0))

        for it in range(max_it):
            total_iters += 1
            Y_proj = _proj_psd2x2_gpu(Y_t - alpha_spg * GY)
            W_proj = _proj_psd3x3_gpu(W_t - alpha_spg * GW, gpu_backend)

            dY = Y_proj - Y_t
            dW = W_proj - W_t
            d_nrm2 = _frob_dot(dY, dW, dY, dW)
            if d_nrm2 <= 1e-22:
                break
            gtd = _frob_dot(GY, GW, dY, dW)
            if gtd >= 0.0:
                alpha_spg = max(1e-7, alpha_spg * 0.25)
                continue

            f_ref = max(f_hist)
            lam_ls = 1.0
            accepted = False
            phi_new = phi
            exact_D_new = exact_D
            z_new = z_cur
            cache_acc = None
            for _ in range(22):
                Y_try = Y_t + lam_ls * dY
                W_try = W_t + lam_ls * dW
                ok_t, phi_t, d_ex_t, _, _, _, _, z_t, cache_t = _eval_barrier_and_grad(
                    Q_t, c_t, y0_hat, k, Y_try, W_try,
                    ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
                    omega, mu_bar, tau, need_grad=False,
                )
                total_cholesky += 1
                if ok_t and phi_t <= f_ref + 1e-4 * lam_ls * gtd:
                    accepted = True
                    phi_new = phi_t
                    exact_D_new = d_ex_t
                    z_new = z_t
                    cache_acc = cache_t
                    break
                lam_ls *= 0.5

            if not accepted or cache_acc is None:
                alpha_spg = max(1e-8, alpha_spg * 0.1)
                if alpha_spg <= 1e-8:
                    break
                continue

            # Reuse Cholesky factor L and y_sol directly (saves 50% of Cholesky calls!)
            L_acc, y_sol_acc = cache_acc
            GY_new, GW_new, x_cur, P_cur = _grad_from_cholesky(
                L_acc, y_sol_acc, z_new, ei_t, ej_t, W_try.shape[0], omega, mu_bar
            )
            z_cur = z_new

            sY = Y_try - Y_t
            sW = W_try - W_t
            yY = GY_new - GY
            yW = GW_new - GW
            ss = _frob_dot(sY, sW, sY, sW)
            sy = _frob_dot(sY, sW, yY, yW)
            yy = _frob_dot(yY, yW, yY, yW)

            Y_t, W_t = Y_try, W_try
            GY, GW = GY_new, GW_new
            phi = phi_new
            f_hist.append(phi)
            if len(f_hist) > M_hist:
                f_hist.pop(0)

            if exact_D_new > best_D_hat:
                best_D_hat = exact_D_new
                best_Y_t = Y_t.clone()
                best_W_t = W_t.clone()
                best_pairs = pairs.copy()

            # Alternating Barzilai-Borwein (BB1 on even, BB2 on odd)
            if sy > 1e-24:
                if (it & 1) == 0:
                    alpha_bb = ss / sy
                else:
                    alpha_bb = sy / max(yy, 1e-30)
                alpha_spg = min(1e6, max(1e-7, alpha_bb))
            else:
                alpha_spg = min(1e4, max(1e-6, alpha_spg * 1.5))

            # Early stage convergence check
            if it >= 15 and len(f_hist) == M_hist:
                if (max(f_hist) - min(f_hist)) <= 2e-7 * max(abs(phi), 1.0):
                    break

        # Optional single zero-shock dual-interior active-pair screen after Stage 1 (dynamic mode only!)
        if allow_dual_screen and st_idx == 1 and x_cur is not None and P_cur is not None and z_cur is not None:
            merged_pairs, n_added = _dual_screen_pairs_gpu(
                x_cur, P_cur, z_cur, mu_bar, pairs,
                max_add=B_add, max_total=E_cap, eps_in=1e-4,
            )
            if n_added > 0:
                screen_added += n_added
                pairs = merged_pairs
                E = len(pairs)
                zeros_add = torch.zeros((n_added, 6), dtype=torch.float64, device=device)
                W_t = torch.cat([W_t, zeros_add], dim=0)
                ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji = _build_index_tensors(pairs)

    # Restore best feasible iterate & try exact analytic (s_i, t_e) tightening
    pairs = best_pairs
    E = len(pairs)
    ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji = _build_index_tensors(pairs)
    w2 = omega * omega

    # Undo omega preconditioning into congruence-scaled coordinates
    Y3_best = torch.stack([w2 * best_Y_t[:, 0], omega * best_Y_t[:, 1], best_Y_t[:, 2]], dim=1)
    if E > 0:
        W6_best = torch.stack([
            w2 * best_W_t[:, 0],
            omega * best_W_t[:, 1],
            omega * best_W_t[:, 2],
            best_W_t[:, 3],
            best_W_t[:, 4],
            best_W_t[:, 5],
        ], dim=1)
    else:
        W6_best = torch.empty((0, 6), dtype=torch.float64, device=device)

    # Analytic (s_i, t_e) tightening (cannot hurt R > 0 at all; only reduces g_i!)
    Y3_tight, W6_tight = _tighten_s_t_gpu(Y3_best, W6_best)
    # Re-check exact dual after tightening (with omega=1 since already un-omega'd)
    ok_ti, _, D_tight, *_ = _eval_barrier_and_grad(
        Q_t, c_t, y0_hat, k, Y3_tight, W6_tight,
        ei_t, ej_t, flat_ii, flat_jj, flat_ij, flat_ji,
        1.0, 1e-12, 1e-6, need_grad=False,
    )
    if ok_ti and D_tight > best_D_hat:
        Y3_best, W6_best = Y3_tight, W6_tight
        best_D_hat = D_tight

    # Unscale back to original (Q, c, y0) coordinates
    Y3_np = Y3_best.detach().cpu().numpy()
    W6_np = W6_best.detach().cpu().numpy() if E > 0 else np.zeros((0, 6), dtype=np.float64)

    Y_orig = np.zeros((p, 2, 2), dtype=np.float64)
    Y_orig[:, 0, 0] = sigma * Y3_np[:, 0]
    Y_orig[:, 0, 1] = Y_orig[:, 1, 0] = sigma * gamma * Y3_np[:, 1]
    Y_orig[:, 1, 1] = sigma * (gamma * gamma) * Y3_np[:, 2]

    W_orig = np.zeros((E, 3, 3), dtype=np.float64)
    if E > 0:
        gi = gamma[pairs[:, 0]]
        gj = gamma[pairs[:, 1]]
        W_orig[:, 0, 0] = sigma * W6_np[:, 0]
        W_orig[:, 0, 1] = W_orig[:, 1, 0] = sigma * gi * W6_np[:, 1]
        W_orig[:, 0, 2] = W_orig[:, 2, 0] = sigma * gj * W6_np[:, 2]
        W_orig[:, 1, 1] = sigma * (gi * gi) * W6_np[:, 3]
        W_orig[:, 1, 2] = W_orig[:, 2, 1] = sigma * (gi * gj) * W6_np[:, 4]
        W_orig[:, 2, 2] = sigma * (gj * gj) * W6_np[:, 5]
        theta_orig = W_orig[:, 0, 0].copy()
        nu_orig = np.zeros(E, dtype=np.float64)
    else:
        theta_orig = np.zeros(0, dtype=np.float64)
        nu_orig = np.zeros(0, dtype=np.float64)

    elapsed_s = float(time.perf_counter() - t0)
    return {
        "Y_orig": Y_orig,
        "W_orig": W_orig,
        "theta_orig": theta_orig,
        "nu_orig": nu_orig,
        "pairs": pairs,
        "info": {
            "polish_time_s": elapsed_s,
            "total_iters": int(total_iters),
            "total_cholesky": int(total_cholesky),
            "init_alpha_max": float(a_max),
            "init_alpha0": float(best_a0),
            "init_dual_obj": float(sigma * best_D_init),
            "final_dual_obj": float(sigma * best_D_hat),
            "screen_added_pairs": int(screen_added),
            "final_E_act": int(E),
        },
    }
