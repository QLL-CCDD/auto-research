"""
Part 0 Solvers & Benchmarks for AR102-08 (SchurKYP-GPU).

Implements in native torch.float64 (allow_tf32=False):
1. Problem generators:
   - Lur'e Sector-[0,1] IQC L2-gain SDP on rotated/oscillatory & canonical HiPPO-LegS
   - Multi-mode K=4 selective SSM common Lyapunov SDP (continuous & discrete-time ZOH)
     across perturbative, large-span Delta in [0.05, 1.0], and strong non-commuting regimes
2. Shared exact original-coordinate KKT evaluator (both standard conic relative KKT
   and strict unscaled original-coordinate KKT without ||A||_2 in denominator)
3. Solvers:
   - Clarabel (official exact IPM oracle)
   - SCS (official first-order ADMM baseline)
   - Outer-lambda Quasi-Newton (BFGS with exact frequency-domain envelope gradient)
     + Inner Hamiltonian/CARE bisection (Leader's killer steelman!)
   - SchurKYP-GPU (Single-loop Restarted Halpern-PDHG with Two-Level Wavefront CUDA)
   - Veto-1d (Identical Schur-PDHG with CPU scipy dtrsyl)
   - Veto-1g (Identical Schur-PDHG with GPU Cayley + Squared-Smith doubling)
   - Veto-1a (Identical Restarted Halpern-PDHG in raw P-coordinates)
   - Veto-1c (Identical Restarted Halpern-PDHG in Ruiz/Jacobi-equilibrated P-coordinates)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.optimize
import torch

from schurkyp_cuda import (
    TwoLevelWavefrontLyapunov,
    TwoLevelWavefrontStein,
    GPUSmithDoublingLyapunov,
    GPUSignFunctionLyapunov,
    WarmStartBlockLanczosPosProj,
)


# ---------------------------------------------------------------------------
# 1. Problem Generators
# ---------------------------------------------------------------------------

def make_hippo_legs(n: int, oscillatory: bool = True, rotated: bool = True, seed: int = 101) -> np.ndarray:
    """
    Build HiPPO-LegS state matrix A (n x n), optionally with guaranteed-Hurwitz
    2x2 oscillatory superdiagonal blocks (producing genuine 2x2 Real Schur blocks)
    and dense orthogonal similarity rotation Q0 A Q0^T.
    """
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        A[i, i] = -(i + 1.0)
        for j in range(i):
            A[i, j] = -math.sqrt((2 * i + 1) * (2 * j + 1))

    if oscillatory:
        # Pair (2k, 2k+1) gets positive superdiagonal +c => trace = -(4k+3) < 0,
        # det = (2k+1)(2k+2) + c*sqrt((4k+1)(4k+3)) > 0, disc < 0 => guaranteed Hurwitz complex pairs!
        for k in range(n // 2):
            i = 2 * k
            A[i, i + 1] = 0.8 + 0.4 * (k % 3)

    if rotated:
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ A @ Q0.T
    return np.ascontiguousarray(A, dtype=np.float64)


def make_advdiff_matrix(n: int, peclet: float = 40.0, rotated: bool = False, seed: int = 101) -> np.ndarray:
    """
    Stiff non-normal 1D Advection-Diffusion PDE matrix:
      du/dt = nu * u_xx - c * u_x on [0, 1] with Dirichlet BCs, nu = 1/peclet, c = 1.0.
    Normalized by dx so eigenvalues span O(1)..O(n) with strong non-normal shear.
    """
    dx = 1.0 / (n + 1)
    nu = 1.0 / peclet
    # Central difference for diffusion + upwind/central for advection
    # Scale by dx to keep spectral norm O(n) (comparable to HiPPO-LegS) while preserving high Peclet non-normality
    scale = dx
    a_sub = (nu / (dx * dx) + 0.5 / dx) * scale
    a_diag = (-2.0 * nu / (dx * dx)) * scale
    a_sup = (nu / (dx * dx) - 0.5 / dx) * scale
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        A[i, i] = a_diag
        if i > 0:
            A[i, i - 1] = a_sub
        if i + 1 < n:
            A[i, i + 1] = a_sup
    if rotated:
        rng = np.random.default_rng(seed)
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ A @ Q0.T
    return np.ascontiguousarray(A, dtype=np.float64)


def make_lure_iqc_instance(
    n: int,
    m: int,
    p_w: int = 4,
    p_z: int = 4,
    seed: int = 101,
    rotated: bool = True,
    oscillatory: bool = True,
    eps_q: float = 1e-3,
    target_loop_gain: float = 0.65,
    system_kind: str = "hippo",
    beta_cap: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Generate a strictly feasible, nontrivial Lur'e Sector-[0,1] IQC L2-gain SDP:
      min_{P, lam>=0, t>=0} t
      s.t. S(P, lam, t) = [ -(A^T P + P A) - Q0,  -P Bq - Cq^T Lam,  -P Bw  ]
                          [ -Bq^T P - Lam Cq,      2 Lam,             0      ] >= 0
                          [ -Bw^T P,               0,                 t I_pw ]
      (and optional Family 3 explicit bound: beta_cap * I_n - P >= 0)
    with Q0 = Cz^T Cz + eps_q I_n (guarantees full-rank P > 0 via Lemma 1).
    """
    rng = np.random.default_rng(seed)
    if system_kind == "hippo":
        A = make_hippo_legs(n, oscillatory=oscillatory, rotated=rotated, seed=seed)
    elif system_kind == "advdiff":
        A = make_advdiff_matrix(n, peclet=40.0, rotated=rotated, seed=seed)
    else:
        raise ValueError(f"Unknown system_kind: {system_kind}")

    norm_A_2 = float(np.linalg.norm(A, 2))

    Bq = rng.standard_normal((n, m)) / math.sqrt(n)
    Cq = rng.standard_normal((m, n)) / math.sqrt(n)
    # Heterogeneous channel weights so optimal lambda* is non-uniform
    ch_w = np.linspace(0.6, 1.4, m)
    Bq = Bq * ch_w[None, :]
    Cq = Cq * ch_w[:, None]

    # Normalize loop gain max_omega ||Cq (j*omega I - A)^{-1} Bq||_2 == target_loop_gain (< 1)
    T_tmp, Q_tmp = scipy.linalg.schur(A, output="real")
    Bq_t = Q_tmp.T @ Bq
    Cq_t = Cq @ Q_tmp
    omegas = [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 15.0, 50.0]
    max_sv = 0.0
    I_n = np.eye(n, dtype=np.complex128)
    for w in omegas:
        G_w = Cq_t @ scipy.linalg.solve(1j * w * I_n - T_tmp, Bq_t)
        sv = float(np.linalg.svd(G_w, compute_uv=False)[0])
        if sv > max_sv:
            max_sv = sv
    scale = math.sqrt(target_loop_gain / max(max_sv, 1e-12))
    Bq = np.ascontiguousarray(Bq * scale)
    Cq = np.ascontiguousarray(Cq * scale)

    Bw = rng.standard_normal((n, p_w))
    Bw = np.ascontiguousarray(Bw * (math.sqrt(p_w) / np.linalg.norm(Bw, "fro")))
    Cz = rng.standard_normal((p_z, n))
    Cz = np.ascontiguousarray(Cz * (math.sqrt(p_z) / np.linalg.norm(Cz, "fro")))
    Q0 = np.ascontiguousarray(Cz.T @ Cz + eps_q * np.eye(n, dtype=np.float64))

    # If beta_cap == -1.0 (auto), choose a binding but strictly feasible upper bound
    # beta_cap = 2.5 * lambda_max(P_open_loop) so the Family 3 constraint is genuinely active!
    if beta_cap is not None and beta_cap < 0.0:
        P_ol = scipy.linalg.solve_continuous_lyapunov(T_tmp.T, -(Q_tmp.T @ Q0 @ Q_tmp))
        P_ol = 0.5 * (P_ol + P_ol.T)
        lam_max_ol = float(np.linalg.eigvalsh(P_ol)[-1])
        beta_cap = 2.5 * max(lam_max_ol, 1e-3)

    return {
        "name": f"lure_{system_kind}_n{n}_m{m}_rot{int(rotated)}" + (f"_fam3" if beta_cap is not None else ""),
        "system_kind": system_kind,
        "n": n,
        "m": m,
        "p_w": p_w,
        "p_z": p_z,
        "A": A,
        "norm_A_2": norm_A_2,
        "Bq": Bq,
        "Cq": Cq,
        "Bw": Bw,
        "Cz": Cz,
        "Q0": Q0,
        "eps_q": eps_q,
        "beta_cap": beta_cap,
        "seed": seed,
    }


def make_multimode_ssm_instance(
    n: int,
    K: int = 4,
    regime: str = "large_span",
    mode_time: str = "continuous",
    seed: int = 101,
) -> Dict[str, Any]:
    """
    Generate K=4 multi-mode selective SSM common Lyapunov contraction SDP:
      Continuous: min t  s.t. -(A_k^T P + P A_k) >= I_n (k=1..K),  t I_n - P >= 0
      Discrete:   min t  s.t.  P - A_k^T P A_k   >= I_n (k=1..K),  t I_n - P >= 0

    Regimes:
      - 'perturbative':   Delta_k in [0.42, 0.58], mild non-commuting eta=0.05
      - 'large_span':     Delta_k in [0.05, 0.20, 0.50, 1.00], moderate non-commuting eta=0.10
      - 'strong_noncomm': Delta_k in [0.05, 0.20, 0.50, 1.00], strong non-commuting eta=0.35
    """
    rng = np.random.default_rng(seed)
    A_base = make_hippo_legs(n, oscillatory=True, rotated=True, seed=seed)

    if regime == "perturbative":
        deltas = [0.42, 0.48, 0.53, 0.58][:K]
        eta = 0.05
    elif regime == "large_span":
        deltas = [0.05, 0.20, 0.50, 1.00][:K]
        eta = 0.10
    elif regime == "strong_noncomm":
        deltas = [0.05, 0.20, 0.50, 1.00][:K]
        eta = 0.35
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Compute base Lyapunov P_ref of -(A_base^T P_ref + P_ref A_base) = I_n so we can
    # construct genuinely non-commuting perturbations that preserve a common quadratic
    # Lyapunov certificate (strict feasibility guaranteed even at large n and strong eta!).
    P_ref = scipy.linalg.solve_continuous_lyapunov(A_base.T, -np.eye(n, dtype=np.float64))
    P_ref = 0.5 * (P_ref + P_ref.T)
    L_ref = scipy.linalg.cholesky(P_ref, lower=True)  # P_ref = L L^T
    L_inv = scipy.linalg.solve_triangular(L_ref, np.eye(n, dtype=np.float64), lower=True)

    # Note: for any skew-symmetric S_k and SPD D_k:
    # Let E_k = L^{-T} (S_k - D_k) L^T.
    # Then E_k^T P_ref + P_ref E_k = L (S_k^T - D_k) L^{-1} L L^T + L L^T L^{-T} (S_k - D_k) L^T
    #                               = L (-2 D_k) L^T <= 0!!
    # So A_k = Delta_k * A_base + eta * Delta_k * E_k is:
    #   (1) Strongly non-normal (inherits full HiPPO-LegS structure)
    #   (2) Strongly non-commuting across modes k (independent random dense S_k, D_k!)
    #   (3) Guaranteed strictly feasible for common Lyapunov (P_ref / min(deltas) is feasible!)
    norm_base = np.linalg.norm(A_base, "fro")
    A_cont_list = []
    for k in range(K):
        G = rng.standard_normal((n, n))
        Sk = 0.5 * (G - G.T)
        # Scale skew part to realistic magnitude relative to A_base
        E_skew = L_inv.T @ Sk @ L_ref.T
        E_skew = E_skew * (norm_base / max(1e-12, np.linalg.norm(E_skew, "fro")))
        # Add mild mode-specific damping variation
        d_vec = rng.uniform(0.05, 0.35, size=n)
        E_damp = L_inv.T @ (d_vec[:, None] * L_ref.T)
        E_damp = E_damp * (0.3 * norm_base / max(1e-12, np.linalg.norm(E_damp, "fro")))
        Ek = E_skew - E_damp
        Ak = deltas[k] * (A_base + eta * Ek)
        A_cont_list.append(np.ascontiguousarray(Ak, dtype=np.float64))

    if mode_time == "continuous":
        A_list = A_cont_list
    elif mode_time == "discrete":
        # ZOH selective SSM discretization: A_{d,k} = exp(Delta_k * A_scaled_k)
        # Scale A_cont so eigenvalues span realistic discrete decay e^{-0.05}..e^{-10}
        scale_c = 10.0 / max(1.0, float(n))
        A_list = [
            np.ascontiguousarray(scipy.linalg.expm(scale_c * Ak), dtype=np.float64)
            for Ak in A_cont_list
        ]
    else:
        raise ValueError(f"Unknown mode_time: {mode_time}")

    # Measure non-commutativity and dispersion
    max_comm = 0.0
    for i in range(K):
        for j in range(i + 1, K):
            comm = np.linalg.norm(A_list[i] @ A_list[j] - A_list[j] @ A_list[i], "fro")
            denom = max(1e-12, np.linalg.norm(A_list[i], "fro") * np.linalg.norm(A_list[j], "fro"))
            max_comm = max(max_comm, float(comm / denom))
    A_mean = sum(A_list) / K
    max_disp = max(
        float(np.linalg.norm(Ak - A_mean, "fro") / max(1e-12, np.linalg.norm(A_mean, "fro")))
        for Ak in A_list
    )

    return {
        "name": f"multimode_{mode_time}_{regime}_K{K}_n{n}",
        "n": n,
        "K": K,
        "regime": regime,
        "mode_time": mode_time,
        "deltas": deltas,
        "eta": eta,
        "A_list": A_list,
        "max_normalized_commutator": max_comm,
        "max_relative_dispersion": max_disp,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# 2. Exact Original-Coordinate KKT Evaluators
# ---------------------------------------------------------------------------

def compute_lure_kkt_torch(
    A: torch.Tensor,
    Bq: torch.Tensor,
    Cq: torch.Tensor,
    Bw: torch.Tensor,
    Q0: torch.Tensor,
    P: torch.Tensor,
    lam: torch.Tensor,
    t: float,
    Z: torch.Tensor,
    check_P_eigs: bool = False,
    norm_A_2: Optional[float] = None,
    beta_cap: Optional[float] = None,
    Z_beta: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Exact original-coordinate KKT residuals for Lur'e IQC SDP (with optional Family 3
    bound beta_cap * I_n - P >= 0).
    Reports:
      - kkt_op:     DIMACS/SCS operator-norm relative KKT (P0-4 primary metric: ||g|| / max(1, ||A||_2 ||Z||_F))
      - kkt_rel:    term-norm relative KKT
      - kkt_strict: unscaled original-coordinate KKT (||g|| / (1 + ||Z||_F), appendix disclosure)
    """
    n = A.shape[0]
    m = Bq.shape[1]
    p_w = Bw.shape[1]
    N = n + m + p_w

    if norm_A_2 is None:
        norm_A_2 = float(torch.linalg.norm(A, 2).item())

    # Primal LMI matrix S(P, lam, t)
    S11 = -(A.T @ P + P @ A) - Q0
    S11 = 0.5 * (S11 + S11.T)
    S12 = -(P @ Bq) - Cq.T * lam.unsqueeze(0)
    S13 = -(P @ Bw)
    S = torch.zeros((N, N), dtype=torch.float64, device=A.device)
    S[:n, :n] = S11
    S[:n, n:n + m] = S12
    S[n:n + m, :n] = S12.T
    S[:n, n + m:] = S13
    S[n + m:, :n] = S13.T
    S[n:n + m, n:n + m] = torch.diag(2.0 * lam)
    S[n + m:, n + m:] = t * torch.eye(p_w, dtype=torch.float64, device=A.device)

    ev_S = torch.linalg.eigvalsh(S)
    neg_S = torch.clamp(-ev_S, min=0.0)
    norm_Q0 = float(torch.linalg.norm(Q0).item())
    r_prim_S = float(torch.linalg.norm(neg_S).item()) / (1.0 + norm_Q0)
    r_prim_lam = float(torch.linalg.norm(torch.clamp(-lam, min=0.0)).item()) / (1.0 + float(torch.linalg.norm(lam).item()))
    r_prim = max(r_prim_S, r_prim_lam)

    if beta_cap is not None:
        I_n = torch.eye(n, dtype=torch.float64, device=A.device)
        S_beta = beta_cap * I_n - 0.5 * (P + P.T)
        ev_b = torch.linalg.eigvalsh(S_beta)
        r_prim_b = float(torch.linalg.norm(torch.clamp(-ev_b, min=0.0)).item()) / (1.0 + beta_cap * math.sqrt(float(n)))
        r_prim = max(r_prim, r_prim_b)

    # Dual residual in original coordinates
    Z11 = Z[:n, :n]
    Z12 = Z[:n, n:n + m]
    Z13 = Z[:n, n + m:]
    Z22 = Z[n:n + m, n:n + m]
    Z33 = Z[n + m:, n + m:]

    AZ = A @ Z11
    term_A = AZ + AZ.T
    ZB = Z12 @ Bq.T + Z13 @ Bw.T
    term_B = ZB + ZB.T
    g_P = -(term_A + term_B)
    if beta_cap is not None and Z_beta is not None:
        # Constraint beta I - P >= 0 contributes -<beta I - P, Z_beta> = +<P, Z_beta> - beta tr(Z_beta)
        # Wait: L = t - <S, Z> - <beta I - P, Z_beta> => dL/dP = -A_S^*(Z) + Z_beta = 0
        # Since g_P = A_S^*(Z) = -(term_A + term_B), stationarity is A_S^*(Z) - Z_beta = 0!
        g_P = g_P - Z_beta

    s_lam = 2.0 * (torch.diagonal(Z22) - torch.sum(Cq * Z12.T, dim=1))
    g_lam = torch.clamp(s_lam, min=0.0)
    g_t = 1.0 - float(torch.trace(Z33).item())

    g_norm = math.sqrt(
        float(torch.sum(g_P * g_P).item())
        + float(torch.sum(g_lam * g_lam).item())
        + g_t * g_t
    )
    norm_Z = float(torch.linalg.norm(Z).item())
    if beta_cap is not None and Z_beta is not None:
        norm_Z = math.sqrt(norm_Z * norm_Z + float(torch.sum(Z_beta * Z_beta).item()))
    r_dual_strict = g_norm / (1.0 + norm_Z)
    r_dual_op = g_norm / max(1.0, norm_A_2 * norm_Z)
    A_scale = float(torch.linalg.norm(term_A).item()) + float(torch.linalg.norm(term_B).item())
    if beta_cap is not None and Z_beta is not None:
        A_scale += float(torch.linalg.norm(Z_beta).item())
    r_dual_rel = g_norm / max(1.0, A_scale)

    p_obj = float(t)
    d_obj = float(torch.sum(Q0 * Z11).item())
    if beta_cap is not None and Z_beta is not None:
        d_obj -= beta_cap * float(torch.trace(Z_beta).item())
    r_gap = abs(p_obj - d_obj) / (1.0 + abs(p_obj) + abs(d_obj))

    out = {
        "r_prim": r_prim,
        "r_dual_op": r_dual_op,
        "r_dual_rel": r_dual_rel,
        "r_dual_strict": r_dual_strict,
        "r_gap": r_gap,
        "kkt_op": max(r_prim, r_dual_op, r_gap),
        "kkt_rel": max(r_prim, r_dual_rel, r_gap),
        "kkt_strict": max(r_prim, r_dual_strict, r_gap),
        "p_obj": p_obj,
        "d_obj": d_obj,
        "lam_min_S": float(ev_S[0].item()),
    }
    if check_P_eigs:
        ev_P = torch.linalg.eigvalsh(0.5 * (P + P.T))
        out["lam_min_P"] = float(ev_P[0].item())
        out["lam_max_P"] = float(ev_P[-1].item())
        ev_Z = torch.linalg.eigvalsh(0.5 * (Z + Z.T))
        zmax = max(1e-16, float(ev_Z[-1].item()))
        out["rank_Z_1e3"] = int((ev_Z > 1e-3 * zmax).sum().item())
        out["rank_Z_1e6"] = int((ev_Z > 1e-6 * zmax).sum().item())
    return out


def compute_multimode_kkt_torch(
    A_list: List[torch.Tensor],
    P: torch.Tensor,
    t: float,
    Z_modes: List[torch.Tensor],
    Z_cap: torch.Tensor,
    mode_time: str = "continuous",
    check_P_eigs: bool = False,
) -> Dict[str, float]:
    """
    Exact original-coordinate KKT residuals for K-mode Common Lyapunov SDP:
      min t  s.t.  M_k(P) - I >= 0 (k=1..K),  t I - P >= 0
      Continuous: M_k(P) = -(A_k^T P + P A_k),  M_k^*(Z) = -(A_k Z + Z A_k^T)
      Discrete:   M_k(P) = P - A_k^T P A_k,     M_k^*(Z) = Z - A_k Z A_k^T
    """
    n = P.shape[0]
    I_n = torch.eye(n, dtype=torch.float64, device=P.device)
    norm_I = math.sqrt(float(n))

    r_prim_list = []
    min_eig_all = float("inf")
    g_P = -Z_cap.clone()
    term_scale = float(torch.linalg.norm(Z_cap).item())
    d_obj = 0.0

    for Ak, Zk in zip(A_list, Z_modes):
        if mode_time == "continuous":
            AP = P @ Ak
            Mk = -(AP + AP.T) - I_n
            AZ = Ak @ Zk
            Mk_adj = -(AZ + AZ.T)
        else:
            Mk = P - Ak.T @ P @ Ak - I_n
            Mk = 0.5 * (Mk + Mk.T)
            Mk_adj = Zk - Ak @ Zk @ Ak.T
            Mk_adj = 0.5 * (Mk_adj + Mk_adj.T)
        ev = torch.linalg.eigvalsh(Mk)
        min_eig_all = min(min_eig_all, float(ev[0].item()))
        neg = torch.clamp(-ev, min=0.0)
        r_prim_list.append(float(torch.linalg.norm(neg).item()) / (1.0 + norm_I))
        g_P = g_P + Mk_adj
        term_scale += float(torch.linalg.norm(Mk_adj).item())
        d_obj += float(torch.trace(Zk).item())

    S_cap = t * I_n - P
    S_cap = 0.5 * (S_cap + S_cap.T)
    ev_cap = torch.linalg.eigvalsh(S_cap)
    min_eig_all = min(min_eig_all, float(ev_cap[0].item()))
    r_prim_cap = float(torch.linalg.norm(torch.clamp(-ev_cap, min=0.0)).item()) / (1.0 + norm_I)
    r_prim = max(max(r_prim_list), r_prim_cap)

    g_t = 1.0 - float(torch.trace(Z_cap).item())
    g_norm = math.sqrt(float(torch.sum(g_P * g_P).item()) + g_t * g_t)
    norm_Z = math.sqrt(
        sum(float(torch.sum(Zk * Zk).item()) for Zk in Z_modes)
        + float(torch.sum(Z_cap * Z_cap).item())
    )
    r_dual_strict = g_norm / (1.0 + norm_Z)
    r_dual_rel = g_norm / max(1.0, term_scale)

    p_obj = float(t)
    r_gap = abs(p_obj - d_obj) / (1.0 + abs(p_obj) + abs(d_obj))

    out = {
        "r_prim": r_prim,
        "r_dual_rel": r_dual_rel,
        "r_dual_strict": r_dual_strict,
        "r_gap": r_gap,
        "kkt_rel": max(r_prim, r_dual_rel, r_gap),
        "kkt_strict": max(r_prim, r_dual_strict, r_gap),
        "p_obj": p_obj,
        "d_obj": d_obj,
        "min_eig_lmi": min_eig_all,
    }
    if check_P_eigs:
        ev_P = torch.linalg.eigvalsh(0.5 * (P + P.T))
        out["lam_min_P"] = float(ev_P[0].item())
        out["lam_max_P"] = float(ev_P[-1].item())
    return out


# ---------------------------------------------------------------------------
# 3. Official Clarabel & SCS Solvers (Exact Conic Oracles)
# ---------------------------------------------------------------------------

def _build_lure_conic_data(inst: Dict[str, Any], order: str = "clarabel"):
    """
    Build sparse conic data for:
      min c^T x  s.t.  A_mat x + s = b,  s in R_+^m x S_+^N
    Variables x = [svec_P (n(n+1)/2), lam (m), t (1)].
    order='clarabel': upper-triangle col-major (i <= j, j outer, i inner)
    order='scs':      lower-triangle col-major (i >= j, j outer, i inner)
    """
    A = inst["A"]
    Bq = inst["Bq"]
    Cq = inst["Cq"]
    Bw = inst["Bw"]
    Q0 = inst["Q0"]
    n, m, p_w = inst["n"], inst["m"], inst["p_w"]
    N = n + m + p_w
    dim_P = n * (n + 1) // 2
    dim_x = dim_P + m + 1
    dim_S = N * (N + 1) // 2
    sq2 = math.sqrt(2.0)

    # Map symmetric (r, c) -> svec index in S_+^N
    def svec_idx_N(r: int, c: int) -> Tuple[int, float]:
        if order == "clarabel":
            i, j = (r, c) if r <= c else (c, r)
            idx = j * (j + 1) // 2 + i
        else:
            # SCS: col-major lower triangle (i >= j)
            i, j = (r, c) if r >= c else (c, r)
            idx = j * N - j * (j - 1) // 2 + (i - j)
        return idx, (1.0 if r == c else sq2)

    # Basis for P: variables p_idx for 0 <= a <= b < n
    # Let P = sum_{a<=b} x_{p_idx} E_{ab}, where E_{aa} = e_a e_a^T, E_{ab} = (e_a e_b^T + e_b e_a^T)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    # Constraint 1: lam >= 0  <=>  -lam + s_lam = 0, s_lam in R_+^m
    for j in range(m):
        rows.append(j)
        cols.append(dim_P + j)
        vals.append(-1.0)

    # Constraint 2: S(P, lam, t) = A_op(x) - C0 >= 0  <=>  -A_op(x) + s_S = -C0, s_S in S_+^N
    # So matrix entry is -coeff(S)!
    offset_S = m

    # P contributions to S11 = -(A^T P + P A):
    # -S11 = +(A^T P + P A)!
    # For P = E_{ab}: (A^T E_{ab} + E_{ab} A)_{r, c} = A[a,r] delta_{b,c} + A[b,r] delta_{a,c} ...
    # Faster & bug-free vectorized construction:
    p_idx = 0
    for b in range(n):
        for a in range(b + 1):
            # -S11 contribution: A^T E_{ab} + E_{ab} A
            # If a == b: (A^T e_a e_a^T + e_a e_a^T A)_{r, c} = A[a, r] delta_{a, c} + delta_{r, a} A[a, c]
            if a == b:
                col_r = A[a, :]  # row a of A
                # r == a, c == a: 2 * A[a, a]
                idx, sc = svec_idx_N(a, a)
                if abs(col_r[a]) > 0.0:
                    rows.append(offset_S + idx)
                    cols.append(p_idx)
                    vals.append(2.0 * col_r[a] * sc)
                for r in range(n):
                    if r == a:
                        continue
                    v = col_r[r]
                    if abs(v) > 0.0:
                        idx, sc = svec_idx_N(r, a)
                        rows.append(offset_S + idx)
                        cols.append(p_idx)
                        vals.append(v * sc)
                # -S12 = +P Bq => row a gets Bq[a, j]
                for j in range(m):
                    v = Bq[a, j]
                    if abs(v) > 0.0:
                        idx, sc = svec_idx_N(a, n + j)
                        rows.append(offset_S + idx)
                        cols.append(p_idx)
                        vals.append(v * sc)
                # -S13 = +P Bw => row a gets Bw[a, j]
                for j in range(p_w):
                    v = Bw[a, j]
                    if abs(v) > 0.0:
                        idx, sc = svec_idx_N(a, n + m + j)
                        rows.append(offset_S + idx)
                        cols.append(p_idx)
                        vals.append(v * sc)
            else:
                # E_{ab} = e_a e_b^T + e_b e_a^T
                row_a = A[a, :]
                row_b = A[b, :]
                # Diagonal entries:
                # (a, a): 2 * A[b, a]
                # (b, b): 2 * A[a, b]
                if abs(row_b[a]) > 0.0:
                    idx, sc = svec_idx_N(a, a)
                    rows.append(offset_S + idx); cols.append(p_idx); vals.append(2.0 * row_b[a] * sc)
                if abs(row_a[b]) > 0.0:
                    idx, sc = svec_idx_N(b, b)
                    rows.append(offset_S + idx); cols.append(p_idx); vals.append(2.0 * row_a[b] * sc)
                # (a, b): A[a, a] + A[b, b]
                v_ab = row_a[a] + row_b[b]
                if abs(v_ab) > 0.0:
                    idx, sc = svec_idx_N(a, b)
                    rows.append(offset_S + idx); cols.append(p_idx); vals.append(v_ab * sc)
                # (r, b) for r not in {a, b}: A[a, r]
                # (r, a) for r not in {a, b}: A[b, r]
                for r in range(n):
                    if r == a or r == b:
                        continue
                    if abs(row_a[r]) > 0.0:
                        idx, sc = svec_idx_N(r, b)
                        rows.append(offset_S + idx); cols.append(p_idx); vals.append(row_a[r] * sc)
                    if abs(row_b[r]) > 0.0:
                        idx, sc = svec_idx_N(r, a)
                        rows.append(offset_S + idx); cols.append(p_idx); vals.append(row_b[r] * sc)
                # -S12 = +E_{ab} Bq => row a gets Bq[b, :], row b gets Bq[a, :]
                for j in range(m):
                    vb = Bq[b, j]
                    va = Bq[a, j]
                    if abs(vb) > 0.0:
                        idx, sc = svec_idx_N(a, n + j)
                        rows.append(offset_S + idx); cols.append(p_idx); vals.append(vb * sc)
                    if abs(va) > 0.0:
                        idx, sc = svec_idx_N(b, n + j)
                        rows.append(offset_S + idx); cols.append(p_idx); vals.append(va * sc)
                # -S13 = +E_{ab} Bw
                for j in range(p_w):
                    vb = Bw[b, j]
                    va = Bw[a, j]
                    if abs(vb) > 0.0:
                        idx, sc = svec_idx_N(a, n + m + j)
                        rows.append(offset_S + idx); cols.append(p_idx); vals.append(vb * sc)
                    if abs(va) > 0.0:
                        idx, sc = svec_idx_N(b, n + m + j)
                        rows.append(offset_S + idx); cols.append(p_idx); vals.append(va * sc)
            p_idx += 1

    # lam contributions to -S:
    # S12 has -Cq^T Lam => -S12 has +Cq^T Lam
    # S22 has +2 Lam => -S22 has -2 Lam
    for j in range(m):
        col_x = dim_P + j
        for i in range(n):
            v = Cq[j, i]
            if abs(v) > 0.0:
                idx, sc = svec_idx_N(i, n + j)
                rows.append(offset_S + idx); cols.append(col_x); vals.append(v * sc)
        idx, sc = svec_idx_N(n + j, n + j)
        rows.append(offset_S + idx); cols.append(col_x); vals.append(-2.0 * sc)

    # t contribution to -S33 = -t I_pw
    col_t = dim_P + m
    for j in range(p_w):
        idx, sc = svec_idx_N(n + m + j, n + m + j)
        rows.append(offset_S + idx); cols.append(col_t); vals.append(-1.0 * sc)

    beta_cap = inst.get("beta_cap", None)
    dim_beta = n * (n + 1) // 2 if beta_cap is not None else 0
    total_rows = m + dim_S + dim_beta

    b_vec = np.zeros(total_rows, dtype=np.float64)
    for r in range(n):
        for c in range(r, n):
            idx, sc = svec_idx_N(r, c)
            b_vec[offset_S + idx] = -Q0[r, c] * sc

    if beta_cap is not None:
        # Constraint 3 (Family 3): beta_cap I_n - P >= 0  <=>  P + s_beta = beta_cap I_n, s_beta in S_+^n
        offset_b = m + dim_S
        p_idx = 0
        for b in range(n):
            for a in range(b + 1):
                if order == "clarabel":
                    b_idx = b * (b + 1) // 2 + a
                else:
                    b_idx = a * n - a * (a - 1) // 2 + (b - a)
                sc = 1.0 if a == b else sq2
                rows.append(offset_b + b_idx); cols.append(p_idx); vals.append(sc)
                p_idx += 1
        for i in range(n):
            if order == "clarabel":
                b_idx = i * (i + 1) // 2 + i
            else:
                b_idx = i * n - i * (i - 1) // 2
            b_vec[offset_b + b_idx] = beta_cap

    A_mat = sp.csc_matrix((vals, (rows, cols)), shape=(total_rows, dim_x))
    c_vec = np.zeros(dim_x, dtype=np.float64)
    c_vec[col_t] = 1.0
    return A_mat, b_vec, c_vec, dim_P


def _unpack_lure_solution(x: np.ndarray, z: np.ndarray, inst: Dict[str, Any], order: str):
    n, m, p_w = inst["n"], inst["m"], inst["p_w"]
    N = n + m + p_w
    dim_P = n * (n + 1) // 2
    P = np.zeros((n, n), dtype=np.float64)
    p_idx = 0
    for b in range(n):
        for a in range(b + 1):
            P[a, b] = x[p_idx]
            P[b, a] = x[p_idx]
            p_idx += 1
    lam = x[dim_P:dim_P + m].copy()
    t = float(x[dim_P + m])

    dim_S = N * (N + 1) // 2
    z_S = z[m:m + dim_S]
    Z = np.zeros((N, N), dtype=np.float64)
    inv_sq2 = 1.0 / math.sqrt(2.0)
    if order == "clarabel":
        k = 0
        for j in range(N):
            for i in range(j + 1):
                v = z_S[k] * (1.0 if i == j else inv_sq2)
                Z[i, j] = v
                Z[j, i] = v
                k += 1
    else:
        k = 0
        for j in range(N):
            for i in range(j, N):
                v = z_S[k] * (1.0 if i == j else inv_sq2)
                Z[i, j] = v
                Z[j, i] = v
                k += 1

    Z_beta = None
    if inst.get("beta_cap", None) is not None and len(z) > m + dim_S:
        z_b = z[m + dim_S:]
        Z_beta = np.zeros((n, n), dtype=np.float64)
        k = 0
        if order == "clarabel":
            for j in range(n):
                for i in range(j + 1):
                    v = z_b[k] * (1.0 if i == j else inv_sq2)
                    Z_beta[i, j] = v
                    Z_beta[j, i] = v
                    k += 1
        else:
            for j in range(n):
                for i in range(j, n):
                    v = z_b[k] * (1.0 if i == j else inv_sq2)
                    Z_beta[i, j] = v
                    Z_beta[j, i] = v
                    k += 1
    return P, lam, t, Z, Z_beta


def solve_clarabel_lure(inst: Dict[str, Any], tol: float = 1e-8) -> Dict[str, Any]:
    import clarabel

    t0 = time.perf_counter()
    A_mat, b_vec, c_vec, dim_P = _build_lure_conic_data(inst, order="clarabel")
    P_zero = sp.csc_matrix((len(c_vec), len(c_vec)))
    N = inst["n"] + inst["m"] + inst["p_w"]
    cones = [clarabel.NonnegativeConeT(inst["m"]), clarabel.PSDTriangleConeT(N)]
    if inst.get("beta_cap", None) is not None:
        cones.append(clarabel.PSDTriangleConeT(inst["n"]))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.time_limit = 25.0
    t_setup = time.perf_counter() - t0

    t1 = time.perf_counter()
    solver = clarabel.DefaultSolver(P_zero, c_vec, A_mat, b_vec, cones, settings)
    sol = solver.solve()
    t_solve = time.perf_counter() - t1

    P, lam, t_val, Z, Z_beta = _unpack_lure_solution(np.array(sol.x), np.array(sol.z), inst, order="clarabel")
    device = torch.device("cpu")
    kkt = compute_lure_kkt_torch(
        torch.as_tensor(inst["A"], device=device),
        torch.as_tensor(inst["Bq"], device=device),
        torch.as_tensor(inst["Cq"], device=device),
        torch.as_tensor(inst["Bw"], device=device),
        torch.as_tensor(inst["Q0"], device=device),
        torch.as_tensor(P, device=device),
        torch.as_tensor(lam, device=device),
        t_val,
        torch.as_tensor(Z, device=device),
        check_P_eigs=True,
        norm_A_2=inst.get("norm_A_2", None),
        beta_cap=inst.get("beta_cap", None),
        Z_beta=(torch.as_tensor(Z_beta, device=device) if Z_beta is not None else None),
    )
    return {
        "solver": "clarabel",
        "status": str(sol.status),
        "iters": int(sol.iterations),
        "T_setup_s": t_setup,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "gamma2": t_val,
        "gamma": math.sqrt(max(0.0, t_val)),
        "lam": lam.tolist(),
        "kkt": kkt,
    }


def solve_scs_lure(inst: Dict[str, Any], tol: float = 1e-5, max_iters: int = 10000) -> Dict[str, Any]:
    import scs

    t0 = time.perf_counter()
    A_mat, b_vec, c_vec, _ = _build_lure_conic_data(inst, order="scs")
    N = inst["n"] + inst["m"] + inst["p_w"]
    data = {"A": A_mat, "b": b_vec, "c": c_vec}
    s_cones = [N, inst["n"]] if inst.get("beta_cap", None) is not None else [N]
    cone = {"l": inst["m"], "s": s_cones}
    t_setup = time.perf_counter() - t0

    t1 = time.perf_counter()
    sol = scs.solve(
        data, cone,
        eps_abs=tol, eps_rel=tol, eps_infeas=tol,
        max_iters=max_iters, time_limit_secs=30.0, verbose=False,
    )
    t_solve = time.perf_counter() - t1

    P, lam, t_val, Z, Z_beta = _unpack_lure_solution(np.array(sol["x"]), np.array(sol["y"]), inst, order="scs")
    device = torch.device("cpu")
    kkt = compute_lure_kkt_torch(
        torch.as_tensor(inst["A"], device=device),
        torch.as_tensor(inst["Bq"], device=device),
        torch.as_tensor(inst["Cq"], device=device),
        torch.as_tensor(inst["Bw"], device=device),
        torch.as_tensor(inst["Q0"], device=device),
        torch.as_tensor(P, device=device),
        torch.as_tensor(lam, device=device),
        t_val,
        torch.as_tensor(Z, device=device),
        check_P_eigs=True,
        norm_A_2=inst.get("norm_A_2", None),
        beta_cap=inst.get("beta_cap", None),
        Z_beta=(torch.as_tensor(Z_beta, device=device) if Z_beta is not None else None),
    )
    return {
        "solver": "scs",
        "status": str(sol["info"]["status"]),
        "iters": int(sol["info"]["iter"]),
        "T_setup_s": t_setup,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "gamma2": t_val,
        "gamma": math.sqrt(max(0.0, t_val)),
        "kkt": kkt,
    }


def solve_clarabel_multimode(inst: Dict[str, Any], tol: float = 1e-8) -> Dict[str, Any]:
    """Exact Clarabel oracle for K-mode Common Lyapunov SDP (continuous or discrete)."""
    import clarabel

    t0 = time.perf_counter()
    A_list = inst["A_list"]
    n, K = inst["n"], inst["K"]
    mode_time = inst["mode_time"]
    dim_P = n * (n + 1) // 2
    dim_x = dim_P + 1
    dim_S = n * (n + 1) // 2
    sq2 = math.sqrt(2.0)

    def svec_idx(r: int, c: int) -> Tuple[int, float]:
        i, j = (r, c) if r <= c else (c, r)
        return j * (j + 1) // 2 + i, (1.0 if r == c else sq2)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    b_vec = np.zeros((K + 1) * dim_S, dtype=np.float64)

    # Basis matrices E_{ab}
    # For each mode k, constraint M_k(P) - I >= 0  <=>  -M_k(P) + s_k = -I
    for k_idx, Ak in enumerate(A_list):
        off = k_idx * dim_S
        for i in range(n):
            idx, sc = svec_idx(i, i)
            b_vec[off + idx] = -1.0 * sc

        p_idx = 0
        for b in range(n):
            for a in range(b + 1):
                if mode_time == "continuous":
                    # -M_k(E_{ab}) = A_k^T E_{ab} + E_{ab} A_k
                    if a == b:
                        ra = Ak[a, :]
                        idx, sc = svec_idx(a, a)
                        rows.append(off + idx); cols.append(p_idx); vals.append(2.0 * ra[a] * sc)
                        for r in range(n):
                            if r != a and abs(ra[r]) > 0.0:
                                idx, sc = svec_idx(r, a)
                                rows.append(off + idx); cols.append(p_idx); vals.append(ra[r] * sc)
                    else:
                        ra, rb = Ak[a, :], Ak[b, :]
                        idx, sc = svec_idx(a, a)
                        rows.append(off + idx); cols.append(p_idx); vals.append(2.0 * rb[a] * sc)
                        idx, sc = svec_idx(b, b)
                        rows.append(off + idx); cols.append(p_idx); vals.append(2.0 * ra[b] * sc)
                        idx, sc = svec_idx(a, b)
                        rows.append(off + idx); cols.append(p_idx); vals.append((ra[a] + rb[b]) * sc)
                        for r in range(n):
                            if r != a and r != b:
                                if abs(ra[r]) > 0.0:
                                    idx, sc = svec_idx(r, b)
                                    rows.append(off + idx); cols.append(p_idx); vals.append(ra[r] * sc)
                                if abs(rb[r]) > 0.0:
                                    idx, sc = svec_idx(r, a)
                                    rows.append(off + idx); cols.append(p_idx); vals.append(rb[r] * sc)
                else:
                    # -M_k(E_{ab}) = A_k^T E_{ab} A_k - E_{ab}
                    if a == b:
                        M = np.outer(Ak[a, :], Ak[a, :])
                        M[a, a] -= 1.0
                    else:
                        M = np.outer(Ak[a, :], Ak[b, :]) + np.outer(Ak[b, :], Ak[a, :])
                        M[a, b] -= 1.0
                        M[b, a] -= 1.0
                    for j in range(n):
                        for i in range(j + 1):
                            v = M[i, j]
                            if abs(v) > 1e-15:
                                idx, sc = svec_idx(i, j)
                                rows.append(off + idx); cols.append(p_idx); vals.append(v * sc)
                p_idx += 1

    # Cap constraint: t I - P >= 0  <=>  P - t I + s_cap = 0
    off_cap = K * dim_S
    p_idx = 0
    for b in range(n):
        for a in range(b + 1):
            idx, sc = svec_idx(a, b)
            rows.append(off_cap + idx); cols.append(p_idx); vals.append(sc)
            p_idx += 1
    for i in range(n):
        idx, sc = svec_idx(i, i)
        rows.append(off_cap + idx); cols.append(dim_P); vals.append(-1.0 * sc)

    A_mat = sp.csc_matrix((vals, (rows, cols)), shape=((K + 1) * dim_S, dim_x))
    P_zero = sp.csc_matrix((dim_x, dim_x))
    c_vec = np.zeros(dim_x, dtype=np.float64)
    c_vec[dim_P] = 1.0
    cones = [clarabel.PSDTriangleConeT(n) for _ in range(K + 1)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.time_limit = 25.0
    t_setup = time.perf_counter() - t0

    t1 = time.perf_counter()
    solver = clarabel.DefaultSolver(P_zero, c_vec, A_mat, b_vec, cones, settings)
    sol = solver.solve()
    t_solve = time.perf_counter() - t1

    x = np.array(sol.x)
    t_val = float(x[dim_P])
    P = np.zeros((n, n), dtype=np.float64)
    p_idx = 0
    for b in range(n):
        for a in range(b + 1):
            P[a, b] = x[p_idx]; P[b, a] = x[p_idx]
            p_idx += 1
    ev_P = np.linalg.eigvalsh(P)
    return {
        "solver": "clarabel",
        "status": str(sol.status),
        "iters": int(sol.iterations),
        "T_setup_s": t_setup,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "t_opt": t_val,
        "lam_min_P": float(ev_P[0]),
    }


# ---------------------------------------------------------------------------
# 4. Killer Steelman: Outer lambda Quasi-Newton (BFGS) + Inner Hamiltonian/ARE
# ---------------------------------------------------------------------------

def solve_outer_qn_are_lure(
    inst: Dict[str, Any],
    tol_gamma: float = 1e-6,
    max_outer_iters: int = 80,
) -> Dict[str, Any]:
    """
    Leader's Killer Steelman:
    Outer low-dimensional Quasi-Newton (L-BFGS-B on u = log(lambda) in R^m)
    using EXACT frequency-domain Envelope-Theorem gradient + Inner 2n x 2n
    Hamiltonian eigenvalue bisection, followed by final CARE certificate P > 0.
    """
    t0_all = time.perf_counter()
    A = inst["A"]
    Bq = inst["Bq"]
    Cq = inst["Cq"]
    Bw = inst["Bw"]
    Q0 = inst["Q0"]
    n, m, p_w = inst["n"], inst["m"], inst["p_w"]

    # Precompute Schur of A once for fast resolvent (j*omega I - T)^{-1} in gradient!
    T, Q_schur = scipy.linalg.schur(A, output="real")
    Bq_t = Q_schur.T @ Bq
    Cq_t = Cq @ Q_schur
    Bw_t = Q_schur.T @ Bw
    Q0_t = Q_schur.T @ Q0 @ Q_schur
    B_aug = np.hstack([Bq_t, Bw_t])
    Bq_Cq = Bq_t @ Cq_t
    A_tilde = T + 0.5 * Bq_Cq
    t_setup = time.perf_counter() - t0_all

    eval_stats = {"ham_eig_calls": 0, "outer_evals": 0}

    def _build_hamiltonian(lam: np.ndarray, gamma2: float) -> np.ndarray:
        inv_2lam = 0.5 / lam
        G = (Bq_t * inv_2lam[None, :]) @ Bq_t.T + (1.0 / gamma2) * (Bw_t @ Bw_t.T)
        Qt = Q0_t + 0.5 * (Cq_t.T * lam[None, :]) @ Cq_t
        H = np.empty((2 * n, 2 * n), dtype=np.float64)
        H[:n, :n] = A_tilde
        H[:n, n:] = G
        H[n:, :n] = -Qt
        H[n:, n:] = -A_tilde.T
        return H

    def _has_imag_eig(H: np.ndarray, imag_tol: float = 1e-6) -> Tuple[bool, List[float]]:
        eval_stats["ham_eig_calls"] += 1
        ev = np.linalg.eigvals(H)
        re_abs = np.abs(np.real(ev))
        scale = np.maximum(1.0, np.abs(ev))
        rel_re = re_abs / scale
        mask = (rel_re < imag_tol) & (np.imag(ev) >= -1e-9)
        if np.any(mask):
            ws = sorted(set(float(abs(np.imag(z))) for z in ev[mask]))
            return True, ws
        idx = int(np.argmin(rel_re))
        return False, [float(abs(np.imag(ev[idx])))]

    last_gamma2 = [2.0]

    def _eval_gamma2_and_grad(u: np.ndarray) -> Tuple[float, np.ndarray]:
        eval_stats["outer_evals"] += 1
        lam = np.exp(np.clip(u, -12.0, 12.0))
        # Warm-started bracket around last_gamma2
        g0 = max(1e-3, last_gamma2[0])
        hi = g0 * 1.5
        has_im, ws_crit = _has_imag_eig(_build_hamiltonian(lam, hi))
        while has_im and hi < 1e8:
            hi *= 4.0
            has_im, ws_crit = _has_imag_eig(_build_hamiltonian(lam, hi))
        if has_im:
            return 1e8, np.zeros(m, dtype=np.float64)

        lo = 0.0
        cand = hi * 0.5
        while cand > 1e-6:
            has_im_c, ws_c = _has_imag_eig(_build_hamiltonian(lam, cand))
            if has_im_c:
                lo = cand
                ws_crit = ws_c
                break
            hi = cand
            cand *= 0.5

        while (hi - lo) > tol_gamma * max(1.0, hi):
            mid = 0.5 * (lo + hi)
            has_im_m, ws_m = _has_imag_eig(_build_hamiltonian(lam, mid))
            if has_im_m:
                lo = mid
                ws_crit = ws_m
            else:
                hi = mid

        gamma2 = hi
        last_gamma2[0] = gamma2

        # Pick the exact active critical frequency w_crit minimizing lambda_min(Psi(w))
        I_n = np.eye(n, dtype=np.complex128)
        best_ev = float("inf")
        best_grad = np.zeros(m, dtype=np.float64)
        # Also test midpoints of close frequency pairs from lo
        cand_ws = list(ws_crit)
        if len(ws_crit) >= 2:
            for k in range(len(ws_crit) - 1):
                cand_ws.append(0.5 * (ws_crit[k] + ws_crit[k + 1]))
        for w_c in cand_ws[:6]:
            M_res = 1j * w_c * I_n - T
            X_aug = scipy.linalg.solve(M_res, B_aug)
            Xq = X_aug[:, :m]
            Xw = X_aug[:, m:]
            G_qq = Cq_t @ Xq
            G_qw = Cq_t @ Xw
            N_freq = m + p_w
            Psi = np.zeros((N_freq, N_freq), dtype=np.complex128)
            Psi[:m, :m] = np.diag(2.0 * lam) - (lam[:, None] * G_qq) - (G_qq.conj().T * lam[None, :])
            Psi[:m, m:] = -(lam[:, None] * G_qw)
            Psi[m:, :m] = -(G_qw.conj().T * lam[None, :])
            Psi[m:, m:] = gamma2 * np.eye(p_w, dtype=np.complex128)
            Psi -= X_aug.conj().T @ (Q0_t @ X_aug)
            Psi = 0.5 * (Psi + Psi.conj().T)
            ev_p, vec_p = np.linalg.eigh(Psi)
            if float(ev_p[0]) < best_ev:
                best_ev = float(ev_p[0])
                v = vec_p[:, 0]
                vq = v[:m]
                vw = v[m:]
                denom = max(1e-14, float(np.real(np.vdot(vw, vw))))
                G_tot_v = G_qq @ vq + G_qw @ vw
                dPsi_dlam = 2.0 * (np.abs(vq) ** 2 - np.real(np.conj(vq) * G_tot_v))
                best_grad = (-dPsi_dlam / denom) * lam
        return gamma2, best_grad

    t_solve_start = time.perf_counter()
    u0 = np.zeros(m, dtype=np.float64)
    bounds = [(-12.0, 12.0)] * m
    res = scipy.optimize.minimize(
        _eval_gamma2_and_grad,
        u0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-9, "gtol": 1e-6, "maxiter": max_outer_iters},
    )
    lam_opt = np.exp(np.clip(res.x, -12.0, 12.0))
    gamma2_opt = float(res.fun)

    # Extract actual Lyapunov certificate P > 0 via ordered Real Schur of H(lam_opt, gamma2_opt*(1+1e-5))
    H_final = _build_hamiltonian(lam_opt, gamma2_opt * (1.0 + 1e-5))
    T_h, Z_h, sdim = scipy.linalg.schur(H_final, output="real", sort="lhp")
    cert_ok = False
    lam_min_P = float("nan")
    lam_min_S = float("nan")
    if sdim == n:
        U11 = Z_h[:n, :n]
        U21 = Z_h[n:, :n]
        P_t = scipy.linalg.solve(U11.T, U21.T).T
        P_t = 0.5 * (P_t + P_t.T)
        P_orig = Q_schur @ P_t @ Q_schur.T
        P_orig = 0.5 * (P_orig + P_orig.T)
        ev_P = np.linalg.eigvalsh(P_orig)
        lam_min_P = float(ev_P[0])
        # Verify LMI feasibility
        N_tot = n + m + p_w
        S = np.zeros((N_tot, N_tot), dtype=np.float64)
        S[:n, :n] = -(A.T @ P_orig + P_orig @ A) - Q0
        S[:n, n:n + m] = -P_orig @ Bq - Cq.T * lam_opt[None, :]
        S[n:n + m, :n] = S[:n, n:n + m].T
        S[:n, n + m:] = -P_orig @ Bw
        S[n + m:, :n] = S[:n, n + m:].T
        S[n:n + m, n:n + m] = np.diag(2.0 * lam_opt)
        S[n + m:, n + m:] = gamma2_opt * (1.0 + 1e-5) * np.eye(p_w)
        lam_min_S = float(np.linalg.eigvalsh(0.5 * (S + S.T))[0])
        cert_ok = (lam_min_P > 0.0 and lam_min_S >= -1e-5)

    t_solve = time.perf_counter() - t_solve_start
    return {
        "solver": "outer_qn_are",
        "status": "converged" if (res.success or cert_ok) else f"stopped({res.message})",
        "outer_iters": int(res.nit),
        "outer_evals": int(eval_stats["outer_evals"]),
        "ham_eig_calls": int(eval_stats["ham_eig_calls"]),
        "T_setup_s": t_setup,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "gamma2": gamma2_opt,
        "gamma": math.sqrt(max(0.0, gamma2_opt)),
        "lam_min_P": lam_min_P,
        "lam_min_S": lam_min_S,
        "cert_ok": cert_ok,
    }


# ---------------------------------------------------------------------------
# 5. Single-Loop Restarted Halpern-PDHG: SchurKYP-GPU & Veto-1d / 1g / 1a / 1c
# ---------------------------------------------------------------------------

class _CPUScipyLyapunov:
    """Veto-1d: CPU scipy.linalg.solve_continuous_lyapunov (LAPACK dtrsyl) on Schur T."""

    def __init__(self, T_np: np.ndarray, device: torch.device):
        self.T = np.ascontiguousarray(T_np, dtype=np.float64)
        self.TT = np.ascontiguousarray(T_np.T, dtype=np.float64)
        self.device = device

    def solve_forward(self, Y: torch.Tensor, negate_rhs: bool = True) -> torch.Tensor:
        Y_np = Y.detach().cpu().numpy()
        rhs = -Y_np if negate_rhs else Y_np
        P_np = scipy.linalg.solve_continuous_lyapunov(self.TT, rhs)
        P_np = 0.5 * (P_np + P_np.T)
        return torch.as_tensor(P_np, dtype=torch.float64, device=self.device)

    def solve_adjoint(self, Z: torch.Tensor, negate_rhs: bool = True) -> torch.Tensor:
        Z_np = Z.detach().cpu().numpy()
        rhs = -Z_np if negate_rhs else Z_np
        W_np = scipy.linalg.solve_continuous_lyapunov(self.T, rhs)
        W_np = 0.5 * (W_np + W_np.T)
        return torch.as_tensor(W_np, dtype=torch.float64, device=self.device)


def solve_schurkyp_lure(
    inst: Dict[str, Any],
    device: torch.device,
    backend: str = "gpu_wavefront",
    proj_mode: str = "partial",
    max_iters: int = 4000,
    tol_stop: float = 1e-6,
    check_every: int = 25,
    outer_block: Optional[int] = None,
    rho_ref: float = 0.0,
) -> Dict[str, Any]:
    """
    Single-loop Restarted Halpern-PDHG in Schur-Lyapunov Y-coordinates:
      backend='gpu_wavefront': SchurKYP-GPU (two-level CUDA wavefront Bartels-Stewart + CUDAGraph)
      backend='gpu_sign':      Veto-1g-Sign (4-line pure DGEMM matrix-sign, ZERO CPU dgees!)
      backend='gpu_smith':     Veto-1g-Smith (15-line pure DGEMM Cayley+Squared-Smith, ZERO CPU dgees!)
      backend='cpu_scipy':     Veto-1d (CPU LAPACK dtrsyl)
    proj_mode:
      'full':    dense torch.linalg.eigh every iteration
      'partial': WarmStartBlockLanczosPosProj (P0-1 Amdahl-wall breaker exploiting low-rank Z*)
    Supports optional Family 3 explicit P upper bound: beta_cap * I_n - P >= 0.
    """
    n, m, p_w = inst["n"], inst["m"], inst["p_w"]
    N = n + m + p_w
    beta_cap = inst.get("beta_cap", None)
    norm_A_2 = inst.get("norm_A_2", float(np.linalg.norm(inst["A"], 2)))

    # --- T_setup: CPU dgees (only for Schur backends) + backend init + block scaling + power iter ---
    t_setup_0 = time.perf_counter()
    use_schur = backend in ("gpu_wavefront", "cpu_scipy")
    if use_schur:
        t_dgees_0 = time.perf_counter()
        T_np, Q_np = scipy.linalg.schur(inst["A"], output="real")
        t_dgees = time.perf_counter() - t_dgees_0
        Q_t = torch.as_tensor(Q_np, dtype=torch.float64, device=device)
        T_t = torch.as_tensor(T_np, dtype=torch.float64, device=device)
        Bq_t = Q_t.T @ torch.as_tensor(inst["Bq"], dtype=torch.float64, device=device)
        Cq_t = torch.as_tensor(inst["Cq"], dtype=torch.float64, device=device) @ Q_t
        Bw_t = Q_t.T @ torch.as_tensor(inst["Bw"], dtype=torch.float64, device=device)
        Q0_t = Q_t.T @ torch.as_tensor(inst["Q0"], dtype=torch.float64, device=device) @ Q_t
        Q0_t = 0.5 * (Q0_t + Q0_t.T)
    else:
        # Veto-1g-Sign / Veto-1g-Smith run directly in original A coordinates: ZERO CPU dgees!
        t_dgees = 0.0
        T_np = inst["A"]
        Q_t = None
        T_t = torch.as_tensor(inst["A"], dtype=torch.float64, device=device)
        Bq_t = torch.as_tensor(inst["Bq"], dtype=torch.float64, device=device)
        Cq_t = torch.as_tensor(inst["Cq"], dtype=torch.float64, device=device)
        Bw_t = torch.as_tensor(inst["Bw"], dtype=torch.float64, device=device)
        Q0_t = torch.as_tensor(inst["Q0"], dtype=torch.float64, device=device)

    if outer_block is None:
        outer_block = 64 if n <= 256 else 128

    if backend == "gpu_wavefront":
        lyap = TwoLevelWavefrontLyapunov(T_np, device=device, outer_block=outer_block, inner_tile=32, use_cuda_graph=True)
    elif backend == "cpu_scipy":
        lyap = _CPUScipyLyapunov(T_np, device=device)
    elif backend == "gpu_sign":
        lyap = GPUSignFunctionLyapunov(T_np, device=device)
    elif backend == "gpu_smith":
        lyap = GPUSmithDoublingLyapunov(T_np, device=device)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # Block congruence scaling D = blkdiag(I_n, d_q I_m, d_w I_pw) via 6 power iterations
    def _est_block_op_norm(B_blk: torch.Tensor, steps: int = 6) -> float:
        Y_v = torch.eye(n, dtype=torch.float64, device=device) / math.sqrt(n)
        norm_est = 1.0
        for _ in range(steps):
            P_v = lyap.solve_forward(Y_v, negate_rhs=True)
            U = P_v @ B_blk
            norm_est = float(torch.linalg.norm(U).item())
            if norm_est < 1e-14:
                return 1e-6
            R_v = U @ B_blk.T
            R_v = 0.5 * (R_v + R_v.T)
            Y_v = lyap.solve_adjoint(R_v, negate_rhs=True)
            yn = float(torch.linalg.norm(Y_v).item())
            if yn < 1e-14:
                return norm_est
            Y_v = Y_v / yn
        return norm_est

    alpha_q = _est_block_op_norm(Bq_t, steps=6)
    alpha_w = _est_block_op_norm(Bw_t, steps=6)
    d_q = 1.0 / max(1e-3, alpha_q)
    d_w = 1.0 / max(1e-3, alpha_w)

    # Family 3 scaling s_beta so Y -> -s_beta * L_T^{-1}(Y) has operator norm ~ 1
    s_beta = 0.0
    if beta_cap is not None:
        Y_v = torch.eye(n, dtype=torch.float64, device=device) / math.sqrt(n)
        beta_est = 1.0
        for _ in range(5):
            P_v = lyap.solve_forward(Y_v, negate_rhs=True)
            beta_est = float(torch.linalg.norm(P_v).item())
            Y_v = lyap.solve_adjoint(P_v, negate_rhs=True)
            yn = float(torch.linalg.norm(Y_v).item())
            if yn > 1e-14:
                Y_v = Y_v / yn
        s_beta = 1.0 / max(1e-3, beta_est)

    Bq_s = d_q * Bq_t
    Cq_s = d_q * Cq_t
    Bw_s = d_w * Bw_t
    cq_row_sq = torch.sum(Cq_s * Cq_s, dim=1)
    s_lam = torch.sqrt(4.0 * (d_q ** 4) + 2.0 * cq_row_sq)
    s_t = (d_w ** 2) * math.sqrt(float(p_w))

    I_n = torch.eye(n, dtype=torch.float64, device=device)
    I_pw = torch.eye(p_w, dtype=torch.float64, device=device)
    inv_s_lam = 1.0 / s_lam
    c_t_hat = 1.0 / s_t

    t_lyap_acc = 0.0
    t_eigh_acc = 0.0

    def A_hat_fwd(Y: torch.Tensor, lam_h: torch.Tensor, t_h: float, track_time: bool = False):
        nonlocal t_lyap_acc
        if track_time:
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
        P = lyap.solve_forward(Y, negate_rhs=True)
        if track_time:
            torch.cuda.synchronize(device)
            t_lyap_acc += time.perf_counter() - ts

        lam = lam_h * inv_s_lam
        S = torch.zeros((N, N), dtype=torch.float64, device=device)
        S[:n, :n] = Y
        S12 = -(P @ Bq_s) - Cq_s.T * lam.unsqueeze(0)
        S13 = -(P @ Bw_s)
        S[:n, n:n + m] = S12
        S[n:n + m, :n] = S12.T
        S[:n, n + m:] = S13
        S[n + m:, :n] = S13.T
        S[n:n + m, n:n + m] = torch.diag((2.0 * d_q * d_q) * lam)
        S[n + m:, n + m:] = (t_h / math.sqrt(float(p_w))) * I_pw
        S_beta = (-s_beta * P) if beta_cap is not None else None
        return S, S_beta

    def A_hat_adj(Z_h: torch.Tensor, Z_bh: Optional[torch.Tensor], track_time: bool = False):
        nonlocal t_lyap_acc
        Z11 = Z_h[:n, :n]
        Z12 = Z_h[:n, n:n + m]
        Z13 = Z_h[:n, n + m:]
        Z22 = Z_h[n:n + m, n:n + m]
        Z33 = Z_h[n + m:, n + m:]

        R = Z12 @ Bq_s.T + Z13 @ Bw_s.T
        R = R + R.T
        if beta_cap is not None and Z_bh is not None:
            # S_beta = -s_beta P => <S_beta, Z_bh> = <-s_beta L^{-1}(Y), Z_bh> = <Y, -s_beta (L^*)^{-1}(Z_bh)>
            R = R + s_beta * Z_bh

        if track_time:
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
        W = lyap.solve_adjoint(R, negate_rhs=True)
        if track_time:
            torch.cuda.synchronize(device)
            t_lyap_acc += time.perf_counter() - ts

        gY = Z11 - W
        gY = 0.5 * (gY + gY.T)
        glam_h = (2.0 * d_q * d_q * torch.diagonal(Z22) - 2.0 * torch.sum(Cq_s * Z12.T, dim=1)) * inv_s_lam
        gt_h = float(torch.trace(Z33).item()) / math.sqrt(float(p_w))
        return gY, glam_h, gt_h

    # Exact operator norm L = ||A_hat||_2 via 10 power iterations
    Y_p = torch.randn((n, n), dtype=torch.float64, device=device)
    Y_p = 0.5 * (Y_p + Y_p.T)
    lam_p = torch.randn(m, dtype=torch.float64, device=device)
    t_p = 1.0
    L_est = 1.0
    for _ in range(10):
        nrm = math.sqrt(float(torch.sum(Y_p * Y_p).item()) + float(torch.sum(lam_p * lam_p).item()) + t_p * t_p)
        Y_p /= nrm; lam_p /= nrm; t_p /= nrm
        S_p, Sb_p = A_hat_fwd(Y_p, lam_p, t_p, track_time=False)
        sq = float(torch.sum(S_p * S_p).item())
        if Sb_p is not None:
            sq += float(torch.sum(Sb_p * Sb_p).item())
        L_est = math.sqrt(sq)
        Y_p, lam_p, t_p = A_hat_adj(S_p, Sb_p, track_time=False)
    L_op = max(1.0, L_est * 1.05)

    C0_h = torch.zeros((N, N), dtype=torch.float64, device=device)
    C0_h[:n, :n] = Q0_t
    C0_bh = (-s_beta * beta_cap * I_n) if beta_cap is not None else None  # S_beta - C0_bh = s_beta*(beta_cap I - P)

    # Objective-RHS balancing: scale objective by kappa_c * s_t so ||c_hat|| == ||C0_h||_F (eliminates O(s_t) primal-dual mismatch!)
    c0_norm = float(torch.linalg.norm(Q0_t).item())
    if C0_bh is not None:
        c0_norm = math.sqrt(c0_norm * c0_norm + float(torch.sum(C0_bh * C0_bh).item()))
    kappa_c = max(1e-3, c0_norm)
    c_t_eff = kappa_c  # scaled objective is kappa_c * t_h => Z_orig = (1 / (kappa_c * s_t)) * D Z_h D
    inv_dual_scale = 1.0 / (kappa_c * s_t)

    proj_Z = (
        WarmStartBlockLanczosPosProj(N=N, device=device, k_init=12, n_probe=4, q_steps=2, warmup_full_iters=40, audit_every=120)
        if proj_mode == "partial" else None
    )
    proj_Zb = (
        WarmStartBlockLanczosPosProj(N=n, device=device, k_init=10, n_probe=4, q_steps=2, warmup_full_iters=40, audit_every=120)
        if (proj_mode == "partial" and beta_cap is not None) else None
    )

    torch.cuda.synchronize(device)
    t_setup = time.perf_counter() - t_setup_0

    # --- T_solve: Single-Loop Restarted Halpern-PDHG ---
    t_solve_0 = time.perf_counter()

    Y = Q0_t.clone()
    lam_h = s_lam.clone()
    t_h = 0.5 * s_t
    Z_h = torch.zeros((N, N), dtype=torch.float64, device=device)
    Z_bh = torch.zeros((n, n), dtype=torch.float64, device=device) if beta_cap is not None else None

    Y0 = Y.clone(); lam0 = lam_h.clone(); t0_v = t_h; Z0 = Z_h.clone()
    Z0_bh = Z_bh.clone() if Z_bh is not None else None

    eta = 0.98 / L_op
    omega = 1.0
    tau = eta / omega
    sigma = eta * omega

    k_inner = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    restarts = 0

    hit_1e5: Optional[Dict[str, Any]] = None
    hit_1e6: Optional[Dict[str, Any]] = None

    D_vec = torch.ones(N, dtype=torch.float64, device=device)
    D_vec[n:n + m] = d_q
    D_vec[n + m:] = d_w

    def _eval_kkt_cur(Y_c, lam_hc, t_hc, Z_hc, Z_bhc, check_P: bool = False):
        P_t = lyap.solve_forward(Y_c, negate_rhs=True)
        lam_c = lam_hc * inv_s_lam
        t_c = t_hc / s_t
        Z_cur = inv_dual_scale * ((D_vec[:, None] * Z_hc) * D_vec[None, :])
        Zb_cur = (inv_dual_scale * s_beta * Z_bhc) if (beta_cap is not None and Z_bhc is not None) else None
        return compute_lure_kkt_torch(
            T_t, Bq_t, Cq_t, Bw_t, Q0_t, P_t, lam_c, t_c, Z_cur,
            check_P_eigs=check_P, norm_A_2=norm_A_2, beta_cap=beta_cap, Z_beta=Zb_cur,
        )

    def _proj_psd(M: torch.Tensor, proj_obj: Optional[WarmStartBlockLanczosPosProj]) -> torch.Tensor:
        nonlocal t_eigh_acc
        torch.cuda.synchronize(device)
        te0 = time.perf_counter()
        if proj_obj is not None:
            Z_out = proj_obj.project(M)
        else:
            evals, evecs = torch.linalg.eigh(M)
            evals_pos = torch.clamp(evals, min=0.0)
            Z_out = (evecs * evals_pos.unsqueeze(0)) @ evecs.T
            Z_out = 0.5 * (Z_out + Z_out.T)
        torch.cuda.synchronize(device)
        t_eigh_acc += time.perf_counter() - te0
        return Z_out

    for it in range(1, max_iters + 1):
        gY, glam_h, gt_h = A_hat_adj(Z_h, Z_bh, track_time=True)
        Y_tilde = Y + tau * gY
        lam_tilde = torch.clamp(lam_h + tau * glam_h, min=0.0)
        t_tilde = max(0.0, t_h - tau * (c_t_eff - gt_h))

        Y_bar = 2.0 * Y_tilde - Y
        lam_bar = 2.0 * lam_tilde - lam_h
        t_bar = 2.0 * t_tilde - t_h

        S_bar_raw, Sb_bar_raw = A_hat_fwd(Y_bar, lam_bar, t_bar, track_time=True)
        S_bar = S_bar_raw - C0_h
        M_dual = Z_h - sigma * S_bar
        M_dual = 0.5 * (M_dual + M_dual.T)
        Z_tilde = _proj_psd(M_dual, proj_Z)

        if beta_cap is not None and Z_bh is not None and Sb_bar_raw is not None:
            Sb_bar = Sb_bar_raw - C0_bh
            Mb_dual = Z_bh - sigma * Sb_bar
            Mb_dual = 0.5 * (Mb_dual + Mb_dual.T)
            Zb_tilde = _proj_psd(Mb_dual, proj_Zb)
        else:
            Zb_tilde = None

        k_inner += 1
        w_cur = float(k_inner) / float(k_inner + 1)
        w_anc = 1.0 / float(k_inner + 1)
        if rho_ref > 0.0:
            c1 = 1.0 + rho_ref
            Y = w_cur * (c1 * Y_tilde - rho_ref * Y) + w_anc * Y0
            lam_h = w_cur * (c1 * lam_tilde - rho_ref * lam_h) + w_anc * lam0
            t_h = w_cur * (c1 * t_tilde - rho_ref * t_h) + w_anc * t0_v
            Z_h = w_cur * (c1 * Z_tilde - rho_ref * Z_h) + w_anc * Z0
            if Z_bh is not None and Zb_tilde is not None and Z0_bh is not None:
                Z_bh = w_cur * (c1 * Zb_tilde - rho_ref * Z_bh) + w_anc * Z0_bh
        else:
            Y = w_cur * Y_tilde + w_anc * Y0
            lam_h = w_cur * lam_tilde + w_anc * lam0
            t_h = w_cur * t_tilde + w_anc * t0_v
            Z_h = w_cur * Z_tilde + w_anc * Z0
            if Z_bh is not None and Zb_tilde is not None and Z0_bh is not None:
                Z_bh = w_cur * Zb_tilde + w_anc * Z0_bh

        if it % check_every == 0 or it == max_iters:
            kkt = _eval_kkt_cur(Y, lam_h, t_h, Z_h, Z_bh, check_P=False)
            r_cur = kkt["kkt_op"]  # P0-4 standard DIMACS/SCS operator-norm KKT
            torch.cuda.synchronize(device)
            elapsed_solve = time.perf_counter() - t_solve_0

            if hit_1e5 is None and r_cur <= 1e-5:
                hit_1e5 = {
                    "iter": it,
                    "T_solve_s": elapsed_solve,
                    "T_total_s": t_setup + elapsed_solve,
                    "kkt_op": r_cur,
                    "kkt_rel": kkt["kkt_rel"],
                    "kkt_strict": kkt["kkt_strict"],
                    "gamma2": kkt["p_obj"],
                }
            if hit_1e6 is None and r_cur <= 1e-6:
                hit_1e6 = {
                    "iter": it,
                    "T_solve_s": elapsed_solve,
                    "T_total_s": t_setup + elapsed_solve,
                    "kkt_op": r_cur,
                    "kkt_rel": kkt["kkt_rel"],
                    "kkt_strict": kkt["kkt_strict"],
                    "gamma2": kkt["p_obj"],
                }

            if r_cur <= tol_stop:
                break

            if r_anchor == float("inf"):
                r_anchor = r_cur
            need_restart = (
                (r_cur <= 0.25 * r_anchor)
                or (r_cur <= 0.85 * r_anchor and r_cur > r_prev)
                or (k_inner >= max(80, int(0.36 * it)))
            )
            if need_restart and k_inner >= 20:
                dx = math.sqrt(
                    float(torch.sum((Y - Y0) ** 2).item())
                    + float(torch.sum((lam_h - lam0) ** 2).item())
                    + (t_h - t0_v) ** 2
                )
                dz_sq = float(torch.sum((Z_h - Z0) ** 2).item())
                if Z_bh is not None and Z0_bh is not None:
                    dz_sq += float(torch.sum((Z_bh - Z0_bh) ** 2).item())
                dz = math.sqrt(dz_sq)
                if dx > 1e-14 and dz > 1e-14:
                    omega = math.exp(0.5 * math.log(omega) + 0.5 * math.log(dz / dx))
                    omega = max(1e-4, min(1e4, omega))
                    tau = eta / omega
                    sigma = eta * omega
                Y0 = Y.clone(); lam0 = lam_h.clone(); t0_v = t_h; Z0 = Z_h.clone()
                if Z_bh is not None:
                    Z0_bh = Z_bh.clone()
                k_inner = 0
                r_anchor = r_cur
                restarts += 1
            r_prev = r_cur

    torch.cuda.synchronize(device)
    t_solve = time.perf_counter() - t_solve_0

    # Final exact verification in ORIGINAL coordinates
    P_t = lyap.solve_forward(Y, negate_rhs=True)
    lam_orig = lam_h * inv_s_lam
    t_orig = t_h / s_t
    Z_cur = inv_dual_scale * ((D_vec[:, None] * Z_h) * D_vec[None, :])
    Zb_cur = (inv_dual_scale * s_beta * Z_bh) if (beta_cap is not None and Z_bh is not None) else None
    if use_schur and Q_t is not None:
        P_orig = Q_t @ P_t @ Q_t.T
        P_orig = 0.5 * (P_orig + P_orig.T)
        Z_orig = Z_cur.clone()
        Z_orig[:n, :n] = Q_t @ Z_cur[:n, :n] @ Q_t.T
        Z_orig[:n, n:] = Q_t @ Z_cur[:n, n:]
        Z_orig[n:, :n] = Z_orig[:n, n:].T
        Z_orig = 0.5 * (Z_orig + Z_orig.T)
        Zb_orig = (0.5 * (Q_t @ Zb_cur @ Q_t.T + (Q_t @ Zb_cur @ Q_t.T).T)) if Zb_cur is not None else None
    else:
        P_orig = 0.5 * (P_t + P_t.T)
        Z_orig = 0.5 * (Z_cur + Z_cur.T)
        Zb_orig = (0.5 * (Zb_cur + Zb_cur.T)) if Zb_cur is not None else None

    kkt_orig = compute_lure_kkt_torch(
        torch.as_tensor(inst["A"], dtype=torch.float64, device=device),
        torch.as_tensor(inst["Bq"], dtype=torch.float64, device=device),
        torch.as_tensor(inst["Cq"], dtype=torch.float64, device=device),
        torch.as_tensor(inst["Bw"], dtype=torch.float64, device=device),
        torch.as_tensor(inst["Q0"], dtype=torch.float64, device=device),
        P_orig, lam_orig, t_orig, Z_orig, check_P_eigs=True,
        norm_A_2=norm_A_2, beta_cap=beta_cap, Z_beta=Zb_orig,
    )

    return {
        "solver": f"schurkyp_{backend}_{proj_mode}",
        "backend": backend,
        "proj_mode": proj_mode,
        "iters": it,
        "restarts": restarts,
        "L_op": L_op,
        "T_setup_s": t_setup,
        "T_dgees_s": t_dgees,
        "T_setup_other_s": t_setup - t_dgees,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "T_lyap_s": t_lyap_acc,
        "T_eigh_s": t_eigh_acc,
        "T_other_s": max(0.0, t_solve - t_lyap_acc - t_eigh_acc),
        "lyap_frac": t_lyap_acc / max(1e-9, t_solve),
        "eigh_frac": t_eigh_acc / max(1e-9, t_solve),
        "ms_per_iter": 1e3 * t_solve / max(1, it),
        "gamma2": t_orig,
        "gamma": math.sqrt(max(0.0, t_orig)),
        "hit_1e5": hit_1e5,
        "hit_1e6": hit_1e6,
        "proj_Z_stats": (proj_Z.stats() if proj_Z is not None else None),
        "kkt_orig": kkt_orig,
    }


def solve_pcoord_pdhg_lure(
    inst: Dict[str, Any],
    device: torch.device,
    precond: str = "none",
    max_iters: int = 4000,
    tol_stop: float = 1e-6,
    check_every: int = 50,
    rho_ref: float = 0.0,
) -> Dict[str, Any]:
    """
    Identical Single-Loop Restarted Halpern-PDHG in raw P-coordinates:
      precond='none': Veto-1a (Raw unpreconditioned PDHG)
      precond='ruiz': Veto-1c (Diagonal congruence / Ruiz-Jacobi equilibrated PDHG)
    """
    n, m, p_w = inst["n"], inst["m"], inst["p_w"]
    N = n + m + p_w

    t_setup_0 = time.perf_counter()
    A = torch.as_tensor(inst["A"], dtype=torch.float64, device=device)
    Bq = torch.as_tensor(inst["Bq"], dtype=torch.float64, device=device)
    Cq = torch.as_tensor(inst["Cq"], dtype=torch.float64, device=device)
    Bw = torch.as_tensor(inst["Bw"], dtype=torch.float64, device=device)
    Q0 = torch.as_tensor(inst["Q0"], dtype=torch.float64, device=device)

    if precond == "ruiz":
        # Diagonal congruence D_x on state + block scaling on q, w (standard Ruiz/Jacobi for LMI)
        # Scale state by row/col norm of A: D_x = diag((||A_{i,:}|| + ||A_{:,i}||)^{-1/2})
        row_n = torch.linalg.norm(A, dim=1)
        col_n = torch.linalg.norm(A, dim=0)
        d_x = 1.0 / torch.sqrt(torch.clamp(0.5 * (row_n + col_n), min=1e-4))
        d_x = d_x / torch.mean(d_x)
        # Similarity/congruence on A: A_s = diag(d_x) A diag(d_x)^{-1}?
        # For congruence D S D >= 0 with D = blkdiag(D_x, d_q I, d_w I),
        # (1,1) block is -(D_x A^T P D_x + D_x P A D_x) = -(A_tilde^T P_tilde + P_tilde A_tilde)
        # where P_tilde = D_x P D_x and A_tilde = D_x^{-1} A D_x!
        inv_dx = 1.0 / d_x
        A_s = inv_dx[:, None] * A * d_x[None, :]
        # Estimate ||A_s||_2
        norm_A = float(torch.linalg.norm(A_s, 2).item())
        scale_P = 1.0 / max(1.0, 2.0 * norm_A)
        d_q = 1.0 / max(1e-3, float(torch.linalg.norm(inv_dx[:, None] * Bq).item()) * scale_P)
        d_w = 1.0 / max(1e-3, float(torch.linalg.norm(inv_dx[:, None] * Bw).item()) * scale_P)
        Bq_s = (inv_dx[:, None] * Bq) * d_q
        Cq_s = (Cq * d_x[None, :]) * d_q
        Bw_s = (inv_dx[:, None] * Bw) * d_w
        Q0_s = d_x[:, None] * Q0 * d_x[None, :]
        s_lam = torch.sqrt(4.0 * (d_q ** 4) + 2.0 * torch.sum(Cq_s * Cq_s, dim=1))
        s_t = (d_w ** 2) * math.sqrt(float(p_w))
    else:
        d_x = torch.ones(n, dtype=torch.float64, device=device)
        inv_dx = d_x
        d_q = 1.0
        d_w = 1.0
        A_s = A
        Bq_s = Bq
        Cq_s = Cq
        Bw_s = Bw
        Q0_s = Q0
        scale_P = 1.0
        s_lam = torch.ones(m, dtype=torch.float64, device=device)
        s_t = 1.0

    inv_s_lam = 1.0 / s_lam
    c_t_hat = 1.0 / s_t
    I_pw = torch.eye(p_w, dtype=torch.float64, device=device)

    def A_hat_fwd(P_h: torch.Tensor, lam_h: torch.Tensor, t_h: float) -> torch.Tensor:
        P_s = P_h * scale_P
        lam = lam_h * inv_s_lam
        AP = P_s @ A_s
        S = torch.zeros((N, N), dtype=torch.float64, device=device)
        S[:n, :n] = -(AP + AP.T)
        S12 = -(P_s @ Bq_s) - Cq_s.T * lam.unsqueeze(0)
        S13 = -(P_s @ Bw_s)
        S[:n, n:n + m] = S12
        S[n:n + m, :n] = S12.T
        S[:n, n + m:] = S13
        S[n + m:, :n] = S13.T
        S[n:n + m, n:n + m] = torch.diag((2.0 * d_q * d_q) * lam)
        S[n + m:, n + m:] = (t_h * (d_w * d_w / s_t)) * I_pw
        return S

    def A_hat_adj(Z_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        Z11 = Z_h[:n, :n]
        Z12 = Z_h[:n, n:n + m]
        Z13 = Z_h[:n, n + m:]
        Z22 = Z_h[n:n + m, n:n + m]
        Z33 = Z_h[n + m:, n + m:]
        AZ = A_s @ Z11
        ZB = Z12 @ Bq_s.T + Z13 @ Bw_s.T
        gP = -scale_P * (AZ + AZ.T + ZB + ZB.T)
        glam = (2.0 * d_q * d_q * torch.diagonal(Z22) - 2.0 * torch.sum(Cq_s * Z12.T, dim=1)) * inv_s_lam
        gt = float(torch.trace(Z33).item()) * (d_w * d_w / s_t)
        return gP, glam, gt

    # Power iteration for exact L_op
    P_p = torch.randn((n, n), dtype=torch.float64, device=device); P_p = 0.5 * (P_p + P_p.T)
    lam_p = torch.randn(m, dtype=torch.float64, device=device)
    t_p = 1.0
    L_est = 1.0
    for _ in range(12):
        nrm = math.sqrt(float(torch.sum(P_p * P_p).item()) + float(torch.sum(lam_p * lam_p).item()) + t_p * t_p)
        P_p /= nrm; lam_p /= nrm; t_p /= nrm
        Sp = A_hat_fwd(P_p, lam_p, t_p)
        L_est = float(torch.linalg.norm(Sp).item())
        P_p, lam_p, t_p = A_hat_adj(Sp)
    L_op = max(1.0, L_est * 1.05)

    C0_h = torch.zeros((N, N), dtype=torch.float64, device=device)
    C0_h[:n, :n] = Q0_s
    kappa_c = max(1e-3, float(torch.linalg.norm(Q0_s).item()))
    c_t_eff = kappa_c
    inv_dual_scale = 1.0 / (kappa_c * s_t)

    torch.cuda.synchronize(device)
    t_setup = time.perf_counter() - t_setup_0

    t_solve_0 = time.perf_counter()
    P_h = torch.eye(n, dtype=torch.float64, device=device) / scale_P
    lam_h = s_lam.clone()
    t_h = 0.5 * s_t
    Z_h = torch.zeros((N, N), dtype=torch.float64, device=device)
    P0 = P_h.clone(); lam0 = lam_h.clone(); t0_v = t_h; Z0 = Z_h.clone()

    eta = 0.98 / L_op
    omega = 1.0
    tau = eta / omega
    sigma = eta * omega
    k_inner = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    restarts = 0
    hit_1e5 = None
    hit_1e6 = None

    D_vec = torch.ones(N, dtype=torch.float64, device=device)
    D_vec[:n] = d_x
    D_vec[n:n + m] = d_q
    D_vec[n + m:] = d_w

    def _to_orig(P_hc, lam_hc, t_hc, Z_hc):
        P_s = P_hc * scale_P
        P_o = inv_dx[:, None] * P_s * inv_dx[None, :]
        P_o = 0.5 * (P_o + P_o.T)
        lam_o = lam_hc * inv_s_lam
        t_o = t_hc / s_t
        Z_o = inv_dual_scale * (D_vec[:, None] * Z_hc * D_vec[None, :])
        return P_o, lam_o, t_o, 0.5 * (Z_o + Z_o.T)

    for it in range(1, max_iters + 1):
        gP, glam_h, gt_h = A_hat_adj(Z_h)
        P_tilde = P_h + tau * gP
        lam_tilde = torch.clamp(lam_h + tau * glam_h, min=0.0)
        t_tilde = max(0.0, t_h - tau * (c_t_eff - gt_h))

        P_bar = 2.0 * P_tilde - P_h
        lam_bar = 2.0 * lam_tilde - lam_h
        t_bar = 2.0 * t_tilde - t_h

        S_bar = A_hat_fwd(P_bar, lam_bar, t_bar) - C0_h
        M_dual = 0.5 * ((Z_h - sigma * S_bar) + (Z_h - sigma * S_bar).T)
        evals, evecs = torch.linalg.eigh(M_dual)
        Z_tilde = (evecs * torch.clamp(evals, min=0.0).unsqueeze(0)) @ evecs.T
        Z_tilde = 0.5 * (Z_tilde + Z_tilde.T)

        k_inner += 1
        w_cur = float(k_inner) / float(k_inner + 1)
        w_anc = 1.0 / float(k_inner + 1)
        c1 = 1.0 + rho_ref
        P_h = w_cur * (c1 * P_tilde - rho_ref * P_h) + w_anc * P0
        lam_h = w_cur * (c1 * lam_tilde - rho_ref * lam_h) + w_anc * lam0
        t_h = w_cur * (c1 * t_tilde - rho_ref * t_h) + w_anc * t0_v
        Z_h = w_cur * (c1 * Z_tilde - rho_ref * Z_h) + w_anc * Z0

        if it % check_every == 0 or it == max_iters:
            P_o, lam_o, t_o, Z_o = _to_orig(P_h, lam_h, t_h, Z_h)
            kkt = compute_lure_kkt_torch(
                A, Bq, Cq, Bw, Q0, P_o, lam_o, t_o, Z_o, check_P_eigs=False,
                norm_A_2=inst.get("norm_A_2", None),
            )
            r_cur = kkt["kkt_op"]
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_solve_0
            if hit_1e5 is None and r_cur <= 1e-5:
                hit_1e5 = {"iter": it, "T_solve_s": elapsed, "T_total_s": t_setup + elapsed, "kkt_op": r_cur, "kkt_rel": kkt["kkt_rel"], "kkt_strict": kkt["kkt_strict"], "gamma2": t_o}
            if hit_1e6 is None and r_cur <= 1e-6:
                hit_1e6 = {"iter": it, "T_solve_s": elapsed, "T_total_s": t_setup + elapsed, "kkt_op": r_cur, "kkt_rel": kkt["kkt_rel"], "kkt_strict": kkt["kkt_strict"], "gamma2": t_o}
            if r_cur <= tol_stop:
                break
            if r_anchor == float("inf"):
                r_anchor = r_cur
            need_restart = (
                (r_cur <= 0.25 * r_anchor)
                or (r_cur <= 0.85 * r_anchor and r_cur > r_prev)
                or (k_inner >= max(80, int(0.36 * it)))
            )
            if need_restart and k_inner >= 20:
                dx = math.sqrt(float(torch.sum((P_h - P0) ** 2).item()) + float(torch.sum((lam_h - lam0) ** 2).item()) + (t_h - t0_v) ** 2)
                dz = float(torch.linalg.norm(Z_h - Z0).item())
                if dx > 1e-14 and dz > 1e-14:
                    omega = max(1e-4, min(1e4, math.exp(0.5 * math.log(omega) + 0.5 * math.log(dz / dx))))
                    tau = eta / omega
                    sigma = eta * omega
                P0 = P_h.clone(); lam0 = lam_h.clone(); t0_v = t_h; Z0 = Z_h.clone()
                k_inner = 0
                r_anchor = r_cur
                restarts += 1
            r_prev = r_cur

    torch.cuda.synchronize(device)
    t_solve = time.perf_counter() - t_solve_0
    P_o, lam_o, t_o, Z_o = _to_orig(P_h, lam_h, t_h, Z_h)
    kkt_orig = compute_lure_kkt_torch(
        A, Bq, Cq, Bw, Q0, P_o, lam_o, t_o, Z_o, check_P_eigs=True,
        norm_A_2=inst.get("norm_A_2", None),
    )
    return {
        "solver": f"pcoord_{precond}",
        "precond": precond,
        "iters": it,
        "restarts": restarts,
        "L_op": L_op,
        "T_setup_s": t_setup,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "ms_per_iter": 1e3 * t_solve / max(1, it),
        "gamma2": t_o,
        "gamma": math.sqrt(max(0.0, t_o)),
        "hit_1e5": hit_1e5,
        "hit_1e6": hit_1e6,
        "kkt_orig": kkt_orig,
    }


# ---------------------------------------------------------------------------
# 6. Multi-Mode K=4 Selective SSM Common Lyapunov Solvers
# ---------------------------------------------------------------------------

def solve_multimode_pdhg(
    inst: Dict[str, Any],
    device: torch.device,
    method: str = "schurkyp",
    max_iters: int = 3000,
    tol_stop: float = 1e-5,
    check_every: int = 25,
    rho_ref: float = 0.5,
) -> Dict[str, Any]:
    """
    Solve K-mode Common Lyapunov Contraction SDP:
      min t  s.t.  M_k(P) - I >= 0 (k=1..K),  t I - P >= 0
    method='schurkyp': Single-mode Real Schur reparameterization (Y = M_ref(P_tilde))
                       using GPU wavefront Bartels-Stewart (continuous) or Stein (discrete)
    method='raw_p':    Veto-1a unpreconditioned Restarted Halpern-PDHG in P-coordinates
    method='ruiz_p':   Veto-1c mode-normalized Restarted Halpern-PDHG in P-coordinates
    """
    n, K = inst["n"], inst["K"]
    mode_time = inst["mode_time"]
    A_list_np = inst["A_list"]

    t_setup_0 = time.perf_counter()
    A_orig_t = [torch.as_tensor(Ak, dtype=torch.float64, device=device) for Ak in A_list_np]
    I_n = torch.eye(n, dtype=torch.float64, device=device)

    t_dgees = 0.0
    if method == "schurkyp":
        # Reference mode: mean mode (continuous) or geometric-median/mean mode (discrete)
        # Normalize each continuous mode by its Frobenius norm before averaging so large-span Delta_k
        # does not drown out the slow Delta_k=0.05 mode!
        if mode_time == "continuous":
            norms = [float(np.linalg.norm(Ak, "fro")) for Ak in A_list_np]
            A_ref_np = sum(Ak / nm for Ak, nm in zip(A_list_np, norms)) / K
            A_ref_np = A_ref_np * float(np.median(norms))
        else:
            # Discrete: use mode with median spectral norm / mean mode (guaranteed Schur-stable)
            # Pick median-delta mode directly so it is guaranteed strictly Schur-stable!
            A_ref_np = A_list_np[K // 2]

        td0 = time.perf_counter()
        T_ref_np, Q_np = scipy.linalg.schur(A_ref_np, output="real")
        t_dgees = time.perf_counter() - td0

        Q_t = torch.as_tensor(Q_np, dtype=torch.float64, device=device)
        A_t = [Q_t.T @ Ak @ Q_t for Ak in A_orig_t]
        outer_b = 64 if n <= 256 else 128
        if mode_time == "continuous":
            lyap = TwoLevelWavefrontLyapunov(T_ref_np, device=device, outer_block=outer_b, inner_tile=32, use_cuda_graph=True)
        else:
            lyap = TwoLevelWavefrontStein(T_ref_np, device=device, outer_block=outer_b, inner_tile=32, use_cuda_graph=True)

        # Mode scaling s_k so each mode block has O(1) operator norm in Y-coords!
        mode_scales = []
        for Ak in A_t:
            # 4 power iterations of Y -> M_k(L_ref^{-1}(Y))
            Yv = I_n / math.sqrt(n)
            est = 1.0
            for _ in range(4):
                Pv = lyap.solve_forward(Yv, negate_rhs=True)
                if mode_time == "continuous":
                    Mv = -(Pv @ Ak + Ak.T @ Pv)
                else:
                    Mv = Pv - Ak.T @ Pv @ Ak
                est = float(torch.linalg.norm(Mv).item())
                if est < 1e-12:
                    est = 1.0
                    break
                if mode_time == "continuous":
                    Rv = -(Ak @ Mv + Mv @ Ak.T)
                else:
                    Rv = Mv - Ak @ Mv @ Ak.T
                Yv = lyap.solve_adjoint(Rv, negate_rhs=True)
                Yv = Yv / max(1e-12, float(torch.linalg.norm(Yv).item()))
            mode_scales.append(1.0 / max(1e-3, est))

        # Cap scaling s_cap so Y -> -L_ref^{-1}(Y) has norm ~ 1
        Yv = I_n / math.sqrt(n)
        cap_est = 1.0
        for _ in range(4):
            Pv = lyap.solve_forward(Yv, negate_rhs=True)
            cap_est = float(torch.linalg.norm(Pv).item())
            Yv = lyap.solve_adjoint(Pv, negate_rhs=True)
            Yv = Yv / max(1e-12, float(torch.linalg.norm(Yv).item()))
        s_cap = 1.0 / max(1e-3, cap_est)
        s_t = s_cap * math.sqrt(float(n))
        c_t_hat = 1.0 / s_t

        def fwd_op(Y: torch.Tensor, t_h: float):
            P = lyap.solve_forward(Y, negate_rhs=True)
            S_list = []
            for Ak, sk in zip(A_t, mode_scales):
                if mode_time == "continuous":
                    AP = P @ Ak
                    Mk = -(AP + AP.T)
                else:
                    Mk = P - Ak.T @ P @ Ak
                    Mk = 0.5 * (Mk + Mk.T)
                S_list.append(sk * Mk)
            S_cap = (t_h / math.sqrt(float(n))) * I_n - s_cap * P
            return S_list, S_cap

        def adj_op(Z_list: List[torch.Tensor], Z_cap: torch.Tensor):
            R = -s_cap * Z_cap
            for Ak, Zk, sk in zip(A_t, Z_list, mode_scales):
                if mode_time == "continuous":
                    AZ = Ak @ Zk
                    R = R - sk * (AZ + AZ.T)
                else:
                    R = R + sk * (Zk - Ak @ Zk @ Ak.T)
            R = 0.5 * (R + R.T)
            gY = lyap.solve_adjoint(R, negate_rhs=True)
            gt = float(torch.trace(Z_cap).item()) / math.sqrt(float(n))
            return gY, gt

        def recover_orig(Y, t_h, Z_list, Z_cap):
            P_t = lyap.solve_forward(Y, negate_rhs=True)
            P_o = 0.5 * (Q_t @ P_t @ Q_t.T + (Q_t @ P_t @ Q_t.T).T)
            t_o = t_h / s_t
            Z_o = [0.5 * sk * (Q_t @ Zk @ Q_t.T + (Q_t @ Zk @ Q_t.T).T) for Zk, sk in zip(Z_list, mode_scales)]
            Zc_o = 0.5 * s_cap * (Q_t @ Z_cap @ Q_t.T + (Q_t @ Z_cap @ Q_t.T).T)
            return P_o, t_o, Z_o, Zc_o
    else:
        # P-coordinates (raw_p or ruiz_p)
        A_t = A_orig_t
        if method == "ruiz_p":
            mode_scales = []
            for Ak in A_t:
                if mode_time == "continuous":
                    mode_scales.append(1.0 / max(1.0, 2.0 * float(torch.linalg.norm(Ak, 2).item())))
                else:
                    mode_scales.append(1.0 / max(1.0, 1.0 + float(torch.linalg.norm(Ak, 2).item()) ** 2))
            s_cap = 1.0
            s_t = math.sqrt(float(n))
        else:
            mode_scales = [1.0 for _ in range(K)]
            s_cap = 1.0
            s_t = 1.0
        c_t_hat = 1.0 / s_t

        def fwd_op(P: torch.Tensor, t_h: float):
            S_list = []
            for Ak, sk in zip(A_t, mode_scales):
                if mode_time == "continuous":
                    AP = P @ Ak
                    Mk = -(AP + AP.T)
                else:
                    Mk = P - Ak.T @ P @ Ak
                    Mk = 0.5 * (Mk + Mk.T)
                S_list.append(sk * Mk)
            S_cap = (t_h * (s_cap / s_t)) * I_n - s_cap * P
            return S_list, S_cap

        def adj_op(Z_list: List[torch.Tensor], Z_cap: torch.Tensor):
            gP = -s_cap * Z_cap
            for Ak, Zk, sk in zip(A_t, Z_list, mode_scales):
                if mode_time == "continuous":
                    AZ = Ak @ Zk
                    gP = gP - sk * (AZ + AZ.T)
                else:
                    gP = gP + sk * (Zk - Ak @ Zk @ Ak.T)
            gP = 0.5 * (gP + gP.T)
            gt = float(torch.trace(Z_cap).item()) * (s_cap / s_t)
            return gP, gt

        def recover_orig(P, t_h, Z_list, Z_cap):
            return 0.5 * (P + P.T), t_h / s_t, [sk * Zk for Zk, sk in zip(Z_list, mode_scales)], s_cap * Z_cap

    # Power iteration for operator norm L_op
    Xv = torch.randn((n, n), dtype=torch.float64, device=device); Xv = 0.5 * (Xv + Xv.T)
    tv = 1.0
    L_est = 1.0
    for _ in range(10):
        nrm = math.sqrt(float(torch.sum(Xv * Xv).item()) + tv * tv)
        Xv /= nrm; tv /= nrm
        Sl, Sc = fwd_op(Xv, tv)
        L_est = math.sqrt(sum(float(torch.sum(S * S).item()) for S in Sl) + float(torch.sum(Sc * Sc).item()))
        Xv, tv = adj_op(Sl, Sc)
    L_op = max(1.0, L_est * 1.05)

    torch.cuda.synchronize(device)
    t_setup = time.perf_counter() - t_setup_0

    # --- Solve ---
    t_solve_0 = time.perf_counter()
    X = I_n.clone()
    t_h = s_t * 2.0
    Z_list = [torch.zeros((n, n), dtype=torch.float64, device=device) for _ in range(K)]
    Z_cap = torch.zeros((n, n), dtype=torch.float64, device=device)
    X0 = X.clone(); t0_v = t_h
    Z0_list = [z.clone() for z in Z_list]; Z0_cap = Z_cap.clone()

    eta = 0.98 / L_op
    omega = max(1e-2, min(1e2, c_t_hat / max(1e-6, math.sqrt(sum(sk * sk * n for sk in mode_scales)))))
    tau = eta / omega
    sigma = eta * omega
    k_inner = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    restarts = 0
    hit_1e5 = None
    hit_1e6 = None

    for it in range(1, max_iters + 1):
        gX, gt = adj_op(Z_list, Z_cap)
        X_tilde = X + tau * gX
        t_tilde = max(0.0, t_h - tau * (c_t_hat - gt))

        X_bar = 2.0 * X_tilde - X
        t_bar = 2.0 * t_tilde - t_h

        Sl_bar, Sc_bar = fwd_op(X_bar, t_bar)
        # Batched PSD projection of all (K+1) n x n matrices in ONE batched torch.linalg.eigh call!
        M_batch = torch.stack(
            [0.5 * ((Z_list[k] - sigma * (Sl_bar[k] - mode_scales[k] * I_n))
                    + (Z_list[k] - sigma * (Sl_bar[k] - mode_scales[k] * I_n)).T)
             for k in range(K)]
            + [0.5 * ((Z_cap - sigma * Sc_bar) + (Z_cap - sigma * Sc_bar).T)],
            dim=0,
        )
        evals_b, evecs_b = torch.linalg.eigh(M_batch)
        Z_batch_tilde = (evecs_b * torch.clamp(evals_b, min=0.0).unsqueeze(1)) @ evecs_b.transpose(-1, -2)
        Z_batch_tilde = 0.5 * (Z_batch_tilde + Z_batch_tilde.transpose(-1, -2))

        k_inner += 1
        w_cur = float(k_inner) / float(k_inner + 1)
        w_anc = 1.0 / float(k_inner + 1)
        c1 = 1.0 + rho_ref
        X = w_cur * (c1 * X_tilde - rho_ref * X) + w_anc * X0
        t_h = w_cur * (c1 * t_tilde - rho_ref * t_h) + w_anc * t0_v
        for k in range(K):
            Z_list[k] = w_cur * (c1 * Z_batch_tilde[k] - rho_ref * Z_list[k]) + w_anc * Z0_list[k]
        Z_cap = w_cur * (c1 * Z_batch_tilde[K] - rho_ref * Z_cap) + w_anc * Z0_cap

        if it % check_every == 0 or it == max_iters:
            P_o, t_o, Z_o, Zc_o = recover_orig(X, t_h, Z_list, Z_cap)
            kkt = compute_multimode_kkt_torch(A_orig_t, P_o, t_o, Z_o, Zc_o, mode_time=mode_time, check_P_eigs=False)
            r_cur = kkt["kkt_rel"]
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_solve_0
            if hit_1e5 is None and r_cur <= 1e-5:
                hit_1e5 = {"iter": it, "T_solve_s": elapsed, "T_total_s": t_setup + elapsed, "kkt_rel": r_cur, "kkt_strict": kkt["kkt_strict"], "t_opt": t_o}
            if hit_1e6 is None and r_cur <= 1e-6:
                hit_1e6 = {"iter": it, "T_solve_s": elapsed, "T_total_s": t_setup + elapsed, "kkt_rel": r_cur, "kkt_strict": kkt["kkt_strict"], "t_opt": t_o}
            if r_cur <= tol_stop:
                break
            if r_anchor == float("inf"):
                r_anchor = r_cur
            need_restart = (
                (r_cur <= 0.25 * r_anchor)
                or (r_cur <= 0.85 * r_anchor and r_cur > r_prev)
                or (k_inner >= max(80, int(0.36 * it)))
            )
            if need_restart and k_inner >= 20:
                dx = math.sqrt(float(torch.sum((X - X0) ** 2).item()) + (t_h - t0_v) ** 2)
                dz = math.sqrt(
                    sum(float(torch.sum((Z_list[k] - Z0_list[k]) ** 2).item()) for k in range(K))
                    + float(torch.sum((Z_cap - Z0_cap) ** 2).item())
                )
                if dx > 1e-14 and dz > 1e-14:
                    omega = max(1e-4, min(1e4, math.exp(0.5 * math.log(omega) + 0.5 * math.log(dz / dx))))
                    tau = eta / omega
                    sigma = eta * omega
                X0 = X.clone(); t0_v = t_h
                Z0_list = [z.clone() for z in Z_list]; Z0_cap = Z_cap.clone()
                k_inner = 0
                r_anchor = r_cur
                restarts += 1
            r_prev = r_cur

    torch.cuda.synchronize(device)
    t_solve = time.perf_counter() - t_solve_0
    P_o, t_o, Z_o, Zc_o = recover_orig(X, t_h, Z_list, Z_cap)
    kkt_orig = compute_multimode_kkt_torch(A_orig_t, P_o, t_o, Z_o, Zc_o, mode_time=mode_time, check_P_eigs=True)
    return {
        "solver": method,
        "iters": it,
        "restarts": restarts,
        "L_op": L_op,
        "T_setup_s": t_setup,
        "T_dgees_s": t_dgees,
        "T_solve_s": t_solve,
        "T_total_s": t_setup + t_solve,
        "ms_per_iter": 1e3 * t_solve / max(1, it),
        "t_opt": t_o,
        "hit_1e5": hit_1e5,
        "hit_1e6": hit_1e6,
        "kkt_orig": kkt_orig,
    }
