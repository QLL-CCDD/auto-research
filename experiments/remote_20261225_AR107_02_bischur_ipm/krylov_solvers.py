"""GPU Preconditioned MINRES + RMINRES recycling + Veto-1a/1b/1e/1f steelman baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

from bischur_core import BalancedTwoLevelPrecond, SaddleSystem


@dataclass
class KrylovResult:
    x: torch.Tensor
    iters: int
    converged: bool
    precond_rel_res: float
    true_rel_res: float
    true_rel_res_fp64: float
    breakdown: bool
    recycled_ritz: Optional[torch.Tensor] = None  # (M, k) Schur-block Ritz vectors for Veto-1e


def preconditioned_minres(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    precond: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    tol: float = 1e-5,
    max_iters: int = 500,
    K_fp64_matvec: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    b_fp64: Optional[torch.Tensor] = None,
    check_true_every: int = 5,
    recycle_sys: Optional[SaddleSystem] = None,
    recycle_k: int = 0,
    recycle_max_basis: int = 64,
) -> KrylovResult:
    """Paige-Saunders Preconditioned MINRES with true residual verification and optional Veto-1e Ritz extraction."""
    device, dtype = b.device, b.dtype
    eps_tiny = 1e-30 if dtype == torch.float64 else 1e-14

    b_norm = torch.linalg.vector_norm(b).item()
    x = torch.zeros_like(b)
    if b_norm == 0.0:
        return KrylovResult(x, 0, True, 0.0, 0.0, 0.0, False)

    v_prev = torch.zeros_like(b)
    v = b.clone()
    z = precond(v)
    beta1_sq = torch.dot(v, z).item()
    if not math.isfinite(beta1_sq) or beta1_sq <= 0.0:
        return KrylovResult(x, 0, False, 1.0, 1.0, 1.0, True)
    beta1 = math.sqrt(beta1_sq)
    beta = beta1
    beta_super = 0.0

    w_prev2 = torch.zeros_like(b)
    w_prev = torch.zeros_like(b)

    c_old, c = 1.0, 1.0
    s_old, s = 0.0, 0.0
    eta = beta1
    phi_bar = beta1

    converged = False
    breakdown = False
    iters_done = 0

    # Optional: collect dual (Schur) slices of Krylov vectors for free Veto-1e Ritz recycling
    dual_cols = []
    collect_recycle = recycle_sys is not None and recycle_k > 0

    for k in range(1, max_iters + 1):
        iters_done = k
        z_scaled = z / beta
        v_scaled = v / beta
        if collect_recycle and len(dual_cols) < recycle_max_basis:
            # Store normalized dual part u_y = D_S^{1/2} z_y (approx eigenvector space of S_tilde)
            y_part = z_scaled[recycle_sys.N :]
            u_y = y_part / recycle_sys.inv_sqrt_dS.clamp_min(1e-30)
            nrm_u = torch.linalg.vector_norm(u_y).item()
            if nrm_u > 1e-14:
                dual_cols.append(u_y / nrm_u)

        Av = matvec(z_scaled)
        alpha = torch.dot(z_scaled, Av).item()
        if not math.isfinite(alpha):
            breakdown = True
            break

        v_next = Av - alpha * v_scaled - (beta_super * v_prev if k > 1 else 0.0)
        z_next = precond(v_next)
        beta_next_sq = torch.dot(v_next, z_next).item()
        if not math.isfinite(beta_next_sq):
            breakdown = True
            break
        if beta_next_sq < 0.0:
            if abs(beta_next_sq) < 1e-10 * beta1_sq:
                beta_next_sq = 0.0
            else:
                breakdown = True
                break
        beta_next = math.sqrt(beta_next_sq)

        eps_k = s_old * beta_super
        delta_bar = c_old * beta_super
        delta_k = c * delta_bar + s * alpha
        gamma_bar = -s * delta_bar + c * alpha

        gamma = math.hypot(gamma_bar, beta_next)
        if gamma < eps_tiny:
            if abs(phi_bar) <= tol * beta1:
                converged = True
            break

        c_new = gamma_bar / gamma
        s_new = beta_next / gamma

        w = (z_scaled - eps_k * w_prev2 - delta_k * w_prev) / gamma
        x = x + (c_new * eta) * w
        eta = -s_new * eta
        phi_bar = abs(eta)

        v_prev = v_scaled
        v = v_next
        z = z_next
        beta_super = beta_next
        beta = beta_next
        w_prev2 = w_prev
        w_prev = w
        c_old, s_old = c, s
        c, s = c_new, s_new

        precond_rel = phi_bar / beta1
        if precond_rel <= tol * 0.5 or (k % check_true_every == 0 and precond_rel <= tol * 5.0) or beta_next < eps_tiny:
            r_true = b - matvec(x)
            last_true = (torch.linalg.vector_norm(r_true) / b_norm).item()
            if last_true <= tol:
                converged = True
                break
            if beta_next < eps_tiny:
                break

    r_true = b - matvec(x)
    true_rel = (torch.linalg.vector_norm(r_true) / b_norm).item()
    if true_rel <= tol:
        converged = True

    if K_fp64_matvec is not None and b_fp64 is not None:
        r64 = b_fp64 - K_fp64_matvec(x.to(torch.float64))
        b64_n = torch.linalg.vector_norm(b_fp64).item()
        true_rel_64 = (torch.linalg.vector_norm(r64) / b64_n).item() if b64_n > 0 else 0.0
    else:
        true_rel_64 = true_rel

    recycled_ritz = None
    if collect_recycle and len(dual_cols) >= 2:
        # Extract smallest k Rayleigh-Ritz vectors of S_tilde from the free Krylov subspace!
        U_raw = torch.stack(dual_cols, dim=1)  # (M, m)
        Q_sub, _ = torch.linalg.qr(U_raw, mode="reduced")
        # Keep numerically independent columns (drop near-zero norm projections)
        E_sub, _, _ = recycle_sys.factored_gram(Q_sub, eps_reg=0.0)
        evals, evecs = torch.linalg.eigh(E_sub)
        k_take = min(recycle_k, Q_sub.shape[1])
        recycled_ritz = Q_sub @ evecs[:, :k_take]

    return KrylovResult(
        x=x,
        iters=iters_done,
        converged=converged,
        precond_rel_res=phi_bar / beta1,
        true_rel_res=true_rel,
        true_rel_res_fp64=true_rel_64,
        breakdown=breakdown,
        recycled_ritz=recycled_ritz,
    )


def estimate_lambda_max(sys: SaddleSystem, n_iters: int = 6, seed: int = 42) -> float:
    g = torch.Generator(device=sys.device)
    g.manual_seed(seed)
    v = torch.randn(sys.M, generator=g, device=sys.device, dtype=sys.dtype)
    v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
    lam = 1.0
    for _ in range(n_iters):
        w = sys.apply_S_tilde(v)
        nrm = torch.linalg.vector_norm(w).item()
        if nrm <= 1e-12:
            return 1.0
        lam = torch.dot(v, w).item()
        v = w / nrm
    return max(lam * 1.05, 1.0)


def make_chebyshev1_smoother(sys: SaddleSystem, lam_max: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Strictly SPD degree-1 polynomial smoother (2 half-SpMVs = exact parity with 2-SpMV BiSchur smoother!).

    p_1(x) = (1 - (1 - x/r1)(1 - x/r2)) / x = (1/r1 + 1/r2) - (1/(r1*r2)) * x
    With 2 Chebyshev nodes on [0.15*b, b], p_1(x) > 0 for all x in [0, b] (min at x=b is > 0).
    """
    b = max(lam_max, 1.0)
    a = 0.20 * b
    r1 = 0.5 * (a + b) + 0.5 * (b - a) * math.cos(math.pi / 4.0)
    r2 = 0.5 * (a + b) + 0.5 * (b - a) * math.cos(3.0 * math.pi / 4.0)
    # Check p_1(b) = (r1 + r2 - b) / (r1 * r2) = a / (r1 * r2) > 0 strictly!
    c0 = (1.0 / r1) + (1.0 / r2)
    c1 = -1.0 / (r1 * r2)

    def smoother(v: torch.Tensor) -> torch.Tensor:
        return c0 * v + c1 * sys.apply_S_tilde(v)

    return smoother


def make_chebyshev2_smoother(sys: SaddleSystem, lam_max: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Strictly SPD degree-2 polynomial smoother (4 half-SpMVs = stronger classical steelman)."""
    b = max(lam_max, 1.0)
    a = 0.10 * b
    roots = [0.5 * (a + b) + 0.5 * (b - a) * math.cos((2 * j - 1) * math.pi / 6.0) for j in (1, 2, 3)]
    inv_r = [1.0 / r for r in roots]
    c0 = inv_r[0] + inv_r[1] + inv_r[2]
    c1 = -(inv_r[0] * inv_r[1] + inv_r[1] * inv_r[2] + inv_r[0] * inv_r[2])
    c2 = inv_r[0] * inv_r[1] * inv_r[2]

    def smoother(v: torch.Tensor) -> torch.Tensor:
        sv = sys.apply_S_tilde(v)
        return c0 * v + sys.apply_S_tilde(c1 * v + c2 * sv)

    return smoother


def lanczos_smallest_ritz(
    sys: SaddleSystem,
    k_defl: int = 24,
    m_steps: int = 48,
    seed: int = 42,
) -> torch.Tensor:
    """Zero-ML Lanczos basis targeting the k_defl SMALLEST eigenvalues of S_tilde."""
    M = sys.M
    m_eff = min(m_steps, M)
    k_eff = min(k_defl, m_eff)
    g = torch.Generator(device=sys.device)
    g.manual_seed(seed)
    q = torch.randn(M, generator=g, device=sys.device, dtype=sys.dtype)
    q = q / torch.linalg.vector_norm(q).clamp_min(1e-12)

    Q = torch.zeros((M, m_eff), device=sys.device, dtype=sys.dtype)
    alphas = torch.zeros(m_eff, device=sys.device, dtype=torch.float64)
    betas = torch.zeros(max(m_eff - 1, 1), device=sys.device, dtype=torch.float64)

    q_prev = torch.zeros(M, device=sys.device, dtype=sys.dtype)
    beta_prev = 0.0
    actual = 0
    for j in range(m_eff):
        Q[:, j] = q
        actual = j + 1
        w = sys.apply_S_tilde(q)
        if j > 0:
            w = w - beta_prev * q_prev
        alpha = torch.dot(q, w).item()
        alphas[j] = alpha
        w = w - alpha * q
        if j > 0:
            proj = Q[:, : j + 1].transpose(0, 1) @ w
            w = w - Q[:, : j + 1] @ proj
        beta = torch.linalg.vector_norm(w).item()
        if beta < (1e-12 if sys.dtype == torch.float64 else 1e-6):
            break
        if j < m_eff - 1:
            betas[j] = beta
            q_prev = q
            q = w / beta
            beta_prev = beta

    T = torch.diag(alphas[:actual])
    if actual > 1:
        off = betas[: actual - 1]
        T = T + torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
    _, evecs = torch.linalg.eigh(T)
    k_take = min(k_eff, actual)
    return Q[:, :actual] @ evecs[:, :k_take].to(sys.dtype)


def randomized_nystrom_shifted(
    sys: SaddleSystem,
    lam_max: float,
    k_defl: int = 24,
    power_q: int = 2,
    seed: int = 42,
) -> torch.Tensor:
    """Zero-ML shifted Randomized Subspace Iteration on (lam_max*I - S_tilde) targeting smallest modes."""
    M = sys.M
    k_eff = min(k_defl, M)
    g = torch.Generator(device=sys.device)
    g.manual_seed(seed)
    Y = torch.randn((M, k_eff), generator=g, device=sys.device, dtype=sys.dtype)
    for _ in range(power_q):
        Y = lam_max * Y - sys.apply_S_tilde(Y)
        Y, _ = torch.linalg.qr(Y, mode="reduced")
    return Y


def build_veto1a_diag(sys: SaddleSystem) -> BalancedTwoLevelPrecond:
    return BalancedTwoLevelPrecond(sys, smoother_fn=lambda v: v, V_coarse=None)


def build_veto1b_cheb_nystrom(
    sys: SaddleSystem,
    k_defl: int = 24,
    cheb_deg: int = 1,
    power_q: int = 2,
    seed: int = 42,
) -> BalancedTwoLevelPrecond:
    lam_max = estimate_lambda_max(sys, n_iters=6, seed=seed)
    smoother = make_chebyshev1_smoother(sys, lam_max) if cheb_deg == 1 else make_chebyshev2_smoother(sys, lam_max)
    V = randomized_nystrom_shifted(sys, lam_max, k_defl=k_defl, power_q=power_q, seed=seed)
    return BalancedTwoLevelPrecond(sys, smoother_fn=smoother, V_coarse=V)


def build_veto1b_cheb_lanczos(
    sys: SaddleSystem,
    k_defl: int = 24,
    cheb_deg: int = 1,
    m_steps: int = 48,
    seed: int = 42,
) -> BalancedTwoLevelPrecond:
    lam_max = estimate_lambda_max(sys, n_iters=6, seed=seed)
    smoother = make_chebyshev1_smoother(sys, lam_max) if cheb_deg == 1 else make_chebyshev2_smoother(sys, lam_max)
    V = lanczos_smallest_ritz(sys, k_defl=k_defl, m_steps=m_steps, seed=seed)
    return BalancedTwoLevelPrecond(sys, smoother_fn=smoother, V_coarse=V)


def build_veto1e_recycled(
    sys: SaddleSystem,
    V_prev: Optional[torch.Tensor],
    cheb_deg: int = 1,
    seed: int = 42,
) -> BalancedTwoLevelPrecond:
    """Veto-1e (RMINRES): Zero-ML reuse of step k-1 smallest Ritz vectors."""
    if cheb_deg == 0:
        smoother = lambda v: v
    else:
        lam_max = estimate_lambda_max(sys, n_iters=5, seed=seed)
        smoother = make_chebyshev1_smoother(sys, lam_max) if cheb_deg == 1 else make_chebyshev2_smoother(sys, lam_max)
    return BalancedTwoLevelPrecond(sys, smoother_fn=smoother, V_coarse=V_prev)


def build_veto1f_static_laplacian(
    sys: SaddleSystem,
    V_static: torch.Tensor,
    cheb_deg: int = 1,
    seed: int = 42,
) -> BalancedTwoLevelPrecond:
    """Veto-1f (Static-Laplacian Deflation): Offline precomputed fixed-grid Laplacian eigenvectors."""
    if cheb_deg == 0:
        smoother = lambda v: v
    else:
        lam_max = estimate_lambda_max(sys, n_iters=5, seed=seed)
        smoother = make_chebyshev1_smoother(sys, lam_max) if cheb_deg == 1 else make_chebyshev2_smoother(sys, lam_max)
    return BalancedTwoLevelPrecond(sys, smoother_fn=smoother, V_coarse=V_static.to(device=sys.device, dtype=sys.dtype))
