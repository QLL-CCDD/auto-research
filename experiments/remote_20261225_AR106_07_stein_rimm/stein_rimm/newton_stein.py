"""Theorem 2B: Multiclass (K >= 3) Permutation-Invariant 1-Strongly-Concave Newton Subspace-Stein.

Features:
  - Row-centered whitened gate matrix A_c = W L - mean_row(W L) for exact permutation invariance.
  - Thin SVD subspace reduction of rank r = min(d, K - 1), handling d < K - 1 (e.g. NASCAR d=2, K=4),
    W = 0, and collinear/parallel rows with zero singular inversions.
  - Vectorized 1-strongly-concave damped Newton solver (H_j >= I_r unconditionally) in O(K r^3).
  - Exact implicit differentiation (IFT) with ZERO differentiation through SVD (0 NaNs on degenerate W=0
    or repeated singular values).
  - Subtraction-free sum-of-squares SPD covariance lift guaranteed positive definite in FP32.
"""

from __future__ import annotations

from typing import Tuple

import torch


def multiclass_newton_stein_tilt(
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    max_iter: int = 8,
    tol: float = 1e-6,
    jitter: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multiclass K-way softmax Stein moment tilting via 1-strongly-concave Newton Subspace-Stein.

    Gate: P(s_{t+1} = j | s_t = i, x_t) = softmax_j(W x_t + b).

    Args:
        mu:    (..., d)
        Sigma: (..., d, d)
        W:     (..., K, d)
        b:     (..., K)

    Returns:
        log_P:        (..., K) log transition probabilities (normalized via log_softmax)
        mu_tilted:    (..., K, d) tilted means for each target mode j=0..K-1
        Sigma_tilted: (..., K, d, d) subtraction-free SPD tilted covariances
    """
    orig_batch = mu.shape[:-1]
    d = mu.shape[-1]
    K = W.shape[-2]
    dtype = mu.dtype
    device = mu.device

    N = 1
    for s in orig_batch:
        N *= s

    mu_f = mu.reshape(N, d)
    Sigma_f = Sigma.reshape(N, d, d)
    W_f = W.reshape(N, K, d)
    b_f = b.reshape(N, K)

    eye_d = torch.eye(d, dtype=dtype, device=device)
    eye_K = torch.eye(K, dtype=dtype, device=device)

    Sigma_sym = 0.5 * (Sigma_f + Sigma_f.transpose(-1, -2))
    L = torch.linalg.cholesky(Sigma_sym + jitter * eye_d)  # (N, d, d)

    # Permutation-equivariant centered logits & whitened gate matrix
    m0 = torch.matmul(W_f, mu_f.unsqueeze(-1)).squeeze(-1) + b_f  # (N, K)
    m0_c = m0 - m0.mean(dim=-1, keepdim=True)  # (N, K)
    WL = torch.matmul(W_f, L)  # (N, K, d)
    A_c = WL - WL.mean(dim=-2, keepdim=True)  # (N, K, d)

    r = min(d, K - 1)
    eye_r = torch.eye(r, dtype=dtype, device=device)

    # --- Forward Newton solve in r-dimensional subspace (no_grad: avoids SVD backward NaNs) ---
    with torch.no_grad():
        A_c_det = A_c.detach()
        m0_det = m0_c.detach()

        # Thin SVD: A_c = U S V^T; since rows of A_c sum to 0, rank <= r = min(d, K - 1)
        U_full, S_full, Vh_full = torch.linalg.svd(A_c_det, full_matrices=False)
        U = U_full[:, :, :r]  # (N, K, r)
        S = S_full[:, :r]  # (N, r)
        V = Vh_full[:, :r, :].transpose(-1, -2)  # (N, d, r)
        M = U * S.unsqueeze(-2)  # (N, K, r), satisfies M @ V^T == A_c_det

        # Initialize eta = 0 for all (N, K) target branches
        eta = torch.zeros((N, K, r), dtype=dtype, device=device)
        m0_exp = m0_det.unsqueeze(1)  # (N, 1, K)
        E_exp = eye_K.unsqueeze(0)  # (1, K, K)

        def _obj_grad_hess(eta_cur: torch.Tensor):
            # logits: (N, K_branch, K_logit)
            logits = m0_exp + torch.matmul(eta_cur, M.transpose(-1, -2))
            log_p = torch.log_softmax(logits, dim=-1)
            log_p_jj = torch.diagonal(log_p, dim1=-2, dim2=-1)  # (N, K)
            obj = -0.5 * (eta_cur * eta_cur).sum(dim=-1) + log_p_jj  # (N, K)
            p = torch.softmax(logits, dim=-1)  # (N, K, K)
            grad = -eta_cur + torch.matmul(E_exp - p, M)  # (N, K, r)
            # H = I_r + M^T (diag(p) - p p^T) M  >= I_r
            M_bar = torch.matmul(p, M)  # (N, K, r)
            M_cent = M.unsqueeze(1) - M_bar.unsqueeze(2)  # (N, K, K, r)
            H = eye_r + torch.matmul((M_cent * p.unsqueeze(-1)).transpose(-1, -2), M_cent)  # (N, K, r, r)
            H = 0.5 * (H + H.transpose(-1, -2))
            return obj, grad, H

        eff_tol = tol if dtype == torch.float32 else min(tol, 1e-13)
        ls_eps = 1e-6 if dtype == torch.float32 else 1e-14
        for _ in range(max_iter):
            obj, grad, H = _obj_grad_hess(eta)
            if grad.abs().max() < eff_tol:
                break
            L_H = torch.linalg.cholesky(H)
            step = torch.cholesky_solve(grad.unsqueeze(-1), L_H).squeeze(-1)  # (N, K, r)

            # Vectorized Armijo backtracking line search (guaranteed ascent by 1-strong concavity)
            g_dot_s = (grad * step).sum(dim=-1)  # (N, K) >= 0
            alpha = torch.ones((N, K), dtype=dtype, device=device)
            accepted = torch.zeros((N, K), dtype=torch.bool, device=device)
            eta_next = eta.clone()

            for _ls in range(10):
                cand = eta + alpha.unsqueeze(-1) * step
                logits_c = m0_exp + torch.matmul(cand, M.transpose(-1, -2))
                log_p_c = torch.log_softmax(logits_c, dim=-1)
                obj_c = -0.5 * (cand * cand).sum(dim=-1) + torch.diagonal(log_p_c, dim1=-2, dim2=-1)
                ok = obj_c >= obj + 1e-4 * alpha * g_dot_s - ls_eps
                newly_ok = ok & (~accepted)
                eta_next = torch.where(newly_ok.unsqueeze(-1), cand, eta_next)
                accepted = accepted | ok
                if accepted.all():
                    break
                alpha = torch.where(accepted, alpha, 0.5 * alpha)

            eta = eta_next

        # Final Hessian & Cholesky at converged eta*
        _, _, H_final = _obj_grad_hess(eta)
        L_H_final = torch.linalg.cholesky(H_final)  # (N, K, r, r)

        # Lift optimum and inverse Hessian back to R^d (subtraction-free SPD!)
        z_det = torch.matmul(eta, V.transpose(-1, -2))  # (N, K, d)
        P_perp = eye_d.unsqueeze(0) - torch.matmul(V, V.transpose(-1, -2))  # (N, d, d)
        # Solve L_H_final @ L_H_inv = I_r  =>  L_H_inv^T = L_H_final^{-T}
        L_H_inv = torch.linalg.solve_triangular(
            L_H_final,
            eye_r.expand(N, K, r, r),
            upper=False,
        )  # (N, K, r, r)
        VL_invT = torch.matmul(V.unsqueeze(1), L_H_inv.transpose(-1, -2))  # (N, K, d, r)
        P_perp_sq = torch.matmul(P_perp, P_perp.transpose(-1, -2))  # (N, d, d)
        H_inv_det = P_perp_sq.unsqueeze(1) + torch.matmul(VL_invT, VL_invT.transpose(-1, -2))  # (N, K, d, d)
        H_inv_det = 0.5 * (H_inv_det + H_inv_det.transpose(-1, -2))
        logdet_det = 2.0 * torch.log(torch.diagonal(L_H_final, dim1=-2, dim2=-1)).sum(dim=-1)  # (N, K)

    # --- Exact Implicit Differentiation (IFT) Re-attachment (ZERO SVD in autograd graph!) ---
    # 1. Exact first-order gradient for z_star via IFT:
    #    F(z*; m0, A_c) = -z* + A_c^T (e_j - p(z*)) = 0  =>  dz* = H_full^{-1} dF
    logits_0 = m0_c.unsqueeze(1) + torch.matmul(z_det, A_c.transpose(-1, -2))  # (N, K, K)
    p_0 = torch.softmax(logits_0, dim=-1)
    g_0 = -z_det + torch.matmul(eye_K.unsqueeze(0) - p_0, A_c)  # (N, K, d)
    # Forward value is bit-exact z_det; backward gradient is exact IFT H_inv_det @ dg_0
    z_star = z_det + torch.matmul(H_inv_det, (g_0 - g_0.detach()).unsqueeze(-1)).squeeze(-1)

    # 2. Differentiable Laplace marginal log-probability log Z_j
    logits_star = m0_c.unsqueeze(1) + torch.matmul(z_star, A_c.transpose(-1, -2))  # (N, K, K)
    log_p_star = torch.log_softmax(logits_star, dim=-1)
    log_p_jj = torch.diagonal(log_p_star, dim1=-2, dim2=-1)  # (N, K)
    p_star = torch.softmax(logits_star, dim=-1)  # (N, K, K)

    # Differentiable full-space Hessian H_full = I_d + A_c^T (diag(p*) - p* p*^T) A_c
    A_bar = torch.matmul(p_star, A_c)  # (N, K, d)
    A_cent = A_c.unsqueeze(1) - A_bar.unsqueeze(2)  # (N, K, K, d)
    H_full = eye_d + torch.matmul((A_cent * p_star.unsqueeze(-1)).transpose(-1, -2), A_cent)  # (N, K, d, d)
    dH = H_full - H_full.detach()  # identically zero in forward, exact dH in backward

    # Exact d(logdet H_full) = Tr(H_inv_det @ dH)
    logdet_H = logdet_det + (H_inv_det * dH).sum(dim=(-1, -2))
    log_Z = -0.5 * (z_star * z_star).sum(dim=-1) + log_p_jj - 0.5 * logdet_H
    log_P = log_Z - torch.logsumexp(log_Z, dim=-1, keepdim=True)  # (N, K)

    # 3. Tilted mean: mu_{i->j} = mu_i + L_i @ z_star_j
    mu_tilted = mu_f.unsqueeze(1) + torch.matmul(z_star, L.transpose(-1, -2))  # (N, K, d)

    # 4. Subtraction-free SPD tilted covariance with exact total derivative:
    #    Forward:  (L P_perp)(L P_perp)^T + (L V L_H^{-T})(L V L_H^{-T})^T  > 0 unconditionally
    #    Backward: (dL) H_inv L^T + L H_inv (dL)^T + L (-H_inv dH H_inv) L^T
    LP_perp = torch.matmul(L, P_perp)  # (N, d, d)
    LV_invT = torch.matmul(L.unsqueeze(1), VL_invT)  # (N, K, d, r)
    Sigma_fwd = torch.matmul(LP_perp, LP_perp.transpose(-1, -2)).unsqueeze(1) + torch.matmul(
        LV_invT, LV_invT.transpose(-1, -2)
    )  # (N, K, d, d)

    L_det = L.detach().unsqueeze(1)  # (N, 1, d, d)
    L_Hinv = torch.matmul(L_det, H_inv_det)  # (N, K, d, d)
    dSigma_from_H = -torch.matmul(torch.matmul(L_Hinv, dH), L_Hinv.transpose(-1, -2))
    Sigma_tilted = Sigma_fwd + dSigma_from_H
    Sigma_tilted = 0.5 * (Sigma_tilted + Sigma_tilted.transpose(-1, -2))

    return (
        log_P.reshape(*orig_batch, K),
        mu_tilted.reshape(*orig_batch, K, d),
        Sigma_tilted.reshape(*orig_batch, K, d, d),
    )
