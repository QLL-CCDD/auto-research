#!/usr/bin/env python3
"""
GE-MAC Core Mathematical Operators (AR102-03, v2 with External-Review Surgical Fixes)
- Strict torch.float32 (allow_tf32=False)
- Exact batched Euclidean projection onto probability simplex Delta^N
- Reward-scale-invariant Dem'yanov-Malozemov / Sion-Dual Minimax Simplex QP solver (adaptive-restart FISTA)
- Exact Adam-preconditioned parameter-space Gram matrix M^{param}_{kj} = gamma_k^T P_Adam gamma_j (Fix #2)
- OOD-penalized Q_adv = Q_bar + beta_ood * |Q1 - Q2| & trust-radius-clipped lookahead (Fix #3)
- Steelman baselines: Hard-Min (M2TD3), Boltzmann SoftMin, Veto-1h (Gradient-Normalized Boltzmann), Pure MGDA
"""
from __future__ import annotations

from typing import Iterable, Tuple

import torch


def enforce_fp32_no_tf32() -> None:
    torch.set_default_dtype(torch.float32)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def project_simplex_batched(v: torch.Tensor) -> torch.Tensor:
    """Exact vectorized Euclidean projection onto Delta^N = {w >= 0, sum(w) = 1} (Duchi et al. 2008)."""
    n = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, n + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho = cond.to(torch.int64).sum(dim=-1, keepdim=True).clamp(min=1)
    theta = cssv.gather(-1, rho - 1) / rho.to(v.dtype)
    w = torch.clamp(v - theta, min=0.0)
    w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return w / w_sum


def solve_simplex_qp_fista(
    M_tilde: torch.Tensor,
    b_tilde: torch.Tensor,
    n_iters: int = 25,
    w_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve batched simplex QP:
        min_{w in Delta^N}  0.5 * w^T M_tilde w + b_tilde^T w
    via adaptive-restart FISTA with Frobenius Lipschitz bound L = ||M_tilde||_F.
    Strictly c^0 scale-invariant when M_tilde and b_tilde are scale-invariant.
    Note: primal form is the unconstrained proximal (quadratic-penalty) minimax subproblem
        max_d min_k [ Q_k + (rho_tr / g_bar) g_k^T d ] - 0.5 ||d||^2_{P^{-1}}.
    """
    B, N, _ = M_tilde.shape
    L = torch.linalg.matrix_norm(M_tilde, ord="fro", dim=(-2, -1)).clamp(min=1e-8)
    step = (1.0 / L).view(B, 1)

    if w_init is None:
        k_min = torch.argmin(b_tilde, dim=-1)
        w = torch.zeros((B, N), device=M_tilde.device, dtype=M_tilde.dtype)
        w.scatter_(1, k_min.unsqueeze(1), 1.0)
    else:
        w = w_init.clone()

    y = w.clone()
    t = torch.ones((B, 1), device=M_tilde.device, dtype=M_tilde.dtype)

    for _ in range(n_iters):
        grad = torch.bmm(M_tilde, y.unsqueeze(-1)).squeeze(-1) + b_tilde
        w_next = project_simplex_batched(y - step * grad)

        diff_yw = y - w_next
        diff_ww = w_next - w
        restart_mask = (diff_yw * diff_ww).sum(dim=-1, keepdim=True) > 0.0

        t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_next
        beta = torch.where(restart_mask, torch.zeros_like(beta), beta)
        t_next = torch.where(restart_mask, torch.ones_like(t_next), t_next)

        y = w_next + beta * diff_ww
        w = w_next
        t = t_next

    return w


def qp_kkt_residual(M_tilde: torch.Tensor, b_tilde: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact Frank-Wolfe duality gap on Delta^N: grad(w)^T w - min_k grad(w)_k >= 0."""
    grad = torch.bmm(M_tilde, w.unsqueeze(-1)).squeeze(-1) + b_tilde
    return (grad * w).sum(dim=-1) - grad.min(dim=-1).values


def compute_gemac_weights_from_gram(
    M: torch.Tensor,
    q_vals: torch.Tensor,
    rho_tr: float = 0.5,
    eps_g: float = 1e-10,
    n_iters: int = 25,
    use_gap: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reward-scale-invariant Dem'yanov-Malozemov / Sion-dual minimax simplex QP.
    Supports ANY symmetric PSD metric Gram matrix M_{kj} = <g_k, g_j>_P (Euclidean or Adam-preconditioned).
    """
    diag_M = torch.diagonal(M, dim1=-2, dim2=-1).clamp(min=0.0)
    g_bar = torch.sqrt(diag_M.mean(dim=-1).clamp(min=0.0)) + eps_g

    M_tilde = M / (g_bar.view(-1, 1, 1) ** 2)
    if use_gap:
        q_min = q_vals.min(dim=-1, keepdim=True).values
        delta = (q_vals - q_min).clamp(min=0.0)
        b_tilde = delta / (float(rho_tr) * g_bar.view(-1, 1))
    else:
        b_tilde = torch.zeros_like(q_vals)

    w = solve_simplex_qp_fista(M_tilde, b_tilde, n_iters=n_iters)
    return w, g_bar, M_tilde, b_tilde


def compute_gemac_weights_from_adam_gram(
    M_adam: torch.Tensor,
    q_vals: torch.Tensor,
    alpha_tr: float = 0.5,
    eps_m: float = 1e-10,
    n_iters: int = 25,
    use_gap: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact c^0 reward-scale-invariant Adam-preconditioned parameter-space Sion-dual QP (Fix #2).
    Under r -> c*r: gamma_k -> c*gamma_k, P_Adam = (sqrt(v_hat)+eps)^-1 -> c^-1 * P_Adam,
    so M_adam_{kj} = gamma_k^T P_Adam gamma_j scales as c^1 (same as Delta_k ~ c^1!).
    Normalizing BOTH M_adam and Delta by m_bar = mean(diag(M_adam)) + eps_m yields exact c^0 invariance:
        min_{w in Delta^N}  0.5 * w^T (M_adam / m_bar) w + (1 / alpha_tr) * w^T (Delta / m_bar).
    """
    diag_M = torch.diagonal(M_adam, dim1=-2, dim2=-1).clamp(min=0.0)
    m_bar = diag_M.mean(dim=-1).clamp(min=0.0) + eps_m  # scales as c^1

    M_tilde = M_adam / m_bar.view(-1, 1, 1)
    if use_gap:
        q_min = q_vals.min(dim=-1, keepdim=True).values
        delta = (q_vals - q_min).clamp(min=0.0)
        b_tilde = delta / (float(alpha_tr) * m_bar.view(-1, 1))
    else:
        b_tilde = torch.zeros_like(q_vals)

    w = solve_simplex_qp_fista(M_tilde, b_tilde, n_iters=n_iters)
    return w, m_bar, M_tilde, b_tilde


def compute_gemac_weights_from_grads(
    grads: torch.Tensor,
    q_vals: torch.Tensor,
    rho_tr: float = 0.5,
    eps_g: float = 1e-10,
    n_iters: int = 25,
    use_gap: bool = True,
    metric_mat: torch.Tensor | None = None,
    metric_diag: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute GE-MAC weights from grads (B, N, D) and q_vals (B, N) under optional metric P:
      - metric_mat (D, D): M_{kj} = g_k^T P g_j
      - metric_diag (D,): M_{kj} = g_k^T diag(P) g_j
      - default: Euclidean M_{kj} = g_k^T g_j
    """
    if metric_mat is not None:
        gp = torch.einsum("bnd,de->bne", grads, metric_mat)
        M = torch.bmm(gp, grads.transpose(1, 2))
    elif metric_diag is not None:
        gp = grads * metric_diag.view(1, 1, -1)
        M = torch.bmm(gp, grads.transpose(1, 2))
    else:
        M = torch.bmm(grads, grads.transpose(1, 2))
    return compute_gemac_weights_from_gram(M, q_vals, rho_tr=rho_tr, eps_g=eps_g, n_iters=n_iters, use_gap=use_gap)


def extract_adam_preconditioner_flat(
    optimizer: torch.optim.Adam,
    params: Iterable[torch.nn.Parameter],
    step_int: int | None = None,
) -> torch.Tensor:
    """Extract exact diagonal Adam preconditioner P_Adam = 1 / (sqrt(v_hat) + eps) as a flat 1D FP32 vector.
    Pass `step_int` (tracked in Python) to eliminate ALL CUDA-to-CPU `.item()` sync stalls!
    """
    group = optimizer.param_groups[0]
    beta2 = float(group["betas"][1])
    eps = float(group["eps"])
    bc2 = max(1e-12, 1.0 - (beta2 ** max(1, int(step_int)))) if (step_int is not None and step_int > 0) else None
    chunks = []
    for p in params:
        st = optimizer.state.get(p, None)
        if st is not None and "exp_avg_sq" in st:
            if bc2 is not None:
                v_hat = st["exp_avg_sq"] / bc2
            elif "step" in st:
                step = float(st["step"].item() if torch.is_tensor(st["step"]) else st["step"])
                v_hat = st["exp_avg_sq"] / max(1e-12, 1.0 - (beta2 ** max(1.0, step)))
            else:
                v_hat = st["exp_avg_sq"]
            p_diag = 1.0 / (torch.sqrt(v_hat.clamp(min=0.0)) + eps)
            chunks.append(p_diag.detach().reshape(-1))
        else:
            chunks.append(torch.ones(p.numel(), device=p.device, dtype=torch.float32))
    return torch.cat(chunks, dim=0)


def aggregate_direction(
    grads: torch.Tensor,
    q_vals: torch.Tensor,
    method: str,
    rho_tr: float = 0.5,
    tau: float = 1.0,
    eps_g: float = 1e-10,
    qp_iters: int = 25,
    metric_mat: torch.Tensor | None = None,
    metric_diag: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample aggregated direction d: (B, D) and weights w: (B, N).
    Methods:
      - 'hard_min': M2TD3 argmin_k Q_k
      - 'boltzmann': SoftM2TD3-Boltzmann, p_k = softmax(-Delta_k / tau), d = sum_k p_k g_k
      - 'boltzmann_norm': Scale-normalized Boltzmann, p_k = softmax(-Delta_k / (tau * g_bar)), d = sum_k p_k g_k
      - 'veto1h': Reviewer's 1-line Gradient-Normalized Boltzmann:
            p_k = softmax(-Delta_k / (rho_tr * g_bar)), d = sum_k p_k (g_k / (||g_k|| + eps))
      - 'veto1h_raw': Raw-tau Veto-1h: p_k = softmax(-Delta_k / tau), d = sum_k p_k (g_k / (||g_k|| + eps))
      - 'pure_mgda': GE-MAC w/o Gap (Delta=0)
      - 'gemac': Exact Sion-Dual Minimax Simplex QP (Euclidean)
      - 'gemac_precond': Exact Metric-Preconditioned Sion-Dual Minimax Simplex QP (Fix #2)
    """
    B, N, _ = grads.shape
    if metric_mat is not None:
        gp = torch.einsum("bnd,de->bne", grads, metric_mat)
        norms_sq = (gp * grads).sum(dim=-1).clamp(min=0.0)
    elif metric_diag is not None:
        norms_sq = (grads * grads * metric_diag.view(1, 1, -1)).sum(dim=-1).clamp(min=0.0)
    else:
        norms_sq = (grads * grads).sum(dim=-1).clamp(min=0.0)

    euc_norms = torch.linalg.norm(grads, dim=-1).clamp(min=0.0)
    g_bar_euc = torch.sqrt((euc_norms ** 2).mean(dim=-1, keepdim=True).clamp(min=0.0)) + eps_g
    q_min = q_vals.min(dim=-1, keepdim=True).values
    delta = (q_vals - q_min).clamp(min=0.0)

    if method == "hard_min":
        k_star = torch.argmin(q_vals, dim=-1)
        w = torch.zeros((B, N), device=grads.device, dtype=grads.dtype)
        w.scatter_(1, k_star.unsqueeze(1), 1.0)
        d = torch.einsum("bn,bnd->bd", w, grads)
        return d, w

    elif method == "boltzmann":
        p = torch.softmax(-delta / float(tau), dim=-1)
        d = torch.einsum("bn,bnd->bd", p, grads)
        return d, p

    elif method == "boltzmann_norm":
        p = torch.softmax(-delta / (float(tau) * g_bar_euc), dim=-1)
        d = torch.einsum("bn,bnd->bd", p, grads)
        return d, p

    elif method == "veto1h":
        # Exact external-review formula: p_k propto exp(-Delta_k / (rho_tr * g_bar)), d = sum p_k g_k/(||g_k||+eps)
        p = torch.softmax(-delta / (float(rho_tr) * g_bar_euc), dim=-1)
        g_unit = grads / (euc_norms.unsqueeze(-1) + 1e-8)
        d = torch.einsum("bn,bnd->bd", p, g_unit)
        return d, p / (euc_norms + 1e-8)

    elif method == "veto1h_raw":
        p = torch.softmax(-delta / float(tau), dim=-1)
        g_unit = grads / (euc_norms.unsqueeze(-1) + 1e-8)
        d = torch.einsum("bn,bnd->bd", p, g_unit)
        return d, p / (euc_norms + 1e-8)

    elif method == "pure_mgda":
        w, _, _, _ = compute_gemac_weights_from_grads(
            grads, q_vals, rho_tr=rho_tr, eps_g=eps_g, n_iters=qp_iters, use_gap=False
        )
        d = torch.einsum("bn,bnd->bd", w, grads)
        return d, w

    elif method == "gemac":
        w, _, _, _ = compute_gemac_weights_from_grads(
            grads, q_vals, rho_tr=rho_tr, eps_g=eps_g, n_iters=qp_iters, use_gap=True
        )
        d = torch.einsum("bn,bnd->bd", w, grads)
        return d, w

    elif method == "gemac_precond":
        w, _, _, _ = compute_gemac_weights_from_grads(
            grads, q_vals, rho_tr=rho_tr, eps_g=eps_g, n_iters=qp_iters, use_gap=True,
            metric_mat=metric_mat, metric_diag=metric_diag,
        )
        d = torch.einsum("bn,bnd->bd", w, grads)
        return d, w

    else:
        raise ValueError(f"Unknown aggregation method: {method}")
