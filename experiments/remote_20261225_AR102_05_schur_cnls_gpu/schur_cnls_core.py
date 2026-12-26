"""SchurCNLS-GPU: Pure FP64 Matrix-Free GPU Active-Set Semismooth Newton Solver.

Exact 10^-6 global KKT solver for multivariate shape-constrained convex regression:
    min_{theta in R^n, Xi in R^{n x d}}  0.5 ||theta - y||_2^2 + (rho/2) ||Xi||_F^2
                                         + sum_j iota_K(xi_j)
    s.t. theta_j - theta_i + xi_j^T (x_i - x_j) <= 0   for all i != j,
where K in {"unconstrained", "monotone", "lipschitz"}.

Strict FP64 numerical discipline: all linear algebra, pricing, and global n(n-1)
KKT verification run in torch.float64 with allow_tf32=False.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def enforce_fp64_guard() -> None:
    """Enforce strict FP64/no-TF32 settings."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# Cone projections and exact Clarke generalized Jacobians Q_j = sigma_K (I - J_Pi(u_j))
# ---------------------------------------------------------------------------

def project_cone(
    U: torch.Tensor,
    cone: str = "unconstrained",
    lipschitz_L: float = 1.0,
    monotone_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact projection Pi_K(U) for U of shape (n, d) in FP64 (supports partial monotone mask)."""
    if cone == "unconstrained":
        return U
    if cone == "monotone":
        if monotone_mask is None:
            return torch.clamp_min(U, 0.0)
        return torch.where(monotone_mask.unsqueeze(0), torch.clamp_min(U, 0.0), U)
    if cone == "lipschitz":
        norms = torch.linalg.vector_norm(U, dim=1, keepdim=True)
        scale = torch.where(norms > lipschitz_L, lipschitz_L / torch.clamp_min(norms, 1e-30), torch.ones_like(norms))
        return U * scale
    raise ValueError(f"Unsupported cone: {cone}")


def cone_clarke_Q(
    U: torch.Tensor,
    sigma_K: float,
    cone: str = "unconstrained",
    lipschitz_L: float = 1.0,
    monotone_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Return exact (n, d, d) generalized Hessian Q_j = sigma_K (I - J_{Pi_K}(u_j)) or None.

    For L-Lipschitz ball B_2(0, L) at ||u_j||_2 > L, returns the exact full-rank SPD block:
        Q_j = sigma_K * [ (1 - L/||u_j||) I_d + (L/||u_j||) u_hat u_hat^T ].
    """
    n, d = U.shape
    if cone == "unconstrained" or sigma_K <= 0.0:
        return None
    if cone == "monotone":
        inactive = (U <= 0.0).to(U.dtype) * sigma_K
        if monotone_mask is not None:
            inactive = inactive * monotone_mask.to(U.dtype).unsqueeze(0)
        Q = torch.zeros((n, d, d), dtype=U.dtype, device=U.device)
        idx = torch.arange(d, device=U.device)
        Q[:, idx, idx] = inactive
        return Q
    if cone == "lipschitz":
        norms = torch.linalg.vector_norm(U, dim=1)
        outside = norms > lipschitz_L
        Q = torch.zeros((n, d, d), dtype=U.dtype, device=U.device)
        if outside.any():
            u_out = U[outside]
            r_out = norms[outside]
            alpha = lipschitz_L / r_out
            u_hat = u_out / r_out.unsqueeze(1)
            eye = torch.eye(d, dtype=U.dtype, device=U.device).unsqueeze(0)
            outer = u_hat.unsqueeze(2) * u_hat.unsqueeze(1)
            Q_out = sigma_K * (
                (1.0 - alpha).view(-1, 1, 1) * eye + alpha.view(-1, 1, 1) * outer
            )
            Q[outside] = Q_out
        return Q
    raise ValueError(f"Unsupported cone: {cone}")


# ---------------------------------------------------------------------------
# IO-Aware Tiled FP64 Exact Cut-Pricing Oracle (O(nd) VRAM)
# ---------------------------------------------------------------------------

@torch.no_grad()
def price_cuts_dgemm_fp64(
    X: torch.Tensor,
    theta: torch.Tensor,
    Xi: torch.Tensor,
    top_k_per_i: int = 2,
    top_k_per_j: int = 1,
    viol_tol: float = 1e-7,
    block_i: int = 4096,
    block_j: int = 4096,
) -> Tuple[float, torch.Tensor, torch.Tensor, float]:
    """Exact FP64 O(nd)-VRAM tiled pricing over all n(n-1) pairs (i != j).

    Violation for edge (i, j):
        V_{i, j} = theta_j - theta_i + xi_j^T (x_i - x_j)
                 = (theta_j - xi_j^T x_j) + x_i^T xi_j - theta_i.
    Note V_{i, i} == 0 identically.

    Returns:
        max_viol: exact global max_{i != j} max(0, V_{i, j})
        cand_i, cand_j: deduplicated candidate violated edges (1D int64 tensors)
        sum_sq_viol: exact sum_{i != j} max(0, V_{i, j})^2
    """
    n, d = X.shape
    device = X.device
    a = theta - (Xi * X).sum(dim=1)  # (n,)

    k_i = min(top_k_per_i, max(1, n - 1)) if top_k_per_i > 0 else 0
    k_j = min(top_k_per_j, max(1, n - 1)) if top_k_per_j > 0 else 0

    if k_i > 0:
        best_val_i = torch.full((n, k_i), -1.0, dtype=torch.float64, device=device)
        best_idx_i = torch.zeros((n, k_i), dtype=torch.int64, device=device)
    if k_j > 0:
        best_val_j = torch.full((n, k_j), -1.0, dtype=torch.float64, device=device)
        best_idx_j = torch.zeros((n, k_j), dtype=torch.int64, device=device)

    max_viol_t = torch.zeros((), dtype=torch.float64, device=device)
    sum_sq_t = torch.zeros((), dtype=torch.float64, device=device)

    for i0 in range(0, n, block_i):
        i1 = min(i0 + block_i, n)
        Xi_blk = X[i0:i1]  # (bi, d)
        th_i = theta[i0:i1].unsqueeze(1)  # (bi, 1)
        bi = i1 - i0

        for j0 in range(0, n, block_j):
            j1 = min(j0 + block_j, n)
            bj = j1 - j0
            # FP64 GEMM: (bi, d) @ (d, bj) -> (bi, bj)
            S = torch.mm(Xi_blk, Xi[j0:j1].T)
            S.add_(a[j0:j1].unsqueeze(0))
            S.sub_(th_i)

            # Mask diagonal when tiles overlap so i != j strictly
            if i0 < j1 and j0 < i1:
                ov_start = max(i0, j0)
                ov_end = min(i1, j1)
                idx = torch.arange(ov_start, ov_end, device=device)
                S[idx - i0, idx - j0] = -1e30

            # Track exact global max and L2 norm of violations
            tile_max = S.max()
            max_viol_t = torch.maximum(max_viol_t, tile_max)
            pos = torch.clamp_min(S, 0.0)
            sum_sq_t = sum_sq_t + (pos * pos).sum()

            if k_i > 0:
                kk = min(k_i, bj)
                vals, cols = torch.topk(S, kk, dim=1)
                cols = cols + j0
                comb_v = torch.cat([best_val_i[i0:i1], vals], dim=1)
                comb_c = torch.cat([best_idx_i[i0:i1], cols], dim=1)
                top_v, top_pos = torch.topk(comb_v, k_i, dim=1)
                best_val_i[i0:i1] = top_v
                best_idx_i[i0:i1] = torch.gather(comb_c, 1, top_pos)

            if k_j > 0:
                kk = min(k_j, bi)
                vals, rows = torch.topk(S, kk, dim=0)
                rows = rows + i0
                comb_v = torch.cat([best_val_j[j0:j1], vals.T], dim=1)
                comb_r = torch.cat([best_idx_j[j0:j1], rows.T], dim=1)
                top_v, top_pos = torch.topk(comb_v, k_j, dim=1)
                best_val_j[j0:j1] = top_v
                best_idx_j[j0:j1] = torch.gather(comb_r, 1, top_pos)

    cand_i_list = []
    cand_j_list = []
    if k_i > 0:
        mask = best_val_i > viol_tol
        if mask.any():
            ii = torch.arange(n, device=device).unsqueeze(1).expand_as(best_val_i)[mask]
            jj = best_idx_i[mask]
            cand_i_list.append(ii)
            cand_j_list.append(jj)
    if k_j > 0:
        mask = best_val_j > viol_tol
        if mask.any():
            jj = torch.arange(n, device=device).unsqueeze(1).expand_as(best_val_j)[mask]
            ii = best_idx_j[mask]
            cand_i_list.append(ii)
            cand_j_list.append(jj)

    if cand_i_list:
        ci = torch.cat(cand_i_list)
        cj = torch.cat(cand_j_list)
        # Filter i != j and deduplicate via 64-bit key
        neq = ci != cj
        ci = ci[neq]
        cj = cj[neq]
        keys = ci * n + cj
        uniq_keys = torch.unique(keys)
        cand_i = torch.div(uniq_keys, n, rounding_mode="floor")
        cand_j = uniq_keys - cand_i * n
    else:
        cand_i = torch.empty(0, dtype=torch.int64, device=device)
        cand_j = torch.empty(0, dtype=torch.int64, device=device)

    return float(max_viol_t.item()), cand_i, cand_j, float(sum_sq_t.item())


if HAS_TRITON:
    @triton.jit
    def _triton_price_top2_fp64_kernel(
        X_ptr,
        Xi_ptr,
        a_ptr,
        theta_ptr,
        out_v1_ptr,
        out_j1_ptr,
        out_v2_ptr,
        out_j2_ptr,
        out_sumsq_ptr,
        n,
        d: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """SRAM-tiled FP64 DFMA fused cut-pricing kernel (zero HBM score matrix).

        Computes V_{i,j} = (theta_j - xi_j^T x_j) + x_i^T xi_j - theta_i for all j != i
        strictly in FP64 registers, returning top-2 maximally violated j per i and
        exact per-row sum_{j != i} max(0, V_{i,j})^2.
        """
        pid_i = tl.program_id(0)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < n

        th_i = tl.load(theta_ptr + offs_i, mask=mask_i, other=0.0)

        v1 = tl.full([BLOCK_I], -1e30, dtype=tl.float64)
        j1 = tl.zeros([BLOCK_I], dtype=tl.int64)
        v2 = tl.full([BLOCK_I], -1e30, dtype=tl.float64)
        j2 = tl.zeros([BLOCK_I], dtype=tl.int64)
        row_sumsq = tl.zeros([BLOCK_I], dtype=tl.float64)

        for j0 in range(0, n, BLOCK_J):
            offs_j = j0 + tl.arange(0, BLOCK_J)
            mask_j = offs_j < n
            a_j = tl.load(a_ptr + offs_j, mask=mask_j, other=-1e30)

            # Initialize tile scores with a_j - theta_i in FP64 registers
            scores = a_j[None, :] - th_i[:, None]
            # Native A100 FP64 DFMA loop over feature dimension d (zero HBM writes!)
            for k in tl.static_range(d):
                xk = tl.load(X_ptr + offs_i * d + k, mask=mask_i, other=0.0)
                xik = tl.load(Xi_ptr + offs_j * d + k, mask=mask_j, other=0.0)
                scores += xk[:, None] * xik[None, :]

            valid = mask_i[:, None] & mask_j[None, :] & (offs_i[:, None] != offs_j[None, :])
            pos = tl.where(valid & (scores > 0.0), scores, 0.0)
            row_sumsq += tl.sum(pos * pos, axis=1)

            masked_scores = tl.where(valid, scores, -1e30)
            # Top-1 in current tile
            t_v1, t_arg1 = tl.max(masked_scores, axis=1, return_indices=True)
            t_j1 = (j0 + t_arg1).to(tl.int64)

            # Mask out top-1 in tile to get top-2 in current tile
            not_top1 = (tl.arange(0, BLOCK_J)[None, :] != t_arg1[:, None])
            masked2 = tl.where(not_top1, masked_scores, -1e30)
            t_v2, t_arg2 = tl.max(masked2, axis=1, return_indices=True)
            t_j2 = (j0 + t_arg2).to(tl.int64)

            # Merge (t_v1, t_j1) into running (v1, j1, v2, j2)
            gt1 = t_v1 > v1
            new_v2 = tl.where(gt1, v1, tl.where(t_v1 > v2, t_v1, v2))
            new_j2 = tl.where(gt1, j1, tl.where(t_v1 > v2, t_j1, j2))
            v1 = tl.where(gt1, t_v1, v1)
            j1 = tl.where(gt1, t_j1, j1)
            v2, j2 = new_v2, new_j2

            # Merge (t_v2, t_j2) into running v2
            gt2 = t_v2 > v2
            v2 = tl.where(gt2, t_v2, v2)
            j2 = tl.where(gt2, t_j2, j2)

        tl.store(out_v1_ptr + offs_i, v1, mask=mask_i)
        tl.store(out_j1_ptr + offs_i, j1, mask=mask_i)
        tl.store(out_v2_ptr + offs_i, v2, mask=mask_i)
        tl.store(out_j2_ptr + offs_i, j2, mask=mask_i)
        tl.store(out_sumsq_ptr + offs_i, row_sumsq, mask=mask_i)


@torch.no_grad()
def price_cuts_triton_fp64(
    X: torch.Tensor,
    theta: torch.Tensor,
    Xi: torch.Tensor,
    viol_tol: float = 1e-7,
    top_k: int = 2,
    symmetric_j: bool = True,
) -> Tuple[float, torch.Tensor, torch.Tensor, float]:
    """SRAM-tiled FP64 DFMA fused exact top-2 per-i (+ optional symmetric top-2 per-j) pricing kernel."""
    if not HAS_TRITON or not X.is_cuda or X.shape[1] > 32:
        return price_cuts_dgemm_fp64(X, theta, Xi, top_k_per_i=top_k, top_k_per_j=top_k if symmetric_j else 0, viol_tol=viol_tol)
    n, d = X.shape
    X_c = X.contiguous()
    Xi_c = Xi.contiguous()
    a = (theta - (Xi_c * X_c).sum(dim=1)).contiguous()
    th_c = theta.contiguous()

    v1 = torch.empty(n, dtype=torch.float64, device=X.device)
    j1 = torch.empty(n, dtype=torch.int64, device=X.device)
    v2 = torch.empty(n, dtype=torch.float64, device=X.device)
    j2 = torch.empty(n, dtype=torch.int64, device=X.device)
    row_sumsq = torch.empty(n, dtype=torch.float64, device=X.device)

    BLOCK_I = 64
    BLOCK_J = 64
    grid = (triton.cdiv(n, BLOCK_I),)
    _triton_price_top2_fp64_kernel[grid](
        X_c, Xi_c, a, th_c, v1, j1, v2, j2, row_sumsq, n,
        d=d, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        num_warps=4, num_stages=2,
    )
    max_viol = float(torch.clamp_min(v1.max(), 0.0).item())
    sum_sq = float(row_sumsq.sum().item())

    ci_list, cj_list = [], []
    m1 = v1 > viol_tol
    if m1.any():
        ci_list.append(torch.nonzero(m1, as_tuple=False).squeeze(1))
        cj_list.append(j1[m1])
    if top_k >= 2:
        m2 = v2 > viol_tol
        if m2.any():
            ci_list.append(torch.nonzero(m2, as_tuple=False).squeeze(1))
            cj_list.append(j2[m2])

    # Exact symmetric duality: V_{i,j} = (-theta_i) + xi_j^T x_i - (-a_j) -> top-2 violated i per j!
    if symmetric_j and max_viol > viol_tol:
        v1_j = torch.empty(n, dtype=torch.float64, device=X.device)
        i1_j = torch.empty(n, dtype=torch.int64, device=X.device)
        v2_j = torch.empty(n, dtype=torch.float64, device=X.device)
        i2_j = torch.empty(n, dtype=torch.int64, device=X.device)
        dummy_ss = torch.empty(n, dtype=torch.float64, device=X.device)
        _triton_price_top2_fp64_kernel[grid](
            Xi_c, X_c, (-th_c).contiguous(), (-a).contiguous(), v1_j, i1_j, v2_j, i2_j, dummy_ss, n,
            d=d, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
            num_warps=4, num_stages=2,
        )
        mj1 = v1_j > viol_tol
        if mj1.any():
            cj_list.append(torch.nonzero(mj1, as_tuple=False).squeeze(1))
            ci_list.append(i1_j[mj1])
        if top_k >= 2:
            mj2 = v2_j > viol_tol
            if mj2.any():
                cj_list.append(torch.nonzero(mj2, as_tuple=False).squeeze(1))
                ci_list.append(i2_j[mj2])

    if ci_list:
        ci = torch.cat(ci_list)
        cj = torch.cat(cj_list)
        neq = ci != cj
        ci, cj = ci[neq], cj[neq]
        keys = torch.unique(ci * n + cj)
        cand_i = torch.div(keys, n, rounding_mode="floor")
        cand_j = keys - cand_i * n
    else:
        cand_i = torch.empty(0, dtype=torch.int64, device=X.device)
        cand_j = torch.empty(0, dtype=torch.int64, device=X.device)
    return max_viol, cand_i, cand_j, sum_sq


# ---------------------------------------------------------------------------
# Exact Global FP64 KKT Verifier
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_global_kkt_fp64(
    X: torch.Tensor,
    y: torch.Tensor,
    theta: torch.Tensor,
    Xi: torch.Tensor,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    lam: torch.Tensor,
    rho: float = 0.0,
    cone: str = "unconstrained",
    lipschitz_L: float = 1.0,
    monotone_mask: Optional[torch.Tensor] = None,
    check_global_n2: bool = True,
    block_size: int = 4096,
) -> Dict[str, float]:
    """Compute exact FP64 KKT residuals across primal, dual, cone, complementarity, and global n(n-1)."""
    n, d = X.shape
    device = X.device
    norm_y = float(torch.linalg.vector_norm(y).item())
    denom = 1.0 + norm_y

    # Active-set constraint values g_e = theta_j - theta_i + xi_j^T (x_i - x_j) <= 0
    if edge_i.numel() > 0:
        d_e = X[edge_i] - X[edge_j]  # (m, d)
        g_e = theta[edge_j] - theta[edge_i] + (Xi[edge_j] * d_e).sum(dim=1)
        pos_g = torch.clamp_min(g_e, 0.0)
        max_viol_active = float(pos_g.max().item())
        rel_primal_active = float(torch.linalg.vector_norm(pos_g).item()) / denom

        # A^T lam: +lam on j, -lam on i
        AT_lam = torch.zeros(n, dtype=torch.float64, device=device)
        AT_lam.index_add_(0, edge_j, lam)
        AT_lam.index_add_(0, edge_i, -lam)

        # B^T lam: sum_{e=(i,j)} lam_e * (x_i - x_j)
        BT_lam = torch.zeros((n, d), dtype=torch.float64, device=device)
        BT_lam.index_add_(0, edge_j, lam.unsqueeze(1) * d_e)

        # Complementarity: min(lam, -g_e) == 0 and |lam^T g_e|
        comp_vec = torch.minimum(lam, -g_e)
        # Note: if g_e > 0, -g_e < 0, so abs(min(lam, -g_e)) captures violation too
        rel_comp_vec = float(torch.linalg.vector_norm(comp_vec).item()) / denom
        dot_comp = abs(float((lam * g_e).sum().item()))
        lam_neg = float(torch.clamp_min(-lam, 0.0).max().item())
    else:
        max_viol_active = 0.0
        rel_primal_active = 0.0
        AT_lam = torch.zeros(n, dtype=torch.float64, device=device)
        BT_lam = torch.zeros((n, d), dtype=torch.float64, device=device)
        rel_comp_vec = 0.0
        dot_comp = 0.0
        lam_neg = 0.0

    # Stationarity wrt theta: (theta - y) + A^T lam = 0
    grad_theta = (theta - y) + AT_lam
    rel_dual_theta = float(torch.linalg.vector_norm(grad_theta).item()) / denom

    # Stationarity wrt Xi + cone K: Xi == Pi_K(Xi - (rho * Xi + B^T lam))
    grad_Xi = rho * Xi + BT_lam
    prox_res_Xi = Xi - project_cone(
        Xi - grad_Xi, cone=cone, lipschitz_L=lipschitz_L, monotone_mask=monotone_mask,
    )
    rel_dual_xi = float(torch.linalg.vector_norm(prox_res_Xi).item()) / denom

    # Cone feasibility ||Xi - Pi_K(Xi)||
    cone_gap = Xi - project_cone(
        Xi, cone=cone, lipschitz_L=lipschitz_L, monotone_mask=monotone_mask,
    )
    cone_feas = float(torch.linalg.vector_norm(cone_gap).item()) / (1.0 + float(torch.linalg.vector_norm(Xi).item()))

    # Primal objective
    p_obj = 0.5 * float(((theta - y) ** 2).sum().item()) + 0.5 * rho * float((Xi ** 2).sum().item())
    rel_comp_dot = dot_comp / (1.0 + abs(p_obj) + float(torch.linalg.vector_norm(lam).item()))

    if check_global_n2:
        if HAS_TRITON and X.is_cuda and d <= 32:
            max_viol_global, _, _, sum_sq_global = price_cuts_triton_fp64(
                X, theta, Xi, viol_tol=1e30, top_k=1,
            )
        else:
            max_viol_global, _, _, sum_sq_global = price_cuts_dgemm_fp64(
                X, theta, Xi, top_k_per_i=0, top_k_per_j=0, viol_tol=1e30,
                block_i=block_size, block_j=block_size,
            )
        rel_primal_global = math.sqrt(sum_sq_global) / denom
    else:
        max_viol_global = max_viol_active
        rel_primal_global = rel_primal_active

    kkt_active = max(rel_primal_active, rel_dual_theta, rel_dual_xi, rel_comp_vec, cone_feas, lam_neg)
    kkt_global = max(kkt_active, rel_primal_global, max_viol_global / max(1.0, float(theta.abs().max().item())))

    return {
        "p_obj": p_obj,
        "max_viol_active": max_viol_active,
        "max_viol_global": max_viol_global,
        "rel_primal_active": rel_primal_active,
        "rel_primal_global": rel_primal_global,
        "rel_dual_theta": rel_dual_theta,
        "rel_dual_xi": rel_dual_xi,
        "cone_feas": cone_feas,
        "rel_comp_vec": rel_comp_vec,
        "rel_comp_dot": rel_comp_dot,
        "lam_neg": lam_neg,
        "kkt_active": kkt_active,
        "kkt_global": kkt_global,
        "certified_1e6": bool(
            kkt_active <= 1e-6 and max_viol_global <= 1e-6 and rel_primal_global <= 1e-6
        ),
    }


# ---------------------------------------------------------------------------
# Exact Primal Block-Diagonal Xi-Schur SSN Operator + (d+1) BNN Affine Deflation
# ---------------------------------------------------------------------------

class SchurSSNOperator:
    """Matrix-free n x n SPD Schur-complement operator S = H_tt - H_tX H_XX^{-1} H_tX^T.

    Factorizes all n independent d x d blocks M_j via batched FP64 Cholesky,
    computes exact diag(S) in O(|J+| d^2), and optionally builds the exact
    (d+1)-dimensional BNN affine-nullspace coarse preconditioner.
    """

    def __init__(
        self,
        X: torch.Tensor,
        act_i: torch.Tensor,
        act_j: torch.Tensor,
        sigma: float,
        rho: float,
        tau_theta: float,
        tau_xi: float,
        Q_cone: Optional[torch.Tensor] = None,
        use_deflation: bool = True,
        W_aff: Optional[torch.Tensor] = None,
    ):
        self.n, self.d = X.shape
        self.device = X.device
        self.act_i = act_i
        self.act_j = act_j
        self.sigma = float(sigma)
        self.alpha_theta = 1.0 + (1.0 / tau_theta if math.isfinite(tau_theta) else 0.0)
        self.alpha_xi = rho + (1.0 / tau_xi if math.isfinite(tau_xi) else 0.0)
        self.m_act = int(act_i.numel())

        # Edge displacements d_e = x_i - x_j for active edges J+
        if self.m_act > 0:
            self.d_e = X[act_i] - X[act_j]  # (m_act, d)
        else:
            self.d_e = torch.empty((0, self.d), dtype=torch.float64, device=self.device)

        # Build batched (n, d, d) SPD blocks M_j
        eye = torch.eye(self.d, dtype=torch.float64, device=self.device)
        M = eye.unsqueeze(0).expand(self.n, self.d, self.d).clone() * self.alpha_xi
        if Q_cone is not None:
            M.add_(Q_cone)
        if self.m_act > 0:
            # Outer products d_e d_e^T accumulated into M[act_j]
            outer = self.d_e.unsqueeze(2) * self.d_e.unsqueeze(1)  # (m_act, d, d)
            M.index_add_(0, act_j, outer, alpha=self.sigma)

        # Batched FP64 Cholesky M = L L^T
        self.M = M
        # Small jitter safety only if alpha_xi == 0 (for exact nullspace unit test)
        try:
            self.L = torch.linalg.cholesky(M)
        except RuntimeError:
            M_reg = M + 1e-14 * eye.unsqueeze(0)
            self.L = torch.linalg.cholesky(M_reg)

        # Exact diagonal of S:
        # S_kk = alpha_theta + sigma * deg(k) - ||L_k^{-1} c_kk||^2 - sum_{e=(k,j)} ||L_j^{-1} (sigma d_e)||^2
        diag_S = torch.full((self.n,), self.alpha_theta, dtype=torch.float64, device=self.device)
        if self.m_act > 0:
            ones = torch.ones(self.m_act, dtype=torch.float64, device=self.device)
            deg = torch.zeros(self.n, dtype=torch.float64, device=self.device)
            deg.index_add_(0, act_j, ones)
            deg.index_add_(0, act_i, ones)
            diag_S.add_(deg, alpha=self.sigma)

            # c_kk = sigma * sum_{e=(i,k)} d_e
            c_kk = torch.zeros((self.n, self.d), dtype=torch.float64, device=self.device)
            c_kk.index_add_(0, act_j, self.d_e, alpha=self.sigma)
            y_kk = torch.linalg.solve_triangular(self.L, c_kk.unsqueeze(2), upper=False).squeeze(2)
            diag_S.sub_((y_kk * y_kk).sum(dim=1))

            # Outgoing edges e = (k, j): ||L_j^{-1} (sigma d_e)||^2
            # Solve batched in chunks if m_act is large to keep VRAM tiny
            out_sub = torch.zeros(self.n, dtype=torch.float64, device=self.device)
            chunk = 131072
            for s0 in range(0, self.m_act, chunk):
                s1 = min(s0 + chunk, self.m_act)
                Lj = self.L[act_j[s0:s1]]  # (c, d, d)
                rhs = (self.sigma * self.d_e[s0:s1]).unsqueeze(2)  # (c, d, 1)
                sol = torch.linalg.solve_triangular(Lj, rhs, upper=False).squeeze(2)
                sq = (sol * sol).sum(dim=1)
                out_sub.index_add_(0, act_i[s0:s1], sq)
            diag_S.sub_(out_sub)

        # Lower bound clamp at alpha_theta (theoretically S >= alpha_theta I)
        self.diag_S = torch.clamp_min(diag_S, max(self.alpha_theta * 0.5, 1e-12))
        self.inv_diag_S = 1.0 / self.diag_S

        # Optional exact (d+1)-dim BNN affine deflation preconditioner
        self.use_deflation = use_deflation
        if use_deflation:
            if W_aff is None:
                W_aff = build_orthonormal_affine_basis(X)
            self.W = W_aff  # (n, k) where k <= d+1
            self.Z = self.matvec_batch(self.W)  # (n, k) = S W
            E = self.W.T @ self.Z  # (k, k) SPD
            E = 0.5 * (E + E.T)
            self.L_E = torch.linalg.cholesky(E)

        # Pre-allocate reusable scratch buffers for zero-alloc matvec
        self._buf_w = torch.empty(self.n, dtype=torch.float64, device=self.device)
        self._buf_rhs_xi = torch.empty((self.n, self.d), dtype=torch.float64, device=self.device)

    def apply_H_tX_T(self, v: torch.Tensor) -> torch.Tensor:
        """Compute H_{theta,Xi}^T v of shape (n, d) for v of shape (n,)."""
        out = torch.zeros((self.n, self.d), dtype=torch.float64, device=self.device)
        if self.m_act > 0:
            diff = v[self.act_j] - v[self.act_i]  # (m_act,)
            out.index_add_(0, self.act_j, diff.unsqueeze(1) * self.d_e, alpha=self.sigma)
        return out

    def apply_H_tX(self, U: torch.Tensor) -> torch.Tensor:
        """Compute H_{theta,Xi} U of shape (n,) for U of shape (n, d)."""
        out = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        if self.m_act > 0:
            edge_u = (self.d_e * U[self.act_j]).sum(dim=1)  # (m_act,)
            out.index_add_(0, self.act_j, edge_u, alpha=self.sigma)
            out.index_add_(0, self.act_i, edge_u, alpha=-self.sigma)
        return out

    def solve_H_XX(self, R: torch.Tensor) -> torch.Tensor:
        """Solve H_{Xi,Xi} U = R for R of shape (n, d) via batched FP64 Cholesky."""
        return torch.cholesky_solve(R.unsqueeze(2), self.L, upper=False).squeeze(2)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Numerically stable matrix-free S v = alpha_theta v + sigma A^T (A v - B u).

        Computes res_e = (v_j - v_i) - d_e^T u_j BEFORE applying sigma A^T to avoid
        catastrophic FP64 cancellation at high sigma (P0-1) and halve scatter passes.
        """
        w = v * self.alpha_theta
        if self.m_act == 0:
            return w
        diff = v[self.act_j] - v[self.act_i]  # (m_act,) = (A v)_e
        rhs_xi = self._buf_rhs_xi
        rhs_xi.zero_()
        rhs_xi.index_add_(0, self.act_j, diff.unsqueeze(1) * self.d_e, alpha=self.sigma)
        u_xi = torch.cholesky_solve(rhs_xi.unsqueeze(2), self.L, upper=False).squeeze(2)
        edge_u = (self.d_e * u_xi[self.act_j]).sum(dim=1)  # (B u)_e
        res_e = diff - edge_u  # (A v - B u)_e (cancellation-free!)
        w.index_add_(0, self.act_j, res_e, alpha=self.sigma)
        w.index_add_(0, self.act_i, res_e, alpha=-self.sigma)
        return w

    def matvec_batch(self, V: torch.Tensor) -> torch.Tensor:
        """Numerically stable matrix-free S V = alpha_theta V + sigma A^T (A V - B U)."""
        k = V.shape[1]
        W_out = V * self.alpha_theta
        if self.m_act == 0:
            return W_out
        diff = V[self.act_j] - V[self.act_i]  # (m_act, k)
        rhs_xi = torch.zeros((self.n, self.d, k), dtype=torch.float64, device=self.device)
        rhs_xi.index_add_(0, self.act_j, self.d_e.unsqueeze(2) * diff.unsqueeze(1), alpha=self.sigma)
        u_xi = torch.cholesky_solve(rhs_xi, self.L, upper=False)  # (n, d, k)
        edge_u = (self.d_e.unsqueeze(2) * u_xi[self.act_j]).sum(dim=1)  # (m_act, k)
        res_e = diff - edge_u
        W_out.index_add_(0, self.act_j, res_e, alpha=self.sigma)
        W_out.index_add_(0, self.act_i, res_e, alpha=-self.sigma)
        return W_out

    def apply_precond(self, r: torch.Tensor) -> torch.Tensor:
        """Apply SPD preconditioner M^{-1} r (BNN affine-deflated Jacobi or plain Jacobi)."""
        if not self.use_deflation:
            return self.inv_diag_S * r
        # M_BNN^{-1} r = P_1 D^{-1} P_1^T r + W E^{-1} W^T r
        # where P_1^T r = r - Z E^{-1} (W^T r), P_1 y = y - W E^{-1} (Z^T y)
        wt_r = self.W.T @ r  # (k,)
        t = torch.cholesky_solve(wt_r.unsqueeze(1), self.L_E, upper=False).squeeze(1)
        r_perp = r - self.Z @ t
        y = self.inv_diag_S * r_perp
        zt_y = self.Z.T @ y
        s = torch.cholesky_solve(zt_y.unsqueeze(1), self.L_E, upper=False).squeeze(1)
        return y + self.W @ (t - s)


def build_orthonormal_affine_basis(X: torch.Tensor) -> torch.Tensor:
    """Build well-conditioned orthonormal basis W for span([1_n, X]) in FP64."""
    n = X.shape[0]
    ones = torch.ones((n, 1), dtype=torch.float64, device=X.device)
    V = torch.cat([ones, X], dim=1)
    Q, R = torch.linalg.qr(V, mode="reduced")
    # Drop numerically rank-deficient columns if any
    diag_R = torch.abs(torch.diagonal(R))
    keep = diag_R > 1e-12 * max(1.0, float(diag_R.max().item()))
    return Q[:, keep].contiguous()


@torch.no_grad()
def solve_pcg(
    matvec_fn,
    precond_fn,
    b: torch.Tensor,
    rtol: float = 1e-6,
    atol: float = 1e-12,
    max_iter: int = 500,
    check_every: int = 8,
) -> Tuple[torch.Tensor, int, float]:
    """Zero-sync GPU SPD Preconditioned Conjugate Gradient in FP64.

    Eliminates per-iteration CUDA-to-CPU syncs by keeping scalars as 0-D GPU tensors
    and checking convergence every `check_every` iterations.
    """
    x = torch.zeros_like(b)
    r = b.clone()
    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm <= atol:
        return x, 0, 0.0
    tol = max(atol, rtol * b_norm)
    tol_sq = tol * tol
    eps_t = torch.tensor(1e-30, dtype=torch.float64, device=b.device)
    zero_t = torch.zeros((), dtype=torch.float64, device=b.device)
    one_t = torch.ones((), dtype=torch.float64, device=b.device)

    z = precond_fn(r)
    p = z.clone()
    rz = torch.dot(r, z)
    rel_res = 1.0

    for it in range(1, max_iter + 1):
        Ap = matvec_fn(p)
        pAp = torch.dot(p, Ap)
        valid = (pAp > eps_t) & (rz > eps_t)
        alpha = torch.where(valid, rz / torch.where(valid, pAp, one_t), zero_t)
        x.add_(p * alpha)
        r.add_(Ap * (-alpha))

        if (it % check_every == 0) or (it == max_iter):
            r_sq = float(torch.dot(r, r).item())
            rel_res = math.sqrt(max(r_sq, 0.0)) / b_norm
            if r_sq <= tol_sq or not math.isfinite(r_sq):
                return x, it, rel_res
            if float(pAp.item()) <= 1e-30:
                return x, it, rel_res

        z = precond_fn(r)
        rz_new = torch.dot(r, z)
        valid_b = (rz > eps_t) & (rz_new > eps_t)
        beta = torch.where(valid_b, rz_new / torch.where(valid_b, rz, one_t), zero_t)
        p.mul_(beta).add_(z)
        rz = rz_new

    return x, max_iter, rel_res


# ---------------------------------------------------------------------------
# Active-Set Manager (Deduplication + Warm-Start + Inactive Pruning)
# ---------------------------------------------------------------------------

class ActiveSet:
    """Active-set manager with hysteresis pruning & permanent tabu lock on re-added cuts (P1-4)."""

    def __init__(self, n: int, device: torch.device):
        self.n = n
        self.device = device
        self.edge_i = torch.empty(0, dtype=torch.int64, device=device)
        self.edge_j = torch.empty(0, dtype=torch.int64, device=device)
        self.keys = torch.empty(0, dtype=torch.int64, device=device)
        self.lam = torch.empty(0, dtype=torch.float64, device=device)
        self.inactive_age = torch.empty(0, dtype=torch.int32, device=device)
        self.ever_pruned = torch.empty(0, dtype=torch.int64, device=device)
        self.tabu_locked = torch.empty(0, dtype=torch.int64, device=device)
        self.total_readded_tabu = 0

    @property
    def size(self) -> int:
        return int(self.keys.numel())

    def add_edges(self, new_i: torch.Tensor, new_j: torch.Tensor) -> int:
        if new_i.numel() == 0:
            return 0
        new_keys = new_i * self.n + new_j
        if self.keys.numel() > 0:
            keep = ~torch.isin(new_keys, self.keys)
            if not keep.any():
                return 0
            new_keys = new_keys[keep]
            new_i = new_i[keep]
            new_j = new_j[keep]
        # Any re-added edge that was previously pruned gets permanently tabu-locked (P1-4)
        if self.ever_pruned.numel() > 0:
            readded_mask = torch.isin(new_keys, self.ever_pruned)
            if readded_mask.any():
                re_keys = new_keys[readded_mask]
                self.tabu_locked = torch.unique(torch.cat([self.tabu_locked, re_keys]))
                self.total_readded_tabu += int(re_keys.numel())
        added = int(new_keys.numel())
        self.keys = torch.cat([self.keys, new_keys])
        self.edge_i = torch.cat([self.edge_i, new_i])
        self.edge_j = torch.cat([self.edge_j, new_j])
        self.lam = torch.cat([self.lam, torch.zeros(added, dtype=torch.float64, device=self.device)])
        self.inactive_age = torch.cat([self.inactive_age, torch.zeros(added, dtype=torch.int32, device=self.device)])
        return added

    def prune_inactive(
        self,
        g_e: torch.Tensor,
        eps_prune: float = 1e-2,
        min_age: int = 2,
        dual_res: float = 0.0,
        dual_res_gate: float = 1e-4,
    ) -> int:
        """Hysteresis pruning: only after subproblem convergence (dual_res <= gate), age >= min_age,
        margin < -eps_prune, lam == 0, and NOT permanently tabu-locked."""
        if self.keys.numel() == 0 or dual_res > dual_res_gate:
            return 0
        is_inactive = (self.lam <= 0.0) & (g_e < -eps_prune)
        self.inactive_age = torch.where(is_inactive, self.inactive_age + 1, torch.zeros_like(self.inactive_age))
        can_prune = is_inactive & (self.inactive_age >= min_age)
        if self.tabu_locked.numel() > 0:
            can_prune = can_prune & (~torch.isin(self.keys, self.tabu_locked))
        pruned = int(can_prune.sum().item())
        if pruned > 0:
            pruned_keys = self.keys[can_prune]
            self.ever_pruned = torch.unique(torch.cat([self.ever_pruned, pruned_keys]))
            keep = ~can_prune
            self.keys = self.keys[keep]
            self.edge_i = self.edge_i[keep]
            self.edge_j = self.edge_j[keep]
            self.lam = self.lam[keep]
            self.inactive_age = self.inactive_age[keep]
        return pruned


def sigma_scaled_inv_tau(sigma: float) -> float:
    """P0-1 + P0-2 LST sigma-scaled proximal inverse weight with FP64 cancellation guard.

    Satisfies 1/tau = max(1e-3 / sigma, 1e-6) AND enforces sigma * tau <= 1e9 (1/tau >= sigma / 1e9).
    """
    return max(1e-3 / max(sigma, 1e-12), 1e-6, sigma / 1e9)


# ---------------------------------------------------------------------------
# Full SchurCNLS-GPU Solver (Outer Cutting-Plane + ripALM + Xi-Schur SSN)
# ---------------------------------------------------------------------------

@dataclass
class SchurCNLSConfig:
    rho: float = 0.0
    cone: str = "unconstrained"
    lipschitz_L: float = 1.0
    monotone_mask: Optional[torch.Tensor] = None
    tol: float = 1e-6
    tau_theta: float = 1e4
    tau_xi: float = 1e4
    sigma_init: float = 10.0
    sigma_max: float = 1e5
    sigma_growth: float = 2.0
    sigma_K_ratio: float = 1.0
    use_sigma_scaled_tau: bool = True
    use_deflation: bool = True
    use_phase1_warmstart: bool = True
    phase1_iters_init: int = 200
    phase1_iters_round: int = 80
    use_pruning: bool = True
    prune_eps: float = 5e-2
    prune_min_age: int = 3
    prune_dual_gate: float = 1e-4
    top_k_per_i: int = 4
    top_k_per_j: int = 2
    max_cp_rounds: int = 40
    max_alm_iters_per_round: int = 35
    max_ssn_iters: int = 12
    pcg_max_iter: int = 500
    pcg_rtol_base: float = 1e-2
    pricing_block: int = 4096
    init_knn: int = 8
    verbose: bool = False


@torch.no_grad()
def pdhg_phase1_warmstart(
    X: torch.Tensor,
    y: torch.Tensor,
    theta: torch.Tensor,
    Xi: torch.Tensor,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    d_e: torch.Tensor,
    lam: torch.Tensor,
    cfg: SchurCNLSConfig,
    max_iters: int,
    sub_tol: float,
    omega: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, int, bool]:
    """LST-style Phase-I matrix-free diagonal PDHG warm-start (50-200 cheap iters).

    Rapidly identifies the active facet J+ and drops KKT residual from ~1e0 to ~1e-2
    so Phase-II exact Xi-Schur SSN enters its superlinear convergence basin immediately.
    Shared identically by SchurCNLS-GPU and Veto-1c for strict fairness.
    """
    m = int(edge_i.numel())
    if m == 0 or max_iters <= 0:
        return theta, Xi, lam, omega, float("inf"), 0, False

    n, d = X.shape
    device = X.device
    abs_de = d_e.abs()
    row_l1 = 2.0 + abs_de.sum(dim=1)
    col_th_l1 = torch.zeros(n, dtype=torch.float64, device=device)
    ones = torch.ones(m, dtype=torch.float64, device=device)
    col_th_l1.index_add_(0, edge_j, ones)
    col_th_l1.index_add_(0, edge_i, ones)
    col_th_l1.clamp_min_(1.0)

    col_xi_l1 = torch.zeros((n, d), dtype=torch.float64, device=device)
    col_xi_l1.index_add_(0, edge_j, abs_de)
    col_xi_l1.clamp_min_(1.0)

    tau_th_base = 0.99 / col_th_l1
    tau_xi_base = 0.99 / col_xi_l1
    sig_base = 0.99 / row_l1

    th = theta.clone()
    xi = Xi.clone()
    lm = lam.clone()
    th_bar = th.clone()
    xi_bar = xi.clone()
    lm_bar = lm.clone()
    avg_cnt = 0

    check_every = 50
    best_err = float("inf")
    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        tau_th = tau_th_base / omega
        tau_xi = tau_xi_base / omega
        sig_e = sig_base * omega

        AT_lm = torch.zeros(n, dtype=torch.float64, device=device)
        AT_lm.index_add_(0, edge_j, lm)
        AT_lm.index_add_(0, edge_i, -lm)
        th_next = (th - tau_th * AT_lm + tau_th * y) / (1.0 + tau_th)

        BT_lm = torch.zeros((n, d), dtype=torch.float64, device=device)
        BT_lm.index_add_(0, edge_j, lm.unsqueeze(1) * d_e)
        if cfg.cone == "unconstrained":
            xi_next = (xi - tau_xi * BT_lm) / (1.0 + cfg.rho * tau_xi)
        elif cfg.cone == "monotone":
            cand = (xi - tau_xi * BT_lm) / (1.0 + cfg.rho * tau_xi)
            xi_next = project_cone(cand, cone="monotone", monotone_mask=cfg.monotone_mask)
        else:
            tau_xi_iso = tau_xi.min(dim=1, keepdim=True).values
            xi_next = project_cone(
                (xi - tau_xi_iso * BT_lm) / (1.0 + cfg.rho * tau_xi_iso),
                cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
            )

        th_ext = 2.0 * th_next - th
        xi_ext = 2.0 * xi_next - xi
        g_ext = (th_ext[edge_j] - th_ext[edge_i]) + (xi_ext[edge_j] * d_e).sum(dim=1)
        lm_next = torch.clamp_min(lm + sig_e * g_ext, 0.0)

        th, xi, lm = th_next, xi_next, lm_next
        avg_cnt += 1
        w_avg = 1.0 / avg_cnt
        th_bar.lerp_(th, w_avg)
        xi_bar.lerp_(xi, w_avg)
        lm_bar.lerp_(lm, w_avg)

        if (it % check_every == 0) or (it == max_iters):
            kkt_cur = verify_global_kkt_fp64(
                X, y, th, xi, edge_i, edge_j, lm,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            kkt_avg = verify_global_kkt_fp64(
                X, y, th_bar, xi_bar, edge_i, edge_j, lm_bar,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            err_cur = max(kkt_cur["kkt_active"], kkt_cur["max_viol_active"])
            err_avg = max(kkt_avg["kkt_active"], kkt_avg["max_viol_active"])
            use_avg = err_avg < err_cur
            best_kkt = kkt_avg if use_avg else kkt_cur
            best_err = err_avg if use_avg else err_cur

            p_res = max(best_kkt["rel_primal_active"], 1e-12)
            d_res = max(best_kkt["rel_dual_theta"], best_kkt["rel_dual_xi"], 1e-12)
            ratio = math.sqrt(p_res / d_res)
            omega = max(1e-3, min(1e3, omega * (ratio ** 0.35)))

            if best_err <= sub_tol:
                if use_avg:
                    return th_bar, xi_bar, lm_bar, omega, best_err, iters_done, True
                return th, xi, lm, omega, best_err, iters_done, True

            if it == max_iters:
                if use_avg:
                    return th_bar, xi_bar, lm_bar, omega, best_err, iters_done, False
                return th, xi, lm, omega, best_err, iters_done, False

    return th, xi, lm, omega, best_err, iters_done, False


def _initial_knn_edges(X: torch.Tensor, k: int = 8, block: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact k-NN bidirectional edges in O(nd) VRAM to warm-start active set."""
    n = X.shape[0]
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        return (
            torch.empty(0, dtype=torch.int64, device=X.device),
            torch.empty(0, dtype=torch.int64, device=X.device),
        )
    x_sq = (X * X).sum(dim=1)  # (n,)
    best_dist = torch.full((n, k_eff), 1e30, dtype=torch.float64, device=X.device)
    best_idx = torch.zeros((n, k_eff), dtype=torch.int64, device=X.device)
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n)
        Xi = X[i0:i1]
        for j0 in range(0, n, block):
            j1 = min(j0 + block, n)
            D = x_sq[i0:i1].unsqueeze(1) + x_sq[j0:j1].unsqueeze(0) - 2.0 * torch.mm(Xi, X[j0:j1].T)
            if i0 < j1 and j0 < i1:
                ov0, ov1 = max(i0, j0), min(i1, j1)
                idx = torch.arange(ov0, ov1, device=X.device)
                D[idx - i0, idx - j0] = 1e30
            kk = min(k_eff, j1 - j0)
            vals, cols = torch.topk(D, kk, dim=1, largest=False)
            cols = cols + j0
            comb_d = torch.cat([best_dist[i0:i1], vals], dim=1)
            comb_c = torch.cat([best_idx[i0:i1], cols], dim=1)
            top_d, top_p = torch.topk(comb_d, k_eff, dim=1, largest=False)
            best_dist[i0:i1] = top_d
            best_idx[i0:i1] = torch.gather(comb_c, 1, top_p)

    ii = torch.arange(n, device=X.device).unsqueeze(1).expand(n, k_eff).reshape(-1)
    jj = best_idx.reshape(-1)
    # Add both (i, j) and (j, i)
    all_i = torch.cat([ii, jj])
    all_j = torch.cat([jj, ii])
    keys = torch.unique(all_i * n + all_j)
    ei = torch.div(keys, n, rounding_mode="floor")
    ej = keys - ei * n
    return ei, ej


def _proxalm_val_grad(
    X: torch.Tensor,
    y: torch.Tensor,
    theta: torch.Tensor,
    Xi: torch.Tensor,
    theta_k: torch.Tensor,
    Xi_k: torch.Tensor,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    d_e: torch.Tensor,
    lam_k: torch.Tensor,
    mu_k: torch.Tensor,
    sigma: float,
    sigma_K: float,
    cfg: SchurCNLSConfig,
    inv_tt: Optional[float] = None,
    inv_tx: Optional[float] = None,
) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate exact C^1 proxALM objective Phi_k and its gradients (r_theta, r_Xi)."""
    n, d = X.shape
    if inv_tt is None:
        inv_tt = sigma_scaled_inv_tau(sigma) if cfg.use_sigma_scaled_tau else (1.0 / cfg.tau_theta)
    if inv_tx is None:
        inv_tx = sigma_scaled_inv_tau(sigma) if cfg.use_sigma_scaled_tau else (1.0 / cfg.tau_xi)

    diff_y = theta - y
    diff_tk = theta - theta_k
    diff_xk = Xi - Xi_k

    val = (
        0.5 * float((diff_y * diff_y).sum().item())
        + 0.5 * cfg.rho * float((Xi * Xi).sum().item())
        + 0.5 * inv_tt * float((diff_tk * diff_tk).sum().item())
        + 0.5 * inv_tx * float((diff_xk * diff_xk).sum().item())
    )

    r_theta = diff_y + inv_tt * diff_tk
    r_Xi = cfg.rho * Xi + inv_tx * diff_xk

    if edge_i.numel() > 0:
        g_e = theta[edge_j] - theta[edge_i] + (Xi[edge_j] * d_e).sum(dim=1)
        z_e = lam_k + sigma * g_e
        lam_tilde = torch.clamp_min(z_e, 0.0)
        val += (0.5 / sigma) * float((lam_tilde * lam_tilde).sum().item())

        r_theta = r_theta.clone()
        r_theta.index_add_(0, edge_j, lam_tilde)
        r_theta.index_add_(0, edge_i, -lam_tilde)

        r_Xi = r_Xi.clone()
        r_Xi.index_add_(0, edge_j, lam_tilde.unsqueeze(1) * d_e)
    else:
        g_e = torch.empty(0, dtype=torch.float64, device=X.device)
        z_e = g_e
        lam_tilde = g_e

    if cfg.cone != "unconstrained":
        U = Xi + mu_k / sigma_K
        proj_U = project_cone(
            U, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
        )
        gap_U = U - proj_U
        val += 0.5 * sigma_K * float((gap_U * gap_U).sum().item())
        r_Xi = r_Xi + sigma_K * gap_U
    else:
        U = Xi

    return val, r_theta, r_Xi, g_e, z_e, U


@torch.no_grad()
def _exact_linesearch_1d(
    theta: torch.Tensor,
    Xi: torch.Tensor,
    d_theta: torch.Tensor,
    d_Xi: torch.Tensor,
    y: torch.Tensor,
    theta_k: torch.Tensor,
    Xi_k: torch.Tensor,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    d_e: torch.Tensor,
    lam_k: torch.Tensor,
    mu_k: torch.Tensor,
    sigma: float,
    sigma_K: float,
    cfg: SchurCNLSConfig,
    inv_tt: float,
    inv_tx: float,
    max_ls_iters: int = 8,
) -> float:
    """Exact 1-D safeguarded Newton line search for strictly convex C^1 Phi_k(alpha).

    Precomputes 1-D ray projections (dg_e, g_e) ONCE, reducing each Newton step to a
    single O(m) 1-D vector reduction (<0.05 ms on GPU, zero extra gather/scatter).
    """
    # Quadratic part: 0.5*||th+a*dth - y||^2 + 0.5*rho*||Xi+a*dXi||^2 + 0.5*inv_tt*||th+a*dth-th_k||^2 + 0.5*inv_tx*||Xi+a*dXi-Xi_k||^2
    # Derivative wrt alpha: q1 + q2 * alpha
    q2 = (
        (1.0 + inv_tt) * float((d_theta * d_theta).sum().item())
        + (cfg.rho + inv_tx) * float((d_Xi * d_Xi).sum().item())
    )
    q1 = (
        float(((theta - y) * d_theta).sum().item())
        + inv_tt * float(((theta - theta_k) * d_theta).sum().item())
        + cfg.rho * float((Xi * d_Xi).sum().item())
        + inv_tx * float(((Xi - Xi_k) * d_Xi).sum().item())
    )

    has_edges = edge_i.numel() > 0
    if has_edges:
        g0 = theta[edge_j] - theta[edge_i] + (Xi[edge_j] * d_e).sum(dim=1)
        dg = d_theta[edge_j] - d_theta[edge_i] + (d_Xi[edge_j] * d_e).sum(dim=1)
        z0 = lam_k + sigma * g0
        dz = sigma * dg

    has_cone = cfg.cone != "unconstrained"
    if has_cone:
        U0 = Xi + mu_k / sigma_K

    def _dphi_ddphi(alpha: float) -> Tuple[float, float]:
        gp = q1 + q2 * alpha
        hpp = q2
        if has_edges:
            za = z0 + alpha * dz
            act = za > 0.0
            if act.any():
                gp += float((za[act] * dg[act]).sum().item())
                hpp += sigma * float((dg[act] * dg[act]).sum().item())
        if has_cone:
            Ua = U0 + alpha * d_Xi
            proj_Ua = project_cone(
                Ua, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
            )
            gap = Ua - proj_Ua
            gp += sigma_K * float((gap * d_Xi).sum().item())
            # Exact 1-D second derivative along d_Xi
            Qa = cone_clarke_Q(
                Ua, sigma_K, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
            )
            if Qa is not None:
                Qd = torch.bmm(Qa, d_Xi.unsqueeze(2)).squeeze(2)
                hpp += float((d_Xi * Qd).sum().item())
        return gp, hpp

    gp0, _ = _dphi_ddphi(0.0)
    if gp0 >= 0.0:
        return 0.0

    # Check full Newton step alpha = 1.0 first (common case near convergence!)
    gp1, hpp1 = _dphi_ddphi(1.0)
    if abs(gp1) <= 0.1 * abs(gp0):
        return 1.0

    # Bracket root of strictly increasing gp(alpha) = 0
    if gp1 < 0.0:
        return 1.0
    else:
        lo, hi = 0.0, 1.0
        # Start with secant / Newton guess from alpha=1
        alpha = 1.0 - gp1 / max(hpp1, 1e-18)
        if not (lo < alpha < hi):
            alpha = 0.5

    for _ in range(max_ls_iters):
        gp, hpp = _dphi_ddphi(alpha)
        if abs(gp) <= 1e-2 * abs(gp0) or (hi - lo) <= 1e-6 * max(1.0, alpha):
            break
        if gp < 0.0:
            lo = alpha
        else:
            hi = alpha
        cand = alpha - gp / max(hpp, 1e-18)
        if lo < cand < hi:
            alpha = cand
        else:
            alpha = 0.5 * (lo + hi)
    return alpha


@torch.no_grad()
def snap_xi_per_vertex(
    X: torch.Tensor,
    theta: torch.Tensor,
    Xi: torch.Tensor,
    Xi_k: torch.Tensor,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    d_e: torch.Tensor,
    lam_k: torch.Tensor,
    mu_k: torch.Tensor,
    sigma: float,
    sigma_K: float,
    cfg: SchurCNLSConfig,
    inv_tx: float,
    max_iters: int = 6,
    tol: float = 1e-9,
) -> torch.Tensor:
    """Nonlinear Variable-Projection Xi-elimination: min_Xi Phi_k(theta, Xi).

    Exploits exact per-vertex separability across j=1..n to solve n independent
    d x d strictly convex subproblems in parallel via batched FP64 Cholesky with
    INDEPENDENT per-vertex step sizes alpha_j in (0, 1], eliminating global line-search
    collapse caused by k_j < d nullspace overshoot on individual vertices.
    """
    n, d = X.shape
    device = X.device
    alpha_xi = cfg.rho + inv_tx
    eye = torch.eye(d, dtype=torch.float64, device=device).unsqueeze(0)
    has_edges = edge_i.numel() > 0
    has_cone = cfg.cone != "unconstrained"
    th_diff = (theta[edge_j] - theta[edge_i]) if has_edges else None
    Xi = Xi.clone()
    lm_j = torch.full((n,), 1e-4, dtype=torch.float64, device=device)

    for _ in range(max_iters):
        r_Xi = cfg.rho * Xi + inv_tx * (Xi - Xi_k)
        if has_edges:
            g0 = th_diff + (Xi[edge_j] * d_e).sum(dim=1)
            z0 = lam_k + sigma * g0
            act = z0 > 0.0
            lam_t = torch.clamp_min(z0, 0.0)
            r_Xi.index_add_(0, edge_j, lam_t.unsqueeze(1) * d_e)
        if has_cone:
            U0 = Xi + mu_k / sigma_K
            gap0 = U0 - project_cone(U0, cfg.cone, cfg.lipschitz_L, cfg.monotone_mask)
            r_Xi = r_Xi + sigma_K * gap0
        else:
            U0 = Xi

        r_norms = torch.linalg.vector_norm(r_Xi, dim=1)
        if float(r_norms.max().item()) <= tol:
            break

        # Batched (n, d, d) SPD blocks M_j + lm_j * I
        M = eye.expand(n, d, d).clone() * (alpha_xi + lm_j).view(n, 1, 1)
        if has_cone:
            Q_c = cone_clarke_Q(U0, sigma_K, cfg.cone, cfg.lipschitz_L, cfg.monotone_mask)
            if Q_c is not None:
                M.add_(Q_c)
        if has_edges and act.any():
            de_a = d_e[act]
            ej_a = edge_j[act]
            outer = de_a.unsqueeze(2) * de_a.unsqueeze(1)
            M.index_add_(0, ej_a, outer, alpha=sigma)

        try:
            L = torch.linalg.cholesky(M)
        except RuntimeError:
            L = torch.linalg.cholesky(M + 1e-12 * eye)
        d_Xi = -torch.cholesky_solve(r_Xi.unsqueeze(2), L, upper=False).squeeze(2)

        # Precompute 1-D ray projections ONCE for zero-dot-product per-vertex backtracking!
        dd_j = (r_Xi * d_Xi).sum(dim=1)
        q2_j = alpha_xi * (d_Xi * d_Xi).sum(dim=1)
        q1_j = (cfg.rho * Xi + inv_tx * (Xi - Xi_k))
        q1_j = (q1_j * d_Xi).sum(dim=1)
        psi0 = 0.5 * cfg.rho * (Xi * Xi).sum(dim=1) + 0.5 * inv_tx * ((Xi - Xi_k) ** 2).sum(dim=1)
        if has_edges:
            dg = (d_Xi[edge_j] * d_e).sum(dim=1)
            dz = sigma * dg
            psi0.index_add_(0, edge_j, lam_t * lam_t, alpha=0.5 / sigma)
        if has_cone:
            psi0 = psi0 + 0.5 * sigma_K * (gap0 * gap0).sum(dim=1)

        need = (r_norms > tol) & (dd_j < 0.0)
        accepted = ~need
        step_j = torch.ones(n, dtype=torch.float64, device=device)
        best_step = torch.zeros(n, dtype=torch.float64, device=device)
        for _bt in range(12):
            # Per-vertex objective change: quad_delta + edge_part + cone_part
            psi_try = (
                0.5 * cfg.rho * (Xi * Xi).sum(dim=1)
                + 0.5 * inv_tx * ((Xi - Xi_k) ** 2).sum(dim=1)
                + step_j * q1_j
                + 0.5 * (step_j * step_j) * q2_j
            )
            if has_edges:
                za = z0 + step_j[edge_j] * dz
                la = torch.clamp_min(za, 0.0)
                psi_try.index_add_(0, edge_j, la * la, alpha=0.5 / sigma)
            if has_cone:
                Ua = U0 + step_j.unsqueeze(1) * d_Xi
                ga = Ua - project_cone(Ua, cfg.cone, cfg.lipschitz_L, cfg.monotone_mask)
                psi_try = psi_try + 0.5 * sigma_K * (ga * ga).sum(dim=1)
            ok = (~accepted) & (psi_try <= psi0 + 1e-4 * step_j * dd_j + 1e-14)
            if ok.any():
                best_step = torch.where(ok, step_j, best_step)
                accepted = accepted | ok
            if accepted.all():
                break
            step_j = torch.where(accepted, step_j, step_j * 0.5)

        Xi = Xi + best_step.unsqueeze(1) * d_Xi
        lm_j = torch.where(
            best_step >= 0.9,
            torch.where(lm_j > 1e-10, lm_j * 0.1, torch.zeros_like(lm_j)),
            torch.clamp_max(torch.clamp_min(lm_j, 1e-4) * 5.0, 10.0),
        )
    return Xi


@torch.no_grad()
def solve_schur_cnls_gpu(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: Optional[SchurCNLSConfig] = None,
    time_limit_s: float = 180.0,
) -> Dict:
    """Solve exact multivariate shape-constrained CNLS to 10^-6 global KKT in FP64."""
    enforce_fp64_guard()
    if cfg is None:
        cfg = SchurCNLSConfig()
    assert X.dtype == torch.float64 and y.dtype == torch.float64
    n, d = X.shape
    device = X.device
    norm_y = float(torch.linalg.vector_norm(y).item())
    denom = 1.0 + norm_y

    use_triton_price = HAS_TRITON and device.type == "cuda" and d <= 32
    # Warm up Triton JIT kernel once for dimension d before wall-clock timing
    if use_triton_price:
        _w_n = min(n, 128)
        price_cuts_triton_fp64(
            X[:_w_n], y[:_w_n], torch.zeros((_w_n, d), dtype=torch.float64, device=device),
            viol_tol=1e30, top_k=2, symmetric_j=True,
        )
        torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    # Precompute orthonormal affine basis W = orth([1, X]) once!
    W_aff = build_orthonormal_affine_basis(X)

    # Initialize (theta, Xi) via OLS linear fit (guaranteed globally convex & zero violation!)
    V_lin = torch.cat([torch.ones((n, 1), dtype=torch.float64, device=device), X], dim=1)
    coef = torch.linalg.lstsq(V_lin, y).solution
    theta = (V_lin @ coef).clone()
    xi_lin = coef[1:].unsqueeze(0).expand(n, d).clone()
    Xi = project_cone(
        xi_lin, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
    ).clone()
    mu = torch.zeros((n, d), dtype=torch.float64, device=device)

    aset = ActiveSet(n, device)
    t_init0 = time.perf_counter()
    if cfg.init_knn > 0:
        ei0, ej0 = _initial_knn_edges(X, k=cfg.init_knn, block=cfg.pricing_block)
        aset.add_edges(ei0, ej0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pricing_total = time.perf_counter() - t_init0
    t_phase1_total = 0.0
    t_ssn_setup_total = 0.0
    t_pcg_total = 0.0

    total_alm_iters = 0
    total_ssn_iters = 0
    total_pcg_iters = 0
    total_phase1_iters = 0
    max_pcg_per_ssn = 0
    pcg_iters_history: List[int] = []
    round_logs: List[Dict] = []
    timed_out = False

    sigma = float(cfg.sigma_init)
    sigma_K = float(cfg.sigma_init * cfg.sigma_K_ratio)
    omega_p1 = 1.0
    cur_kkt_est = 1.0  # Adaptive proximal damping tracker

    for cp_round in range(1, cfg.max_cp_rounds + 1):
        if time.perf_counter() - t_start > time_limit_s:
            timed_out = True
            break
        if cp_round > 1 or aset.size == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tp0 = time.perf_counter()
            if use_triton_price:
                max_viol_g, ci, cj, sum_sq_g = price_cuts_triton_fp64(
                    X, theta, Xi, viol_tol=min(cfg.tol * 0.5, 5e-7), top_k=2,
                )
            else:
                max_viol_g, ci, cj, sum_sq_g = price_cuts_dgemm_fp64(
                    X, theta, Xi,
                    top_k_per_i=cfg.top_k_per_i,
                    top_k_per_j=cfg.top_k_per_j,
                    viol_tol=min(cfg.tol * 0.5, 5e-7),
                    block_i=cfg.pricing_block,
                    block_j=cfg.pricing_block,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_pricing_total += time.perf_counter() - tp0
            rel_p_global = math.sqrt(sum_sq_g) / denom

            kkt_check = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            if (
                kkt_check["kkt_active"] <= cfg.tol
                and max_viol_g <= cfg.tol
                and rel_p_global <= cfg.tol
            ):
                round_logs.append({
                    "cp_round": cp_round,
                    "active_edges": aset.size,
                    "added": 0,
                    "pruned": 0,
                    "max_viol_global": max_viol_g,
                    "kkt_active": kkt_check["kkt_active"],
                    "sigma": sigma,
                })
                break

            added = aset.add_edges(ci, cj)
            if added == 0:
                sub_tol = cfg.tol * 0.5
            elif max_viol_g > 5e-1:
                sub_tol = 1e-2
            else:
                sub_tol = max(cfg.tol * 0.5, min(2e-3, max_viol_g * 0.08))
            if added > 0:
                cur_kkt_est = max(cur_kkt_est, max_viol_g)
                if sigma * max_viol_g > 5.0:
                    sigma = max(cfg.sigma_init, min(sigma, 5.0 / max(max_viol_g, 1e-6)))
                    sigma_K = max(cfg.sigma_init * cfg.sigma_K_ratio, min(sigma_K, sigma * cfg.sigma_K_ratio))
        else:
            max_viol_g = float("inf")
            added = aset.size
            sub_tol = 5e-3

        d_e = X[aset.edge_i] - X[aset.edge_j] if aset.size > 0 else torch.empty((0, d), dtype=torch.float64, device=device)

        # Phase-I LST-style cheap matrix-free PDHG warm-start to enter SSN superlinear basin
        p1_done = False
        if cfg.use_phase1_warmstart and aset.size > 0 and (cp_round == 1 or max_viol_g > 5e-2 or added > max(20, int(0.1 * n))):
            p1_cap = cfg.phase1_iters_init if (cp_round == 1 or max_viol_g > 2e-1) else cfg.phase1_iters_round
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t10 = time.perf_counter()
            theta, Xi, aset.lam, omega_p1, p1_err, p1_it, p1_done = pdhg_phase1_warmstart(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, d_e, aset.lam,
                cfg, max_iters=p1_cap, sub_tol=sub_tol, omega=omega_p1,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_phase1_total += time.perf_counter() - t10
            total_phase1_iters += p1_it
            cur_kkt_est = p1_err
            if cfg.cone != "unconstrained":
                BT_l = torch.zeros((n, d), dtype=torch.float64, device=device)
                BT_l.index_add_(0, aset.edge_j, aset.lam.unsqueeze(1) * d_e)
                mu_raw = -(cfg.rho * Xi + BT_l)
                if cfg.cone == "monotone":
                    if cfg.monotone_mask is None:
                        mu = torch.clamp_max(mu_raw, 0.0)
                    else:
                        mu = torch.where(cfg.monotone_mask.unsqueeze(0), torch.clamp_max(mu_raw, 0.0), torch.zeros_like(mu_raw))
                else:
                    mu = mu_raw

        kkt_act = verify_global_kkt_fp64(
            X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
            rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
            monotone_mask=cfg.monotone_mask, check_global_n2=False,
        )

        # Phase-II exact ripALM + Nonlinear Variable-Projection Xi-Schur SSN
        alm_cap = 0 if p1_done else (12 if sub_tol > 1e-4 else cfg.max_alm_iters_per_round)
        prev_primal_act = float("inf")
        for alm_it in range(1, alm_cap + 1):
            if time.perf_counter() - t_start > time_limit_s:
                timed_out = True
                break
            total_alm_iters += 1
            theta_k = theta.clone()
            Xi_k = Xi.clone()
            lam_k = aset.lam.clone()
            mu_k = mu.clone()

            # Exact LST sigma-scaled proximal weight (zero outer ALM drag thanks to VarPro Xi-snap!)
            inv_tt = sigma_scaled_inv_tau(sigma) if cfg.use_sigma_scaled_tau else (1.0 / cfg.tau_theta)
            inv_tx = sigma_scaled_inv_tau(sigma) if cfg.use_sigma_scaled_tau else (1.0 / cfg.tau_xi)
            cur_tau_t = 1.0 / inv_tt
            cur_tau_x = 1.0 / inv_tx

            ssn_grad_tol = max(sub_tol * 0.15 * denom, 1e-9 * denom)
            xi_snap_tol = max(1e-10, 0.05 * ssn_grad_tol / math.sqrt(n))
            g_norm = float("inf")
            for ssn_it in range(1, cfg.max_ssn_iters + 1):
                if time.perf_counter() - t_start > time_limit_s:
                    timed_out = True
                    break
                # Nonlinear VarPro Xi-elimination: snap Xi -> Xi*(theta) with independent per-vertex alpha_j
                if aset.size > 0 or cfg.cone != "unconstrained":
                    Xi = snap_xi_per_vertex(
                        X, theta, Xi, Xi_k, aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                        sigma, sigma_K, cfg, inv_tx=inv_tx,
                        max_iters=6 if ssn_it == 1 else 4, tol=xi_snap_tol,
                    )

                val, r_theta, r_Xi, g_e, z_e, U = _proxalm_val_grad(
                    X, y, theta, Xi, theta_k, Xi_k,
                    aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                    sigma, sigma_K, cfg, inv_tt=inv_tt, inv_tx=inv_tx,
                )
                g_norm = math.sqrt(
                    float((r_theta * r_theta).sum().item()) + float((r_Xi * r_Xi).sum().item())
                )
                step_norm = math.sqrt(
                    float(((theta - theta_k) ** 2).sum().item())
                    + float(((Xi - Xi_k) ** 2).sum().item())
                )
                rip_tol = max(ssn_grad_tol, 0.3 * min(inv_tt, inv_tx) * step_norm)
                if g_norm <= ssn_grad_tol or (ssn_it > 1 and g_norm <= rip_tol and g_norm <= 0.15 * sub_tol * denom):
                    break

                total_ssn_iters += 1
                if z_e.numel() > 0:
                    act_mask = z_e > 0.0
                    act_i = aset.edge_i[act_mask]
                    act_j = aset.edge_j[act_mask]
                else:
                    act_i = aset.edge_i
                    act_j = aset.edge_j

                Q_cone = cone_clarke_Q(
                    U, sigma_K, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
                )

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts0 = time.perf_counter()
                op = SchurSSNOperator(
                    X, act_i, act_j,
                    sigma=sigma, rho=cfg.rho,
                    tau_theta=cur_tau_t, tau_xi=cur_tau_x,
                    Q_cone=Q_cone,
                    use_deflation=cfg.use_deflation,
                    W_aff=W_aff,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ssn_setup_total += time.perf_counter() - ts0

                u_r = op.solve_H_XX(r_Xi)
                r_schur = r_theta - op.apply_H_tX(u_r)

                cg_rtol = min(1e-3, max(1e-7, 1e-2 * min(1.0, g_norm / denom)))

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tc0 = time.perf_counter()
                d_theta, cg_iters, _ = solve_pcg(
                    op.matvec, op.apply_precond, -r_schur,
                    rtol=cg_rtol, atol=1e-13 * denom, max_iter=cfg.pcg_max_iter,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_pcg_total += time.perf_counter() - tc0

                total_pcg_iters += cg_iters
                max_pcg_per_ssn = max(max_pcg_per_ssn, cg_iters)
                pcg_iters_history.append(cg_iters)

                d_Xi = -op.solve_H_XX(r_Xi + op.apply_H_tX_T(d_theta))

                dir_deriv = float((r_theta * d_theta).sum().item() + (r_Xi * d_Xi).sum().item())
                if dir_deriv >= 0.0:
                    d_theta = -r_theta
                    d_Xi = -r_Xi

                step = _exact_linesearch_1d(
                    theta, Xi, d_theta, d_Xi, y, theta_k, Xi_k,
                    aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                    sigma, sigma_K, cfg, inv_tt=inv_tt, inv_tx=inv_tx,
                )
                if step < 0.25 and (aset.size > 0 or cfg.cone != "unconstrained"):
                    # Reduced-function Armijo on theta alone with per-vertex Xi*(theta) re-snap!
                    dd_th = float((r_theta * d_theta).sum().item())
                    if dd_th < 0.0:
                        st_th = 1.0
                        accepted_vp = False
                        for _ in range(6):
                            th_try = theta + st_th * d_theta
                            xi_try = snap_xi_per_vertex(
                                X, th_try, Xi + st_th * d_Xi * 0.1, Xi_k,
                                aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                                sigma, sigma_K, cfg, inv_tx=inv_tx, max_iters=5, tol=xi_snap_tol * 5.0,
                            )
                            v_try, _, _, _, _, _ = _proxalm_val_grad(
                                X, y, th_try, xi_try, theta_k, Xi_k,
                                aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                                sigma, sigma_K, cfg, inv_tt=inv_tt, inv_tx=inv_tx,
                            )
                            if v_try <= val + 1e-4 * st_th * dd_th + 1e-14:
                                theta, Xi = th_try, xi_try
                                accepted_vp = True
                                break
                            st_th *= 0.5
                        if accepted_vp:
                            continue
                if step <= 1e-12:
                    break
                theta = theta + step * d_theta
                Xi = Xi + step * d_Xi

            if aset.size > 0:
                g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
                aset.lam = torch.clamp_min(lam_k + sigma * g_e, 0.0)
            if cfg.cone != "unconstrained":
                U = Xi + mu_k / sigma_K
                mu = sigma_K * (
                    U - project_cone(U, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask)
                )

            kkt_act = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            cur_act_err = max(kkt_act["kkt_active"], kkt_act["max_viol_active"])
            cur_kkt_est = cur_act_err
            if cur_act_err <= sub_tol:
                break

            cur_p = max(kkt_act["rel_primal_active"], kkt_act["max_viol_active"], kkt_act["cone_feas"])
            cur_d = max(kkt_act["rel_dual_theta"], kkt_act["rel_dual_xi"])
            ssn_ok = g_norm <= max(sub_tol * denom, 1e-4 * denom)
            should_grow = (
                ssn_ok
                and cur_p > sub_tol
                and (
                    (alm_it == 1 and cur_p > 10.0 * sub_tol and cur_d <= 0.25 * cur_p)
                    or (alm_it >= 2 and cur_p > 0.72 * prev_primal_act and cur_d <= max(5.0 * cur_p, 1e-2))
                )
            )
            if should_grow:
                sigma = min(cfg.sigma_max, sigma * cfg.sigma_growth)
                sigma_K = min(cfg.sigma_max, sigma_K * cfg.sigma_growth)
            prev_primal_act = cur_p

        pruned = 0
        if cfg.use_pruning and aset.size > max(12 * n, 2 * n * d):
            g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
            d_res_cur = max(kkt_act["rel_dual_theta"], kkt_act["rel_dual_xi"])
            pruned = aset.prune_inactive(
                g_e, eps_prune=cfg.prune_eps, min_age=cfg.prune_min_age,
                dual_res=d_res_cur, dual_res_gate=cfg.prune_dual_gate,
            )

        round_logs.append({
            "cp_round": cp_round,
            "active_edges": aset.size,
            "added": added,
            "pruned": pruned,
            "max_viol_global_before": max_viol_g if math.isfinite(max_viol_g) else None,
            "kkt_active": kkt_act["kkt_active"],
            "sigma": sigma,
        })
        if cfg.verbose:
            print(
                f"[SchurCNLS] round={cp_round} |S|={aset.size} (+{added}/-{pruned}) "
                f"kkt_act={kkt_act['kkt_active']:.2e} max_viol_g={max_viol_g:.2e} sigma={sigma:.1e}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_total = time.perf_counter() - t_start

    final_kkt = verify_global_kkt_fp64(
        X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
        rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
        monotone_mask=cfg.monotone_mask,
        check_global_n2=True, block_size=cfg.pricing_block,
    )
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "theta": theta,
        "Xi": Xi,
        "edge_i": aset.edge_i,
        "edge_j": aset.edge_j,
        "lam": aset.lam,
        "kkt": final_kkt,
        "wall_time_s": t_total,
        "t_pricing_s": t_pricing_total,
        "t_phase1_s": t_phase1_total,
        "t_ssn_setup_s": t_ssn_setup_total,
        "t_pcg_s": t_pcg_total,
        "peak_vram_gb": peak_vram_gb,
        "cp_rounds": len(round_logs),
        "total_phase1_iters": total_phase1_iters,
        "total_alm_iters": total_alm_iters,
        "total_ssn_iters": total_ssn_iters,
        "total_pcg_iters": total_pcg_iters,
        "mean_pcg_per_ssn": total_pcg_iters / max(1, total_ssn_iters),
        "max_pcg_per_ssn": max_pcg_per_ssn,
        "final_active_edges": aset.size,
        "timed_out": timed_out,
        "round_logs": round_logs,
    }
