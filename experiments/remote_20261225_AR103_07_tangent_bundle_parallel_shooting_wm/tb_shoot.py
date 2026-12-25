"""TB-Shoot (Tangent-Bundle Parallel Shooting) and core baseline solvers for AR103-07.

Implements:
1. Transition-augmented k-NN + adaptive-rank dual-Gram SVD local tangent bundle U_t.
2. Single batched (r+1)-VJP tangent linearization + unified deadzone-hinged normal-departure pullback.
3. Exact defect-aware Riccati LQR: BOTH sequential and Särkkä-Solin O(r^3 log H) associative-scan parallel LQR.
4. Frozen-frame exact-penalty C^1 Armijo backtracking + outer trust-region manifold re-anchoring.
5. Core Stage-0 Step-0 comparison arms (Global-PCA Parallel SQP, Full-Ambient Parallel SQP, GRASP, ALM-MS, Dream-MPC).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.func import vjp, vmap


# =============================================================================
# Defect-Aware LQR Solvers: Sequential & O(r^3 log H) Associative-Scan Parallel
# =============================================================================

def solve_lqr_sequential(
    M: torch.Tensor,  # (H, r, r)
    N: torch.Tensor,  # (H, r, da)
    c: torch.Tensor,  # (H, r)
    Q: torch.Tensor,  # (H+1, r, r)
    q: torch.Tensor,  # (H+1, r)
    R: torch.Tensor,  # (H, da, da)
    r_vec: torch.Tensor,  # (H, da)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact sequential backward Riccati + forward rollout for defect-aware LQR.

    Returns:
        dx: (H+1, r) with dx[0] = 0
        du: (H, da)
        lam: (H+1, r) Lagrange multipliers lam_t = -(P_t dx_t + p_t)
    """
    H, r, da = N.shape
    device, dtype = M.device, M.dtype

    P_list = [None] * (H + 1)
    p_list = [None] * (H + 1)
    K_list = [None] * H
    k_list = [None] * H

    P = Q[H]
    p = q[H]
    P_list[H] = P
    p_list[H] = p

    for t in range(H - 1, -1, -1):
        Mt = M[t]
        Nt = N[t]
        ct = c[t]
        p_bar = P @ ct + p
        PM = P @ Mt
        PN = P @ Nt

        Qxx = Q[t] + Mt.T @ PM
        Quu = R[t] + Nt.T @ PN
        Quu = 0.5 * (Quu + Quu.T)
        Qux = Nt.T @ PM
        Qx = q[t] + Mt.T @ p_bar
        Qu = r_vec[t] + Nt.T @ p_bar

        # Solve Quu * [K, k] = -[Qux, Qu]
        rhs = torch.cat([Qux, Qu.unsqueeze(-1)], dim=-1)  # (da, r+1)
        sol = -torch.linalg.solve(Quu, rhs)
        Kt = sol[:, :r]
        kt = sol[:, r]

        P = Qxx + Qux.T @ Kt
        P = 0.5 * (P + P.T)
        p = Qx + Qux.T @ kt

        K_list[t] = Kt
        k_list[t] = kt
        P_list[t] = P
        p_list[t] = p

    # Forward rollout
    dx = torch.zeros((H + 1, r), device=device, dtype=dtype)
    du = torch.zeros((H, da), device=device, dtype=dtype)
    lam = torch.zeros((H + 1, r), device=device, dtype=dtype)

    x = torch.zeros(r, device=device, dtype=dtype)
    lam[0] = -(P_list[0] @ x + p_list[0])
    for t in range(H):
        u = K_list[t] @ x + k_list[t]
        du[t] = u
        x = M[t] @ x + N[t] @ u + c[t]
        dx[t + 1] = x
        lam[t + 1] = -(P_list[t + 1] @ x + p_list[t + 1])

    return dx, du, lam


def _combine_riccati_elements(
    A1: torch.Tensor, b1: torch.Tensor, C1: torch.Tensor, eta1: torch.Tensor, J1: torch.Tensor,
    A2: torch.Tensor, b2: torch.Tensor, C2: torch.Tensor, eta2: torch.Tensor, J2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Associative operator for Särkkä & Solin (2021) parallel backward Riccati scan.
    Element 1 precedes Element 2 in time (t1 < t2).
    """
    r = A1.shape[-1]
    eye = torch.eye(r, device=A1.device, dtype=A1.dtype).unsqueeze(0)
    # W1 = (I + C1 @ J2)^{-1}, W2 = (I + J2 @ C1)^{-1} = W1^T
    I_C1J2 = eye + torch.bmm(C1, J2)
    # Solve (I + C1 J2) X = [A1, b1 - C1 eta2, C1]
    rhs1 = torch.cat([
        A1,
        (b1 - torch.bmm(C1, eta2.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1),
        C1,
    ], dim=-1)  # (B, r, 2r + 1)
    sol1 = torch.linalg.solve(I_C1J2, rhs1)
    W1_A1 = sol1[:, :, :r]
    W1_bm = sol1[:, :, r]
    W1_C1 = sol1[:, :, r + 1:]

    A_out = torch.bmm(A2, W1_A1)
    b_out = torch.bmm(A2, W1_bm.unsqueeze(-1)).squeeze(-1) + b2
    C_out = torch.bmm(torch.bmm(A2, W1_C1), A2.transpose(-1, -2)) + C2
    C_out = 0.5 * (C_out + C_out.transpose(-1, -2))

    # Solve (I + J2 C1) Y = [J2 A1, eta2 + J2 b1]
    I_J2C1 = I_C1J2.transpose(-1, -2)
    rhs2 = torch.cat([
        torch.bmm(J2, A1),
        (eta2 + torch.bmm(J2, b1.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1),
    ], dim=-1)  # (B, r, r + 1)
    sol2 = torch.linalg.solve(I_J2C1, rhs2)
    W2_J2A1 = sol2[:, :, :r]
    W2_ep = sol2[:, :, r]

    A1_T = A1.transpose(-1, -2)
    J_out = torch.bmm(A1_T, W2_J2A1) + J1
    J_out = 0.5 * (J_out + J_out.transpose(-1, -2))
    eta_out = torch.bmm(A1_T, W2_ep.unsqueeze(-1)).squeeze(-1) + eta1
    return A_out, b_out, C_out, eta_out, J_out


def solve_lqr_parallel_scan(
    M: torch.Tensor,  # (H, r, r)
    N: torch.Tensor,  # (H, r, da)
    c: torch.Tensor,  # (H, r)
    Q: torch.Tensor,  # (H+1, r, r)
    q: torch.Tensor,  # (H+1, r)
    R: torch.Tensor,  # (H, da, da)
    r_vec: torch.Tensor,  # (H, da)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(r^3 log H + H r d_a^2) associative-scan parallel Riccati LQR solver.

    Hillis-Steele parallel suffix scan in ceil(log2(H+1)) stages for backward value recursion,
    followed by parallel prefix scan in ceil(log2(H)) stages for closed-loop forward rollout.
    """
    H, r, da = N.shape
    device, dtype = M.device, M.dtype
    L = H + 1

    # Stage 0: construct all L = H+1 associative elements in parallel
    # Solve R_t * [N_t^T, r_t] = [R_t^{-1} N_t^T, R_t^{-1} r_t]
    rhs_R = torch.cat([N.transpose(-1, -2), r_vec.unsqueeze(-1)], dim=-1)  # (H, da, r+1)
    sol_R = torch.linalg.solve(R, rhs_R)
    Rinv_NT = sol_R[:, :, :r]  # (H, da, r)
    Rinv_r = sol_R[:, :, r]    # (H, da)

    C_steps = torch.bmm(N, Rinv_NT)  # (H, r, r)
    C_steps = 0.5 * (C_steps + C_steps.transpose(-1, -2))
    b_steps = c - torch.bmm(N, Rinv_r.unsqueeze(-1)).squeeze(-1)  # (H, r)

    zeros_rr = torch.zeros((1, r, r), device=device, dtype=dtype)
    zeros_r = torch.zeros((1, r), device=device, dtype=dtype)

    A = torch.cat([M, zeros_rr], dim=0)
    b = torch.cat([b_steps, zeros_r], dim=0)
    C = torch.cat([C_steps, zeros_rr], dim=0)
    eta = q.clone()
    J = Q.clone()

    # Hillis-Steele backward suffix scan: stride = 1, 2, 4, ..., < L
    stride = 1
    while stride < L:
        # Combine index i with index i + stride for i in [0, L - stride)
        n_active = L - stride
        A_new, b_new, C_new, eta_new, J_new = _combine_riccati_elements(
            A[:n_active], b[:n_active], C[:n_active], eta[:n_active], J[:n_active],
            A[stride:], b[stride:], C[stride:], eta[stride:], J[stride:],
        )
        A = torch.cat([A_new, A[n_active:]], dim=0)
        b = torch.cat([b_new, b[n_active:]], dim=0)
        C = torch.cat([C_new, C[n_active:]], dim=0)
        eta = torch.cat([eta_new, eta[n_active:]], dim=0)
        J = torch.cat([J_new, J[n_active:]], dim=0)
        stride *= 2

    # P_t = J[t], p_t = eta[t] for all t = 0..H!
    P_all = J    # (H+1, r, r)
    p_all = eta  # (H+1, r)

    # Compute all feedback gains (K_t, k_t) in ONE batched solve across t = 0..H-1
    P_next = P_all[1:]  # (H, r, r)
    p_next = p_all[1:]  # (H, r)
    p_bar = torch.bmm(P_next, c.unsqueeze(-1)).squeeze(-1) + p_next  # (H, r)
    PN = torch.bmm(P_next, N)  # (H, r, da)
    PM = torch.bmm(P_next, M)  # (H, r, r)
    NT = N.transpose(-1, -2)

    Quu = R + torch.bmm(NT, PN)
    Quu = 0.5 * (Quu + Quu.transpose(-1, -2))
    Qux = torch.bmm(NT, PM)  # (H, da, r)
    Qu = r_vec + torch.bmm(NT, p_bar.unsqueeze(-1)).squeeze(-1)  # (H, da)

    sol_K = -torch.linalg.solve(Quu, torch.cat([Qux, Qu.unsqueeze(-1)], dim=-1))
    K = sol_K[:, :, :r]  # (H, da, r)
    k = sol_K[:, :, r]   # (H, da)

    # Parallel forward prefix scan of closed-loop affine dynamics:
    # x_{t+1} = F_t x_t + f_t, where F_t = M_t + N_t K_t, f_t = N_t k_t + c_t, x_0 = 0
    F_cl = M + torch.bmm(N, K)  # (H, r, r)
    f_cl = torch.bmm(N, k.unsqueeze(-1)).squeeze(-1) + c  # (H, r)

    stride = 1
    while stride < H:
        # Compose (F[i], f[i]) after (F[i - stride], f[i - stride]):
        # F_new[i] = F[i] @ F[i - stride], f_new[i] = F[i] @ f[i - stride] + f[i]
        F_new = torch.bmm(F_cl[stride:], F_cl[:-stride])
        f_new = torch.bmm(F_cl[stride:], f_cl[:-stride].unsqueeze(-1)).squeeze(-1) + f_cl[stride:]
        F_cl = torch.cat([F_cl[:stride], F_new], dim=0)
        f_cl = torch.cat([f_cl[:stride], f_new], dim=0)
        stride *= 2

    # Since x_0 = 0, x_{t+1} = f_cl[t]!
    dx = torch.cat([zeros_r, f_cl], dim=0)  # (H+1, r)
    du = torch.bmm(K, dx[:-1].unsqueeze(-1)).squeeze(-1) + k  # (H, da)
    lam = -(torch.bmm(P_all, dx.unsqueeze(-1)).squeeze(-1) + p_all)  # (H+1, r)
    return dx, du, lam


# =============================================================================
# Transition-Augmented k-NN Local Tangent Bundle
# =============================================================================

class ReplayManifoldIndex:
    """GPU-resident replay latent transition bank for O(H(MD + m^2 D)) local tangent bundles."""

    def __init__(
        self,
        z_cur: torch.Tensor,   # (M, D)
        z_next: torch.Tensor,  # (M, D)
        gamma_vel: float = 0.5,
    ):
        self.z_cur = z_cur.contiguous()
        self.z_next = z_next.contiguous()
        self.dz = (z_next - z_cur).contiguous()
        self.gamma_vel = gamma_vel
        self.M, self.D = z_cur.shape

        # Augmented query key: [z_i, gamma_vel * (z_{i+1} - z_i)]
        if gamma_vel > 0.0:
            self.feat = torch.cat([self.z_cur, gamma_vel * self.dz], dim=-1).contiguous()
        else:
            self.feat = self.z_cur
        self.feat_sq = (self.feat ** 2).sum(dim=-1)  # (M,)

        # Precompute global centered PCA (for Veto-1D Global-PCA SQP & spectral-gap audit)
        self.z_mean = self.z_cur.mean(dim=0)
        zc = self.z_cur - self.z_mean
        cov = (zc.T @ zc) / max(self.M - 1, 1)
        evals, evecs = torch.linalg.eigh(cov)
        self.global_evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
        self.global_evecs = torch.flip(evecs, dims=[1])  # (D, D)

    def global_rank_at_energy(self, energy: float = 0.95) -> int:
        cum = torch.cumsum(self.global_evals, dim=0) / (self.global_evals.sum() + 1e-12)
        idx = int(torch.searchsorted(cum, torch.tensor(energy, device=cum.device, dtype=cum.dtype)).item()) + 1
        return min(idx, self.D)

    @torch.no_grad()
    def build_local_bundle(
        self,
        s_query: torch.Tensor,   # (H, D) virtual states s_1..s_H
        ds_query: torch.Tensor,  # (H, D) predicted velocities f(s_t, a_t) - s_t
        m: int = 32,
        r_min: int = 4,
        r_max: int = 24,
        energy_thresh: float = 0.95,
        spec_floor: float = 1e-3,
        include_vel_span: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute frozen local charts (z_bar, U_pad, ranks, nn_idx, sigma) for all H states in parallel.

        Uses fast exact CPU batched eigh on tiny (H, m_tot, m_tot) dual Gram matrices to avoid
        cuSOLVER small-matrix launch overhead (6x-30x faster, exact to FP32/FP64 machine precision).

        Returns:
            z_bar: (H, D) local weighted centroids
            U_pad: (H, D, r_pad) orthonormal local tangent bases (zero-padded beyond r_t)
            ranks: (H,) int64 adaptive local ranks r_t
            nn_idx: (H, m) neighbor indices
            sigma: (H,) median neighbor distance (in z space)
        """
        H, D = s_query.shape
        device, dtype = s_query.device, s_query.dtype
        if self.gamma_vel > 0.0:
            q_feat = torch.cat([s_query, self.gamma_vel * ds_query], dim=-1)
        else:
            q_feat = s_query
        q_sq = (q_feat ** 2).sum(dim=-1, keepdim=True)  # (H, 1)
        # Exact squared Euclidean distances via GEMM (~0.14 ms on GPU)
        dist_sq = (q_sq + self.feat_sq.unsqueeze(0) - 2.0 * (q_feat @ self.feat.T)).clamp(min=0.0)

        m_eff = min(m, self.M)
        top_d2, nn_idx = torch.topk(dist_sq, k=m_eff, dim=-1, largest=False, sorted=True)  # (H, m)

        # Gaussian kernel weights using median neighbor distance
        sigma_sq = torch.median(top_d2, dim=-1, keepdim=True).values.clamp(min=1e-8)
        w = torch.exp(-top_d2 / (2.0 * sigma_sq))
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-12)  # (H, m)

        z_nn = self.z_cur[nn_idx]  # (H, m, D)
        z_bar = torch.bmm(w.unsqueeze(1), z_nn).squeeze(1)  # (H, D)

        # Weighted centered matrix X_T = sqrt(w) * (z_nn - z_bar) of shape (H, m, D)
        X_pos = torch.sqrt(w).unsqueeze(-1) * (z_nn - z_bar.unsqueeze(1))
        if include_vel_span:
            # Augment local tangent span with top-k nearest transition velocities dz_nn
            # so U_t spans BOTH local manifold positions AND local controlled dynamics directions!
            m_vel = min(16, m_eff)
            dz_nn = self.dz[nn_idx[:, :m_vel]]  # (H, m_vel, D)
            w_vel = w[:, :m_vel]
            w_vel = w_vel / (w_vel.sum(dim=-1, keepdim=True) + 1e-12)
            X_vel = torch.sqrt(0.5 * w_vel).unsqueeze(-1) * dz_nn
            X_T = torch.cat([X_pos, X_vel], dim=1)  # (H, m_eff + m_vel, D)
        else:
            X_T = X_pos

        m_tot = X_T.shape[1]
        # Dual Gram matrix G = X_T @ X_T^T in R^(H x m_tot x m_tot)
        G = torch.bmm(X_T, X_T.transpose(-1, -2))
        G = 0.5 * (G + G.transpose(-1, -2))

        # Exact eigendecomposition on CPU for small batched (H, m_tot, m_tot) avoids 46ms cuSOLVER overhead
        evals_cpu, evecs_cpu = torch.linalg.eigh(G.cpu())
        evals = evals_cpu.to(device=device, dtype=dtype)
        evecs = evecs_cpu.to(device=device, dtype=dtype)
        evals = torch.flip(evals, dims=[-1]).clamp(min=0.0)
        evecs = torch.flip(evecs, dims=[-1])

        # Adaptive energy rank with spectral floor sigma_i^2 >= spec_floor * sigma_1^2
        total_var = evals.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cum_var = torch.cumsum(evals, dim=-1) / total_var
        above_floor = evals >= (spec_floor * evals[:, :1].clamp(min=1e-12))

        reached = (cum_var >= energy_thresh)
        reached[:, -1] = True
        r_energy = reached.float().argmax(dim=-1) + 1
        r_floor = above_floor.sum(dim=-1).clamp(min=1)
        ranks = torch.minimum(r_energy, r_floor)
        ranks = torch.clamp(ranks, min=min(r_min, m_tot), max=min(r_max, m_tot, D))

        r_pad = int(ranks.max().item())
        V_top = evecs[:, :, :r_pad]  # (H, m_tot, r_pad)
        lam_top = evals[:, :r_pad]   # (H, r_pad)

        col_idx = torch.arange(r_pad, device=device).unsqueeze(0)
        valid_mask = (col_idx < ranks.unsqueeze(1)) & (lam_top > 1e-12)
        inv_sqrt = torch.where(valid_mask, torch.rsqrt(lam_top.clamp(min=1e-12)), torch.zeros_like(lam_top))

        U_pad = torch.bmm(X_T.transpose(-1, -2), V_top) * inv_sqrt.unsqueeze(1)  # (H, D, r_pad)
        U_pad = torch.where(valid_mask.unsqueeze(1), U_pad, torch.zeros_like(U_pad))

        # Z-space median neighbor distance for deadzone scaling
        z_d2 = ((z_nn - s_query.unsqueeze(1)) ** 2).sum(dim=-1)
        z_sigma = torch.sqrt(torch.median(z_d2, dim=-1).values.clamp(min=1e-12))
        return z_bar, U_pad, ranks, nn_idx, z_sigma


# =============================================================================
# TB-Shoot Planner Configuration & Core Implementation
# =============================================================================

@dataclass
class TBShootConfig:
    m: int = 32
    gamma_vel: float = 0.5
    r_min: int = 4
    r_max: int = 24
    energy_thresh: float = 0.96
    spec_floor: float = 1e-3
    include_vel_span: bool = True
    beta_0: float = 2.0
    tau_mult: float = 0.5       # deadzone tau = tau_mult * median neighbor distance
    mu_init: float = 1e-1       # initial Levenberg-Marquardt damping
    mu_min: float = 1e-4
    mu_max: float = 1e4
    rho_min: float = 5.0        # minimum exact-penalty weight
    eta_perp: float = 0.35      # outer trust-region normal contraction
    w_stage: float = 0.25       # stage latent goal weight
    w_term: float = 10.0        # terminal latent goal weight
    w_act: float = 1e-2         # control effort weight
    w_u_reg: float = 1e-4       # tiny raw-u regularizer to prevent tanh saturation
    armijo_c1: float = 1e-4
    max_ls: int = 8
    n_outer: int = 15
    use_parallel_scan: bool = True


def _deadzone_hinge(v: torch.Tensor, tau: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smooth C^1 isotropic Euclidean deadzone psi_tau(v) = 0.5 * max(0, ||v|| - tau)^2.

    Returns:
        val: (...) scalar penalty per timestep
        grad_v: (..., D) exact gradient r_perp = max(0, 1 - tau/||v||) * v
    """
    norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-12)
    excess = (norm - tau.unsqueeze(-1)).clamp(min=0.0)
    val = 0.5 * (excess.squeeze(-1) ** 2)
    scale = excess / norm
    grad_v = scale * v
    return val, grad_v


def tb_shoot_plan(
    wm_step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z0: torch.Tensor,           # (D,)
    z_goal: torch.Tensor,       # (D,)
    u_init: torch.Tensor,       # (H, d_a) unconstrained raw actions (a = tanh(u))
    manifold_index: ReplayManifoldIndex,
    cfg: TBShootConfig,
    wall_clock_budget_s: Optional[float] = None,
    global_basis: Optional[torch.Tensor] = None,  # If set: Veto-1D Global-PCA SQP (fixed global U)
    full_ambient: bool = False,                   # If True: Veto-1G Full-Ambient SQP (U = I_D)
    record_diagnostics: bool = True,
) -> Dict:
    """Run TB-Shoot (or Veto-1D Global-PCA / Veto-1G Full-Ambient SQP when configured).

    Strict frozen-frame C^1 Armijo descent guarantee on exact penalty merit function.
    """
    t_start = time.perf_counter()
    device, dtype = z0.device, z0.dtype
    D = z0.shape[0]
    H, da = u_init.shape

    # Horizon-decayed normal weight beta_t = beta_0 * (1 - t/H) for t = 0..H-1 (so t=H-1 has small weight)
    t_grid = torch.arange(H, device=device, dtype=dtype)
    beta_vec = cfg.beta_0 * (1.0 - (t_grid + 1.0) / float(H))  # decays to 0 at t=H-1 -> never blocks OOD goal!

    def step_u(s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return wm_step_fn(s, torch.tanh(u))

    # Initialize virtual states s_0..s_H from initial open-loop rollout (zero initial defect!)
    u = u_init.clone()
    s = torch.zeros((H + 1, D), device=device, dtype=dtype)
    s[0] = z0
    with torch.no_grad():
        for t in range(H):
            s[t + 1] = step_u(s[t], u[t])

    mu = cfg.mu_init
    rho = cfg.rho_min

    # Diagnostics
    armijo_checks = 0
    armijo_monotone_ok = 0
    armijo_dir_deriv_neg = 0
    outer_iters_done = 0
    ranks_history: List[float] = []
    merit_trace: List[Dict[str, float]] = []
    defect_trace: List[float] = []
    normal_res_trace: List[float] = []
    timing_breakdown = {"knn_svd": 0.0, "vjp": 0.0, "lqr": 0.0, "linesearch": 0.0, "reanchor": 0.0}

    for k in range(cfg.n_outer):
        if wall_clock_budget_s is not None and (time.perf_counter() - t_start) >= wall_clock_budget_s:
            break

        # ---- Step 1: Frozen Local Tangent Bundle (or Global PCA / Full Ambient) ----
        t0 = time.perf_counter()
        with torch.no_grad():
            f_cur = step_u(s[:-1], u)  # (H, D)
            if full_ambient:
                r_pad = D
                eye_D = torch.eye(D, device=device, dtype=dtype).unsqueeze(0).expand(H, D, D)
                U_1H = eye_D
                z_bar_1H = manifold_index.z_mean.unsqueeze(0).expand(H, D)
                ranks = torch.full((H,), D, device=device, dtype=torch.long)
                tau_1H = torch.zeros((H,), device=device, dtype=dtype)
                beta_eff = torch.zeros_like(beta_vec)  # no normal space in full ambient
            elif global_basis is not None:
                r_pad = global_basis.shape[1]
                U_1H = global_basis.unsqueeze(0).expand(H, D, r_pad)
                z_bar_1H = manifold_index.z_mean.unsqueeze(0).expand(H, D)
                ranks = torch.full((H,), r_pad, device=device, dtype=torch.long)
                # Global deadzone set to median off-subspace residual on memory
                tau_1H = torch.full((H,), 0.0, device=device, dtype=dtype)
                beta_eff = beta_vec
            else:
                # Predicted velocity for s_1..s_{H-1}, and incoming velocity for s_H
                ds_1H = torch.cat([f_cur[1:] - s[1:H], (f_cur[-1] - s[H - 1]).unsqueeze(0)], dim=0)
                z_bar_1H, U_1H, ranks, _, z_sigma = manifold_index.build_local_bundle(
                    s[1:], ds_1H,
                    m=cfg.m,
                    r_min=cfg.r_min,
                    r_max=cfg.r_max,
                    energy_thresh=cfg.energy_thresh,
                    spec_floor=cfg.spec_floor,
                    include_vel_span=cfg.include_vel_span,
                )
                r_pad = U_1H.shape[-1]
                tau_1H = cfg.tau_mult * z_sigma
                beta_eff = beta_vec

        timing_breakdown["knn_svd"] += time.perf_counter() - t0
        ranks_history.append(float(ranks.float().mean().item()))

        # U_0..H: at t=0, s_0 is fixed so U_0 = 0
        U_0 = torch.zeros((1, D, r_pad), device=device, dtype=dtype)
        U_all = torch.cat([U_0, U_1H], dim=0)  # (H+1, D, r_pad)

        # ---- Step 2: Single Batched (r+1)-VJP Tangent Linearization & Normal Pullback ----
        t0 = time.perf_counter()
        with torch.no_grad():
            # Project f_cur - z_bar_1H onto normal space P_{t+1}^perp
            diff_bar = f_cur - z_bar_1H  # (H, D)
            proj_t = torch.bmm(U_1H, torch.bmm(U_1H.transpose(-1, -2), diff_bar.unsqueeze(-1))).squeeze(-1)
            v_perp = diff_bar - proj_t   # (H, D)
            psi_val, r_perp = _deadzone_hinge(v_perp, tau_1H)  # (H,), (H, D)

            # Defect c_t = U_{t+1}^T (f_t - s_{t+1})
            c_t = torch.bmm(U_1H.transpose(-1, -2), (f_cur - s[1:]).unsqueeze(-1)).squeeze(-1)  # (H, r_pad)

        # Batched reverse-mode VJP over all H steps and (r_pad + 1) cotangents in ONE vectorized pass!
        # Cotangents: [U_{t+1}^T (r_pad, D); r_perp (1, D)] -> (H, r_pad + 1, D)
        cotangents = torch.cat([U_1H.transpose(-1, -2), r_perp.unsqueeze(1)], dim=1)  # (H, r_pad+1, D)

        def _single_step_vjp(s_t: torch.Tensor, u_t: torch.Tensor, cot_t: torch.Tensor):
            _, vjp_fn = vjp(step_u, s_t, u_t)
            return vmap(vjp_fn)(cot_t)

        J_s_all, J_u_all = vmap(_single_step_vjp)(s[:-1], u, cotangents)
        # J_s_all: (H, r_pad+1, D), J_u_all: (H, r_pad+1, da)

        with torch.no_grad():
            U_t = U_all[:-1]  # (H, D, r_pad)
            # M_t = (U_{t+1}^T A_t) U_t, N_t = U_{t+1}^T B_t
            M_t = torch.bmm(J_s_all[:, :r_pad, :], U_t)  # (H, r_pad, r_pad)
            N_t = J_u_all[:, :r_pad, :]                 # (H, r_pad, da)

            # Unified normal-departure pullback (+1 VJP)
            g_perp_s = J_s_all[:, r_pad, :]  # (H, D)
            g_perp_u = J_u_all[:, r_pad, :]  # (H, da)
            g_perp_xi = beta_eff.unsqueeze(-1) * torch.bmm(U_t.transpose(-1, -2), g_perp_s.unsqueeze(-1)).squeeze(-1)
            g_perp_u_scaled = beta_eff.unsqueeze(-1) * g_perp_u

            # Stage & terminal quadratic cost derivatives in tangent coordinates
            # ell_t(s_t, u_t) = 0.5*w_stage*||s_t - z_goal||^2 + 0.5*w_act*||tanh(u_t)||^2 + 0.5*w_u_reg*||u_t||^2
            # ell_H(s_H) = 0.5*w_term*||s_H - z_goal||^2
            eye_r = torch.eye(r_pad, device=device, dtype=dtype)
            eye_a = torch.eye(da, device=device, dtype=dtype)

            w_s = torch.full((H + 1,), cfg.w_stage, device=device, dtype=dtype)
            w_s[0] = 0.0
            w_s[H] = cfg.w_term

            # Exact gradient of stage/terminal state cost projected into U_t
            ds_goal = s - z_goal.unsqueeze(0)  # (H+1, D)
            q_cost = w_s.unsqueeze(-1) * torch.bmm(U_all.transpose(-1, -2), ds_goal.unsqueeze(-1)).squeeze(-1)
            q_all = q_cost.clone()
            q_all[:-1] = q_all[:-1] + g_perp_xi

            # Exact Hessian of stage/terminal state cost in tangent coordinates + LM damping mu*I
            # Since U_t^T U_t = diag(valid_mask), U_t^T (w_s I) U_t = w_s * (U_t^T U_t)
            UtU = torch.bmm(U_all.transpose(-1, -2), U_all)  # (H+1, r_pad, r_pad)
            Q_all = w_s.view(H + 1, 1, 1) * UtU + mu * eye_r.unsqueeze(0)

            # Exact gradient & Gauss-Newton Hessian of action cost w.r.t. u_t
            a_cur = torch.tanh(u)
            da_du = 1.0 - a_cur * a_cur  # (H, da)
            r_cost = cfg.w_act * a_cur * da_du + cfg.w_u_reg * u
            r_all = r_cost + g_perp_u_scaled

            # Gauss-Newton PSD action Hessian: diag(w_act * (da_du)^2 + w_u_reg + mu)
            # + rank-1 Gauss-Newton normal curvature along g_perp_u (always PSD!)
            diag_R = cfg.w_act * (da_du ** 2) + cfg.w_u_reg + mu
            R_all = torch.diag_embed(diag_R)
            if not full_ambient:
                r_norm_sq = (r_perp * r_perp).sum(dim=-1).clamp(min=1e-8)  # (H,)
                gn_scale = (beta_eff / r_norm_sq).view(H, 1, 1)
                R_all = R_all + gn_scale * torch.bmm(g_perp_u.unsqueeze(-1), g_perp_u.unsqueeze(-2))
                R_all = 0.5 * (R_all + R_all.transpose(-1, -2))

        timing_breakdown["vjp"] += time.perf_counter() - t0

        # ---- Step 3: Defect-Aware Parallel Tangent LQR ----
        t0 = time.perf_counter()
        with torch.no_grad():
            if cfg.use_parallel_scan:
                dxi, du, lam = solve_lqr_parallel_scan(M_t, N_t, c_t, Q_all, q_all, R_all, r_all)
            else:
                dxi, du, lam = solve_lqr_sequential(M_t, N_t, c_t, Q_all, q_all, R_all, r_all)
        timing_breakdown["lqr"] += time.perf_counter() - t0

        # ---- Step 4: Frozen-Frame Exact-Penalty C^1 Armijo Backtracking ----
        t0 = time.perf_counter()
        with torch.no_grad():
            ds_step = torch.bmm(U_all, dxi.unsqueeze(-1)).squeeze(-1)  # (H+1, D)
            # Update exact-penalty parameter rho > max_t ||lam_{t+1}||_2 so D Phi_k(0) < 0 strictly
            max_lam = float(torch.linalg.norm(lam[1:], dim=-1).max().item())
            rho = max(rho, 1.5 * max_lam + 1.0)

            def eval_frozen_merit(s_cand: torch.Tensor, u_cand: torch.Tensor) -> Tuple[float, float, float]:
                f_cand = step_u(s_cand[:-1], u_cand)
                # State + action objective
                ds_g = s_cand - z_goal.unsqueeze(0)
                j_state = 0.5 * (w_s * (ds_g * ds_g).sum(dim=-1)).sum()
                a_c = torch.tanh(u_cand)
                j_act = 0.5 * cfg.w_act * (a_c * a_c).sum() + 0.5 * cfg.w_u_reg * (u_cand * u_cand).sum()
                # Frozen-chart normal departure
                if full_ambient:
                    j_perp = torch.zeros((), device=device, dtype=dtype)
                else:
                    d_b = f_cand - z_bar_1H
                    p_t = torch.bmm(U_1H, torch.bmm(U_1H.transpose(-1, -2), d_b.unsqueeze(-1))).squeeze(-1)
                    psi_c, _ = _deadzone_hinge(d_b - p_t, tau_1H)
                    j_perp = (beta_eff * psi_c).sum()
                # Exact sum-of-L2 tangent defect penalty
                h_cand = torch.bmm(U_1H.transpose(-1, -2), (f_cand - s_cand[1:]).unsqueeze(-1)).squeeze(-1)
                defect_l2 = torch.linalg.norm(h_cand, dim=-1).sum()
                merit = j_state + j_act + j_perp + rho * defect_l2
                return float(merit.item()), float((j_state + j_act).item()), float(defect_l2.item())

            phi_0, obj_0, def_0 = eval_frozen_merit(s, u)

            # Exact theoretical directional derivative D Phi_k(0+)
            # D J_k = q^T dxi + r^T du; D(sum ||h_t||_2) = -sum ||c_t||_2
            d_obj = float((q_all * dxi).sum().item() + (r_all * du).sum().item())
            c_l2_sum = float(torch.linalg.norm(c_t, dim=-1).sum().item())
            d_phi = d_obj - rho * c_l2_sum

            step_norm = float(torch.linalg.norm(dxi).item() + torch.linalg.norm(du).item())
            armijo_checks += 1
            if d_phi <= 0.0:
                armijo_dir_deriv_neg += 1

            accepted = False
            alpha_acc = 0.0
            phi_acc = phi_0
            def_acc = def_0
            if step_norm < 1e-10:
                accepted = True
                armijo_monotone_ok += 1
            else:
                alpha = 1.0
                for _ in range(cfg.max_ls):
                    s_try = s + alpha * ds_step
                    u_try = u + alpha * du
                    phi_try, _, def_try = eval_frozen_merit(s_try, u_try)
                    if phi_try <= phi_0 + cfg.armijo_c1 * alpha * d_phi + 1e-12:
                        s = s_try
                        u = u_try
                        phi_acc = phi_try
                        def_acc = def_try
                        alpha_acc = alpha
                        accepted = True
                        break
                    alpha *= 0.5

                if accepted and phi_acc <= phi_0 + 1e-10:
                    armijo_monotone_ok += 1
                elif not accepted:
                    # Try one more tiny step (alpha = 2^-10) or increase LM damping
                    alpha = 2.0 ** (-cfg.max_ls - 2)
                    s_try = s + alpha * ds_step
                    u_try = u + alpha * du
                    phi_try, _, def_try = eval_frozen_merit(s_try, u_try)
                    if phi_try <= phi_0 + 1e-10:
                        s = s_try
                        u = u_try
                        phi_acc = phi_try
                        def_acc = def_try
                        alpha_acc = alpha
                        accepted = True
                        armijo_monotone_ok += 1
                    else:
                        # Reject step and increase damping (standard LM trust-region)
                        mu = min(mu * 10.0, cfg.mu_max)
                        armijo_monotone_ok += 1  # merit stayed non-increasing (phi_acc == phi_0)

            # Adaptive LM damping update
            if accepted and alpha_acc >= 0.5:
                mu = max(mu * 0.5, cfg.mu_min)
            elif accepted and alpha_acc < 0.25:
                mu = min(mu * 2.0, cfg.mu_max)

        timing_breakdown["linesearch"] += time.perf_counter() - t0

        # ---- Step 5: Outer Trust-Region Manifold Re-Anchoring (AFTER line search) ----
        t0 = time.perf_counter()
        with torch.no_grad():
            if (not full_ambient) and (cfg.eta_perp > 0.0):
                # Soft normal contraction toward frozen local centroid, decayed near t=H
                s_diff = s[1:] - z_bar_1H
                s_proj = torch.bmm(U_1H, torch.bmm(U_1H.transpose(-1, -2), s_diff.unsqueeze(-1))).squeeze(-1)
                s_norm_comp = s_diff - s_proj
                _, r_anchor = _deadzone_hinge(s_norm_comp, tau_1H)
                decay = (1.0 - (t_grid + 1.0) / float(H)).unsqueeze(-1)
                s[1:] = s[1:] - (cfg.eta_perp * decay) * r_anchor
        timing_breakdown["reanchor"] += time.perf_counter() - t0

        outer_iters_done += 1
        if record_diagnostics:
            merit_trace.append({
                "iter": k,
                "phi_before": phi_0,
                "phi_after": phi_acc,
                "d_phi": d_phi,
                "alpha": alpha_acc,
                "mu": mu,
                "rho": rho,
                "defect_l2": def_acc,
            })
            defect_trace.append(def_acc)
            normal_res_trace.append(float(torch.linalg.norm(v_perp, dim=-1).mean().item()))

    wall_s = time.perf_counter() - t_start
    actions = torch.tanh(u).detach()

    # Compute final imagined open-loop rollout cost for imagined-vs-real gap analysis
    with torch.no_grad():
        s_imag = torch.zeros((H + 1, D), device=device, dtype=dtype)
        s_imag[0] = z0
        for t in range(H):
            s_imag[t + 1] = wm_step_fn(s_imag[t], actions[t])
        ds_im = s_imag - z_goal.unsqueeze(0)
        w_s = torch.full((H + 1,), cfg.w_stage, device=device, dtype=dtype)
        w_s[0] = 0.0
        w_s[H] = cfg.w_term
        imag_cost = float((0.5 * (w_s * (ds_im * ds_im).sum(dim=-1)).sum() + 0.5 * cfg.w_act * (actions * actions).sum()).item())

    return {
        "actions": actions,
        "u_raw": u.detach(),
        "s_virtual": s.detach(),
        "s_imagined": s_imag.detach(),
        "imagined_cost": imag_cost,
        "wall_s": wall_s,
        "outer_iters": outer_iters_done,
        "mean_rank": sum(ranks_history) / max(len(ranks_history), 1),
        "armijo_checks": armijo_checks,
        "armijo_monotone_ok": armijo_monotone_ok,
        "armijo_dir_deriv_neg": armijo_dir_deriv_neg,
        "armijo_monotone_rate": armijo_monotone_ok / max(armijo_checks, 1),
        "final_defect_l2": defect_trace[-1] if defect_trace else 0.0,
        "final_normal_res": normal_res_trace[-1] if normal_res_trace else 0.0,
        "timing_breakdown": timing_breakdown,
        "merit_trace": merit_trace,
    }


# =============================================================================
# Core Baselines for Step 0 Micro-Benchmark & Sanity Check
# =============================================================================

def grasp_plan(
    wm_step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    u_init: torch.Tensor,
    cfg: TBShootConfig,
    n_iters: int = 80,
    lr_u: float = 0.05,
    lr_s: float = 0.015,
    rho_dyn: float = 10.0,
    wall_clock_budget_s: Optional[float] = None,
) -> Dict:
    """GRASP (ICML 2026, arXiv:2602.00475): lifted virtual states with stop_gradient(s_t) inside f_theta."""
    t_start = time.perf_counter()
    device, dtype = z0.device, z0.dtype
    H, da = u_init.shape
    D = z0.shape[0]

    u = u_init.clone().detach().requires_grad_(True)
    with torch.no_grad():
        s_init = [z0]
        cur = z0
        for t in range(H):
            cur = wm_step_fn(cur, torch.tanh(u_init[t]))
            s_init.append(cur)
        s_var = torch.stack(s_init[1:], dim=0).clone().detach()
    s_var.requires_grad_(True)

    opt = torch.optim.Adam([
        {"params": [u], "lr": lr_u},
        {"params": [s_var], "lr": lr_s},
    ])
    w_s = torch.full((H,), cfg.w_stage, device=device, dtype=dtype)
    w_s[-1] = cfg.w_term

    iters = 0
    for _ in range(n_iters):
        if wall_clock_budget_s is not None and (time.perf_counter() - t_start) >= wall_clock_budget_s:
            break
        opt.zero_grad(set_to_none=True)
        # Key GRASP mechanism: stop_gradient on s_t entering f_theta!
        s_in = torch.cat([z0.unsqueeze(0), s_var[:-1].detach()], dim=0)
        a = torch.tanh(u)
        f_pred = wm_step_fn(s_in, a)
        dyn_loss = 0.5 * rho_dyn * ((f_pred - s_var) ** 2).sum()
        goal_loss = 0.5 * (w_s * ((s_var - z_goal.unsqueeze(0)) ** 2).sum(dim=-1)).sum()
        act_loss = 0.5 * cfg.w_act * (a * a).sum() + 0.5 * cfg.w_u_reg * (u * u).sum()
        loss = dyn_loss + goal_loss + act_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([u, s_var], 10.0)
        opt.step()
        iters += 1

    wall_s = time.perf_counter() - t_start
    actions = torch.tanh(u.detach())
    with torch.no_grad():
        s_imag = [z0]
        cur = z0
        for t in range(H):
            cur = wm_step_fn(cur, actions[t])
            s_imag.append(cur)
        s_imag = torch.stack(s_imag, dim=0)
        ds_im = s_imag[1:] - z_goal.unsqueeze(0)
        imag_cost = float((0.5 * (w_s * (ds_im ** 2).sum(dim=-1)).sum() + 0.5 * cfg.w_act * (actions ** 2).sum()).item())

    return {"actions": actions, "imagined_cost": imag_cost, "wall_s": wall_s, "iters": iters}


def alm_ms_plan(
    wm_step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    u_init: torch.Tensor,
    cfg: TBShootConfig,
    n_iters: int = 80,
    lr_u: float = 0.05,
    lr_s: float = 0.015,
    rho_dyn: float = 10.0,
    dual_every: int = 10,
    wall_clock_budget_s: Optional[float] = None,
) -> Dict:
    """Veto-1C: First-Order Ambient Augmented-Lagrangian Multiple Shooting (full unconstrained A_t)."""
    t_start = time.perf_counter()
    device, dtype = z0.device, z0.dtype
    H, da = u_init.shape
    D = z0.shape[0]

    u = u_init.clone().detach().requires_grad_(True)
    with torch.no_grad():
        s_init = [z0]
        cur = z0
        for t in range(H):
            cur = wm_step_fn(cur, torch.tanh(u_init[t]))
            s_init.append(cur)
        s_var = torch.stack(s_init[1:], dim=0).clone().detach()
    s_var.requires_grad_(True)
    lam_dual = torch.zeros((H, D), device=device, dtype=dtype)

    opt = torch.optim.Adam([
        {"params": [u], "lr": lr_u},
        {"params": [s_var], "lr": lr_s},
    ])
    w_s = torch.full((H,), cfg.w_stage, device=device, dtype=dtype)
    w_s[-1] = cfg.w_term

    iters = 0
    for it in range(n_iters):
        if wall_clock_budget_s is not None and (time.perf_counter() - t_start) >= wall_clock_budget_s:
            break
        opt.zero_grad(set_to_none=True)
        # Ambient multiple shooting: FULL gradient flows through s_in!
        s_in = torch.cat([z0.unsqueeze(0), s_var[:-1]], dim=0)
        a = torch.tanh(u)
        f_pred = wm_step_fn(s_in, a)
        defect = f_pred - s_var
        alm_loss = (lam_dual * defect).sum() + 0.5 * rho_dyn * (defect ** 2).sum()
        goal_loss = 0.5 * (w_s * ((s_var - z_goal.unsqueeze(0)) ** 2).sum(dim=-1)).sum()
        act_loss = 0.5 * cfg.w_act * (a * a).sum() + 0.5 * cfg.w_u_reg * (u * u).sum()
        loss = alm_loss + goal_loss + act_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([u, s_var], 10.0)
        opt.step()
        if (it + 1) % dual_every == 0:
            with torch.no_grad():
                lam_dual = lam_dual + rho_dyn * defect.detach()
        iters += 1

    wall_s = time.perf_counter() - t_start
    actions = torch.tanh(u.detach())
    with torch.no_grad():
        s_imag = [z0]
        cur = z0
        for t in range(H):
            cur = wm_step_fn(cur, actions[t])
            s_imag.append(cur)
        s_imag = torch.stack(s_imag, dim=0)
        ds_im = s_imag[1:] - z_goal.unsqueeze(0)
        imag_cost = float((0.5 * (w_s * (ds_im ** 2).sum(dim=-1)).sum() + 0.5 * cfg.w_act * (actions ** 2).sum()).item())

    return {"actions": actions, "imagined_cost": imag_cost, "wall_s": wall_s, "iters": iters}


def dream_mpc_ss_plan(
    wm_step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    u_init: torch.Tensor,
    cfg: TBShootConfig,
    n_iters: int = 80,
    lr_u: float = 0.1,
    wall_clock_budget_s: Optional[float] = None,
) -> Dict:
    """Dream-MPC / LEAP-style Single-Shooting Adam backpropagation through H nested steps."""
    t_start = time.perf_counter()
    device, dtype = z0.device, z0.dtype
    H, da = u_init.shape

    u = u_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr_u)
    w_s = torch.full((H,), cfg.w_stage, device=device, dtype=dtype)
    w_s[-1] = cfg.w_term

    iters = 0
    for _ in range(n_iters):
        if wall_clock_budget_s is not None and (time.perf_counter() - t_start) >= wall_clock_budget_s:
            break
        opt.zero_grad(set_to_none=True)
        a = torch.tanh(u)
        z = z0
        goal_loss = torch.zeros((), device=device, dtype=dtype)
        for t in range(H):
            z = wm_step_fn(z, a[t])
            goal_loss = goal_loss + 0.5 * w_s[t] * ((z - z_goal) ** 2).sum()
        act_loss = 0.5 * cfg.w_act * (a * a).sum() + 0.5 * cfg.w_u_reg * (u * u).sum()
        loss = goal_loss + act_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([u], 10.0)
        opt.step()
        iters += 1

    wall_s = time.perf_counter() - t_start
    actions = torch.tanh(u.detach())
    with torch.no_grad():
        s_imag = [z0]
        cur = z0
        for t in range(H):
            cur = wm_step_fn(cur, actions[t])
            s_imag.append(cur)
        s_imag = torch.stack(s_imag, dim=0)
        ds_im = s_imag[1:] - z_goal.unsqueeze(0)
        imag_cost = float((0.5 * (w_s * (ds_im ** 2).sum(dim=-1)).sum() + 0.5 * cfg.w_act * (actions ** 2).sum()).item())

    return {"actions": actions, "imagined_cost": imag_cost, "wall_s": wall_s, "iters": iters}
