"""Vectorized GPU/CPU EdgeCROWN-Dual bound propagation, single-pass FP64 outward-rounded
soundness certificates, and GPU steelman bound engines (IBP-Knapsack, Box-LiRPA).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .models import ExtractedWeights, VerificationInstance

# Higham IEEE-754 FP64 unit roundoff u = 2^-53; conservative 4x factor for GPU FMA/reductions
_FP64_U = 2.0 ** -53
_FP64_SAFETY = 4.0 * _FP64_U


@dataclass
class BatchedInstances:
    """Padded batch of K verification instances for unified N=1 or N=100 GPU execution."""

    B: int
    N: int
    M: int
    F_dim: int
    X: torch.Tensor  # [B, N, F]
    A0: torch.Tensor  # [B, N, N]
    ext_deg: torch.Tensor  # [B, N]
    node_mask: torch.Tensor  # [B, N] float (1 real, 0 pad)
    cand_u: torch.Tensor  # [B, M] long
    cand_v: torch.Tensor  # [B, M] long
    cand_a0: torch.Tensor  # [B, M] float
    cand_sign: torch.Tensor  # [B, M] float (0 for padded edges)
    cand_valid: torch.Tensor  # [B, M] bool
    target_node: torch.Tensor  # [B] long (-1 for graph)
    target_class: torch.Tensor  # [B] long
    alt_class: torch.Tensor  # [B] long
    task_type: str  # "graph" or "node"

    def to(self, device: torch.device, dtype: torch.dtype) -> "BatchedInstances":
        return BatchedInstances(
            B=self.B,
            N=self.N,
            M=self.M,
            F_dim=self.F_dim,
            X=self.X.to(device=device, dtype=dtype),
            A0=self.A0.to(device=device, dtype=dtype),
            ext_deg=self.ext_deg.to(device=device, dtype=dtype),
            node_mask=self.node_mask.to(device=device, dtype=dtype),
            cand_u=self.cand_u.to(device=device),
            cand_v=self.cand_v.to(device=device),
            cand_a0=self.cand_a0.to(device=device, dtype=dtype),
            cand_sign=self.cand_sign.to(device=device, dtype=dtype),
            cand_valid=self.cand_valid.to(device=device),
            target_node=self.target_node.to(device=device),
            target_class=self.target_class.to(device=device),
            alt_class=self.alt_class.to(device=device),
            task_type=self.task_type,
        )

    def gather(self, idx: torch.Tensor) -> "BatchedInstances":
        return BatchedInstances(
            B=int(idx.numel()),
            N=self.N,
            M=self.M,
            F_dim=self.F_dim,
            X=self.X[idx],
            A0=self.A0[idx],
            ext_deg=self.ext_deg[idx],
            node_mask=self.node_mask[idx],
            cand_u=self.cand_u[idx],
            cand_v=self.cand_v[idx],
            cand_a0=self.cand_a0[idx],
            cand_sign=self.cand_sign[idx],
            cand_valid=self.cand_valid[idx],
            target_node=self.target_node[idx],
            target_class=self.target_class[idx],
            alt_class=self.alt_class[idx],
            task_type=self.task_type,
        )


def pack_instances(
    insts: list[VerificationInstance],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> BatchedInstances:
    """Pack 1 or more VerificationInstances into a padded GPU/CPU tensor batch."""
    B = len(insts)
    assert B > 0
    N = max(inst.X.size(0) for inst in insts)
    M = max(max(inst.cand_u.numel() for inst in insts), 1)
    F_dim = insts[0].X.size(1)
    task_type = insts[0].task_type

    X = torch.zeros((B, N, F_dim), dtype=dtype)
    A0 = torch.zeros((B, N, N), dtype=dtype)
    ext_deg = torch.ones((B, N), dtype=dtype)  # dummy padded nodes have deg>=1 safely
    node_mask = torch.zeros((B, N), dtype=dtype)
    cand_u = torch.zeros((B, M), dtype=torch.long)
    cand_v = torch.zeros((B, M), dtype=torch.long)
    cand_a0 = torch.zeros((B, M), dtype=dtype)
    cand_sign = torch.zeros((B, M), dtype=dtype)
    cand_valid = torch.zeros((B, M), dtype=torch.bool)
    target_node = torch.full((B,), -1, dtype=torch.long)
    target_class = torch.zeros((B,), dtype=torch.long)
    alt_class = torch.zeros((B,), dtype=torch.long)

    for b, inst in enumerate(insts):
        n = inst.X.size(0)
        m = inst.cand_u.numel()
        X[b, :n] = inst.X.to(dtype=dtype)
        A0[b, :n, :n] = inst.A0.to(dtype=dtype)
        ext_deg[b, :n] = inst.ext_deg.to(dtype=dtype)
        node_mask[b, :n] = 1.0
        if m > 0:
            cand_u[b, :m] = inst.cand_u
            cand_v[b, :m] = inst.cand_v
            cand_a0[b, :m] = inst.cand_a0.to(dtype=dtype)
            cand_sign[b, :m] = inst.cand_sign.to(dtype=dtype)
            cand_valid[b, :m] = True
        target_node[b] = inst.target_node
        target_class[b] = inst.target_class
        alt_class[b] = inst.alt_class

    return BatchedInstances(
        B=B,
        N=N,
        M=M,
        F_dim=F_dim,
        X=X,
        A0=A0,
        ext_deg=ext_deg,
        node_mask=node_mask,
        cand_u=cand_u,
        cand_v=cand_v,
        cand_a0=cand_a0,
        cand_sign=cand_sign,
        cand_valid=cand_valid,
        target_node=target_node,
        target_class=target_class,
        alt_class=alt_class,
        task_type=task_type,
    ).to(device=device, dtype=dtype)


@dataclass
class DualParams:
    """Optimizable dual parameters for EdgeCROWN-Dual (strictly clamped before use)."""

    alpha1: torch.Tensor  # [B, N, H] in [0, 1]
    alpha2: Optional[torch.Tensor]  # [B, N, H2] in [0, 1] if relu_after_conv2
    mu_lo: torch.Tensor  # [B, N, N] in [0, 1]
    mu_hi: torch.Tensor  # [B, N, N] in [0, 1]
    lam_u: torch.Tensor  # [B, N] >= 0
    nu: torch.Tensor  # [B] real (active only when target_deg_exact >= 0)

    def detach_clone(self) -> "DualParams":
        return DualParams(
            alpha1=self.alpha1.detach().clone(),
            alpha2=None if self.alpha2 is None else self.alpha2.detach().clone(),
            mu_lo=self.mu_lo.detach().clone(),
            mu_hi=self.mu_hi.detach().clone(),
            lam_u=self.lam_u.detach().clone(),
            nu=self.nu.detach().clone(),
        )

    def gather(self, idx: torch.Tensor) -> "DualParams":
        return DualParams(
            alpha1=self.alpha1[idx],
            alpha2=None if self.alpha2 is None else self.alpha2[idx],
            mu_lo=self.mu_lo[idx],
            mu_hi=self.mu_hi[idx],
            lam_u=self.lam_u[idx],
            nu=self.nu[idx],
        )


@dataclass
class BoundOutput:
    """Outputs of a batched EdgeCROWN-Dual / steelman bound evaluation."""

    lb: torch.Tensor  # [B] lower bound on margin
    g_edge: torch.Tensor  # [B, M] linear edge sensitivity coefficients
    infeasible: torch.Tensor  # [B] bool (pruned by budget/stratum infeasibility)
    dual: DualParams
    contracted_state: torch.Tensor  # [B, M] uint8 after domain contraction


def _build_domain_geometry(
    batch: BatchedInstances,
    edge_state: torch.Tensor,  # [B, M] uint8: 0=free, 1=fixed_0, 2=fixed_1
    Q_rem: torch.Tensor,  # [B] long
    q_rem: torch.Tensor,  # [B, N] long
    target_deg_exact: torch.Tensor,  # [B] long (-1 if unstratified)
    arch: str,
    eps1: float,
    eps2: float,
    dtype: torch.dtype,
    outward_fp64: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute contracted edge states, exact degree bounds, conditional degree bounds,
    and exact affine lower/upper bounds on P_{uv}(delta) for GCN / SAGE / GIN.
    """
    device = batch.X.device
    B, N, M = batch.B, batch.N, batch.M
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, M)

    # 1. Domain contraction: free edges with exhausted budget are forced to fixed_0
    q_u_e = q_rem[b_idx, batch.cand_u]  # [B, M]
    q_v_e = q_rem[b_idx, batch.cand_v]  # [B, M]
    can_flip = (Q_rem.unsqueeze(1) > 0) & (q_u_e > 0) & (q_v_e > 0) & batch.cand_valid
    c_state = edge_state.clone()
    force_zero = (c_state == 0) & (~can_flip)
    c_state[force_zero] = 1
    # Invalid padded edges are always fixed_0
    c_state[~batch.cand_valid] = 1

    infeasible = (Q_rem < 0) | (q_rem.min(dim=1).values < 0)

    is_free = (c_state == 0) & batch.cand_valid
    is_f1 = (c_state == 2) & batch.cand_valid
    a_base = torch.where(is_f1, 1.0 - batch.cand_a0, batch.cand_a0)
    s_act = torch.where(is_free, batch.cand_sign, torch.zeros_like(batch.cand_sign))

    # Build A_base [B, N, N] and free-edge masks
    A_base = batch.A0.clone()
    # Apply fixed_1 flips to A_base
    # Note: cand_u/cand_v are unique per instance for valid edges; scatter safely using masks
    for_scatter = batch.cand_valid
    if for_scatter.any():
        vb = b_idx[for_scatter]
        vu = batch.cand_u[for_scatter]
        vv = batch.cand_v[for_scatter]
        va = a_base[for_scatter]
        A_base[vb, vu, vv] = va
        A_base[vb, vv, vu] = va

    is_free_mat = torch.zeros((B, N, N), dtype=torch.bool, device=device)
    if is_free.any():
        fb = b_idx[is_free]
        fu = batch.cand_u[is_free]
        fv = batch.cand_v[is_free]
        is_free_mat[fb, fu, fv] = True
        is_free_mat[fb, fv, fu] = True

    # 2. Exact degree intervals per node
    d_base = A_base.sum(dim=2) + batch.ext_deg  # [B, N] (exact integer in float)
    n_plus = torch.zeros((B, N), dtype=torch.long, device=device)
    n_minus = torch.zeros((B, N), dtype=torch.long, device=device)
    pos_free = (is_free & (s_act > 0.5)).to(torch.long)
    neg_free = (is_free & (s_act < -0.5)).to(torch.long)
    n_plus.scatter_add_(1, batch.cand_u, pos_free)
    n_plus.scatter_add_(1, batch.cand_v, pos_free)
    n_minus.scatter_add_(1, batch.cand_u, neg_free)
    n_minus.scatter_add_(1, batch.cand_v, neg_free)

    q_cap = torch.minimum(q_rem.clamp(min=0), Q_rem.clamp(min=0).unsqueeze(1))  # [B, N]
    delta_plus = torch.minimum(n_plus, q_cap).to(dtype)
    delta_minus = torch.minimum(n_minus, q_cap).to(dtype)
    d_min = (d_base - delta_minus).clamp(min=0.0)
    d_max = d_base + delta_plus

    # Target-degree stratification (exact equality d_{v0}(delta) == target_deg_exact, P0-1)
    # Plus non-direct remaining budget tightening: at least |k| flips MUST be incident to v0,
    # so non-incident free edges have remaining budget at most Q_rem - |k|!
    strat_mask = (target_deg_exact >= 0) & (batch.target_node >= 0)
    delta_star_v0 = torch.zeros((B,), dtype=dtype, device=device)
    if strat_mask.any():
        sb = torch.arange(B, device=device)[strat_mask]
        sv = batch.target_node[strat_mask]
        tdeg = target_deg_exact[strat_mask].to(dtype)
        k_req = (tdeg - d_base[sb, sv]).abs().round().to(torch.long)
        bad_strat = (
            (tdeg < d_min[sb, sv] - 1e-6)
            | (tdeg > d_max[sb, sv] + 1e-6)
            | (k_req > Q_rem[sb])
            | (k_req > q_rem[sb, sv])
        )
        infeasible[sb] = infeasible[sb] | bad_strat
        # Clamp only where feasible
        ok_sb = sb[~bad_strat]
        ok_sv = sv[~bad_strat]
        ok_tdeg = tdeg[~bad_strat]
        ok_k = k_req[~bad_strat]
        if ok_sb.numel() > 0:
            d_min[ok_sb, ok_sv] = ok_tdeg
            d_max[ok_sb, ok_sv] = ok_tdeg
            delta_star_v0[ok_sb] = ok_tdeg - d_base[ok_sb, ok_sv]
            # Tighten non-incident free edges & non-incident node degree caps using Q_non_v0 = Q_rem - |k|!
            q_non_v0 = (Q_rem[ok_sb] - ok_k).clamp(min=0)
            # If Q_non_v0 == 0, ALL free edges NOT incident to v0 are immediately contracted to fixed_0!
            zero_non = q_non_v0 == 0
            if zero_non.any():
                z_sb = ok_sb[zero_non]
                z_sv = ok_sv[zero_non].unsqueeze(1)
                non_inc = (batch.cand_u[z_sb] != z_sv) & (batch.cand_v[z_sb] != z_sv) & is_free[z_sb]
                if non_inc.any():
                    c_state[z_sb] = torch.where(non_inc, torch.ones_like(c_state[z_sb]), c_state[z_sb])
                    is_free[z_sb] = is_free[z_sb] & (~non_inc)
                    s_act[z_sb] = torch.where(non_inc, torch.zeros_like(s_act[z_sb]), s_act[z_sb])
                    # Refresh is_free_mat for contracted edges
                    for local_r in range(z_sb.numel()):
                        rb = int(z_sb[local_r].item())
                        ni_e = non_inc[local_r].nonzero(as_tuple=False).view(-1)
                        if ni_e.numel() > 0:
                            uu = batch.cand_u[rb, ni_e]
                            vv = batch.cand_v[rb, ni_e]
                            is_free_mat[rb, uu, vv] = False
                            is_free_mat[rb, vv, uu] = False
                    # Recompute tighter d_min / d_max for nodes in z_sb (except v0 which is exact)
                    np_z = torch.zeros((z_sb.numel(), N), dtype=torch.long, device=device)
                    nm_z = torch.zeros((z_sb.numel(), N), dtype=torch.long, device=device)
                    pf_z = (is_free[z_sb] & (s_act[z_sb] > 0.5)).to(torch.long)
                    nf_z = (is_free[z_sb] & (s_act[z_sb] < -0.5)).to(torch.long)
                    np_z.scatter_add_(1, batch.cand_u[z_sb], pf_z)
                    np_z.scatter_add_(1, batch.cand_v[z_sb], pf_z)
                    nm_z.scatter_add_(1, batch.cand_u[z_sb], nf_z)
                    nm_z.scatter_add_(1, batch.cand_v[z_sb], nf_z)
                    n_plus[z_sb] = np_z
                    n_minus[z_sb] = nm_z
                    qc_z = torch.minimum(q_rem[z_sb].clamp(min=0), Q_rem[z_sb].clamp(min=0).unsqueeze(1))
                    d_min[z_sb] = (d_base[z_sb] - torch.minimum(nm_z, qc_z).to(dtype)).clamp(min=0.0)
                    d_max[z_sb] = d_base[z_sb] + torch.minimum(np_z, qc_z).to(dtype)
                    d_min[z_sb, ok_sv[zero_non]] = ok_tdeg[zero_non]
                    d_max[z_sb, ok_sv[zero_non]] = ok_tdeg[zero_non]

    # 3. Build P_L, P_U and exact affine bounds:
    #    P_lo(delta) = p_lo_c0 + p_lo_sx * d_u + p_lo_sy * d_v + p_lo_e * delta_e
    #    P_hi(delta) = p_hi_c0 + p_hi_sx * d_u + p_hi_sy * d_v + p_hi_e * delta_e
    # where d_u := Delta d_u(delta) = sum_{e free, u in e} s_act[e] * delta_e.
    eye = torch.eye(N, dtype=dtype, device=device).unsqueeze(0).expand(B, N, N)
    eye_bool = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0).expand(B, N, N)

    P_L = torch.zeros((B, N, N), dtype=dtype, device=device)
    P_U = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_lo_c0 = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_lo_sx = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_lo_sy = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_hi_c0 = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_hi_sx = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_hi_sy = torch.zeros((B, N, N), dtype=dtype, device=device)
    # Direct edge coefficients for free edges e=(u,v): p_lo_e[b, u, v] multiplies delta_e
    p_lo_e = torch.zeros((B, N, N), dtype=dtype, device=device)
    p_hi_e = torch.zeros((B, N, N), dtype=dtype, device=device)

    # Note: for GIN, layer 1 and layer 2 differ only on diagonal (1 + eps1 vs 1 + eps2).
    # We store off-diagonal + default diag (eps1) here and pass eps2 separately for GIN layer 2.
    if arch == "gin":
        # Fixed off-diagonal edges
        fix_active = (A_base > 0.5) & (~is_free_mat) & (~eye_bool)
        P_L = torch.where(fix_active, torch.ones_like(P_L), P_L)
        P_U = torch.where(fix_active, torch.ones_like(P_U), P_U)
        p_lo_c0 = torch.where(fix_active, torch.ones_like(p_lo_c0), p_lo_c0)
        p_hi_c0 = torch.where(fix_active, torch.ones_like(p_hi_c0), p_hi_c0)
        # Diagonal: exact constant 1 + eps1 (layer 2 overrides with 1 + eps2)
        diag_val = torch.full((B, N, N), 1.0 + eps1, dtype=dtype, device=device)
        P_L = torch.where(eye_bool, diag_val, P_L)
        P_U = torch.where(eye_bool, diag_val, P_U)
        p_lo_c0 = torch.where(eye_bool, diag_val, p_lo_c0)
        p_hi_c0 = torch.where(eye_bool, diag_val, p_hi_c0)
        # Free candidate edges: EXACT affine a_base + s_act * delta_e, P in [0, 1]
        if is_free.any():
            fb = b_idx[is_free]
            fu = batch.cand_u[is_free]
            fv = batch.cand_v[is_free]
            fa = a_base[is_free]
            fs = s_act[is_free]
            P_L[fb, fu, fv] = 0.0
            P_L[fb, fv, fu] = 0.0
            P_U[fb, fu, fv] = 1.0
            P_U[fb, fv, fu] = 1.0
            p_lo_c0[fb, fu, fv] = fa
            p_lo_c0[fb, fv, fu] = fa
            p_hi_c0[fb, fu, fv] = fa
            p_hi_c0[fb, fv, fu] = fa
            p_lo_e[fb, fu, fv] = fs
            p_lo_e[fb, fv, fu] = fs
            p_hi_e[fb, fu, fv] = fs
            p_hi_e[fb, fv, fu] = fs

    elif arch == "gcn":
        td_base = d_base + 1.0  # [B, N] >= 1
        td_min = (d_min + 1.0).clamp(min=1.0)
        td_max = (d_max + 1.0).clamp(min=1.0)

        # (a) Self-loops (u == v): f(t) = 1 / t on [a, b]
        a = td_min
        b = td_max
        t0 = torch.sqrt(a * b)
        lo_s = -1.0 / (t0 * t0)
        lo_c = 2.0 / t0 + lo_s * td_base
        hi_s = torch.where(b > a + 1e-9, -1.0 / (a * b), torch.zeros_like(a))
        hi_c = torch.where(b > a + 1e-9, (a + b - td_base) / (a * b), 1.0 / a)
        # If a == b, exact constant
        same = (b <= a + 1e-9)
        lo_s = torch.where(same, torch.zeros_like(lo_s), lo_s)
        lo_c = torch.where(same, 1.0 / a, lo_c)
        diag_PL = 1.0 / b
        diag_PU = 1.0 / a

        if outward_fp64:
            # Conservative FP64 outward padding for sqrt / division
            pad_d = 12.0 * _FP64_SAFETY * (diag_PU + 1.0)
            diag_PL = (diag_PL - pad_d).clamp(min=0.0)
            diag_PU = diag_PU + pad_d
            lo_c = lo_c - pad_d
            hi_c = hi_c + pad_d

        diag_idx = torch.arange(N, device=device)
        P_L[:, diag_idx, diag_idx] = diag_PL
        P_U[:, diag_idx, diag_idx] = diag_PU
        p_lo_c0[:, diag_idx, diag_idx] = lo_c
        p_lo_sx[:, diag_idx, diag_idx] = lo_s
        p_hi_c0[:, diag_idx, diag_idx] = hi_c
        p_hi_sx[:, diag_idx, diag_idx] = hi_s

        # (b) Fixed active off-diagonal edges: g(x, y) = (x * y)^(-1/2)
        fix_active = (A_base > 0.5) & (~is_free_mat) & (~eye_bool)
        xL = td_min.unsqueeze(2).expand(B, N, N)
        xU = td_max.unsqueeze(2).expand(B, N, N)
        yL = td_min.unsqueeze(1).expand(B, N, N)
        yU = td_max.unsqueeze(1).expand(B, N, N)
        xb = td_base.unsqueeze(2).expand(B, N, N)
        yb = td_base.unsqueeze(1).expand(B, N, N)

        gLL = (xL * yL).pow(-0.5)
        gLU = (xL * yU).pow(-0.5)
        gUL = (xU * yL).pow(-0.5)
        gUU = (xU * yU).pow(-0.5)

        x0 = torch.sqrt(xL * xU)
        y0 = torch.sqrt(yL * yU)
        g0 = (x0 * y0).pow(-0.5)
        sx_lo = torch.where(xU > xL + 1e-9, -0.5 * g0 / x0, torch.zeros_like(g0))
        sy_lo = torch.where(yU > yL + 1e-9, -0.5 * g0 / y0, torch.zeros_like(g0))
        # Exact tangent: g(x0,y0) + sx*(x-x0) + sy*(y-y0)
        c0_lo = g0 + sx_lo * (xb - x0) + sy_lo * (yb - y0)

        dx = (xU - xL).clamp(min=1.0)
        dy = (yU - yL).clamp(min=1.0)
        has_dx = xU > xL + 1e-9
        has_dy = yU > yL + 1e-9
        sx1 = torch.where(has_dx, (gUU - gLU) / dx, torch.zeros_like(g0))
        sy1 = torch.where(has_dy, (gLU - gLL) / dy, torch.zeros_like(g0))
        sx2 = torch.where(has_dx, (gUL - gLL) / dx, torch.zeros_like(g0))
        sy2 = torch.where(has_dy, (gUU - gUL) / dy, torch.zeros_like(g0))
        sx_hi = 0.5 * (sx1 + sx2)
        sy_hi = 0.5 * (sy1 + sy2)
        c0_hi = gLL + sx_hi * (xb - xL) + sy_hi * (yb - yL)

        if outward_fp64:
            # Verify all 4 corners + tangent conservatively in FP64
            pad_g = 16.0 * _FP64_SAFETY * (gLL + 1.0)
            gUU_safe = (gUU - pad_g).clamp(min=0.0)
            gLL_safe = gLL + pad_g
            c0_lo = c0_lo - pad_g
            c0_hi = c0_hi + pad_g
        else:
            gUU_safe = gUU
            gLL_safe = gLL

        P_L = torch.where(fix_active, gUU_safe, P_L)
        P_U = torch.where(fix_active, gLL_safe, P_U)
        p_lo_c0 = torch.where(fix_active, c0_lo, p_lo_c0)
        p_lo_sx = torch.where(fix_active, sx_lo, p_lo_sx)
        p_lo_sy = torch.where(fix_active, sy_lo, p_lo_sy)
        p_hi_c0 = torch.where(fix_active, c0_hi, p_hi_c0)
        p_hi_sx = torch.where(fix_active, sx_hi, p_hi_sx)
        p_hi_sy = torch.where(fix_active, sy_hi, p_hi_sy)

        # (c) Free candidate edges e=(u,v): conditional degree bounds given a'_e = 1!
        if is_free.any():
            fb = b_idx[is_free]
            fu = batch.cand_u[is_free]
            fv = batch.cand_v[is_free]
            fa = a_base[is_free]
            fs = s_act[is_free]
            is_add = fs > 0.5

            def _cond_td(node_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                db = d_base[fb, node_ids]
                np_ = n_plus[fb, node_ids]
                nm_ = n_minus[fb, node_ids]
                qr = q_rem[fb, node_ids].clamp(min=0)
                Qr = Q_rem[fb].clamp(min=0)
                # If addition (delta_e = 1): d increases by +1, uses 1 flip from qr & Qr, n_plus drops by 1
                qr_add = (qr - 1).clamp(min=0)
                Qr_add = (Qr - 1).clamp(min=0)
                cap_add = torch.minimum(qr_add, Qr_add)
                add_min = db + 1.0 - torch.minimum(nm_, cap_add).to(dtype)
                add_max = db + 1.0 + torch.minimum((np_ - 1).clamp(min=0), cap_add).to(dtype)
                # If deletion (delta_e = 0): d stays at db, uses 0 flips, n_minus drops by 1
                cap_del = torch.minimum(qr, Qr)
                del_min = db - torch.minimum((nm_ - 1).clamp(min=0), cap_del).to(dtype)
                del_max = db + torch.minimum(np_, cap_del).to(dtype)
                cmin = torch.where(is_add, add_min, del_min).clamp(min=1.0)
                cmax = torch.where(is_add, add_max, del_max).clamp(min=1.0)
                # Respect target-degree stratification if node_ids == target_node and feasible
                is_tn = (target_deg_exact[fb] >= 0) & (node_ids == batch.target_node[fb])
                if is_tn.any():
                    td_t = target_deg_exact[fb].to(dtype)
                    ok = is_tn & (td_t >= cmin - 1e-6) & (td_t <= cmax + 1e-6) & (td_t >= 1.0)
                    cmin = torch.where(ok, td_t, cmin)
                    cmax = torch.where(ok, td_t, cmax)
                return cmin + 1.0, cmax + 1.0

            tdu_min, tdu_max = _cond_td(fu)
            tdv_min, tdv_max = _cond_td(fv)
            wL = (tdu_max * tdv_max).pow(-0.5)
            wU = (tdu_min * tdv_min).pow(-0.5)
            if outward_fp64:
                pad_w = 12.0 * _FP64_SAFETY * (wU + 1.0)
                wL = (wL - pad_w).clamp(min=0.0)
                wU = wU + pad_w

            # wL * (a_base + s_act * delta) <= P_uv <= wU * (a_base + s_act * delta)
            P_L[fb, fu, fv] = 0.0
            P_L[fb, fv, fu] = 0.0
            P_U[fb, fu, fv] = wU
            P_U[fb, fv, fu] = wU
            p_lo_c0[fb, fu, fv] = wL * fa
            p_lo_c0[fb, fv, fu] = wL * fa
            p_lo_e[fb, fu, fv] = wL * fs
            p_lo_e[fb, fv, fu] = wL * fs
            p_hi_c0[fb, fu, fv] = wU * fa
            p_hi_c0[fb, fv, fu] = wU * fa
            p_hi_e[fb, fu, fv] = wU * fs
            p_hi_e[fb, fv, fu] = wU * fs

    elif arch == "sage":
        # Row-normalized asymmetric P_{uv} = A'_{uv} / max(d_u, 1), P_{uu} = 0
        fix_active = (A_base > 0.5) & (~is_free_mat) & (~eye_bool)
        # For fixed active (u, v), d_u >= 1 always!
        a = d_min.clamp(min=1.0)
        b = d_max.clamp(min=1.0)
        t0 = torch.sqrt(a * b)
        lo_s = -1.0 / (t0 * t0)
        lo_c = 2.0 / t0 + lo_s * d_base
        same = (b <= a + 1e-9)
        lo_s = torch.where(same, torch.zeros_like(lo_s), lo_s)
        lo_c = torch.where(same, 1.0 / a, lo_c)
        hi_s = torch.where(~same, -1.0 / (a * b), torch.zeros_like(a))
        hi_c = torch.where(~same, (a + b - d_base) / (a * b), 1.0 / a)
        row_PL = 1.0 / b
        row_PU = 1.0 / a
        if outward_fp64:
            pad_s = 12.0 * _FP64_SAFETY * (row_PU + 1.0)
            row_PL = (row_PL - pad_s).clamp(min=0.0)
            row_PU = row_PU + pad_s
            lo_c = lo_c - pad_s
            hi_c = hi_c + pad_s

        P_L = torch.where(fix_active, row_PL.unsqueeze(2).expand(B, N, N), P_L)
        P_U = torch.where(fix_active, row_PU.unsqueeze(2).expand(B, N, N), P_U)
        p_lo_c0 = torch.where(fix_active, lo_c.unsqueeze(2).expand(B, N, N), p_lo_c0)
        p_lo_sx = torch.where(fix_active, lo_s.unsqueeze(2).expand(B, N, N), p_lo_sx)
        p_hi_c0 = torch.where(fix_active, hi_c.unsqueeze(2).expand(B, N, N), p_hi_c0)
        p_hi_sx = torch.where(fix_active, hi_s.unsqueeze(2).expand(B, N, N), p_hi_sx)

        if is_free.any():
            fb = b_idx[is_free]
            fu = batch.cand_u[is_free]
            fv = batch.cand_v[is_free]
            fa = a_base[is_free]
            fs = s_act[is_free]
            is_add = fs > 0.5

            def _cond_d(node_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                db = d_base[fb, node_ids]
                np_ = n_plus[fb, node_ids]
                nm_ = n_minus[fb, node_ids]
                qr = q_rem[fb, node_ids].clamp(min=0)
                Qr = Q_rem[fb].clamp(min=0)
                qr_add = (qr - 1).clamp(min=0)
                Qr_add = (Qr - 1).clamp(min=0)
                cap_add = torch.minimum(qr_add, Qr_add)
                add_min = db + 1.0 - torch.minimum(nm_, cap_add).to(dtype)
                add_max = db + 1.0 + torch.minimum((np_ - 1).clamp(min=0), cap_add).to(dtype)
                cap_del = torch.minimum(qr, Qr)
                del_min = db - torch.minimum((nm_ - 1).clamp(min=0), cap_del).to(dtype)
                del_max = db + torch.minimum(np_, cap_del).to(dtype)
                cmin = torch.where(is_add, add_min, del_min).clamp(min=1.0)
                cmax = torch.where(is_add, add_max, del_max).clamp(min=1.0)
                is_tn = (target_deg_exact[fb] >= 0) & (node_ids == batch.target_node[fb])
                if is_tn.any():
                    td_t = target_deg_exact[fb].to(dtype)
                    ok = is_tn & (td_t >= cmin - 1e-6) & (td_t <= cmax + 1e-6) & (td_t >= 1.0)
                    cmin = torch.where(ok, td_t, cmin)
                    cmax = torch.where(ok, td_t, cmax)
                return cmin, cmax

            du_min, du_max = _cond_d(fu)
            dv_min, dv_max = _cond_d(fv)
            wu_L, wu_U = 1.0 / du_max, 1.0 / du_min
            wv_L, wv_U = 1.0 / dv_max, 1.0 / dv_min
            if outward_fp64:
                pad_u = 12.0 * _FP64_SAFETY * (wu_U + 1.0)
                pad_v = 12.0 * _FP64_SAFETY * (wv_U + 1.0)
                wu_L, wu_U = (wu_L - pad_u).clamp(min=0.0), wu_U + pad_u
                wv_L, wv_U = (wv_L - pad_v).clamp(min=0.0), wv_U + pad_v

            # Direction (u <- v) uses d_u; direction (v <- u) uses d_v!
            P_L[fb, fu, fv] = 0.0
            P_U[fb, fu, fv] = wu_U
            p_lo_c0[fb, fu, fv] = wu_L * fa
            p_lo_e[fb, fu, fv] = wu_L * fs
            p_hi_c0[fb, fu, fv] = wu_U * fa
            p_hi_e[fb, fu, fv] = wu_U * fs

            P_L[fb, fv, fu] = 0.0
            P_U[fb, fv, fu] = wv_U
            p_lo_c0[fb, fv, fu] = wv_L * fa
            p_lo_e[fb, fv, fu] = wv_L * fs
            p_hi_c0[fb, fv, fu] = wv_U * fa
            p_hi_e[fb, fv, fu] = wv_U * fs
    else:
        raise ValueError(arch)

    return {
        "c_state": c_state,
        "infeasible": infeasible,
        "is_free": is_free,
        "is_free_mat": is_free_mat,
        "a_base": a_base,
        "s_act": s_act,
        "A_base": A_base,
        "d_base": d_base,
        "d_min": d_min,
        "d_max": d_max,
        "delta_star_v0": delta_star_v0,
        "strat_mask": strat_mask,
        "P_L": P_L,
        "P_U": P_U,
        "p_lo_c0": p_lo_c0,
        "p_lo_sx": p_lo_sx,
        "p_lo_sy": p_lo_sy,
        "p_lo_e": p_lo_e,
        "p_hi_c0": p_hi_c0,
        "p_hi_sx": p_hi_sx,
        "p_hi_sy": p_hi_sy,
        "p_hi_e": p_hi_e,
    }


def _knapsack_min_sum(
    g: torch.Tensor,  # [..., M]
    is_free: torch.Tensor,  # [B, M] bool
    Q_rem: torch.Tensor,  # [B] long
    box_only: bool = False,
) -> torch.Tensor:
    """Exact minimum of sum_{e free} g_e * delta_e s.t. sum delta_e <= Q_rem, delta_e in {0,1}.
    Uses O(M * Q_max) topk instead of O(M log M) full sort when Q_max is small.
    When box_only=True (Veto-1a Box-LiRPA), ignores Q_rem and sums all negative g_e.
    Supports g of shape [B, M] or [B, K, M].
    """
    neg = torch.clamp(g, max=0.0)
    if g.dim() == 2:
        neg = torch.where(is_free, neg, torch.zeros_like(neg))
        if box_only:
            return neg.sum(dim=1)
        M = g.size(1)
        q_clamped = Q_rem.clamp(min=0, max=M)
        q_max = int(q_clamped.max().item()) if g.size(0) > 0 else 0
        if q_max <= 0:
            return torch.zeros((g.size(0),), dtype=g.dtype, device=g.device)
        if q_max < M:
            s, _ = torch.topk(neg, k=q_max, dim=1, largest=False, sorted=True)
            idx = torch.arange(q_max, device=g.device).unsqueeze(0)
            mask = idx < q_clamped.unsqueeze(1)
            return (s * mask.to(g.dtype)).sum(dim=1)
        return neg.sum(dim=1)
    elif g.dim() == 3:
        # [B, K, M]
        neg = torch.where(is_free.unsqueeze(1), neg, torch.zeros_like(neg))
        if box_only:
            return neg.sum(dim=2)
        M = g.size(2)
        q_clamped = Q_rem.clamp(min=0, max=M)
        q_max = int(q_clamped.max().item()) if g.size(0) > 0 else 0
        if q_max <= 0:
            return torch.zeros((g.size(0), g.size(1)), dtype=g.dtype, device=g.device)
        if q_max < M:
            s, _ = torch.topk(neg, k=q_max, dim=2, largest=False, sorted=True)
            idx = torch.arange(q_max, device=g.device).view(1, 1, q_max)
            mask = idx < q_clamped.view(-1, 1, 1)
            return (s * mask.to(g.dtype)).sum(dim=2)
        return neg.sum(dim=2)
    else:
        raise ValueError(f"Unsupported dim: {g.dim()}")


def _knapsack_min_sum_with_argmax(
    g: torch.Tensor,  # [B, M]
    is_free: torch.Tensor,  # [B, M] bool
    Q_rem: torch.Tensor,  # [B] long
    q_max_hint: int,
    box_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (min_sum [B], delta_star [B, M] in {0,1}) with ZERO host syncs."""
    B, M = g.shape
    neg = torch.where(is_free, torch.clamp(g, max=0.0), torch.zeros_like(g))
    if box_only:
        d_star = (is_free & (g < 0.0)).to(g.dtype)
        return neg.sum(dim=1), d_star
    k = min(max(q_max_hint, 0), M)
    if k <= 0:
        return torch.zeros((B,), dtype=g.dtype, device=g.device), torch.zeros_like(g)
    vals, top_idx = torch.topk(neg, k=k, dim=1, largest=False, sorted=True)
    ar_k = torch.arange(k, device=g.device).unsqueeze(0)
    take = (ar_k < Q_rem.clamp(min=0, max=k).unsqueeze(1)) & (vals < 0.0)
    min_sum = (vals * take.to(g.dtype)).sum(dim=1)
    d_star = torch.zeros_like(g)
    d_star.scatter_(1, top_idx, take.to(g.dtype))
    return min_sum, d_star


def _slice_geom(geom: dict[str, torch.Tensor], s: int, e: int) -> dict[str, torch.Tensor]:
    return {k: v[s:e] for k, v in geom.items()}


def _compute_layer1_preact_bounds(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    Q_rem: torch.Tensor,
    box_only: bool = False,
    ibp_mode: bool = False,
    outward_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact sound pre-activation bounds [L1, U1] on Z^{(1)} [B, N, H],
    returning (L1, U1, T1, R1). Automatically chunks along B when B*N*H*M > 4e7
    to keep peak GPU VRAM strictly bounded (P0-6, < 4 GiB even at M=500).
    """
    B, N, M = batch.B, batch.N, batch.M
    H = w.W1.size(0)
    # Note: non-IBP path computes sparse 2-endpoint active-node gathers and chunks along K_act internally!
    # Only chunk along B for ibp_mode where [B, N, M, H] is allocated directly.
    if ibp_mode:
        elem_limit = 20_000_000 if outward_fp64 else 40_000_000
        if B > 1 and (B * N * H * M) > elem_limit:
            chunk_b = max(1, elem_limit // max(N * H * M, 1))
            L1s, U1s, T1s, R1s = [], [], [], []
            dev = batch.X.device
            for s in range(0, B, chunk_b):
                e = min(B, s + chunk_b)
                idx = torch.arange(s, e, device=dev)
                l1, u1, t1, r1 = _compute_layer1_preact_bounds_core(
                    batch.gather(idx), w, _slice_geom(geom, s, e), Q_rem[s:e],
                    box_only=box_only, ibp_mode=ibp_mode, outward_fp64=outward_fp64,
                )
                L1s.append(l1); U1s.append(u1); T1s.append(t1); R1s.append(r1)
            return torch.cat(L1s, 0), torch.cat(U1s, 0), torch.cat(T1s, 0), torch.cat(R1s, 0)
    return _compute_layer1_preact_bounds_core(
        batch, w, geom, Q_rem, box_only=box_only, ibp_mode=ibp_mode, outward_fp64=outward_fp64
    )


def _compute_layer1_preact_bounds_core(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    Q_rem: torch.Tensor,
    box_only: bool = False,
    ibp_mode: bool = False,
    outward_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Core vectorized Layer-1 pre-activation bound computation."""
    device = batch.X.device
    dtype = batch.X.dtype
    B, N, M = batch.B, batch.N, batch.M
    H = w.W1.size(0)
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, M)

    T1 = torch.matmul(batch.X, w.W1.t())  # [B, N, H]
    R1 = (
        torch.matmul(batch.X, w.W1_root.t())
        if (w.arch == "sage" and w.W1_root is not None)
        else torch.zeros((B, N, H), dtype=dtype, device=device)
    )
    const_bias = R1 + w.b1.view(1, 1, H)

    # Error envelope for T1 & R1 in FP64 outward mode
    if outward_fp64:
        err_T1 = (batch.F_dim + 4) * _FP64_SAFETY * torch.matmul(batch.X.abs(), w.W1.abs().t())
        err_R1 = (
            (batch.F_dim + 4) * _FP64_SAFETY * torch.matmul(batch.X.abs(), w.W1_root.abs().t())
            if (w.arch == "sage" and w.W1_root is not None)
            else torch.zeros_like(T1)
        )
    else:
        err_T1 = err_R1 = None

    T1_pos = torch.clamp(T1, min=0.0)
    T1_neg = torch.clamp(T1, max=0.0)

    if ibp_mode:
        # Decoupled IBP-Knapsack for Layer 1:
        # Fixed entries use [P_L, P_U] intervals directly; free edges use top-Q_rem knapsack on [0, P_U] * T1!
        is_free_mat = geom["is_free_mat"]
        P_L_fix = torch.where(is_free_mat, torch.zeros_like(geom["P_L"]), geom["P_L"])
        P_U_fix = torch.where(is_free_mat, torch.zeros_like(geom["P_U"]), geom["P_U"])
        L1 = torch.matmul(P_L_fix, T1_pos) + torch.matmul(P_U_fix, T1_neg) + const_bias
        U1 = torch.matmul(P_U_fix, T1_pos) + torch.matmul(P_L_fix, T1_neg) + const_bias

        # Free edges contribution per (b, u, h): a'_e in {0, 1}, P_uv in [0, P_U] (or wL..wU when a'=1)
        # Using a_base + s_act * delta_e with wL/wU on free edges only:
        is_free = geom["is_free"]
        if is_free.any():
            # Base value when delta=0:
            # For lower bound of sum_{v: free(u,v)} P_uv T_v:
            #   if T_v >= 0: P_uv >= p_lo_c0 + p_lo_e * delta_e
            #   if T_v <  0: P_uv <= p_hi_c0 + p_hi_e * delta_e
            p_lo_c0_f = torch.where(is_free_mat, geom["p_lo_c0"], torch.zeros_like(geom["p_lo_c0"]))
            p_hi_c0_f = torch.where(is_free_mat, geom["p_hi_c0"], torch.zeros_like(geom["p_hi_c0"]))
            L1 = L1 + torch.matmul(p_lo_c0_f, T1_pos) + torch.matmul(p_hi_c0_f, T1_neg)
            U1 = U1 + torch.matmul(p_hi_c0_f, T1_pos) + torch.matmul(p_lo_c0_f, T1_neg)

            # Edge coefficients for free edges incident to u:
            # Scatter edge e=(u,v) onto both endpoints u and v!
            eu = batch.cand_u  # [B, M]
            ev = batch.cand_v  # [B, M]
            # Gather T1[b, v, h] and T1[b, u, h] -> [B, M, H]
            Tv = T1[b_idx, ev]
            Tu = T1[b_idx, eu]
            plo_uv = geom["p_lo_e"][b_idx, eu, ev].unsqueeze(2)
            phi_uv = geom["p_hi_e"][b_idx, eu, ev].unsqueeze(2)
            plo_vu = geom["p_lo_e"][b_idx, ev, eu].unsqueeze(2)
            phi_vu = geom["p_hi_e"][b_idx, ev, eu].unsqueeze(2)

            # Lower coeff for node u from edge e=(u,v):
            gL_uv = torch.where(Tv >= 0.0, plo_uv * Tv, phi_uv * Tv)
            gU_uv = torch.where(Tv >= 0.0, phi_uv * Tv, plo_uv * Tv)
            gL_vu = torch.where(Tu >= 0.0, plo_vu * Tu, phi_vu * Tu)
            gU_vu = torch.where(Tu >= 0.0, phi_vu * Tu, plo_vu * Tu)

            # Assemble [B, N, H, M] only via sparse incidence (or simple per-edge mask)
            # For speed & exactness, build [B, N*H, M] in one vectorized scatter!
            gL_all = torch.zeros((B, N, M, H), dtype=dtype, device=device)
            gU_all = torch.zeros((B, N, M, H), dtype=dtype, device=device)
            m_idx = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
            mask_f = is_free.unsqueeze(2)
            gL_all[b_idx, eu, m_idx] = torch.where(mask_f, gL_uv, torch.zeros_like(gL_uv))
            gL_all[b_idx, ev, m_idx] = torch.where(mask_f, gL_vu, torch.zeros_like(gL_vu))
            gU_all[b_idx, eu, m_idx] = torch.where(mask_f, gU_uv, torch.zeros_like(gU_uv))
            gU_all[b_idx, ev, m_idx] = torch.where(mask_f, gU_vu, torch.zeros_like(gU_vu))

            gL_flat = gL_all.permute(0, 1, 3, 2).reshape(B, N * H, M)
            gU_flat = gU_all.permute(0, 1, 3, 2).reshape(B, N * H, M)
            L1 = L1 + _knapsack_min_sum(gL_flat, is_free, Q_rem, box_only=box_only).view(B, N, H)
            U1 = U1 - _knapsack_min_sum(-gU_flat, is_free, Q_rem, box_only=box_only).view(B, N, H)
    else:
        # Tight affine-in-delta Layer-1 bounds (captures cross-neighbor degree coupling too!)
        # Lower bound: Z_{u,h} >= sum_v (T1_pos[v,h]*P_lo[u,v](delta) + T1_neg[v,h]*P_hi[u,v](delta)) + const_bias
        L1_c0 = torch.matmul(geom["p_lo_c0"], T1_pos) + torch.matmul(geom["p_hi_c0"], T1_neg) + const_bias
        U1_c0 = torch.matmul(geom["p_hi_c0"], T1_pos) + torch.matmul(geom["p_lo_c0"], T1_neg) + const_bias

        is_free = geom["is_free"]
        if is_free.any():
            # Sparse 2-endpoint active-node Layer-1 bound kernel (100% mathematically identical to dense GEMM,
            # exploits that each candidate edge e=(eu,ev) touches ONLY 2 endpoints & 2L node-clf only reads 1-hop active_u!):
            deg_self_L = torch.matmul(geom["p_lo_sx"], T1_pos) + torch.matmul(geom["p_hi_sx"], T1_neg)
            deg_self_U = torch.matmul(geom["p_hi_sx"], T1_pos) + torch.matmul(geom["p_lo_sx"], T1_neg)

            eu = batch.cand_u  # [B, M]
            ev = batch.cand_v  # [B, M]
            s_masked = torch.where(is_free, geom["s_act"], torch.zeros_like(geom["s_act"]))  # [B, M]
            Tv_pos = T1_pos[b_idx, ev]  # [B, M, H]
            Tv_neg = T1_neg[b_idx, ev]
            Tu_pos = T1_pos[b_idx, eu]
            Tu_neg = T1_neg[b_idx, eu]

            plo_uv = geom["p_lo_e"][b_idx, eu, ev].unsqueeze(2)
            phi_uv = geom["p_hi_e"][b_idx, eu, ev].unsqueeze(2)
            plo_vu = geom["p_lo_e"][b_idx, ev, eu].unsqueeze(2)
            phi_vu = geom["p_hi_e"][b_idx, ev, eu].unsqueeze(2)
            mask_f = is_free.unsqueeze(2)
            dL_uv = torch.where(mask_f, plo_uv * Tv_pos + phi_uv * Tv_neg, torch.zeros_like(Tv_pos))
            dU_uv = torch.where(mask_f, phi_uv * Tv_pos + plo_uv * Tv_neg, torch.zeros_like(Tv_pos))
            dL_vu = torch.where(mask_f, plo_vu * Tu_pos + phi_vu * Tu_neg, torch.zeros_like(Tu_pos))
            dU_vu = torch.where(mask_f, phi_vu * Tu_pos + plo_vu * Tu_neg, torch.zeros_like(Tu_pos))

            # Select active (b, u) rows: for 2L node classification, Z2[v0] ONLY reads H1[u] where P_U[v0,u]>0 or u==v0!
            nm_bool = batch.node_mask > 0.5
            if (w.task_type == "node") and (w.W3 is None):
                b_ar = torch.arange(B, device=device)
                active_u = (geom["P_U"][b_ar, batch.target_node] > 0.0) & nm_bool
                active_u[b_ar, batch.target_node] = True
            else:
                active_u = nm_bool

            au_b, au_u = active_u.nonzero(as_tuple=True)
            K_act = int(au_b.numel())
            if K_act > 0:
                L1 = L1_c0.clone()
                U1 = U1_c0.clone()
                # Chunk along K_act to guarantee bounded peak VRAM (< 1.5 GiB even at M=500 in FP64!)
                elem_lim = 12_000_000 if outward_fp64 else 28_000_000
                k_chunk = max(64, elem_lim // max(M * H, 1))
                is_gcn = (w.arch == "gcn")
                for ks in range(0, K_act, k_chunk):
                    ke = min(K_act, ks + k_chunk)
                    kb = au_b[ks:ke]
                    ku = au_u[ks:ke]
                    eu_k = eu[kb]  # [Kc, M]
                    ev_k = ev[kb]  # [Kc, M]
                    s_k = s_masked[kb]  # [Kc, M]
                    is_f_k = is_free[kb]  # [Kc, M]
                    ku_col = ku.unsqueeze(1)
                    hit_u = (eu_k == ku_col) & is_f_k
                    hit_v = (ev_k == ku_col) & is_f_k
                    s_self = torch.where(hit_u | hit_v, s_k, torch.zeros_like(s_k))  # [Kc, M]

                    # 1) Self-degree contribution
                    gL_k = deg_self_L[kb, ku].unsqueeze(1) * s_self.unsqueeze(2)  # [Kc, M, H]
                    gU_k = deg_self_U[kb, ku].unsqueeze(1) * s_self.unsqueeze(2)

                    # 2) Neighbor-degree contribution (GCN only): exact 2-endpoint sparse gather (replaces O(N^2 H M) GEMM!)
                    if is_gcn:
                        plo_sy_row = geom["p_lo_sy"][kb, ku]  # [Kc, N]
                        phi_sy_row = geom["p_hi_sy"][kb, ku]  # [Kc, N]
                        plo_eu = (plo_sy_row.gather(1, eu_k) * s_k).unsqueeze(2)  # [Kc, M, 1]
                        plo_ev = (plo_sy_row.gather(1, ev_k) * s_k).unsqueeze(2)
                        phi_eu = (phi_sy_row.gather(1, eu_k) * s_k).unsqueeze(2)
                        phi_ev = (phi_sy_row.gather(1, ev_k) * s_k).unsqueeze(2)
                        gL_k = (
                            gL_k
                            + plo_eu * Tu_pos[kb] + phi_eu * Tu_neg[kb]
                            + plo_ev * Tv_pos[kb] + phi_ev * Tv_neg[kb]
                        )
                        gU_k = (
                            gU_k
                            + phi_eu * Tu_pos[kb] + plo_eu * Tu_neg[kb]
                            + phi_ev * Tv_pos[kb] + plo_ev * Tv_neg[kb]
                        )

                    # 3) Direct free-edge contribution
                    hu_f = hit_u.to(dtype).unsqueeze(2)
                    hv_f = hit_v.to(dtype).unsqueeze(2)
                    gL_k = gL_k + hu_f * dL_uv[kb] + hv_f * dL_vu[kb]
                    gU_k = gU_k + hu_f * dU_uv[kb] + hv_f * dU_vu[kb]

                    # Knapsack over M for [Kc, H, M]
                    gL_hm = gL_k.transpose(1, 2).contiguous()
                    gU_hm = gU_k.transpose(1, 2).contiguous()
                    Q_k = Q_rem[kb]
                    L1[kb, ku] = L1_c0[kb, ku] + _knapsack_min_sum(gL_hm, is_f_k, Q_k, box_only=box_only)
                    U1[kb, ku] = U1_c0[kb, ku] - _knapsack_min_sum(-gU_hm, is_f_k, Q_k, box_only=box_only)
            else:
                L1 = L1_c0
                U1 = U1_c0
        else:
            L1 = L1_c0
            U1 = U1_c0

    if outward_fp64:
        # Rigorous FP64 outward rounding inflation for Layer-1 pre-activation bounds
        P_abs = geom["P_U"].abs()
        err_prop = torch.matmul(P_abs, err_T1) + (N + M + 8) * _FP64_SAFETY * (
            torch.matmul(P_abs, T1.abs()) + R1.abs() + w.b1.abs().view(1, 1, H) + 1.0
        )
        err_total = err_prop + err_R1 + 1e-13
        L1 = L1 - err_total
        U1 = U1 + err_total

    # Guard against tiny numerical inversion
    U1 = torch.maximum(U1, L1)
    # Zero out padded nodes
    nm = batch.node_mask.unsqueeze(2)
    L1 = L1 * nm
    U1 = U1 * nm
    return L1, U1, T1, R1


def _compute_layer2_preact_ibp(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    H1_L: torch.Tensor,  # [B, N, H] >= 0
    H1_U: torch.Tensor,  # [B, N, H] >= 0
    Q_rem: torch.Tensor,
    box_only: bool = False,
    outward_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute decoupled IBP-Knapsack bounds [L2, U2] on Z^{(2)} [B, N, H2]
    (used for relu_after_conv2 intermediate bounds AND for Veto-1b IBP-EdgeBaB-GPU).
    """
    device = batch.X.device
    dtype = batch.X.dtype
    B, N, M = batch.B, batch.N, batch.M
    H2 = w.W2.size(0)
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, M)

    # First bound M2 = P * H1 in [M2_L, M2_U] (since H1 >= 0, P_L <= P <= P_U):
    P_L = geom["P_L"].clone()
    P_U = geom["P_U"].clone()
    if w.arch == "gin":
        diag_idx = torch.arange(N, device=device)
        P_L[:, diag_idx, diag_idx] = 1.0 + w.eps2
        P_U[:, diag_idx, diag_idx] = 1.0 + w.eps2

    is_free_mat = geom["is_free_mat"]
    P_L_fix = torch.where(is_free_mat, torch.zeros_like(P_L), P_L)
    P_U_fix = torch.where(is_free_mat, torch.zeros_like(P_U), P_U)

    # Note: for GIN, diag 1+eps2 could be negative if eps2 < -1 (rare), handle general sign!
    M2_L = torch.matmul(torch.clamp(P_L_fix, min=0.0), H1_L) + torch.matmul(torch.clamp(P_L_fix, max=0.0), H1_U)
    M2_U = torch.matmul(torch.clamp(P_U_fix, min=0.0), H1_U) + torch.matmul(torch.clamp(P_U_fix, max=0.0), H1_L)

    is_free = geom["is_free"]
    if is_free.any():
        # Free edges have P in [wL, wU] * a'_e >= 0 and H1 >= 0!
        p_lo_c0_f = torch.where(is_free_mat, geom["p_lo_c0"], torch.zeros_like(P_L))
        p_hi_c0_f = torch.where(is_free_mat, geom["p_hi_c0"], torch.zeros_like(P_U))
        M2_L = M2_L + torch.matmul(p_lo_c0_f, H1_L)
        M2_U = M2_U + torch.matmul(p_hi_c0_f, H1_U)

        eu = batch.cand_u
        ev = batch.cand_v
        m_idx = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
        H = H1_L.size(2)
        gL_all = torch.zeros((B, N, M, H), dtype=dtype, device=device)
        gU_all = torch.zeros((B, N, M, H), dtype=dtype, device=device)
        mask_f = is_free.unsqueeze(2)

        # Lower coeff: if s_act > 0 (add), adds wL * H1_L; if s_act < 0 (del), removes at most wU * H1_U!
        plo_uv = geom["p_lo_e"][b_idx, eu, ev].unsqueeze(2)
        phi_uv = geom["p_hi_e"][b_idx, eu, ev].unsqueeze(2)
        plo_vu = geom["p_lo_e"][b_idx, ev, eu].unsqueeze(2)
        phi_vu = geom["p_hi_e"][b_idx, ev, eu].unsqueeze(2)
        is_add = (geom["s_act"] > 0.5).unsqueeze(2)

        # Careful: p_lo_e = wL * s_act, p_hi_e = wU * s_act.
        # When s_act = +1: p_lo_e = +wL, p_hi_e = +wU.
        #   Lower delta contribution is +wL * H1_L = plo * H1_L.
        #   Upper delta contribution is +wU * H1_U = phi * H1_U.
        # When s_act = -1: p_lo_e = -wL, p_hi_e = -wU (note: -wU <= -wL!).
        #   In a_base=1, we added wL*H1_L to M2_L, and removing edge sets contribution to 0!
        #   Wait: if we remove edge (delta=1), actual P*H1 drops from [wL*H1_L, wU*H1_U] to 0!
        #   So lower bound drops by wL*H1_L (giving 0!), and upper bound drops by wU*H1_U (giving 0!)!
        #   WAIT: check! For any h in [H1_L, H1_U], w in [wL, wU], a' = 1 - delta:
        #     a' * w * h >= wL * H1_L * (1 - delta) = wL*H1_L + (-wL*H1_L)*delta = p_lo_c0*H1_L + p_lo_e*H1_L*delta!
        #     a' * w * h <= wU * H1_U * (1 - delta) = wU*H1_U + (-wU*H1_U)*delta = p_hi_c0*H1_U + p_hi_e*H1_U*delta!
        #   YES!! Because H1_L >= 0, H1_U >= 0, wL >= 0, wU >= 0, both are EXACT at delta=0 and delta=1!
        dL_uv = torch.where(mask_f, plo_uv * H1_L[b_idx, ev], torch.zeros_like(H1_L[b_idx, ev]))
        dU_uv = torch.where(mask_f, phi_uv * H1_U[b_idx, ev], torch.zeros_like(H1_U[b_idx, ev]))
        dL_vu = torch.where(mask_f, plo_vu * H1_L[b_idx, eu], torch.zeros_like(H1_L[b_idx, eu]))
        dU_vu = torch.where(mask_f, phi_vu * H1_U[b_idx, eu], torch.zeros_like(H1_U[b_idx, eu]))

        gL_all[b_idx, eu, m_idx] = dL_uv
        gL_all[b_idx, ev, m_idx] = dL_vu
        gU_all[b_idx, eu, m_idx] = dU_uv
        gU_all[b_idx, ev, m_idx] = dU_vu

        gL_flat = gL_all.permute(0, 1, 3, 2).reshape(B, N * H, M)
        gU_flat = gU_all.permute(0, 1, 3, 2).reshape(B, N * H, M)
        M2_L = M2_L + _knapsack_min_sum(gL_flat, is_free, Q_rem, box_only=box_only).view(B, N, H)
        M2_U = M2_U - _knapsack_min_sum(-gU_flat, is_free, Q_rem, box_only=box_only).view(B, N, H)

    W2_pos = torch.clamp(w.W2, min=0.0)
    W2_neg = torch.clamp(w.W2, max=0.0)
    L2 = torch.matmul(M2_L, W2_pos.t()) + torch.matmul(M2_U, W2_neg.t()) + w.b2.view(1, 1, H2)
    U2 = torch.matmul(M2_U, W2_pos.t()) + torch.matmul(M2_L, W2_neg.t()) + w.b2.view(1, 1, H2)

    if w.arch == "sage" and w.W2_root is not None:
        Wr_pos = torch.clamp(w.W2_root, min=0.0)
        Wr_neg = torch.clamp(w.W2_root, max=0.0)
        L2 = L2 + torch.matmul(H1_L, Wr_pos.t()) + torch.matmul(H1_U, Wr_neg.t())
        U2 = U2 + torch.matmul(H1_U, Wr_pos.t()) + torch.matmul(H1_L, Wr_neg.t())

    if outward_fp64:
        H_in = H1_L.size(2)
        err2 = (N + H_in + M + 8) * _FP64_SAFETY * (
            torch.matmul(M2_U.abs(), w.W2.abs().t()) + w.b2.abs().view(1, 1, H2) + 1.0
        ) + 1e-13
        L2 = L2 - err2
        U2 = U2 + err2

    U2 = torch.maximum(U2, L2)
    nm = batch.node_mask.unsqueeze(2)
    return L2 * nm, U2 * nm


def init_dual_params(
    batch: BatchedInstances,
    w: ExtractedWeights,
    L1: torch.Tensor,
    U1: torch.Tensor,
    geom: dict[str, torch.Tensor],
    L2: Optional[torch.Tensor] = None,
    U2: Optional[torch.Tensor] = None,
    fixed_mu: Optional[float] = None,
) -> DualParams:
    """Smart initialization of dual parameters (alpha, mu, lam_u, nu)."""
    device = batch.X.device
    dtype = batch.X.dtype
    B, N = batch.B, batch.N
    # Standard CROWN slope heuristic: 1 if U1 > -L1 else 0
    alpha1 = (U1 > -L1).to(dtype)
    alpha2 = None if (L2 is None or U2 is None) else (U2 > -L2).to(dtype)

    if fixed_mu is not None:
        mu_lo = torch.full((B, N, N), float(fixed_mu), dtype=dtype, device=device)
        mu_hi = torch.full((B, N, N), float(fixed_mu), dtype=dtype, device=device)
    else:
        # Tight around unperturbed graph A_base:
        # For free edges with a_base=1: mu_lo=1, mu_hi=0 (tight at P=P_U)
        # For free edges with a_base=0: mu_lo=0, mu_hi=1 (tight at P=0=P_L)
        # For fixed varying-degree edges: midpoint 0.5
        is_free_mat = geom["is_free_mat"]
        a_is_1 = geom["A_base"] > 0.5
        mu_lo = torch.where(is_free_mat, a_is_1.to(dtype), torch.full((B, N, N), 0.5, dtype=dtype, device=device))
        mu_hi = torch.where(is_free_mat, (~a_is_1).to(dtype), torch.full((B, N, N), 0.5, dtype=dtype, device=device))

    lam_u = torch.zeros((B, N), dtype=dtype, device=device)
    nu = torch.zeros((B,), dtype=dtype, device=device)
    return DualParams(alpha1=alpha1, alpha2=alpha2, mu_lo=mu_lo, mu_hi=mu_hi, lam_u=lam_u, nu=nu)


def _accumulate_P_affine(
    omega_pos: torch.Tensor,  # [B, N, N] >= 0 (multiplies P_lo)
    omega_neg: torch.Tensor,  # [B, N, N] <= 0 (multiplies P_hi)
    geom: dict[str, torch.Tensor],
    batch: BatchedInstances,
    const: torch.Tensor,  # [B]
    g_deg: torch.Tensor,  # [B, N]
    g_edge: torch.Tensor,  # [B, M]
    err_acc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Accumulate sum_{u,v} (omega_pos[u,v]*P_lo[u,v](delta) + omega_neg[u,v]*P_hi[u,v](delta))
    into (const, g_deg, g_edge) with optional FP64 outward error tracking.
    """
    B, N, M = batch.B, batch.N, batch.M
    b_idx = torch.arange(B, device=const.device).unsqueeze(1).expand(B, M)

    const = const + (omega_pos * geom["p_lo_c0"] + omega_neg * geom["p_hi_c0"]).sum(dim=(1, 2))
    g_deg = g_deg + (omega_pos * geom["p_lo_sx"] + omega_neg * geom["p_hi_sx"]).sum(dim=2)
    g_deg = g_deg + (omega_pos * geom["p_lo_sy"] + omega_neg * geom["p_hi_sy"]).sum(dim=1)

    # Free edge direct coefficients (both directions (u,v) and (v,u))
    eu = batch.cand_u
    ev = batch.cand_v
    t_uv = omega_pos[b_idx, eu, ev] * geom["p_lo_e"][b_idx, eu, ev] + omega_neg[b_idx, eu, ev] * geom["p_hi_e"][b_idx, eu, ev]
    t_vu = omega_pos[b_idx, ev, eu] * geom["p_lo_e"][b_idx, ev, eu] + omega_neg[b_idx, ev, eu] * geom["p_hi_e"][b_idx, ev, eu]
    g_edge = g_edge + torch.where(geom["is_free"], t_uv + t_vu, torch.zeros_like(t_uv))

    if err_acc is not None:
        mag = (omega_pos.abs() * geom["P_U"].abs() + omega_neg.abs() * geom["P_U"].abs()).sum(dim=(1, 2))
        err_acc = err_acc + (N * N + M + 8) * _FP64_SAFETY * (mag + 1.0)

    return const, g_deg, g_edge, err_acc


def _propagate_graphconv_backward(
    C_Z_out: torch.Tensor,  # [B, N, H_out]
    W_layer: torch.Tensor,  # [H_out, H_in]
    b_layer: torch.Tensor,  # [H_out]
    W_root: Optional[torch.Tensor],
    eps_layer: float,
    H_prev_L: torch.Tensor,  # [B, N, H_in] >= 0
    H_prev_U: torch.Tensor,  # [B, N, H_in] >= 0
    mu_lo: torch.Tensor,  # [B, N, N] in [0, 1]
    mu_hi: torch.Tensor,  # [B, N, N] in [0, 1]
    geom: dict[str, torch.Tensor],
    batch: BatchedInstances,
    arch: str,
    eps1_base: float,
    const: torch.Tensor,
    g_deg: torch.Tensor,
    g_edge: torch.Tensor,
    err_acc: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Propagate linear lower-bound coefficients backward across one GraphConv layer (l >= 2)."""
    device = C_Z_out.device
    dtype = C_Z_out.dtype
    B, N = batch.B, batch.N
    H_out, H_in = W_layer.shape

    const = const + (C_Z_out * b_layer.view(1, 1, H_out)).sum(dim=(1, 2))
    C_msg = torch.matmul(C_Z_out, W_layer)  # [B, N, H_in]
    C_H_prev = (
        torch.matmul(C_Z_out, W_root)
        if (arch == "sage" and W_root is not None)
        else torch.zeros((B, N, H_in), dtype=dtype, device=device)
    )
    if err_acc is not None:
        err_Cmsg = (H_out + 4) * _FP64_SAFETY * torch.matmul(C_Z_out.abs(), W_layer.abs())
        err_acc = err_acc + (H_out + 4) * _FP64_SAFETY * (C_Z_out.abs() * b_layer.abs().view(1, 1, H_out)).sum(dim=(1, 2))
    else:
        err_Cmsg = None

    P_Ll = geom["P_L"]
    P_Ul = geom["P_U"]
    if arch == "gin" and abs(eps_layer - eps1_base) > 0.0:
        P_Ll = P_Ll.clone()
        P_Ul = P_Ul.clone()
        diag_idx = torch.arange(N, device=device)
        P_Ll[:, diag_idx, diag_idx] = 1.0 + eps_layer
        P_Ul[:, diag_idx, diag_idx] = 1.0 + eps_layer

    varying = (P_Ul - P_Ll) > 1e-12
    P_const = torch.where(varying, torch.zeros_like(P_Ll), P_Ll)
    C_H_prev = C_H_prev + torch.matmul(P_const.transpose(1, 2), C_msg)
    if err_acc is not None:
        err_acc = err_acc + (N * H_in + 8) * _FP64_SAFETY * (
            torch.matmul(P_const.abs().transpose(1, 2), C_msg.abs()) * H_prev_U
            + torch.matmul(P_const.abs().transpose(1, 2), err_Cmsg) * H_prev_U
        ).sum(dim=(1, 2))

    if varying.any():
        PL_v = torch.where(varying, P_Ll, torch.zeros_like(P_Ll))
        PU_v = torch.where(varying, P_Ul, torch.zeros_like(P_Ul))
        v_mask = varying.to(dtype)

        c_pos = torch.clamp(C_msg, min=0.0)
        om_mlo = (1.0 - mu_lo) * v_mask
        mlo = mu_lo * v_mask
        kappa_h_pos = om_mlo * PL_v + mlo * PU_v
        C_H_prev = C_H_prev + torch.matmul(kappa_h_pos.transpose(1, 2), c_pos)
        cL_pos = torch.matmul(c_pos, H_prev_L.transpose(1, 2))
        cU_pos = torch.matmul(c_pos, H_prev_U.transpose(1, 2))
        omega_pos = om_mlo * cL_pos + mlo * cU_pos
        const = const - (om_mlo * PL_v * cL_pos + mlo * PU_v * cU_pos).sum(dim=(1, 2))

        c_neg = torch.clamp(C_msg, max=0.0)
        om_mhi = (1.0 - mu_hi) * v_mask
        mhi = mu_hi * v_mask
        kappa_h_neg = om_mhi * PU_v + mhi * PL_v
        C_H_prev = C_H_prev + torch.matmul(kappa_h_neg.transpose(1, 2), c_neg)
        cL_neg = torch.matmul(c_neg, H_prev_L.transpose(1, 2))
        cU_neg = torch.matmul(c_neg, H_prev_U.transpose(1, 2))
        omega_neg = om_mhi * cL_neg + mhi * cU_neg
        const = const - (om_mhi * PU_v * cL_neg + mhi * PL_v * cU_neg).sum(dim=(1, 2))

        const, g_deg, g_edge, err_acc = _accumulate_P_affine(
            omega_pos, omega_neg, geom, batch, const, g_deg, g_edge, err_acc
        )
        if err_acc is not None:
            mcc_mag = (PU_v * (cU_pos.abs() + cU_neg.abs())).sum(dim=(1, 2))
            err_from_cmsg = (PU_v * torch.matmul(err_Cmsg, H_prev_U.transpose(1, 2))).sum(dim=(1, 2))
            err_acc = err_acc + (N * H_in + 16) * _FP64_SAFETY * (mcc_mag + 1.0) + err_from_cmsg

    return C_H_prev, const, g_deg, g_edge, err_acc


def _propagate_relu_backward(
    C_H: torch.Tensor,
    L: torch.Tensor,
    U: torch.Tensor,
    alpha: torch.Tensor,
    const: torch.Tensor,
    err_acc: Optional[torch.Tensor],
    outward_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    active = L >= 0.0
    inactive = U <= 0.0
    cross = (~active) & (~inactive)
    denom = (U - L).clamp(min=1e-12)
    slope = torch.where(cross, U / denom, torch.zeros_like(U))
    intercept_pad = (8.0 * _FP64_SAFETY * (U.abs() + L.abs() + 1.0)) if outward_fp64 else 0.0
    ch_pos = torch.clamp(C_H, min=0.0)
    ch_neg = torch.clamp(C_H, max=0.0)
    C_Z = torch.where(active, C_H, torch.zeros_like(C_H))
    C_Z = torch.where(cross, ch_pos * alpha + ch_neg * slope, C_Z)
    const = const + torch.where(cross, ch_neg * (-slope * L + intercept_pad), torch.zeros_like(C_H)).sum(dim=(1, 2))
    if err_acc is not None:
        N, H = L.size(1), L.size(2)
        err_acc = err_acc + (N * H + 8) * _FP64_SAFETY * (C_H.abs() * (U.abs() + L.abs() + 1.0)).sum(dim=(1, 2))
    return C_Z, const, err_acc


def _compute_layer2_preact_crown(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    L1: torch.Tensor,
    U1: torch.Tensor,
    T1: torch.Tensor,
    R1: torch.Tensor,
    Q_rem: torch.Tensor,
    q_rem: torch.Tensor,
    box_only: bool = False,
    outward_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CROWN-tight Layer-2 pre-activation bounds [L2, U2] (P0-3 mitigation for 3-layer GNNs),
    intersected with decoupled IBP bounds so guaranteed >= IBP tightness and 100% sound!
    """
    H1_L = torch.clamp(L1, min=0.0)
    H1_U = torch.clamp(U1, min=0.0)
    L2_ibp, U2_ibp = _compute_layer2_preact_ibp(
        batch, w, geom, H1_L, H1_U, Q_rem, box_only=box_only, outward_fp64=outward_fp64
    )
    device = batch.X.device
    dtype = batch.X.dtype
    B, N, M = batch.B, batch.N, batch.M
    H2 = w.W2.size(0)
    L2_out = L2_ibp.clone()
    U2_out = U2_ibp.clone()

    # Smart fixed dual initialization for Layer-2 CROWN pre-activation pass
    alpha1 = (U1 > -L1).to(dtype)
    is_free_mat = geom["is_free_mat"]
    a_is_1 = geom["A_base"] > 0.5
    mu_lo = torch.where(is_free_mat, a_is_1.to(dtype), torch.full((B, N, N), 0.5, dtype=dtype, device=device))
    mu_hi = torch.where(is_free_mat, (~a_is_1).to(dtype), torch.full((B, N, N), 0.5, dtype=dtype, device=device))

    # For each sample b in batch, compute tight CROWN lower & upper bounds for all crossing (u, j)
    # in vectorized chunks of specs (size 128) using exact same backward GraphConv2 -> ReLU1 -> GraphConv1!
    spec_chunk = 128
    for b in range(B):
        cross_mask = (L2_ibp[b] < 0.0) & (U2_ibp[b] > 0.0) & (batch.node_mask[b].unsqueeze(1) > 0.5)
        coords = cross_mask.nonzero(as_tuple=False)  # [K, 2] -> (u, j)
        K = coords.size(0)
        if K == 0:
            continue
        b_single = batch.gather(torch.tensor([b], dtype=torch.long, device=device))
        geom_single = {k: v[b : b + 1] for k, v in geom.items()}
        L1_s, U1_s, T1_s, R1_s = L1[b : b + 1], U1[b : b + 1], T1[b : b + 1], R1[b : b + 1]
        H1L_s, H1U_s = H1_L[b : b + 1], H1_U[b : b + 1]
        a1_s, mlo_s, mhi_s = alpha1[b : b + 1], mu_lo[b : b + 1], mu_hi[b : b + 1]
        Qr_s = Q_rem[b : b + 1]

        for s in range(0, K, spec_chunk):
            e = min(K, s + spec_chunk)
            c_sub = coords[s:e]  # [kc, 2]
            kc = c_sub.size(0)
            # Stack +e_{u,j} (for lower bound) and -e_{u,j} (for upper bound) -> 2*kc specs!
            S_tot = 2 * kc
            C_Z2 = torch.zeros((S_tot, N, H2), dtype=dtype, device=device)
            ar_k = torch.arange(kc, device=device)
            C_Z2[ar_k, c_sub[:, 0], c_sub[:, 1]] = 1.0
            C_Z2[kc + ar_k, c_sub[:, 0], c_sub[:, 1]] = -1.0

            rep_idx = torch.zeros((S_tot,), dtype=torch.long, device=device)
            b_rep = b_single.gather(rep_idx)
            geom_rep = {k: v.expand(S_tot, *v.shape[1:]) for k, v in geom_single.items()}
            const = torch.zeros((S_tot,), dtype=dtype, device=device)
            g_deg = torch.zeros((S_tot, N), dtype=dtype, device=device)
            g_edge = torch.zeros((S_tot, M), dtype=dtype, device=device)
            err_acc = torch.zeros((S_tot,), dtype=dtype, device=device) if outward_fp64 else None

            C_H1, const, g_deg, g_edge, err_acc = _propagate_graphconv_backward(
                C_Z2, w.W2, w.b2, w.W2_root, w.eps2,
                H1L_s.expand(S_tot, N, -1), H1U_s.expand(S_tot, N, -1),
                mlo_s.expand(S_tot, N, N), mhi_s.expand(S_tot, N, N),
                geom_rep, b_rep, w.arch, w.eps1, const, g_deg, g_edge, err_acc,
            )
            C_Z1, const, err_acc = _propagate_relu_backward(
                C_H1, L1_s.expand(S_tot, N, -1), U1_s.expand(S_tot, N, -1),
                a1_s.expand(S_tot, N, -1), const, err_acc, outward_fp64,
            )
            const = const + (C_Z1 * (R1_s.expand(S_tot, N, -1) + w.b1.view(1, 1, -1))).sum(dim=(1, 2))
            W_L1 = torch.matmul(C_Z1, T1_s.expand(S_tot, N, -1).transpose(1, 2))
            const, g_deg, g_edge, err_acc = _accumulate_P_affine(
                torch.clamp(W_L1, min=0.0), torch.clamp(W_L1, max=0.0),
                geom_rep, b_rep, const, g_deg, g_edge, err_acc,
            )
            if err_acc is not None:
                err_acc = err_acc + (w.W1.size(0) + batch.F_dim + 12) * _FP64_SAFETY * (
                    (C_Z1.abs() * (R1_s.abs().expand(S_tot, N, -1) + w.b1.abs().view(1, 1, -1) + 1.0)).sum(dim=(1, 2))
                    + (geom_rep["P_U"].abs() * torch.matmul(C_Z1.abs(), T1_s.abs().expand(S_tot, N, -1).transpose(1, 2))).sum(dim=(1, 2))
                )
            b2 = torch.arange(S_tot, device=device).unsqueeze(1).expand(S_tot, M)
            deg_c = (g_deg[b2, b_rep.cand_u] + g_deg[b2, b_rep.cand_v]) * geom_rep["s_act"]
            g_tot = torch.where(geom_rep["is_free"], g_edge + deg_c, torch.zeros_like(g_edge))
            knap = _knapsack_min_sum(g_tot, geom_rep["is_free"], Qr_s.expand(S_tot), box_only=box_only)
            lbs = const + knap
            if err_acc is not None:
                lbs = lbs - err_acc - (M + N + 16) * _FP64_SAFETY * (const.abs() + g_tot.abs().sum(dim=1) + 1.0) - 1e-12

            lb_cr = lbs[:kc]
            ub_cr = -lbs[kc:]
            L2_out[b, c_sub[:, 0], c_sub[:, 1]] = torch.maximum(L2_out[b, c_sub[:, 0], c_sub[:, 1]], lb_cr)
            U2_out[b, c_sub[:, 0], c_sub[:, 1]] = torch.minimum(U2_out[b, c_sub[:, 0], c_sub[:, 1]], ub_cr)

    U2_out = torch.maximum(U2_out, L2_out)
    nm = batch.node_mask.unsqueeze(2)
    return L2_out * nm, U2_out * nm


def _edgecrown_backward_pass(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    L1: torch.Tensor,
    U1: torch.Tensor,
    T1: torch.Tensor,
    R1: torch.Tensor,
    L2: Optional[torch.Tensor],
    U2: Optional[torch.Tensor],
    dual: DualParams,
    Q_rem: torch.Tensor,
    q_rem: torch.Tensor,
    box_only: bool = False,
    outward_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single differentiable (or FP64 outward-rounded) EdgeCROWN-Dual backward pass (2L & 3L)."""
    device = batch.X.device
    dtype = batch.X.dtype
    B, N, M = batch.B, batch.N, batch.M
    H = w.W1.size(0)
    H2 = w.W2.size(0)
    b_idx = torch.arange(B, device=device)

    alpha1 = dual.alpha1.clamp(0.0, 1.0)
    mu_lo = dual.mu_lo.clamp(0.0, 1.0)
    mu_hi = dual.mu_hi.clamp(0.0, 1.0)
    lam_u = dual.lam_u.clamp(min=0.0)
    nu = torch.where(geom["strat_mask"], dual.nu, torch.zeros_like(dual.nu))

    err_acc = torch.zeros((B,), dtype=dtype, device=device) if outward_fp64 else None
    const = torch.zeros((B,), dtype=dtype, device=device)
    g_deg = torch.zeros((B, N), dtype=dtype, device=device)
    g_edge = torch.zeros((B, M), dtype=dtype, device=device)

    # 1. Readout -> C_Z_last (Z3 for 3-layer GNN, or Z2 for 2-layer GNN)
    if w.W3 is not None:
        H3 = w.W3.size(0)
        assert L2 is not None and U2 is not None and dual.alpha2 is not None
        if w.task_type == "node":
            C_Z3 = torch.zeros((B, N, H3), dtype=dtype, device=device)
            C_Z3[b_idx, batch.target_node, batch.target_class] = 1.0
            C_Z3[b_idx, batch.target_node, batch.alt_class] = -1.0
        else:
            w_diff = w.W_out[batch.target_class] - w.W_out[batch.alt_class]
            b_diff = w.b_out[batch.target_class] - w.b_out[batch.alt_class]
            const = const + b_diff
            C_Z3 = w_diff.unsqueeze(1) * batch.node_mask.unsqueeze(2)
        H2_L = torch.clamp(L2, min=0.0)
        H2_U = torch.clamp(U2, min=0.0)
        C_H2, const, g_deg, g_edge, err_acc = _propagate_graphconv_backward(
            C_Z3, w.W3, w.b3, w.W3_root, w.eps3, H2_L, H2_U, mu_lo, mu_hi,
            geom, batch, w.arch, w.eps1, const, g_deg, g_edge, err_acc,
        )
        C_Z2, const, err_acc = _propagate_relu_backward(
            C_H2, L2, U2, dual.alpha2.clamp(0.0, 1.0), const, err_acc, outward_fp64
        )
    else:
        if w.task_type == "node":
            C_Z2 = torch.zeros((B, N, H2), dtype=dtype, device=device)
            C_Z2[b_idx, batch.target_node, batch.target_class] = 1.0
            C_Z2[b_idx, batch.target_node, batch.alt_class] = -1.0
        else:
            w_diff = w.W_out[batch.target_class] - w.W_out[batch.alt_class]  # [B, H2]
            b_diff = w.b_out[batch.target_class] - w.b_out[batch.alt_class]  # [B]
            const = const + b_diff
            C_H2 = w_diff.unsqueeze(1) * batch.node_mask.unsqueeze(2)  # [B, N, H2]
            if w.relu_after_conv2:
                assert L2 is not None and U2 is not None and dual.alpha2 is not None
                C_Z2, const, err_acc = _propagate_relu_backward(
                    C_H2, L2, U2, dual.alpha2.clamp(0.0, 1.0), const, err_acc, outward_fp64
                )
            else:
                C_Z2 = C_H2

    # 2. Layer 2 GraphConv -> C_H1
    H1_L = torch.clamp(L1, min=0.0)
    H1_U = torch.clamp(U1, min=0.0)
    C_H1, const, g_deg, g_edge, err_acc = _propagate_graphconv_backward(
        C_Z2, w.W2, w.b2, w.W2_root, w.eps2, H1_L, H1_U, mu_lo, mu_hi,
        geom, batch, w.arch, w.eps1, const, g_deg, g_edge, err_acc,
    )

    # 3. ReLU 1 -> C_Z1
    C_Z1, const, err_acc = _propagate_relu_backward(
        C_H1, L1, U1, alpha1, const, err_acc, outward_fp64
    )

    # 4. Layer 1 GraphConv: Z1 = P * T1 + R1 + b1 (T1, R1 are CONSTANTS!)
    const = const + (C_Z1 * (R1 + w.b1.view(1, 1, H))).sum(dim=(1, 2))
    W_L1 = torch.matmul(C_Z1, T1.transpose(1, 2))  # [B, N, N]
    omega1_pos = torch.clamp(W_L1, min=0.0)
    omega1_neg = torch.clamp(W_L1, max=0.0)

    const, g_deg, g_edge, err_acc = _accumulate_P_affine(
        omega1_pos, omega1_neg, geom, batch, const, g_deg, g_edge, err_acc
    )
    if err_acc is not None:
        err_L1 = (H + batch.F_dim + 12) * _FP64_SAFETY * (
            (C_Z1.abs() * (R1.abs() + w.b1.abs().view(1, 1, H) + 1.0)).sum(dim=(1, 2))
            + (geom["P_U"].abs() * torch.matmul(C_Z1.abs(), T1.abs().transpose(1, 2))).sum(dim=(1, 2))
        )
        err_acc = err_acc + err_L1

    # 5. Fold node-degree duals g_deg onto free candidate edges e=(u,v) -> SHARED cross-layer g_total!
    b2 = b_idx.unsqueeze(1).expand(B, M)
    eu = batch.cand_u
    ev = batch.cand_v
    deg_contrib = (g_deg[b2, eu] + g_deg[b2, ev]) * geom["s_act"]
    g_total = torch.where(geom["is_free"], g_edge + deg_contrib, torch.zeros_like(g_edge))

    # 6. Closed-form 0-1 knapsack Lagrangian dual over Q_rem, local q_rem, and target-degree equality!
    if box_only:
        knap = _knapsack_min_sum(g_total, geom["is_free"], Q_rem, box_only=True)
        lb = const + knap
    else:
        # Local node multipliers lam_u >= 0 and stratum multiplier nu
        touches_v0 = ((eu == batch.target_node.unsqueeze(1)) | (ev == batch.target_node.unsqueeze(1))) & geom["strat_mask"].unsqueeze(1)
        nu_term = torch.where(touches_v0, nu.unsqueeze(1) * geom["s_act"], torch.zeros_like(g_total))
        g_eff = torch.where(
            geom["is_free"],
            g_total + lam_u[b2, eu] + lam_u[b2, ev] + nu_term,
            torch.zeros_like(g_total),
        )
        knap = _knapsack_min_sum(g_eff, geom["is_free"], Q_rem, box_only=False)
        lam_penalty = (lam_u * q_rem.clamp(min=0).to(dtype)).sum(dim=1)
        nu_penalty = nu * geom["delta_star_v0"]
        lb = const - lam_penalty - nu_penalty + knap

    if err_acc is not None:
        final_mag = const.abs() + g_total.abs().sum(dim=1) + (lam_u * q_rem.clamp(min=0).to(dtype)).sum(dim=1) + (nu * geom["delta_star_v0"]).abs() + 1.0
        err_acc = err_acc + (M + N + 16) * _FP64_SAFETY * final_mag + 1e-12
        lb = lb - err_acc

    return lb, g_total


def evaluate_bounds_batch(
    batch: BatchedInstances,
    weights: ExtractedWeights,
    edge_state: torch.Tensor,  # [B, M] uint8
    Q_rem: torch.Tensor,  # [B] long
    q_rem: torch.Tensor,  # [B, N] long
    target_deg_exact: torch.Tensor,  # [B] long (-1 if unstratified)
    mode: str = "edgecrown",  # "edgecrown", "ibp_knapsack", "box_lirpa"
    opt_steps: int = 0,
    opt_lr: float = 0.25,
    fixed_mu: Optional[float] = None,
    warm_dual: Optional[DualParams] = None,
    use_l2_crown: bool = True,
) -> BoundOutput:
    """Evaluate batched lower bounds in strict torch.float32 (allow_tf32=False)."""
    device = batch.X.device
    dtype = torch.float32
    w = weights.to(device=device, dtype=dtype)

    geom = _build_domain_geometry(
        batch, edge_state, Q_rem, q_rem, target_deg_exact,
        arch=w.arch, eps1=w.eps1, eps2=w.eps2, dtype=dtype, outward_fp64=False,
    )

    if mode == "ibp_knapsack":
        L1, U1, _T1, _R1 = _compute_layer1_preact_bounds(
            batch, w, geom, Q_rem, box_only=False, ibp_mode=True, outward_fp64=False
        )
        H1_L = torch.clamp(L1, min=0.0)
        H1_U = torch.clamp(U1, min=0.0)
        L2, U2 = _compute_layer2_preact_ibp(batch, w, geom, H1_L, H1_U, Q_rem, box_only=False, outward_fp64=False)
        b_idx = torch.arange(batch.B, device=device)
        if w.W3 is not None:
            w3_as_2 = ExtractedWeights(
                arch=w.arch, task_type=w.task_type, W1=w.W1, b1=w.b1,
                W2=w.W3, b2=w.b3, W2_root=w.W3_root, eps1=w.eps1, eps2=w.eps3,
            )
            L_last, U_last = _compute_layer2_preact_ibp(
                batch, w3_as_2, geom, torch.clamp(L2, min=0.0), torch.clamp(U2, min=0.0),
                Q_rem, box_only=False, outward_fp64=False,
            )
        else:
            L_last, U_last = L2, U2
        if w.task_type == "node":
            lb = L_last[b_idx, batch.target_node, batch.target_class] - U_last[b_idx, batch.target_node, batch.alt_class]
        else:
            H_oL = torch.clamp(L_last, min=0.0) if (w.relu_after_conv2 and w.W3 is None) else L_last
            H_oU = torch.clamp(U_last, min=0.0) if (w.relu_after_conv2 and w.W3 is None) else U_last
            w_diff = w.W_out[batch.target_class] - w.W_out[batch.alt_class]  # [B, H2]
            b_diff = w.b_out[batch.target_class] - w.b_out[batch.alt_class]  # [B]
            wd_pos = torch.clamp(w_diff, min=0.0).unsqueeze(1)
            wd_neg = torch.clamp(w_diff, max=0.0).unsqueeze(1)
            lb = (wd_pos * H_oL + wd_neg * H_oU).sum(dim=(1, 2)) + b_diff

        # Estimate simple edge sensitivity for IBP-EdgeBaB branching (impact on Layer-1 width)
        eu, ev = batch.cand_u, batch.cand_v
        b2 = b_idx.unsqueeze(1).expand(batch.B, batch.M)
        node_width = (U1 - L1).sum(dim=2)  # [B, N]
        g_sens = -torch.where(geom["is_free"], node_width[b2, eu] + node_width[b2, ev], torch.zeros((batch.B, batch.M), dtype=dtype, device=device))
        dummy_dual = init_dual_params(batch, w, L1, U1, geom, L2, U2, fixed_mu=fixed_mu)
        lb = torch.where(geom["infeasible"], torch.full_like(lb, 1e9), lb)
        return BoundOutput(lb=lb, g_edge=g_sens, infeasible=geom["infeasible"], dual=dummy_dual, contracted_state=geom["c_state"])

    box_only = (mode == "box_lirpa")
    L1, U1, T1, R1 = _compute_layer1_preact_bounds(
        batch, w, geom, Q_rem, box_only=box_only, ibp_mode=False, outward_fp64=False
    )
    L2 = U2 = None
    if (w.W3 is not None) or (w.task_type == "graph" and w.relu_after_conv2):
        if use_l2_crown:
            L2, U2 = _compute_layer2_preact_crown(
                batch, w, geom, L1, U1, T1, R1, Q_rem, q_rem,
                box_only=box_only, outward_fp64=False,
            )
        else:
            L2, U2 = _compute_layer2_preact_ibp(
                batch, w, geom, torch.clamp(L1, min=0.0), torch.clamp(U1, min=0.0),
                Q_rem, box_only=box_only, outward_fp64=False,
            )

    if warm_dual is not None and fixed_mu is None:
        dual = warm_dual.detach_clone()
    else:
        dual = init_dual_params(batch, w, L1, U1, geom, L2, U2, fixed_mu=fixed_mu)

    if opt_steps <= 0:
        with torch.no_grad():
            lb, g_edge = _edgecrown_backward_pass(
                batch, w, geom, L1, U1, T1, R1, L2, U2, dual, Q_rem, q_rem,
                box_only=box_only, outward_fp64=False,
            )
    else:
        lb, g_edge, dual = _dispatch_dual_opt(
            batch, w, geom, L1, U1, T1, R1, L2, U2, dual, Q_rem, q_rem,
            opt_steps=opt_steps, opt_lr=opt_lr, fixed_mu=fixed_mu, box_only=box_only,
        )

    lb = torch.where(geom["infeasible"], torch.full_like(lb, 1e9), lb)
    return BoundOutput(
        lb=lb,
        g_edge=g_edge,
        infeasible=geom["infeasible"],
        dual=dual,
        contracted_state=geom["c_state"],
    )


@torch.no_grad()
def _optimize_dual_analytic_2l(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    L1: torch.Tensor,
    U1: torch.Tensor,
    T1: torch.Tensor,
    R1: torch.Tensor,
    dual: DualParams,
    Q_rem: torch.Tensor,
    q_rem: torch.Tensor,
    opt_steps: int,
    opt_lr: float,
    fixed_mu: Optional[float],
    box_only: bool,
) -> tuple[torch.Tensor, torch.Tensor, DualParams]:
    """Zero-autograd, zero-host-sync exact Danskin analytic subgradient dual ascent
    for 2-layer GNNs (GCN / GraphSAGE-Mean / GIN). Runs identically on GPU & CPU16.
    """
    device = batch.X.device
    dtype = batch.X.dtype
    B, N, M = batch.B, batch.N, batch.M
    H = w.W1.size(0)
    H2 = w.W2.size(0)
    b_idx = torch.arange(B, device=device)
    b2 = b_idx.unsqueeze(1).expand(B, M)
    eu = batch.cand_u
    ev = batch.cand_v
    is_free = geom["is_free"]
    s_act = geom["s_act"]
    strat_mask = geom["strat_mask"]
    delta_star_v0 = geom["delta_star_v0"]
    q_rem_f = q_rem.clamp(min=0).to(dtype)
    q_max_hint = int(Q_rem.clamp(min=0, max=M).max().item()) if B > 0 else 0

    # --- Precompute ALL step-invariant Layer-2 & ReLU-1 tensors ONCE ---
    const_base = torch.zeros((B,), dtype=dtype, device=device)
    if w.task_type == "node":
        C_Z2 = torch.zeros((B, N, H2), dtype=dtype, device=device)
        C_Z2[b_idx, batch.target_node, batch.target_class] = 1.0
        C_Z2[b_idx, batch.target_node, batch.alt_class] = -1.0
    else:
        w_diff = w.W_out[batch.target_class] - w.W_out[batch.alt_class]
        const_base = const_base + (w.b_out[batch.target_class] - w.b_out[batch.alt_class])
        C_Z2 = w_diff.unsqueeze(1) * batch.node_mask.unsqueeze(2)

    const_base = const_base + (C_Z2 * w.b2.view(1, 1, H2)).sum(dim=(1, 2))
    C_msg = torch.matmul(C_Z2, w.W2)  # [B, N, H]
    C_H1_base = (
        torch.matmul(C_Z2, w.W2_root)
        if (w.arch == "sage" and w.W2_root is not None)
        else torch.zeros((B, N, H), dtype=dtype, device=device)
    )

    P_L2 = geom["P_L"]
    P_U2 = geom["P_U"]
    if w.arch == "gin" and abs(w.eps2 - w.eps1) > 0.0:
        P_L2 = P_L2.clone()
        P_U2 = P_U2.clone()
        d_i = torch.arange(N, device=device)
        P_L2[:, d_i, d_i] = 1.0 + w.eps2
        P_U2[:, d_i, d_i] = 1.0 + w.eps2

    varying = (P_U2 - P_L2) > 1e-12
    has_var = bool(varying.any().item())
    P_const = torch.where(varying, torch.zeros_like(P_L2), P_L2)
    C_H1_base = C_H1_base + torch.matmul(P_const.transpose(1, 2), C_msg)

    H1_L = torch.clamp(L1, min=0.0)
    H1_U = torch.clamp(U1, min=0.0)
    if has_var:
        PL_v = torch.where(varying, P_L2, torch.zeros_like(P_L2))
        PU_v = torch.where(varying, P_U2, torch.zeros_like(P_U2))
        v_mask = varying.to(dtype)
        c_pos = torch.clamp(C_msg, min=0.0)
        c_neg = torch.clamp(C_msg, max=0.0)
        cL_pos = torch.matmul(c_pos, H1_L.transpose(1, 2))
        cU_pos = torch.matmul(c_pos, H1_U.transpose(1, 2))
        cL_neg = torch.matmul(c_neg, H1_L.transpose(1, 2))
        cU_neg = torch.matmul(c_neg, H1_U.transpose(1, 2))
        dP_v = PU_v - PL_v
        dc_pos = cU_pos - cL_pos
        dc_neg = cU_neg - cL_neg
        dPc_pos = PU_v * cU_pos - PL_v * cL_pos
        dPc_neg = PL_v * cU_neg - PU_v * cL_neg
    else:
        PL_v = PU_v = v_mask = c_pos = c_neg = cL_pos = cU_pos = cL_neg = cU_neg = None
        dP_v = dc_pos = dc_neg = dPc_pos = dPc_neg = None

    active1 = L1 >= 0.0
    inactive1 = U1 <= 0.0
    cross1 = (~active1) & (~inactive1)
    slope1 = torch.where(cross1, U1 / (U1 - L1).clamp(min=1e-12), torch.zeros_like(U1))
    neg_slope1_L1 = torch.where(cross1, -slope1 * L1, torch.zeros_like(L1))
    R1_b1 = R1 + w.b1.view(1, 1, H)
    T1_T = T1.transpose(1, 2).contiguous()  # [B, H, N]

    p_lo_c0, p_lo_sx, p_lo_sy = geom["p_lo_c0"], geom["p_lo_sx"], geom["p_lo_sy"]
    p_hi_c0, p_hi_sx, p_hi_sy = geom["p_hi_c0"], geom["p_hi_sx"], geom["p_hi_sy"]
    plo_e_uv = geom["p_lo_e"][b2, eu, ev]
    phi_e_uv = geom["p_hi_e"][b2, eu, ev]
    plo_e_vu = geom["p_lo_e"][b2, ev, eu]
    phi_e_vu = geom["p_hi_e"][b2, ev, eu]

    touches_v0 = ((eu == batch.target_node.unsqueeze(1)) | (ev == batch.target_node.unsqueeze(1))) & strat_mask.unsqueeze(1)
    v0_sact = torch.where(touches_v0 & is_free, s_act, torch.zeros_like(s_act))

    # Optimizable dual state + fused Adam moments (zero torch.optim overhead!)
    a1 = dual.alpha1.clamp(0.0, 1.0).clone()
    mlo = dual.mu_lo.clamp(0.0, 1.0).clone()
    mhi = dual.mu_hi.clamp(0.0, 1.0).clone()
    lu = dual.lam_u.clamp(min=0.0).clone()
    nu = torch.where(strat_mask, dual.nu, torch.zeros_like(dual.nu)).clone()

    opt_mu = (fixed_mu is None) and has_var
    opt_lam = (not box_only)
    m_a1 = torch.zeros_like(a1); v_a1 = torch.zeros_like(a1)
    m_mlo = torch.zeros_like(mlo) if opt_mu else None; v_mlo = torch.zeros_like(mlo) if opt_mu else None
    m_mhi = torch.zeros_like(mhi) if opt_mu else None; v_mhi = torch.zeros_like(mhi) if opt_mu else None
    m_lu = torch.zeros_like(lu) if opt_lam else None; v_lu = torch.zeros_like(lu) if opt_lam else None
    m_nu = torch.zeros_like(nu) if opt_lam else None; v_nu = torch.zeros_like(nu) if opt_lam else None

    best_lb = torch.full((B,), -1e30, dtype=dtype, device=device)
    best_g = torch.zeros((B, M), dtype=dtype, device=device)
    best_a1 = a1.clone()
    best_mlo = mlo.clone()
    best_mhi = mhi.clone()
    best_lu = lu.clone()
    best_nu = nu.clone()

    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    not_inf = ~geom["infeasible"]

    for step in range(opt_steps):
        # 1. Layer 2 -> C_H1 & L2 edge/degree contributions
        const = const_base.clone()
        if has_var:
            om_mlo = (1.0 - mlo) * v_mask
            mlo_m = mlo * v_mask
            om_mhi = (1.0 - mhi) * v_mask
            mhi_m = mhi * v_mask

            kappa_h_pos = om_mlo * PL_v + mlo_m * PU_v
            kappa_h_neg = om_mhi * PU_v + mhi_m * PL_v
            C_H1 = C_H1_base + torch.matmul(kappa_h_pos.transpose(1, 2), c_pos) + torch.matmul(kappa_h_neg.transpose(1, 2), c_neg)

            omega_pos_L2 = om_mlo * cL_pos + mlo_m * cU_pos
            omega_neg_L2 = om_mhi * cL_neg + mhi_m * cU_neg
            const = const - (om_mlo * PL_v * cL_pos + mlo_m * PU_v * cU_pos + om_mhi * PU_v * cL_neg + mhi_m * PL_v * cU_neg).sum(dim=(1, 2))
        else:
            C_H1 = C_H1_base
            omega_pos_L2 = None
            omega_neg_L2 = None

        # 2. ReLU 1 -> C_Z1
        ch_pos = torch.clamp(C_H1, min=0.0)
        ch_neg = torch.clamp(C_H1, max=0.0)
        C_Z1 = torch.where(active1, C_H1, torch.zeros_like(C_H1))
        C_Z1 = torch.where(cross1, ch_pos * a1 + ch_neg * slope1, C_Z1)
        const = const + (ch_neg * neg_slope1_L1).sum(dim=(1, 2))

        # 3. Layer 1 -> W_L1 = C_Z1 @ T1^T
        const = const + (C_Z1 * R1_b1).sum(dim=(1, 2))
        W_L1 = torch.matmul(C_Z1, T1_T)
        omega_pos = torch.clamp(W_L1, min=0.0)
        omega_neg = torch.clamp(W_L1, max=0.0)
        if omega_pos_L2 is not None:
            omega_pos = omega_pos + omega_pos_L2
            omega_neg = omega_neg + omega_neg_L2

        # 4. Accumulate combined Layer 1 + Layer 2 affine P bounds in ONE pass!
        const = const + (omega_pos * p_lo_c0 + omega_neg * p_hi_c0).sum(dim=(1, 2))
        g_deg = (omega_pos * p_lo_sx + omega_neg * p_hi_sx).sum(dim=2) + (omega_pos * p_lo_sy + omega_neg * p_hi_sy).sum(dim=1)
        t_uv = omega_pos[b2, eu, ev] * plo_e_uv + omega_neg[b2, eu, ev] * phi_e_uv
        t_vu = omega_pos[b2, ev, eu] * plo_e_vu + omega_neg[b2, ev, eu] * phi_e_vu
        deg_c = (g_deg[b2, eu] + g_deg[b2, ev]) * s_act
        g_total = torch.where(is_free, t_uv + t_vu + deg_c, torch.zeros_like(t_uv))

        # 5. Exact closed-form 0-1 knapsack + argmax delta_star (ZERO host sync!)
        if box_only:
            knap, d_star = _knapsack_min_sum_with_argmax(g_total, is_free, Q_rem, q_max_hint, box_only=True)
            cur_lb = const + knap
        else:
            g_eff = torch.where(is_free, g_total + lu[b2, eu] + lu[b2, ev] + nu.unsqueeze(1) * v0_sact, torch.zeros_like(g_total))
            knap, d_star = _knapsack_min_sum_with_argmax(g_eff, is_free, Q_rem, q_max_hint, box_only=False)
            cur_lb = const - (lu * q_rem_f).sum(dim=1) - nu * delta_star_v0 + knap

        # Track per-row best dual (pure masked torch.where, zero host sync!)
        imp = cur_lb > best_lb
        best_lb = torch.where(imp, cur_lb, best_lb)
        best_g = torch.where(imp.unsqueeze(1), g_total, best_g)
        best_a1 = torch.where(imp.view(B, 1, 1), a1, best_a1)
        if opt_mu:
            best_mlo = torch.where(imp.view(B, 1, 1), mlo, best_mlo)
            best_mhi = torch.where(imp.view(B, 1, 1), mhi, best_mhi)
        if opt_lam:
            best_lu = torch.where(imp.view(B, 1), lu, best_lu)
            best_nu = torch.where(imp, nu, best_nu)

        if step == opt_steps - 1:
            break

        # Only update rows that are feasible and still <= 1e-3 (check early-exit every 4 steps)
        act_bool = not_inf & (best_lb <= 1e-3)
        if (step & 3) == 3 and not bool(act_bool.any().item()):
            break
        act_mask = act_bool.to(dtype)

        # 6. EXACT Danskin Analytic Subgradients at delta_star (NO AUTOGRAD!)
        # Reconstruct P_lo(delta_star) and P_hi(delta_star)
        sd = s_act * d_star
        d_deg_star = torch.zeros((B, N), dtype=dtype, device=device)
        d_deg_star.scatter_add_(1, eu, sd)
        d_deg_star.scatter_add_(1, ev, sd)

        P_lo_star = p_lo_c0 + p_lo_sx * d_deg_star.unsqueeze(2) + p_lo_sy * d_deg_star.unsqueeze(1)
        P_hi_star = p_hi_c0 + p_hi_sx * d_deg_star.unsqueeze(2) + p_hi_sy * d_deg_star.unsqueeze(1)
        # Add direct free-edge delta_star contributions (fresh tensors above, no clone needed!)
        P_lo_star[b2, eu, ev] = P_lo_star[b2, eu, ev] + plo_e_uv * d_star
        P_lo_star[b2, ev, eu] = P_lo_star[b2, ev, eu] + plo_e_vu * d_star
        P_hi_star[b2, eu, ev] = P_hi_star[b2, eu, ev] + phi_e_uv * d_star
        P_hi_star[b2, ev, eu] = P_hi_star[b2, ev, eu] + phi_e_vu * d_star

        P1_eff = torch.where(W_L1 >= 0.0, P_lo_star, P_hi_star)
        Z1_star = torch.matmul(P1_eff, T1) + R1_b1  # [B, N, H]

        # Exact dL / d(alpha1)
        g_a1 = torch.where(cross1 & (C_H1 > 0.0), C_H1 * Z1_star, torch.zeros_like(Z1_star)) * act_mask.view(B, 1, 1)

        # Fused Adam ascent step (maximize L => param += lr_t * m / (sqrt(v) + eps))
        t_step = step + 1
        bc1 = 1.0 - (beta1 ** t_step)
        bc2 = 1.0 - (beta2 ** t_step)
        lr_t = opt_lr * ((bc2 ** 0.5) / bc1)

        m_a1.mul_(beta1).add_(g_a1, alpha=1.0 - beta1)
        v_a1.mul_(beta2).addcmul_(g_a1, g_a1, value=1.0 - beta2)
        a1.addcdiv_(m_a1, v_a1.sqrt().add_(eps_adam), value=lr_t).clamp_(0.0, 1.0)

        if opt_mu:
            H1_eff = torch.where(active1, Z1_star, torch.zeros_like(Z1_star))
            H1_eff = torch.where(cross1 & (C_H1 >= 0.0), a1 * Z1_star, H1_eff)
            H1_eff = torch.where(cross1 & (C_H1 < 0.0), slope1 * (Z1_star - L1), H1_eff)
            cH_pos = torch.matmul(c_pos, H1_eff.transpose(1, 2))
            cH_neg = torch.matmul(c_neg, H1_eff.transpose(1, 2))
            g_mlo = v_mask * (dP_v * cH_pos + dc_pos * P_lo_star - dPc_pos) * act_mask.view(B, 1, 1)
            g_mhi = v_mask * ((-dP_v) * cH_neg + dc_neg * P_hi_star - dPc_neg) * act_mask.view(B, 1, 1)
            m_mlo.mul_(beta1).add_(g_mlo, alpha=1.0 - beta1)
            v_mlo.mul_(beta2).addcmul_(g_mlo, g_mlo, value=1.0 - beta2)
            mlo.addcdiv_(m_mlo, v_mlo.sqrt().add_(eps_adam), value=lr_t).clamp_(0.0, 1.0)
            m_mhi.mul_(beta1).add_(g_mhi, alpha=1.0 - beta1)
            v_mhi.mul_(beta2).addcmul_(g_mhi, g_mhi, value=1.0 - beta2)
            mhi.addcdiv_(m_mhi, v_mhi.sqrt().add_(eps_adam), value=lr_t).clamp_(0.0, 1.0)

        if opt_lam:
            used_u = torch.zeros((B, N), dtype=dtype, device=device)
            used_u.scatter_add_(1, eu, d_star)
            used_u.scatter_add_(1, ev, d_star)
            g_lu = (used_u - q_rem_f) * act_mask.view(B, 1)
            m_lu.mul_(beta1).add_(g_lu, alpha=1.0 - beta1)
            v_lu.mul_(beta2).addcmul_(g_lu, g_lu, value=1.0 - beta2)
            lu.addcdiv_(m_lu, v_lu.sqrt().add_(eps_adam), value=lr_t).clamp_(min=0.0)

            g_nu = torch.where(strat_mask, (v0_sact * d_star).sum(dim=1) - delta_star_v0, torch.zeros_like(nu)) * act_mask
            m_nu.mul_(beta1).add_(g_nu, alpha=1.0 - beta1)
            v_nu.mul_(beta2).addcmul_(g_nu, g_nu, value=1.0 - beta2)
            nu.addcdiv_(m_nu, v_nu.sqrt().add_(eps_adam), value=lr_t)
            nu = torch.where(strat_mask, nu, torch.zeros_like(nu))

    out_dual = DualParams(
        alpha1=best_a1.clamp(0.0, 1.0),
        alpha2=None,
        mu_lo=best_mlo.clamp(0.0, 1.0),
        mu_hi=best_mhi.clamp(0.0, 1.0),
        lam_u=best_lu.clamp(min=0.0),
        nu=best_nu,
    )
    return best_lb, best_g, out_dual


def _dispatch_dual_opt(
    batch: BatchedInstances,
    w: ExtractedWeights,
    geom: dict[str, torch.Tensor],
    L1: torch.Tensor,
    U1: torch.Tensor,
    T1: torch.Tensor,
    R1: torch.Tensor,
    L2: Optional[torch.Tensor],
    U2: Optional[torch.Tensor],
    dual: DualParams,
    Q_rem: torch.Tensor,
    q_rem: torch.Tensor,
    opt_steps: int,
    opt_lr: float,
    fixed_mu: Optional[float],
    box_only: bool,
) -> tuple[torch.Tensor, torch.Tensor, DualParams]:
    """Use zero-autograd analytic dual ascent for 2-layer models; autograd fallback for 3L / 2-ReLU."""
    if w.W3 is None and not (w.task_type == "graph" and w.relu_after_conv2):
        return _optimize_dual_analytic_2l(
            batch, w, geom, L1, U1, T1, R1, dual, Q_rem, q_rem,
            opt_steps=opt_steps, opt_lr=opt_lr, fixed_mu=fixed_mu, box_only=box_only,
        )
    device, dtype = batch.X.device, batch.X.dtype
    a1 = dual.alpha1.detach().clone().requires_grad_(True)
    a2 = None if dual.alpha2 is None else dual.alpha2.detach().clone().requires_grad_(True)
    params = [a1] + ([a2] if a2 is not None else [])
    mlo = dual.mu_lo.detach().clone().requires_grad_(True) if fixed_mu is None else dual.mu_lo.detach()
    mhi = dual.mu_hi.detach().clone().requires_grad_(True) if fixed_mu is None else dual.mu_hi.detach()
    if fixed_mu is None:
        params.extend([mlo, mhi])
    lu = dual.lam_u.detach().clone().requires_grad_(True) if not box_only else dual.lam_u.detach()
    nu_p = dual.nu.detach().clone().requires_grad_(True) if not box_only else dual.nu.detach()
    if not box_only:
        params.extend([lu, nu_p])
    opt = torch.optim.Adam(params, lr=opt_lr)
    best_lb = torch.full((batch.B,), -1e30, dtype=dtype, device=device)
    best_g = torch.zeros((batch.B, batch.M), dtype=dtype, device=device)
    best_a1, best_a2 = a1.detach().clone(), (None if a2 is None else a2.detach().clone())
    best_mlo, best_mhi = mlo.detach().clone(), mhi.detach().clone()
    best_lu, best_nu = lu.detach().clone(), nu_p.detach().clone()
    for _step in range(opt_steps):
        opt.zero_grad()
        cur_dual = DualParams(alpha1=a1, alpha2=a2, mu_lo=mlo, mu_hi=mhi, lam_u=lu, nu=nu_p)
        cur_lb, cur_g = _edgecrown_backward_pass(
            batch, w, geom, L1, U1, T1, R1, L2, U2, cur_dual, Q_rem, q_rem,
            box_only=box_only, outward_fp64=False,
        )
        with torch.no_grad():
            imp = cur_lb > best_lb
            best_lb = torch.where(imp, cur_lb.detach(), best_lb)
            best_g = torch.where(imp.unsqueeze(1), cur_g.detach(), best_g)
            best_a1 = torch.where(imp.view(-1, 1, 1), a1.detach(), best_a1)
            if a2 is not None and best_a2 is not None:
                best_a2 = torch.where(imp.view(-1, 1, 1), a2.detach(), best_a2)
            best_mlo = torch.where(imp.view(-1, 1, 1), mlo.detach(), best_mlo)
            best_mhi = torch.where(imp.view(-1, 1, 1), mhi.detach(), best_mhi)
            best_lu = torch.where(imp.view(-1, 1), lu.detach(), best_lu)
            best_nu = torch.where(imp, nu_p.detach(), best_nu)
        active_opt = (~geom["infeasible"]) & (cur_lb.detach() <= 1e-3)
        if not active_opt.any():
            break
        (-cur_lb[active_opt].sum()).backward()
        opt.step()
        with torch.no_grad():
            a1.clamp_(0.0, 1.0)
            if a2 is not None:
                a2.clamp_(0.0, 1.0)
            if fixed_mu is None:
                mlo.clamp_(0.0, 1.0); mhi.clamp_(0.0, 1.0)
            if not box_only:
                lu.clamp_(min=0.0)
    return best_lb, best_g, DualParams(
        alpha1=best_a1.clamp(0.0, 1.0),
        alpha2=None if best_a2 is None else best_a2.clamp(0.0, 1.0),
        mu_lo=best_mlo.clamp(0.0, 1.0),
        mu_hi=best_mhi.clamp(0.0, 1.0),
        lam_u=best_lu.clamp(min=0.0),
        nu=best_nu,
    )


@torch.no_grad()
def certify_batch_fp64_outward(
    batch: BatchedInstances,
    weights: ExtractedWeights,
    edge_state: torch.Tensor,  # [B, M] uint8
    Q_rem: torch.Tensor,  # [B] long
    q_rem: torch.Tensor,  # [B, N] long
    target_deg_exact: torch.Tensor,  # [B] long
    dual: DualParams,
    mode: str = "edgecrown",
    use_l2_crown: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass FP64 outward-rounded soundness certificate.
    Every pruned B&B subdomain MUST pass this certificate before pruning.
    Returns (cert_lb_fp64 [B], infeasible [B]).
    """
    device = batch.X.device
    dtype = torch.float64
    b64 = batch.to(device=device, dtype=dtype)
    w64 = weights.to(device=device, dtype=dtype)

    geom = _build_domain_geometry(
        b64, edge_state, Q_rem, q_rem, target_deg_exact,
        arch=w64.arch, eps1=w64.eps1, eps2=w64.eps2, dtype=dtype, outward_fp64=True,
    )

    if mode == "ibp_knapsack":
        L1, U1, _T1, _R1 = _compute_layer1_preact_bounds(
            b64, w64, geom, Q_rem, box_only=False, ibp_mode=True, outward_fp64=True
        )
        H1_L = torch.clamp(L1, min=0.0)
        H1_U = torch.clamp(U1, min=0.0)
        L2, U2 = _compute_layer2_preact_ibp(b64, w64, geom, H1_L, H1_U, Q_rem, box_only=False, outward_fp64=True)
        b_idx = torch.arange(b64.B, device=device)
        if w64.W3 is not None:
            w3_as_2 = ExtractedWeights(
                arch=w64.arch, task_type=w64.task_type, W1=w64.W1, b1=w64.b1,
                W2=w64.W3, b2=w64.b3, W2_root=w64.W3_root, eps1=w64.eps1, eps2=w64.eps3,
            )
            L_last, U_last = _compute_layer2_preact_ibp(
                b64, w3_as_2, geom, torch.clamp(L2, min=0.0), torch.clamp(U2, min=0.0),
                Q_rem, box_only=False, outward_fp64=True,
            )
        else:
            L_last, U_last = L2, U2
        if w64.task_type == "node":
            lb = L_last[b_idx, b64.target_node, b64.target_class] - U_last[b_idx, b64.target_node, b64.alt_class] - 1e-12
        else:
            H_oL = torch.clamp(L_last, min=0.0) if (w64.relu_after_conv2 and w64.W3 is None) else L_last
            H_oU = torch.clamp(U_last, min=0.0) if (w64.relu_after_conv2 and w64.W3 is None) else U_last
            w_diff = w64.W_out[b64.target_class] - w64.W_out[b64.alt_class]
            b_diff = w64.b_out[b64.target_class] - w64.b_out[b64.alt_class]
            wd_pos = torch.clamp(w_diff, min=0.0).unsqueeze(1)
            wd_neg = torch.clamp(w_diff, max=0.0).unsqueeze(1)
            lb = (wd_pos * H_oL + wd_neg * H_oU).sum(dim=(1, 2)) + b_diff - 1e-12
        lb = torch.where(geom["infeasible"], torch.full_like(lb, 1e9), lb)
        return lb, geom["infeasible"]

    box_only = (mode == "box_lirpa")
    L1, U1, T1, R1 = _compute_layer1_preact_bounds(
        b64, w64, geom, Q_rem, box_only=box_only, ibp_mode=False, outward_fp64=True
    )
    L2 = U2 = None
    if (w64.W3 is not None) or (w64.task_type == "graph" and w64.relu_after_conv2):
        if use_l2_crown:
            L2, U2 = _compute_layer2_preact_crown(
                b64, w64, geom, L1, U1, T1, R1, Q_rem, q_rem,
                box_only=box_only, outward_fp64=True,
            )
        else:
            L2, U2 = _compute_layer2_preact_ibp(
                b64, w64, geom, torch.clamp(L1, min=0.0), torch.clamp(U1, min=0.0),
                Q_rem, box_only=box_only, outward_fp64=True,
            )

    d64 = DualParams(
        alpha1=dual.alpha1.to(device=device, dtype=dtype).clamp(0.0, 1.0),
        alpha2=None if dual.alpha2 is None else dual.alpha2.to(device=device, dtype=dtype).clamp(0.0, 1.0),
        mu_lo=dual.mu_lo.to(device=device, dtype=dtype).clamp(0.0, 1.0),
        mu_hi=dual.mu_hi.to(device=device, dtype=dtype).clamp(0.0, 1.0),
        lam_u=dual.lam_u.to(device=device, dtype=dtype).clamp(min=0.0),
        nu=dual.nu.to(device=device, dtype=dtype),
    )

    cert_lb, _ = _edgecrown_backward_pass(
        b64, w64, geom, L1, U1, T1, R1, L2, U2, d64, Q_rem, q_rem,
        box_only=box_only, outward_fp64=True,
    )
    cert_lb = torch.where(geom["infeasible"], torch.full_like(cert_lb, 1e9), cert_lb)
    return cert_lb, geom["infeasible"]
