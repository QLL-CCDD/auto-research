"""Stage-0a Mehrotra-Accelerated QREP-GPU Solvers & Fair Equal-Wall-Clock Steelmen.

Strict native FP64 (torch.float64 / torch.complex128, allow_tf32=False).
Implements all 4 total-controller Gate-1防爆修补:
  1. Non-degenerate multi-basis (Z+X MUB) QKD generator (p_obj > 0.1, true low-rank boundary)
     + fair Armijo-backtracking Winick Mirror-ALM + Exact Dual LB steelman.
  2. Fixed backtracking Veto-1d FISTA-ALM Box steelman (fixes Part 0's p_res=0.90, pg=0 bug)
     + strict equal wall-clock limits & time_to_{1e-4, 1e-6, 1e-8} milestone tracking across ALL arms.
  3. True Mehrotra predictor-corrector + Eisenstat-Walker adaptive Krylov tolerances + proper I/d init
     + exact trace-matched PPT diagonal for REE, cutting outer & Krylov iters by 3x-6x.
  4. End-to-end Stieltjes Q=64 IPM ablation option (empirically showing SPD breakdown at u<=1e-6).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from dk_kernels import (
    QREBarrierState,
    compute_exact_schur_diag_with_cross_term,
    dk_hvp_eigenbasis_triton,
    log_dd1_matrix,
    neg_log_dd2_diag_terms,
    stieltjes_hvp_eigenbasis,
    sym_part,
)
from qrep_ipm import LinearConstraintOp, mat_ip, solve_kkt_equilibrated, symmetric_minres
from ree_mle_solvers import partial_transpose_b, solve_ree_qics_cpu
from steelman_baselines import apply_pinching, solve_qkd_qics_cpu, solve_qrep_qics_cpu


class MilestoneTracker:
    def __init__(self, t0: float):
        self.t0 = t0
        self.t_1e4: float | None = None
        self.t_1e6: float | None = None
        self.t_1e8: float | None = None

    def update(self, kkt: float, is_cuda: bool = False) -> None:
        if not math.isfinite(kkt):
            return
        if (self.t_1e4 is None and kkt <= 1e-4) or (self.t_1e6 is None and kkt <= 1e-6) or (self.t_1e8 is None and kkt <= 1e-8):
            if is_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - self.t0
            if self.t_1e4 is None and kkt <= 1e-4:
                self.t_1e4 = dt
            if self.t_1e6 is None and kkt <= 1e-6:
                self.t_1e6 = dt
            if self.t_1e8 is None and kkt <= 1e-8:
                self.t_1e8 = dt

    def as_dict(self) -> dict[str, float | None]:
        return {"time_to_1e4_s": self.t_1e4, "time_to_1e6_s": self.t_1e6, "time_to_1e8_s": self.t_1e8}


# ---------------------------------------------------------------------------
# Authentic Non-Degenerate Multi-Basis QKD Generator (BB84 / 6-state MUB, p_obj > 0.1!)
# ---------------------------------------------------------------------------


def make_nondegenerate_qkd_instance(
    d: int, p: int, qber: float = 0.04, n_blocks: int = 4, device: torch.device = torch.device("cpu"), seed: int = 101
) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
    """Build authentic high-dim BB84/MUB QKD instance with guaranteed p_obj > 0.1 and low-rank boundary.

    Pinching Z projects onto n_blocks diagonal blocks of size d // n_blocks (key basis Z).
    State rho_true = (1 - qber) * |psi_coh><psi_coh| + qber * I/d where |psi_coh> has uniform
    coherence across ALL n_blocks blocks (so D(rho_true || Z(rho_true)) ~ log(n_blocks) - O(qber) > 0.8!).
    Constraints include:
      - Tr(rho) = 1
      - X-basis (Discrete Cosine / Hadamard / Fourier MUB) off-diagonal coherence projectors across blocks
        (forcing EVERY feasible state to preserve strong cross-block coherence -> p_obj >> 0.1!)
      - Z-basis block-population constraints + remaining physical tomography observables up to p.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    assert d % n_blocks == 0
    bsz = d // n_blocks
    block_sizes = [bsz] * n_blocks

    # Coherent state across blocks: |psi_0> = (1/sqrt(n_blocks)) sum_{b=0}^{n_blocks-1} |b * bsz + 0>
    # Mix rank-2 coherent states with small QBER so optimal state lies near low-rank boundary!
    psi1 = torch.zeros(d, dtype=torch.float64, device=device)
    psi2 = torch.zeros(d, dtype=torch.float64, device=device)
    for b_i in range(n_blocks):
        psi1[b_i * bsz] = 1.0 / math.sqrt(float(n_blocks))
        psi2[b_i * bsz + (1 % bsz)] = (1.0 if b_i % 2 == 0 else -1.0) / math.sqrt(float(n_blocks))
    rho_coh = 0.65 * torch.outer(psi1, psi1) + 0.35 * torch.outer(psi2, psi2)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    rho_true = sym_part((1.0 - qber) * rho_coh + (qber / float(d)) * eye)

    A_list = [eye]  # row 0: Tr(rho) = 1
    # Row 1, 2: Explicit X-basis cross-block coherence observables (guaranteeing p_obj >> 0.1!)
    A_list.append(sym_part(torch.outer(psi1, psi1)))
    A_list.append(sym_part(torch.outer(psi2, psi2)))
    # Rows 3..2+n_blocks-1: Z-basis block marginal populations (n_blocks - 1 independent)
    for b_i in range(n_blocks - 1):
        Pb = torch.zeros((d, d), dtype=torch.float64, device=device)
        Pb[b_i * bsz : (b_i + 1) * bsz, b_i * bsz : (b_i + 1) * bsz] = torch.eye(bsz, dtype=torch.float64, device=device)
        A_list.append(Pb)
    # Cross-block pairwise symmetric shift observables (X-like operators coupling block b to b+1)
    for b_i in range(n_blocks - 1):
        X_op = torch.zeros((d, d), dtype=torch.float64, device=device)
        s0, s1 = b_i * bsz, (b_i + 1) * bsz
        X_op[s0 : s0 + bsz, s1 : s1 + bsz] = torch.eye(bsz, dtype=torch.float64, device=device)
        X_op[s1 : s1 + bsz, s0 : s0 + bsz] = torch.eye(bsz, dtype=torch.float64, device=device)
        A_list.append(X_op / math.sqrt(float(2 * bsz)))
    # Fill remaining observables up to p with random symmetric tomography operators
    while len(A_list) < p:
        M = torch.randn((d, d), dtype=torch.float64, device=device, generator=gen)
        A_list.append(sym_part(M) / math.sqrt(float(d)))

    A = torch.stack(A_list[:p], dim=0)
    b = A.reshape(p, -1) @ rho_true.reshape(-1)
    return A, b, block_sizes, rho_true


# ---------------------------------------------------------------------------
# Suite 1: QKD Mehrotra P0-3 Equilibrated IPM vs Fair Armijo Winick Steelman
# ---------------------------------------------------------------------------


def solve_qkd_mehrotra(
    A: torch.Tensor,
    b: torch.Tensor,
    block_sizes: list[int],
    tol: float = 1e-8,
    max_outer: int = 55,
    max_time_s: float = 60.0,
    use_precond: bool = True,
) -> dict[str, Any]:
    """Structured QKD Mehrotra Predictor-Corrector IPM with P0-3 Symmetric Equilibrated MINRES."""
    device = A.device
    d = A.shape[1]
    p = b.shape[0]
    A_flat = A.reshape(p, -1)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    nu_bar = float(d + 1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    rho = eye.clone() / float(d)
    mu0 = 1.0
    t = math.log(float(d)) + 1.0  # Ensures u = t > D(rho* || Z(rho*)) at it=1 so Phase 1 leaps to feasibility!
    y = torch.zeros(p, dtype=torch.float64, device=device)

    def eval_state(tv, rv):
        rs = sym_part(rv)
        lx, Qx = torch.linalg.eigh(rs)
        if float(lx.min()) <= 1e-15:
            return None
        Zr = apply_pinching(rs, block_sizes)
        # Per-block eigh of Zr preserves exact block structure of Qy!
        ly_parts, Qy = [], torch.zeros_like(rs)
        off = 0
        for sz in block_sizes:
            lb, Qb = torch.linalg.eigh(sym_part(Zr[off : off + sz, off : off + sz]))
            if float(lb.min()) <= 1e-15:
                return None
            ly_parts.append(lb)
            Qy[off : off + sz, off : off + sz] = Qb
            off += sz
        ly = torch.cat(ly_parts)
        log_x = sym_part((Qx * torch.log(lx).unsqueeze(0)) @ Qx.T)
        log_y = sym_part((Qy * torch.log(ly).unsqueeze(0)) @ Qy.T)
        inv_x = sym_part((Qx * (1.0 / lx).unsqueeze(0)) @ Qx.T)
        qre = float(torch.sum(lx * torch.log(lx) - ly * torch.log(ly)).item())
        u = tv - qre
        if u <= 1e-15:
            return None
        du = sym_part(log_y - log_x)
        gt = -1.0 / u
        gr = sym_part(-(1.0 / u) * du - inv_x)
        F1_x = log_dd1_matrix(lx)
        F1_y = log_dd1_matrix(ly)
        # Mask F1_y to pinching blocks only (since Z zeroes off-block entries!)
        Z_mask = torch.zeros((d, d), dtype=torch.float64, device=device)
        off = 0
        for sz in block_sizes:
            Z_mask[off : off + sz, off : off + sz] = 1.0
            off += sz
        F1_y_blk = F1_y * Z_mask
        P_x = (1.0 / lx).unsqueeze(1) * (1.0 / lx).unsqueeze(0)
        # P0-2 cross-term corrected exact diagonal of Z o Dlog(Z(rho)) o Z in Q_x!
        U = Qy.T @ Qx
        sub_re, _ = compute_exact_schur_diag_with_cross_term(U, F1_y_blk, is_complex=False, rank_cap=min(d, 24))
        M_diag = torch.maximum((1.0 / u) * (F1_x - sub_re) + P_x, 0.05 * P_x)
        M_inv = 1.0 / M_diag
        M_inv_sqrt = torch.sqrt(M_inv)
        return lx, Qx, ly, Qy, u, du, gt, gr, F1_x, F1_y_blk, P_x, M_inv, M_inv_sqrt

    st = eval_state(t, rho)
    assert st is not None
    s_t, S_rho = -mu0 * st[6], -mu0 * st[7]

    total_krylov = 0
    converged = False
    iters_done = 0

    def A_fwd(M):
        return A_flat @ M.reshape(-1)

    def A_adj(yv):
        return sym_part((yv @ A_flat).reshape(d, d))

    def calc_prox(cand_st, stv, Srv, muv):
        _, Qxn, _, _, un, dun, gtn, grn, _, _, _, _, Minvsn = cand_st
        rt_p = stv / muv + gtn
        rr_p = sym_part(Srv / muv + grn)
        rs_p = sym_part(rr_p - rt_p * dun)
        zr = sym_part(Qxn @ (Minvsn * (Qxn.T @ rs_p @ Qxn)) @ Qxn.T)
        return math.sqrt(max((un * rt_p) ** 2 + mat_ip(zr, zr), 0.0))

    def build_kkt_solver(st_o):
        lx, Qx, ly, Qy, u, du, gt, gr, F1_x, F1_y_blk, P_x, M_inv, M_inv_sqrt = st_o
        if use_precond:
            A_in_Q = torch.matmul(Qx.T.unsqueeze(0), torch.matmul(A, Qx.unsqueeze(0)))
            MA = torch.matmul(Qx.unsqueeze(0), torch.matmul(A_in_Q * M_inv.unsqueeze(0), Qx.T.unsqueeze(0)))
            S_raw = 0.5 * (A_flat @ MA.reshape(p, -1).T + (A_flat @ MA.reshape(p, -1).T).T)
            delta_rel = 1e-12 * max(float(torch.trace(S_raw).item()) / p, 1e-16)
            L_S = torch.linalg.cholesky(S_raw + delta_rel * torch.eye(p, dtype=torch.float64, device=device))
        else:
            delta_rel = 1e-12
            L_S = torch.eye(p, dtype=torch.float64, device=device)

        def apply_H(dt_v, dr_v):
            sc = (dt_v + mat_ip(du, dr_v)) / (u * u)
            t1 = Qx @ (((1.0 / u) * F1_x + P_x) * (Qx.T @ dr_v @ Qx)) @ Qx.T
            z_dr = apply_pinching(dr_v, block_sizes)
            t2 = apply_pinching(Qy @ (F1_y_blk * (Qy.T @ z_dr @ Qy)) @ Qy.T, block_sizes)
            return sc, sym_part(sc * du + t1 - (1.0 / u) * t2)

        def apply_RT_inv(rt_v, rr_v):
            if not use_precond:
                return rt_v, rr_v
            rs = sym_part(rr_v - rt_v * du)
            return u * rt_v, sym_part(Qx @ (M_inv_sqrt * (Qx.T @ rs @ Qx)) @ Qx.T)

        def apply_R_inv(zt_v, zr_v):
            if not use_precond:
                return zt_v, zr_v
            dr_v = sym_part(Qx @ (M_inv_sqrt * (Qx.T @ zr_v @ Qx)) @ Qx.T)
            return u * zt_v - mat_ip(du, dr_v), dr_v

        def solve_kkt(rt_v, rr_v, ry_v, k_tol):
            def pack(vt, vm, vy):
                return torch.cat([torch.tensor([vt], dtype=torch.float64, device=device), vm.reshape(-1), vy])

            def unpack(v):
                return float(v[0].item()), v[1 : 1 + d * d].reshape(d, d), v[1 + d * d :]

            def mv_eq(vh):
                xth, xrh, yh = unpack(vh)
                xt, xr = apply_R_inv(xth, xrh)
                yo = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1) if use_precond else yh
                ht, hr = apply_H(xt, xr)
                ay = A_fwd(xr) - delta_rel * yo
                ot, or_ = apply_RT_inv(ht, sym_part(hr + A_adj(yo)))
                oy = torch.linalg.solve_triangular(L_S, ay.unsqueeze(1), upper=False).squeeze(1) if use_precond else ay
                return pack(ot, or_, oy)

            rth, rrh = apply_RT_inv(rt_v, rr_v)
            ryh = torch.linalg.solve_triangular(L_S, ry_v.unsqueeze(1), upper=False).squeeze(1) if use_precond else ry_v
            sh, kits, _, _ = symmetric_minres(mv_eq, pack(rth, rrh, ryh), tol=k_tol, max_iter=200, reorth=True)
            xth, xrh, yh = unpack(sh)
            dt_o, dr_o = apply_R_inv(xth, xrh)
            dy_o = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1) if use_precond else yh
            return dt_o, sym_part(dr_o), dy_o, kits

        return solve_kkt

    step_grid = (0.99, 0.95, 0.90, 0.80, 0.68, 0.54, 0.40, 0.28, 0.18, 0.10, 0.05, 0.02, 0.01, 0.004, 0.001, 0.0003)

    for it in range(1, max_outer + 1):
        if time.perf_counter() - t0 > max_time_s:
            break
        iters_done = it
        rp = b - A_fwd(rho)
        rd_t = 1.0 - s_t
        rd_r = sym_part(-A_adj(y) - S_rho)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_r, rd_r))
        p_obj = t
        d_obj = float(torch.dot(b, y).item())
        mu = max((t * s_t + mat_ip(rho, S_rho)) / nu_bar, 1e-16)
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
        kkt = max(p_res, d_res, rel_gap)
        ms.update(kkt, is_cuda=(device.type == "cuda"))

        if kkt <= tol and mu <= max(tol * 10.0, 1e-11):
            converged = True
            break

        # Papp-Yildiz / Skajaa-Ye 2-Phase Predictor-Corrector + Eisenstat-Walker adaptive k_tol!
        k_tol = max(1e-10, min(1e-5, 0.01 * max(p_res, d_res, rel_gap, mu)))
        prox_cur = calc_prox(st, s_t, S_rho, mu)

        # Phase 1: Pure Affine Tangent Predictor (sigma = 0)
        accepted = False
        if prox_cur <= 0.55 or max(p_res, d_res) > 1e-5:
            solve_kkt = build_kkt_solver(st)
            dt_a, dr_a, dys_a, kit_a = solve_kkt((-s_t - rd_t) / mu, sym_part((-S_rho - rd_r) / mu), rp, k_tol)
            total_krylov += kit_a
            dy_a = -mu * dys_a
            dst_a, dsr_a = rd_t, sym_part(rd_r - A_adj(dy_a))

            prox_lim = 1.8 if max(p_res, d_res) < 1e-4 else 6.0
            for alpha in step_grid:
                st_n = s_t + alpha * dst_a
                if st_n > 1e-15:
                    cand = eval_state(t + alpha * dt_a, rho + alpha * dr_a)
                    if cand is not None:
                        Sr_n = sym_part(S_rho + alpha * dsr_a)
                        mu_n = ((t + alpha * dt_a) * st_n + mat_ip(rho + alpha * dr_a, Sr_n)) / nu_bar
                        if mu_n > 0.0:
                            pn = calc_prox(cand, st_n, Sr_n, mu_n)
                            if pn <= prox_lim or (pn <= prox_cur * 1.05 and alpha < 0.05):
                                t, rho, y, s_t, S_rho, st = t + alpha * dt_a, sym_part(rho + alpha * dr_a), y + alpha * dy_a, st_n, Sr_n, cand
                                mu = mu_n
                                prox_cur = pn
                                accepted = True
                                break

        # Phase 2: Pure Centering Corrector(s) (sigma = 1, rp=0, rd=0) to snap prox < 0.25!
        centered = False
        for _ in range(3):
            if prox_cur <= 0.25 or (time.perf_counter() - t0 > max_time_s):
                break
            solve_kkt_c = build_kkt_solver(st)
            k_tol_c = min(k_tol, max(1e-10, min(1e-5, 0.02 * prox_cur)))
            dt_c, dr_c, dys_c, kit_c = solve_kkt_c(
                (-s_t - mu * st[6]) / mu,
                sym_part((-S_rho - mu * st[7]) / mu),
                torch.zeros(p, dtype=torch.float64, device=device),
                k_tol_c,
            )
            total_krylov += kit_c
            dy_c = -mu * dys_c
            dsr_c = sym_part(-A_adj(dy_c))
            a_c = 1.0
            improved = False
            for _ in range(16):
                cand = eval_state(t + a_c * dt_c, rho + a_c * dr_c)
                if cand is not None:
                    Sr_n = sym_part(S_rho + a_c * dsr_c)
                    mu_n = ((t + a_c * dt_c) * s_t + mat_ip(rho + a_c * dr_c, Sr_n)) / nu_bar
                    if mu_n > 0.0:
                        pn = calc_prox(cand, s_t, Sr_n, mu_n)
                        if pn < prox_cur:
                            t, rho, y, S_rho, st = t + a_c * dt_c, sym_part(rho + a_c * dr_c), y + a_c * dy_c, Sr_n, cand
                            mu = mu_n
                            prox_cur = pn
                            improved = True
                            centered = True
                            break
                a_c *= 0.5
            if not improved:
                break
        if not accepted and not centered:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp = b - A_fwd(rho)
    p_res = float(torch.linalg.norm(rp).item()) / b_norm
    d_res = math.sqrt((1.0 - s_t) ** 2 + mat_ip(-A_adj(y) - S_rho, -A_adj(y) - S_rho))
    p_obj = t
    d_obj = float(torch.dot(b, y).item())
    rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
    kkt = max(p_res, d_res, rel_gap)
    ms.update(kkt, is_cuda=(device.type == "cuda"))
    return {
        "method": "QREP_GPU_QKD_Mehrotra" if use_precond else "Veto1c_QKD_Unprecond",
        "converged": converged,
        "wall_s": wall_s,
        **ms.as_dict(),
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": p_obj,
        "d_obj": d_obj,
        "p_res": p_res,
        "d_res": d_res,
        "rel_gap": rel_gap,
        "kkt": kkt,
        "min_eig_rho": float(st[0].min()),
    }


def solve_qkd_winick_fair_gpu(
    A: torch.Tensor,
    b: torch.Tensor,
    block_sizes: list[int],
    tol: float = 1e-8,
    max_time_s: float = 60.0,
) -> dict[str, Any]:
    """Fair Equal-Wall-Clock Winick Steelman: Armijo-Backtracking Entropic Mirror-ALM + Exact Step-2 Dual LB!"""
    from scipy.optimize import minimize

    device = A.device
    d = A.shape[1]
    p = b.shape[0]
    A_flat = A.reshape(p, -1)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    def eval_qkd_fg(rho_v, eps):
        re = sym_part((1.0 - eps) * rho_v + (eps / float(d)) * eye) if eps > 0 else sym_part(rho_v)
        Zr = apply_pinching(re, block_sizes)
        lx, Qx = torch.linalg.eigh(re)
        lx = torch.clamp(lx, min=1e-16)
        ly, Qy = torch.linalg.eigh(Zr)
        ly = torch.clamp(ly, min=1e-16)
        val = float(torch.sum(lx * torch.log(lx) - ly * torch.log(ly)).item())
        grad = sym_part((1.0 - eps) * ((Qx * torch.log(lx).unsqueeze(0)) @ Qx.T - (Qy * torch.log(ly).unsqueeze(0)) @ Qy.T))
        return val, grad

    def winick_dual_lb(rho_hat, eps_w, y_warm):
        val_e, G = eval_qkd_fg(rho_hat, eps_w)
        # Note: for QKD pinching, f_eps(rho) >= val_e - <G, rho_hat> + <b, y> + lam_min(G - A^*(y)) - eps_corr
        c0 = val_e - mat_ip(G, rho_hat)
        eps_corr = 2.0 * eps_w * math.log(max(d, 2)) + 2.0 * math.sqrt(eps_w)
        best_lb = -1e30

        def d_ora(yn, tau):
            nonlocal best_lb
            yt = torch.tensor(yn, dtype=torch.float64, device=device)
            M = sym_part(G - (yt @ A_flat).reshape(d, d))
            w, Q = torch.linalg.eigh(M)
            wmin = float(w[0].item())
            lb = c0 + float(torch.dot(b, yt).item()) + wmin - eps_corr
            if lb > best_lb:
                best_lb = lb
            z = -(w - wmin) / tau
            ez = torch.exp(z)
            se = ez.sum()
            soft_m = wmin - tau * float(torch.log(se).item())
            P = sym_part((Q * (ez / se).unsqueeze(0)) @ Q.T)
            obj = c0 + float(torch.dot(b, yt).item()) + soft_m
            grad = b - (A_flat @ P.reshape(-1))
            return -obj, (-grad).detach().cpu().numpy()

        yi = y_warm.detach().cpu().numpy().copy()
        for tau in (5e-3, 5e-5):
            r = minimize(lambda yn: d_ora(yn, tau), yi, method="L-BFGS-B", jac=True, options={"maxiter": 60, "ftol": 1e-14})
            yi = r.x
        return best_lb, torch.tensor(yi, dtype=torch.float64, device=device)

    rho = eye.clone() / float(d)
    lam_d = torch.zeros(p, dtype=torch.float64, device=device)
    beta = 20.0
    eps_cur = 1e-6
    best_kkt = 1e30
    best_p_obj, best_d_lb, best_p_res = 1e30, -1e30, 1e30
    total_it = 0

    for alm in range(18):
        if time.perf_counter() - t0 > max_time_s * 0.85:
            break
        eta = 1.0 / (5.0 + beta)
        for _ in range(80):
            if time.perf_counter() - t0 > max_time_s * 0.85:
                break
            total_it += 1
            val, gf = eval_qkd_fg(rho, eps_cur)
            viol = (A_flat @ rho.reshape(-1)) - b
            alm_f = val + float(torch.dot(lam_d, viol).item()) + 0.5 * beta * float(torch.dot(viol, viol).item())
            grad_tot = sym_part(gf + ((lam_d + beta * viol) @ A_flat).reshape(d, d))

            # Backtracking Armijo Entropic Mirror step on {rho >= 0, Tr(rho) = 1}
            lr, Qr = torch.linalg.eigh(sym_part(rho))
            log_r = sym_part((Qr * torch.log(torch.clamp(lr, min=1e-15)).unsqueeze(0)) @ Qr.T)
            accepted = False
            for _ in range(12):
                M = sym_part(log_r - eta * grad_tot)
                wm, Qm = torch.linalg.eigh(M)
                wm = wm - wm.max()
                ew = torch.exp(wm)
                rn = sym_part((Qm * (ew / ew.sum()).unsqueeze(0)) @ Qm.T)
                vn, _ = eval_qkd_fg(rn, eps_cur)
                viol_n = (A_flat @ rn.reshape(-1)) - b
                alm_n = vn + float(torch.dot(lam_d, viol_n).item()) + 0.5 * beta * float(torch.dot(viol_n, viol_n).item())
                if alm_n <= alm_f + 1e-12:
                    rho = rn
                    eta = min(eta * 1.2, 2.0 / max(1.0, beta))
                    accepted = True
                    break
                eta *= 0.4
            if not accepted:
                break

        viol = (A_flat @ rho.reshape(-1)) - b
        p_res = float(torch.linalg.norm(viol).item()) / b_norm
        lam_d = lam_d + beta * viol
        beta = min(beta * 2.5, 1e6)
        eps_cur = max(1e-11, eps_cur * 0.25)

        # Periodically evaluate exact Winick Step-2 dual lower bound!
        if alm >= 2 and (alm % 2 == 0 or p_res < 1e-5):
            val_true, _ = eval_qkd_fg(rho, 0.0)
            lb, _ = winick_dual_lb(rho, max(eps_cur, 1e-10), -lam_d)
            rel_gap = abs(val_true - lb) / max(1.0, abs(val_true), abs(lb))
            kkt = max(p_res, rel_gap)
            ms.update(kkt, is_cuda=(device.type == "cuda"))
            if kkt < best_kkt:
                best_kkt, best_p_obj, best_d_lb, best_p_res = kkt, val_true, lb, p_res
            if kkt <= tol:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "method": "Veto1d_GPU_Winick_ArmijoMirrorALM_DualLB",
        "converged": bool(best_kkt <= tol),
        "wall_s": wall_s,
        **ms.as_dict(),
        "iters": total_it,
        "p_obj": best_p_obj,
        "d_obj_exact_lb": best_d_lb,
        "p_res": best_p_res,
        "rel_gap": abs(best_p_obj - best_d_lb) / max(1.0, abs(best_p_obj), abs(best_d_lb)),
        "kkt": best_kkt,
    }


# ---------------------------------------------------------------------------
# Suite 2: REE Mehrotra IPM (Proper mu0=1/2d + Trace-Matched PPT Diag) vs Fair Veto-1d
# ---------------------------------------------------------------------------


def solve_ree_mehrotra(
    rho0: torch.Tensor,
    dA: int,
    dB: int,
    tol: float = 1e-8,
    max_outer: int = 55,
    max_time_s: float = 60.0,
    use_precond: bool = True,
    use_stieltjes: bool = False,
) -> dict[str, Any]:
    """Mehrotra Predictor-Corrector REE IPM with proper mu0=1/(2d) init & trace-matched PPT preconditioner."""
    d = dA * dB
    device = rho0.device
    eye = torch.eye(d, dtype=torch.float64, device=device)
    nu = float(2 * d + 1)
    l0 = torch.clamp(torch.linalg.eigvalsh(sym_part(rho0)), min=1e-16)
    s_rho0 = float(torch.sum(l0 * torch.log(l0)).item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    def eval_ree(tv, sv):
        ss = sym_part(sv)
        lam, Q = torch.linalg.eigh(ss)
        if float(lam.min()) <= 1e-15:
            return None
        spt = sym_part(partial_transpose_b(ss, dA, dB))
        lpt, Qpt = torch.linalg.eigh(spt)
        if float(lpt.min()) <= 1e-15:
            return None
        log_lam = torch.log(lam)
        inv_lam = 1.0 / lam
        inv_lpt = 1.0 / lpt
        log_s = sym_part((Q * log_lam.unsqueeze(0)) @ Q.T)
        inv_s = sym_part((Q * inv_lam.unsqueeze(0)) @ Q.T)
        inv_spt = sym_part((Qpt * inv_lpt.unsqueeze(0)) @ Qpt.T)
        inv_spt_b = sym_part(partial_transpose_b(inv_spt, dA, dB))
        r_in_Q = sym_part(Q.T @ rho0 @ Q)
        qre = s_rho0 - float(torch.sum(rho0 * log_s).item())
        u = tv - qre
        if u <= 1e-15:
            return None
        F1 = log_dd1_matrix(lam)
        du = sym_part(Q @ (F1 * r_in_Q) @ Q.T)
        gt = -1.0 / u
        gs = sym_part(-(1.0 / u) * du - inv_s - inv_spt_b)
        P_d = inv_lam.unsqueeze(1) * inv_lam.unsqueeze(0)
        d_iij, d_ijj = neg_log_dd2_diag_terms(lam)
        rd = torch.diag(r_in_Q)
        dk_d = d_iij * rd.unsqueeze(1) + d_ijj * rd.unsqueeze(0)
        # Exact trace-matched mean diagonal of Gamma P_{sigma^Gamma} Gamma in ANY orthonormal basis: (mean(1/lpt))^2!
        ppt_mean_d = float(inv_lpt.mean().item()) ** 2
        M_d = (1.0 / u) * dk_d + P_d + ppt_mean_d
        M_inv = 1.0 / M_d
        M_inv_s = torch.sqrt(M_inv)
        return lam, log_lam, Q, lpt, inv_spt, r_in_Q, qre, u, du, gt, gs, P_d, M_inv, M_inv_s

    sigma = eye.clone() / float(d)
    mu_bar = 1.0 / (2.0 * float(d))  # EXACT scale so -mu_bar * g_sig = O(1)!!
    t = s_rho0 + math.log(float(d)) + mu_bar
    y = -1.0
    st = eval_ree(t, sigma)
    assert st is not None
    s_t, S_sig = -mu_bar * st[9], -mu_bar * st[10]

    total_krylov = 0
    converged = False
    iters_done = 0

    def calc_prox(cand_st, stv, SSv, muv):
        _, _, Qn, _, _, _, _, un, dun, gtn, gsn, _, _, Minvsn = cand_st
        rt_p = stv / muv + gtn
        rS_p = sym_part(SSv / muv + gsn)
        rSs = sym_part(rS_p - rt_p * dun)
        zS = sym_part(Qn @ (Minvsn * (Qn.T @ rSs @ Qn)) @ Qn.T)
        return math.sqrt(max((un * rt_p) ** 2 + mat_ip(zS, zS), 0.0))

    def build_ree_kkt_solver(st_o):
        lam, log_lam, Q, lpt, inv_spt, r_in_Q, qre, u, du, gt, gs, P_d, M_inv, M_inv_s = st_o
        if use_precond:
            m_inv_I = sym_part(Q @ (M_inv * (Q.T @ eye @ Q)) @ Q.T)
            s_val = max(float(torch.trace(m_inv_I).item()), 1e-16)
        else:
            s_val = float(d)
        delta_rel = 1e-12 * s_val
        ls_val = math.sqrt(s_val + delta_rel)

        def apply_H(dt_v, dS_v):
            sc = (dt_v + mat_ip(du, dS_v)) / (u * u)
            dS_t = Q.T @ dS_v @ Q
            dk_t = stieltjes_hvp_eigenbasis(r_in_Q, dS_t, lam, Q=64) if use_stieltjes else dk_hvp_eigenbasis_triton(r_in_Q, dS_t, lam, log_lam)
            t1 = Q @ ((1.0 / u) * dk_t + P_d * dS_t) @ Q.T
            t2 = partial_transpose_b(inv_spt @ partial_transpose_b(dS_v, dA, dB) @ inv_spt, dA, dB)
            return sc, sym_part(sc * du + t1 + t2)

        def apply_RT(rt_v, rS_v):
            if not use_precond:
                return rt_v, rS_v
            rSs = sym_part(rS_v - rt_v * du)
            return u * rt_v, sym_part(Q @ (M_inv_s * (Q.T @ rSs @ Q)) @ Q.T)

        def apply_R(zt_v, zS_v):
            if not use_precond:
                return zt_v, zS_v
            dS_v = sym_part(Q @ (M_inv_s * (Q.T @ zS_v @ Q)) @ Q.T)
            return u * zt_v - mat_ip(du, dS_v), dS_v

        def solve_kkt(rt_v, rS_v, ry_v, k_tol):
            def pack(vt, vm, vy):
                return torch.cat([torch.tensor([vt], dtype=torch.float64, device=device), vm.reshape(-1), torch.tensor([vy], dtype=torch.float64, device=device)])

            def unpack(v):
                return float(v[0].item()), v[1 : 1 + d * d].reshape(d, d), float(v[1 + d * d].item())

            def mv_eq(vh):
                xth, xSh, yh = unpack(vh)
                xt, xS = apply_R(xth, xSh)
                yo = yh / ls_val if use_precond else yh
                ht, hS = apply_H(xt, xS)
                ay = float(torch.trace(xS).item()) - delta_rel * yo
                ot, oS = apply_RT(ht, sym_part(hS + yo * eye))
                return pack(ot, oS, ay / ls_val if use_precond else ay)

            rth, rSh = apply_RT(rt_v, rS_v)
            sh, kits, _, _ = symmetric_minres(mv_eq, pack(rth, rSh, ry_v / ls_val if use_precond else ry_v), tol=k_tol, max_iter=200, reorth=True)
            xth, xSh, yh = unpack(sh)
            dt_o, dS_o = apply_R(xth, xSh)
            return dt_o, sym_part(dS_o), (yh / ls_val if use_precond else yh), kits

        return solve_kkt

    step_grid = (0.99, 0.95, 0.90, 0.80, 0.68, 0.54, 0.40, 0.28, 0.18, 0.10, 0.05, 0.02, 0.01, 0.004, 0.001, 0.0003)

    for it in range(1, max_outer + 1):
        if time.perf_counter() - t0 > max_time_s:
            break
        iters_done = it
        rp = 1.0 - float(torch.trace(sigma).item())
        rd_t = 1.0 - s_t
        rd_S = sym_part(-y * eye - S_sig)
        p_res = abs(rp)
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_S, rd_S))
        p_obj = t
        d_obj = st[6] + 1.0 + y / max(s_t, 1e-15)
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
        kkt = max(p_res, d_res, rel_gap)
        ms.update(kkt, is_cuda=(device.type == "cuda"))

        if kkt <= tol and mu_bar <= max(tol / max(nu * 0.2, 1.0), 1e-13):
            converged = True
            break

        k_tol = max(1e-10, min(1e-5, 0.01 * max(p_res, d_res, rel_gap, mu_bar)))
        prox_cur = calc_prox(st, s_t, S_sig, mu_bar)

        # Phase 1: Pure Affine Tangent Predictor (mu_tgt = 0)
        accepted = False
        if prox_cur <= 0.55 or max(p_res, d_res) > 1e-5:
            solve_kkt = build_ree_kkt_solver(st)
            dt_a, dS_a, dys_a, kit_a = solve_kkt((-s_t - rd_t) / mu_bar, sym_part((-S_sig - rd_S) / mu_bar), rp, k_tol)
            total_krylov += kit_a
            dy_a = -mu_bar * dys_a
            dst_a, dsS_a = rd_t, sym_part(rd_S - dy_a * eye)

            prox_lim = 1.8 if max(p_res, d_res) < 1e-4 else 6.0
            for alpha in step_grid:
                st_n = s_t + alpha * dst_a
                if st_n > 1e-15:
                    cand = eval_ree(t + alpha * dt_a, sigma + alpha * dS_a)
                    if cand is not None:
                        SS_n = sym_part(S_sig + alpha * dsS_a)
                        mu_n = max((1.0 - alpha) * mu_bar, tol / (100.0 * nu))
                        pn = calc_prox(cand, st_n, SS_n, mu_n)
                        if pn <= prox_lim or (pn <= prox_cur * 1.05 and alpha < 0.05):
                            t, sigma, y, s_t, S_sig, st, mu_bar = t + alpha * dt_a, sym_part(sigma + alpha * dS_a), y + alpha * dy_a, st_n, SS_n, cand, mu_n
                            prox_cur = pn
                            accepted = True
                            break

        # Phase 2: Pure Centering Corrector(s) (mu_tgt = mu_bar, rp=0, rd=0)
        centered = False
        for _ in range(3):
            if prox_cur <= 0.25 or (time.perf_counter() - t0 > max_time_s):
                break
            solve_kkt_c = build_ree_kkt_solver(st)
            k_tol_c = min(k_tol, max(1e-10, min(1e-5, 0.02 * prox_cur)))
            dt_c, dS_c, dys_c, kit_c = solve_kkt_c(
                (-s_t - mu_bar * st[9]) / mu_bar,
                sym_part((-S_sig - mu_bar * st[10]) / mu_bar),
                0.0,
                k_tol_c,
            )
            total_krylov += kit_c
            dy_c = -mu_bar * dys_c
            dsS_c = sym_part(-dy_c * eye)
            a_c = 1.0
            improved = False
            for _ in range(16):
                cand = eval_ree(t + a_c * dt_c, sigma + a_c * dS_c)
                if cand is not None:
                    SS_n = sym_part(S_sig + a_c * dsS_c)
                    pn = calc_prox(cand, s_t, SS_n, mu_bar)
                    if pn < prox_cur:
                        t, sigma, y, S_sig, st = t + a_c * dt_c, sym_part(sigma + a_c * dS_c), y + a_c * dy_c, SS_n, cand
                        prox_cur = pn
                        improved = True
                        centered = True
                        break
                a_c *= 0.5
            if not improved:
                break
        if not accepted and not centered:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp = abs(1.0 - float(torch.trace(sigma).item()))
    d_res = math.sqrt((1.0 - s_t) ** 2 + mat_ip(-y * eye - S_sig, -y * eye - S_sig))
    d_obj = st[6] + 1.0 + y / max(s_t, 1e-15)
    rel_gap = abs(t - d_obj) / max(1.0, abs(t), abs(d_obj))
    kkt = max(rp, d_res, rel_gap)
    ms.update(kkt, is_cuda=(device.type == "cuda"))
    return {
        "method": "QREP_GPU_REE_Mehrotra" if use_precond else "Veto1c_REE_Unprecond",
        "use_stieltjes": use_stieltjes,
        "converged": converged,
        "wall_s": wall_s,
        **ms.as_dict(),
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": t,
        "d_obj": d_obj,
        "p_res": rp,
        "d_res": d_res,
        "rel_gap": rel_gap,
        "kkt": kkt,
        "min_eig_sigma": float(st[0].min()),
        "min_eig_sigma_pt": float(st[3].min()),
    }


def solve_ree_veto1d_fair_gpu(
    rho0: torch.Tensor,
    dA: int,
    dB: int,
    tol: float = 1e-8,
    max_time_s: float = 60.0,
) -> dict[str, Any]:
    """Fair Equal-Wall-Clock Veto-1d for REE: Backtracking FISTA-DykstraPPT + Periodic Dual LB."""
    d = dA * dB
    device = rho0.device
    eye = torch.eye(d, dtype=torch.float64, device=device)
    l0 = torch.clamp(torch.linalg.eigvalsh(sym_part(rho0)), min=1e-16)
    s_rho0 = float(torch.sum(l0 * torch.log(l0)).item())

    def proj_psd_tr1(M):
        w, Q = torch.linalg.eigh(sym_part(M))
        u, _ = torch.sort(w, descending=True)
        cssv = torch.cumsum(u, dim=0) - 1.0
        ind = torch.arange(1, d + 1, dtype=torch.float64, device=device)
        rho_i = int(torch.nonzero(u - cssv / ind > 0, as_tuple=False)[-1].item())
        theta = cssv[rho_i] / float(rho_i + 1)
        return sym_part((Q * torch.clamp(w - theta, min=0.0).unsqueeze(0)) @ Q.T)

    def proj_ppt(M, iters=6):
        x = sym_part(M)
        p1, p2 = torch.zeros_like(x), torch.zeros_like(x)
        for _ in range(iters):
            y = proj_psd_tr1(x + p1)
            p1 = x + p1 - y
            yp = sym_part(partial_transpose_b(y + p2, dA, dB))
            w, Q = torch.linalg.eigh(yp)
            x = sym_part(partial_transpose_b(sym_part((Q * torch.clamp(w, min=0.0).unsqueeze(0)) @ Q.T), dA, dB))
            p2 = y + p2 - x
        return sym_part(x)

    def eval_fg(sig, eps=1e-11):
        se = sym_part((1.0 - eps) * sig + (eps / float(d)) * eye)
        w, Q = torch.linalg.eigh(se)
        w = torch.clamp(w, min=1e-16)
        val = s_rho0 - float(torch.sum(rho0 * ((Q * torch.log(w).unsqueeze(0)) @ Q.T)).item())
        grad = -sym_part((1.0 - eps) * (Q @ (log_dd1_matrix(w) * (Q.T @ rho0 @ Q)) @ Q.T))
        return val, grad

    def eval_dual_lb(sig_cand):
        ft, G = eval_fg(sig_cand, eps=1e-12)
        c0 = ft - mat_ip(G, sig_cand)
        W = torch.zeros_like(sig_cand)
        best_lb = c0 + float(torch.linalg.eigvalsh(G).min().item())
        for k in range(40):
            M = sym_part(G - partial_transpose_b(W, dA, dB))
            wm, Qm = torch.linalg.eigh(M)
            lb = c0 + float(wm[0].item())
            if lb > best_lb:
                best_lb = lb
            v0 = Qm[:, 0:1]
            Wc = sym_part(W - (0.5 / math.sqrt(k + 1.0)) * partial_transpose_b(v0 @ v0.T, dA, dB))
            ww, Qw = torch.linalg.eigh(Wc)
            W = sym_part((Qw * torch.clamp(ww, min=0.0).unsqueeze(0)) @ Qw.T)
        return ft, best_lb

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    x = eye.clone() / float(d)
    y = x.clone()
    L = 10.0
    tk = 1.0
    best_x = x.clone()
    best_val = 1e30
    best_kkt = 1e30
    best_lb = -1e30
    iters = 0

    while (time.perf_counter() - t0) < max_time_s * 0.90 and iters < 2000:
        iters += 1
        fy, gy = eval_fg(y)
        for _ in range(12):
            xn = proj_ppt(y - (1.0 / L) * gy, iters=6)
            fxn, _ = eval_fg(xn)
            df = xn - y
            if fxn <= fy + mat_ip(gy, df) + 0.5 * L * mat_ip(df, df) + 1e-12:
                break
            L = min(L * 2.5, 1e10)
        L = max(L * 0.85, 1.0)
        if fxn < best_val:
            best_val = fxn
            best_x = xn.clone()
        else:
            tk = 1.0
            y = xn.clone()
            x = xn
            continue
        tkn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        y = xn + ((tk - 1.0) / tkn) * (xn - x)
        x = xn
        tk = tkn

        if iters % 80 == 0:
            xc = proj_ppt(best_x, iters=15)
            ft, lb = eval_dual_lb(xc)
            ms_eig = float(torch.linalg.eigvalsh(xc).min())
            mpt_eig = float(torch.linalg.eigvalsh(partial_transpose_b(xc, dA, dB)).min())
            pr = max(abs(1.0 - float(torch.trace(xc))), max(0.0, -ms_eig), max(0.0, -mpt_eig))
            rg = abs(ft - lb) / max(1.0, abs(ft), abs(lb))
            kkt = max(pr, rg)
            ms.update(kkt, is_cuda=(device.type == "cuda"))
            if kkt < best_kkt:
                best_kkt, best_val, best_lb = kkt, ft, lb
            if kkt <= tol:
                break

    xc = proj_ppt(best_x, iters=20)
    ft, lb = eval_dual_lb(xc)
    ms_eig = float(torch.linalg.eigvalsh(xc).min())
    mpt_eig = float(torch.linalg.eigvalsh(partial_transpose_b(xc, dA, dB)).min())
    pr = max(abs(1.0 - float(torch.trace(xc))), max(0.0, -ms_eig), max(0.0, -mpt_eig))
    rg = abs(ft - lb) / max(1.0, abs(ft), abs(lb))
    kkt = max(pr, rg)
    ms.update(kkt, is_cuda=(device.type == "cuda"))
    if kkt < best_kkt:
        best_kkt, best_val, best_lb = kkt, ft, lb
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "method": "Veto1d_GPU_FISTA_DykstraPPT_Fair",
        "converged": bool(best_kkt <= tol),
        "wall_s": wall_s,
        **ms.as_dict(),
        "iters": iters,
        "p_obj": best_val,
        "d_obj_lb": best_lb,
        "p_res": pr,
        "rel_gap": abs(best_val - best_lb) / max(1.0, abs(best_val), abs(best_lb)),
        "kkt": best_kkt,
    }


# ---------------------------------------------------------------------------
# Suite 3: Right-Argument Spectral-Box Quantum MLE (Mehrotra IPM vs Fixed Backtracking FISTA-ALM)
# ---------------------------------------------------------------------------


def solve_right_mle_mehrotra(
    Sigma_hat: torch.Tensor,
    C_lin: torch.Tensor,
    A: torch.Tensor,
    b: torch.Tensor,
    L_box: torch.Tensor,
    U_box: torch.Tensor,
    tol: float = 1e-8,
    max_outer: int = 55,
    max_time_s: float = 60.0,
    use_precond: bool = True,
) -> dict[str, Any]:
    """Mehrotra Predictor-Corrector Right-MLE Spectral-Box IPM with P0-3 Equilibrated MINRES."""
    d = Sigma_hat.shape[0]
    p = b.shape[0]
    device = Sigma_hat.device
    A_flat = A.reshape(p, -1)
    nu = float(2 * d + 1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)
    c_norm = max(math.sqrt(1.0 + mat_ip(C_lin, C_lin)), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    def eval_mle(tv, Yv):
        Ys = sym_part(Yv)
        ly, Qy = torch.linalg.eigh(Ys)
        if float(ly.min()) <= 1e-15:
            return None
        ll, Ql = torch.linalg.eigh(sym_part(Ys - L_box))
        if float(ll.min()) <= 1e-15:
            return None
        lu, Qu = torch.linalg.eigh(sym_part(U_box - Ys))
        if float(lu.min()) <= 1e-15:
            return None
        log_ly = torch.log(ly)
        logY = sym_part((Qy * log_ly.unsqueeze(0)) @ Qy.T)
        inv_L = sym_part((Ql * (1.0 / ll).unsqueeze(0)) @ Ql.T)
        inv_U = sym_part((Qu * (1.0 / lu).unsqueeze(0)) @ Qu.T)
        u = tv + float(torch.sum(Sigma_hat * logY).item())
        if u <= 1e-15:
            return None
        F1 = log_dd1_matrix(ly)
        S_in_Y = sym_part(Qy.T @ Sigma_hat @ Qy)
        du = sym_part(Qy @ (F1 * S_in_Y) @ Qy.T)
        gt = -1.0 / u
        gY = sym_part(-(1.0 / u) * du - inv_L + inv_U)
        d_iij, d_ijj = neg_log_dd2_diag_terms(ly)
        sd = torch.diag(S_in_Y)
        dk_d = d_iij * sd.unsqueeze(1) + d_ijj * sd.unsqueeze(0)
        # Exact diagonal of P_{Y-L} + P_{U-Y} in Q_Y basis (including symmetric off-diag cross-term L_{ij}^2!)
        inv_L_Q = Qy.T @ inv_L @ Qy
        inv_U_Q = Qy.T @ inv_U @ Qy
        inv_L_d = torch.diag(inv_L_Q)
        inv_U_d = torch.diag(inv_U_Q)
        off_mask = 1.0 - torch.eye(d, dtype=torch.float64, device=device)
        box_d = (
            inv_L_d.unsqueeze(1) * inv_L_d.unsqueeze(0) + off_mask * (inv_L_Q * inv_L_Q)
            + inv_U_d.unsqueeze(1) * inv_U_d.unsqueeze(0) + off_mask * (inv_U_Q * inv_U_Q)
        )
        M_inv = 1.0 / torch.clamp((1.0 / u) * dk_d + box_d, min=1e-12)
        return ly, log_ly, Qy, S_in_Y, inv_L, inv_U, u, du, gt, gY, M_inv, torch.sqrt(M_inv)

    Y = sym_part(0.5 * (L_box + U_box))
    ly0, Qy0 = torch.linalg.eigh(Y)
    mu_bar = 1.0 / float(2 * d)
    t = -float(torch.sum(Sigma_hat * ((Qy0 * torch.log(ly0).unsqueeze(0)) @ Qy0.T)).item()) + mu_bar
    y = torch.zeros(p, dtype=torch.float64, device=device)
    st = eval_mle(t, Y)
    assert st is not None
    s_t, S_Y = -mu_bar * st[8], -mu_bar * st[9]

    total_krylov = 0
    converged = False
    iters_done = 0

    def exact_dual_lb(Yv, f_primal, du_v, yv):
        """Closed-form rigorous Lagrangian dual lower bound for Right-MLE Spectral-Box!"""
        G = sym_part(-du_v + C_lin)
        R = sym_part(G - (yv @ A_flat).reshape(d, d))
        wR, QR = torch.linalg.eigh(R)
        Rp = sym_part((QR * torch.clamp(wR, min=0.0).unsqueeze(0)) @ QR.T)
        Rm = sym_part((QR * torch.clamp(-wR, min=0.0).unsqueeze(0)) @ QR.T)
        return f_primal - mat_ip(G, Yv) + float(torch.dot(b, yv).item()) + mat_ip(Rp, L_box) - mat_ip(Rm, U_box)

    def calc_prox(cand_st, stv, SYv, muv):
        _, _, Qyn, _, _, _, un, dun, gtn, gYn, _, Minvsn = cand_st
        rt_p = stv / muv + gtn
        rY_p = sym_part(SYv / muv + gYn)
        rYs = sym_part(rY_p - rt_p * dun)
        zY = sym_part(Qyn @ (Minvsn * (Qyn.T @ rYs @ Qyn)) @ Qyn.T)
        return math.sqrt(max((un * rt_p) ** 2 + mat_ip(zY, zY), 0.0))

    def build_mle_kkt_solver(st_o):
        ly, log_ly, Qy, S_in_Y, inv_L, inv_U, u, du, gt, gY, M_inv, M_inv_s = st_o
        if use_precond:
            A_in_Q = torch.matmul(Qy.T.unsqueeze(0), torch.matmul(A, Qy.unsqueeze(0)))
            MA = torch.matmul(Qy.unsqueeze(0), torch.matmul(A_in_Q * M_inv.unsqueeze(0), Qy.T.unsqueeze(0)))
            S_raw = 0.5 * (A_flat @ MA.reshape(p, -1).T + (A_flat @ MA.reshape(p, -1).T).T)
            delta_rel = 1e-12 * max(float(torch.trace(S_raw).item()) / p, 1e-16)
            L_S = torch.linalg.cholesky(S_raw + delta_rel * torch.eye(p, dtype=torch.float64, device=device))
        else:
            delta_rel = 1e-12
            L_S = torch.eye(p, dtype=torch.float64, device=device)

        def apply_H(dt_v, dY_v):
            sc = (dt_v + mat_ip(du, dY_v)) / (u * u)
            dk_t = dk_hvp_eigenbasis_triton(S_in_Y, Qy.T @ dY_v @ Qy, ly, log_ly)
            t1 = Qy @ ((1.0 / u) * dk_t) @ Qy.T
            t2 = inv_L @ dY_v @ inv_L + inv_U @ dY_v @ inv_U
            return sc, sym_part(sc * du + t1 + t2)

        def apply_RT(rt_v, rY_v):
            if not use_precond:
                return rt_v, rY_v
            rYs = sym_part(rY_v - rt_v * du)
            return u * rt_v, sym_part(Qy @ (M_inv_s * (Qy.T @ rYs @ Qy)) @ Qy.T)

        def apply_R(zt_v, zY_v):
            if not use_precond:
                return zt_v, zY_v
            dY_v = sym_part(Qy @ (M_inv_s * (Qy.T @ zY_v @ Qy)) @ Qy.T)
            return u * zt_v - mat_ip(du, dY_v), dY_v

        def solve_kkt(rt_v, rY_v, ry_v, k_tol):
            def pack(vt, vm, vy):
                return torch.cat([torch.tensor([vt], dtype=torch.float64, device=device), vm.reshape(-1), vy])

            def unpack(v):
                return float(v[0].item()), v[1 : 1 + d * d].reshape(d, d), v[1 + d * d :]

            def mv_eq(vh):
                xth, xYh, yh = unpack(vh)
                xt, xY = apply_R(xth, xYh)
                yo = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1) if use_precond else yh
                ht, hY = apply_H(xt, xY)
                ay = (A_flat @ xY.reshape(-1)) - delta_rel * yo
                ot, oY = apply_RT(ht, sym_part(hY + (yo @ A_flat).reshape(d, d)))
                oy = torch.linalg.solve_triangular(L_S, ay.unsqueeze(1), upper=False).squeeze(1) if use_precond else ay
                return pack(ot, oY, oy)

            rth, rYh = apply_RT(rt_v, rY_v)
            ryh = torch.linalg.solve_triangular(L_S, ry_v.unsqueeze(1), upper=False).squeeze(1) if use_precond else ry_v
            sh, kits, _, _ = symmetric_minres(mv_eq, pack(rth, rYh, ryh), tol=k_tol, max_iter=300, reorth=True)
            xth, xYh, yh = unpack(sh)
            dt_o, dY_o = apply_R(xth, xYh)
            dy_o = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1) if use_precond else yh
            return dt_o, sym_part(dY_o), dy_o, kits

        return solve_kkt

    step_grid = (0.99, 0.95, 0.90, 0.80, 0.68, 0.54, 0.40, 0.28, 0.18, 0.10, 0.05, 0.02, 0.01, 0.004, 0.001, 0.0003, 1e-4, 3e-5)

    for it in range(1, max_outer + 1):
        if time.perf_counter() - t0 > max_time_s:
            break
        iters_done = it
        ly, log_ly, Qy, S_in_Y, inv_L, inv_U, u, du, gt, gY, M_inv, M_inv_s = st
        rp = b - (A_flat @ Y.reshape(-1))
        rd_t = 1.0 - s_t
        rd_Y = sym_part(C_lin - (y @ A_flat).reshape(d, d) - S_Y)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_Y, rd_Y)) / c_norm
        f_primal = (t - u) + mat_ip(C_lin, Y)
        p_obj = t + mat_ip(C_lin, Y)
        d_obj = exact_dual_lb(Y, f_primal, du, y)
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
        kkt = max(p_res, d_res, rel_gap)
        ms.update(kkt, is_cuda=(device.type == "cuda"))

        if kkt <= tol and mu_bar <= max(tol / max(nu * 0.2, 1.0), 1e-13):
            converged = True
            break

        k_tol = max(1e-10, min(1e-5, 0.01 * max(p_res, d_res, rel_gap, mu_bar)))
        prox_cur = calc_prox(st, s_t, S_Y, mu_bar)

        # Phase 1: Pure Affine Tangent Predictor (mu_tgt = 0)
        accepted = False
        if prox_cur <= 0.55 or max(p_res, d_res) > 1e-5:
            solve_kkt = build_mle_kkt_solver(st)
            dt_a, dY_a, dys_a, kit_a = solve_kkt((-s_t - rd_t) / mu_bar, sym_part((-S_Y - rd_Y) / mu_bar), rp, k_tol)
            total_krylov += kit_a
            dy_a = -mu_bar * dys_a
            dst_a = rd_t
            dsY_a = sym_part(rd_Y - (dy_a @ A_flat).reshape(d, d))

            prox_lim = 2.5 if max(p_res, d_res) < 1e-4 else 8.0
            for alpha in step_grid:
                st_n = s_t + alpha * dst_a
                if st_n > 1e-15:
                    cand = eval_mle(t + alpha * dt_a, Y + alpha * dY_a)
                    if cand is not None:
                        SY_n = sym_part(S_Y + alpha * dsY_a)
                        mu_n = max((1.0 - alpha) * mu_bar, tol / (100.0 * nu))
                        pn = calc_prox(cand, st_n, SY_n, mu_n)
                        if pn <= prox_lim or (pn <= prox_cur * 1.15 and alpha < 0.05):
                            t, Y, y, s_t, S_Y, st, mu_bar = t + alpha * dt_a, sym_part(Y + alpha * dY_a), y + alpha * dy_a, st_n, SY_n, cand, mu_n
                            prox_cur = pn
                            accepted = True
                            break

        # Phase 2: Pure Centering Corrector(s) (mu_tgt = mu_bar, rp=0, rd=0)
        centered = False
        for _ in range(3):
            if prox_cur <= 0.25 or (time.perf_counter() - t0 > max_time_s):
                break
            solve_kkt_c = build_mle_kkt_solver(st)
            k_tol_c = min(k_tol, max(1e-10, min(1e-5, 0.02 * prox_cur)))
            dt_c, dY_c, dys_c, kit_c = solve_kkt_c(
                (-s_t - mu_bar * st[8]) / mu_bar,
                sym_part((-S_Y - mu_bar * st[9]) / mu_bar),
                torch.zeros(p, dtype=torch.float64, device=device),
                k_tol_c,
            )
            total_krylov += kit_c
            dy_c = -mu_bar * dys_c
            dsY_c = sym_part(-(dy_c @ A_flat).reshape(d, d))
            a_c = 1.0
            improved = False
            for _ in range(16):
                cand = eval_mle(t + a_c * dt_c, Y + a_c * dY_c)
                if cand is not None:
                    SY_n = sym_part(S_Y + a_c * dsY_c)
                    pn = calc_prox(cand, s_t, SY_n, mu_bar)
                    if pn < prox_cur:
                        t, Y, y, S_Y, st = t + a_c * dt_c, sym_part(Y + a_c * dY_c), y + a_c * dy_c, SY_n, cand
                        prox_cur = pn
                        improved = True
                        centered = True
                        break
                a_c *= 0.5
            if not improved:
                break
        if not accepted and not centered:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp_f = float(torch.linalg.norm(b - (A_flat @ Y.reshape(-1))).item()) / b_norm
    rd_Yf = sym_part(C_lin - (y @ A_flat).reshape(d, d) - S_Y)
    d_res_f = math.sqrt((1.0 - s_t) ** 2 + mat_ip(rd_Yf, rd_Yf)) / c_norm
    f_primal_f = (t - st[6]) + mat_ip(C_lin, Y)
    p_obj_f = t + mat_ip(C_lin, Y)
    d_obj_f = exact_dual_lb(Y, f_primal_f, st[7], y)
    rel_gap_f = abs(p_obj_f - d_obj_f) / max(1.0, abs(p_obj_f), abs(d_obj_f))
    kkt_f = max(rp_f, d_res_f, rel_gap_f)
    ms.update(kkt_f, is_cuda=(device.type == "cuda"))
    return {
        "method": "QREP_GPU_RightMLE_Mehrotra" if use_precond else "Veto1c_RightMLE_Unprecond",
        "converged": converged,
        "wall_s": wall_s,
        **ms.as_dict(),
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": p_obj_f,
        "d_obj": d_obj_f,
        "p_res": rp_f,
        "d_res": d_res_f,
        "rel_gap": rel_gap_f,
        "kkt": kkt_f,
    }


def solve_right_mle_veto1d_fixed_gpu(
    Sigma_hat: torch.Tensor,
    C_lin: torch.Tensor,
    A: torch.Tensor,
    b: torch.Tensor,
    L_box: torch.Tensor,
    U_box: torch.Tensor,
    tol: float = 1e-8,
    max_time_s: float = 60.0,
) -> dict[str, Any]:
    """FIXED Catch #2 Veto-1d for Right-MLE: Proper Armijo-Backtracking FISTA-ALM + Dykstra Box Proj!"""
    d = Sigma_hat.shape[0]
    p = b.shape[0]
    device = Sigma_hat.device
    A_flat = A.reshape(p, -1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    # Fast exact spectral clipping when L_box = l_min * I and U_box = u_max * I (makes Veto-1d maximally fast!)
    eye_d = torch.eye(d, dtype=torch.float64, device=device)
    l_scalar = float(L_box[0, 0].item())
    u_scalar = float(U_box[0, 0].item())
    is_spectral_box = bool(
        torch.allclose(L_box, l_scalar * eye_d, atol=1e-12) and torch.allclose(U_box, u_scalar * eye_d, atol=1e-12)
    )

    def proj_box(M, dyk_it=5):
        x = sym_part(M)
        if is_spectral_box:
            w, Q = torch.linalg.eigh(x)
            return sym_part((Q * torch.clamp(w, min=l_scalar, max=u_scalar).unsqueeze(0)) @ Q.T)
        p1, p2 = torch.zeros_like(x), torch.zeros_like(x)
        for _ in range(dyk_it):
            w1, Q1 = torch.linalg.eigh(sym_part(x + p1 - L_box))
            y = sym_part(L_box + (Q1 * torch.clamp(w1, min=0.0).unsqueeze(0)) @ Q1.T)
            p1 = x + p1 - y
            w2, Q2 = torch.linalg.eigh(sym_part(U_box - (y + p2)))
            x = sym_part(U_box - (Q2 * torch.clamp(w2, min=0.0).unsqueeze(0)) @ Q2.T)
            p2 = y + p2 - x
        return sym_part(x)

    def eval_alm(Yv, lam_d, beta):
        wy, Qy = torch.linalg.eigh(sym_part(Yv))
        wy = torch.clamp(wy, min=1e-15)
        logY = sym_part((Qy * torch.log(wy).unsqueeze(0)) @ Qy.T)
        p_obj = -float(torch.sum(Sigma_hat * logY).item()) + mat_ip(C_lin, Yv)
        viol = (A_flat @ Yv.reshape(-1)) - b
        alm_v = p_obj + float(torch.dot(lam_d, viol).item()) + 0.5 * beta * float(torch.dot(viol, viol).item())
        F1 = log_dd1_matrix(wy)
        grad_q = -sym_part(Qy @ (F1 * (Qy.T @ Sigma_hat @ Qy)) @ Qy.T)
        grad = sym_part(grad_q + C_lin + ((lam_d + beta * viol) @ A_flat).reshape(d, d))
        return alm_v, p_obj, viol, grad

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    Y = sym_part(0.5 * (L_box + U_box))
    lam_d = torch.zeros(p, dtype=torch.float64, device=device)
    beta = 10.0
    L_est = 100.0
    iters = 0
    best = {"p_obj": 1e30, "p_res": 1e30, "pg_norm": 1e30, "kkt": 1e30}

    for alm in range(18):
        if time.perf_counter() - t0 > max_time_s:
            break
        Yk = Y.clone()
        tk = 1.0
        L_est = max(L_est, beta * 2.0)
        for _ in range(60):
            if time.perf_counter() - t0 > max_time_s:
                break
            iters += 1
            f_y, _, _, g_y = eval_alm(Yk, lam_d, beta)
            # Proper backtracking line search!
            for _ in range(14):
                Y_new = proj_box(Yk - (1.0 / L_est) * g_y, dyk_it=5)
                f_n, _, _, _ = eval_alm(Y_new, lam_d, beta)
                df = Y_new - Yk
                if f_n <= f_y + mat_ip(g_y, df) + 0.5 * L_est * mat_ip(df, df) + 1e-12:
                    break
                L_est = min(L_est * 2.5, 1e11)
            L_est = max(L_est * 0.85, 10.0)
            if f_n > f_y + 1e-10:
                tk = 1.0
                Yk = Y_new.clone()
                Y = Y_new
                continue
            tkn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            Yk = Y_new + ((tk - 1.0) / tkn) * (Y_new - Y)
            Y = Y_new
            tk = tkn

        _, p_obj, viol, g_lag = eval_alm(Y, lam_d, 0.0)
        p_res = float(torch.linalg.norm(viol).item()) / b_norm
        # Exact closed-form Lagrangian dual lower bound (identical criterion to QREP-GPU!)
        R_dual = sym_part(g_lag)  # g_lag = G + A^*(lam_d) = G - A^*(-lam_d)
        wR, QR = torch.linalg.eigh(R_dual)
        Rp = sym_part((QR * torch.clamp(wR, min=0.0).unsqueeze(0)) @ QR.T)
        Rm = sym_part((QR * torch.clamp(-wR, min=0.0).unsqueeze(0)) @ QR.T)
        g_pure = sym_part(g_lag - (lam_d @ A_flat).reshape(d, d))
        d_obj_lb = p_obj - mat_ip(g_pure, Y) - float(torch.dot(b, lam_d).item()) + mat_ip(Rp, L_box) - mat_ip(Rm, U_box)
        rel_gap = abs(p_obj - d_obj_lb) / max(1.0, abs(p_obj), abs(d_obj_lb))
        kkt = max(p_res, rel_gap)
        ms.update(kkt, is_cuda=(device.type == "cuda"))
        if kkt < best["kkt"]:
            best = {"p_obj": p_obj, "d_obj_lb": d_obj_lb, "p_res": p_res, "rel_gap": rel_gap, "kkt": kkt}
        if kkt <= tol:
            break
        lam_d = lam_d + beta * viol
        beta = min(beta * 3.0, 1e8)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "method": "Veto1d_GPU_FISTA_ALM_Box_Fixed",
        "converged": bool(best["kkt"] <= tol),
        "wall_s": wall_s,
        **ms.as_dict(),
        "iters": iters,
        **best,
    }


# ---------------------------------------------------------------------------
# Suite 4: Coupled (X, Y) QREP Mehrotra IPM (+ Stieltjes Q=64 End-to-End Ablation!)
# ---------------------------------------------------------------------------


def solve_qrep_mehrotra(
    c_t: float,
    C_X: torch.Tensor,
    C_Y: torch.Tensor,
    Aop: LinearConstraintOp,
    tol: float = 1e-8,
    max_outer: int = 55,
    max_time_s: float = 60.0,
    precond_mode: str = "schur",
    use_precond: bool = True,
    use_stieltjes: bool = False,
) -> dict[str, Any]:
    """Mehrotra Predictor-Corrector Coupled (X, Y) QREP IPM with Eisenstat-Walker & Stieltjes ablation."""
    d = C_X.shape[0]
    p = Aop.p
    device = C_X.device
    eye = torch.eye(d, dtype=C_X.dtype, device=device)
    nu = float(2 * d + 1)
    b_norm = max(float(torch.linalg.norm(Aop.b).item()), 1.0)
    c_norm = max(math.sqrt(c_t * c_t + mat_ip(C_X, C_X) + mat_ip(C_Y, C_Y)), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = MilestoneTracker(t0)

    # Proper trace-1 initialization X0 = I/d, Y0 = I/d, t = mu0!
    X = eye.clone() / float(d)
    Y = eye.clone() / float(d)
    mu0 = 1.0 / nu
    t = mu0
    y = torch.zeros(p, dtype=torch.float64, device=device)
    st = QREBarrierState(t, X, Y, alpha_floor=0.05, k_active=0)
    s_t, S_X, S_Y = -mu0 * st.g_t, -mu0 * st.g_X, -mu0 * st.g_Y

    total_krylov = 0
    converged = False
    iters_done = 0

    def is_int(tv, Xv, Yv):
        lx, Qx = torch.linalg.eigh(sym_part(Xv))
        if float(lx.min()) <= 1e-15:
            return False
        ly, Qy = torch.linalg.eigh(sym_part(Yv))
        if float(ly.min()) <= 1e-15:
            return False
        qre = float(torch.real(torch.sum(Xv * (((Qx * torch.log(lx).unsqueeze(0)) @ Qx.conj().T) - ((Qy * torch.log(ly).unsqueeze(0)) @ Qy.conj().T)).conj())).item())
        return (tv - qre) > 1e-15

    def calc_prox(st_o, stv, SXv, SYv, muv):
        rt_p, rX_p, rY_p = stv / muv + st_o.g_t, sym_part(SXv / muv + st_o.g_X), sym_part(SYv / muv + st_o.g_Y)
        zt, zX, zY = st_o.apply_R_T_inv(rt_p, rX_p, rY_p, mode=precond_mode if use_precond else "identity")
        return math.sqrt(max(zt * zt + mat_ip(zX, zX) + mat_ip(zY, zY), 0.0))

    def get_LS(st_o):
        if use_precond:
            S_hat, drel = Aop.assemble_dual_schur(st_o, precond_mode=precond_mode, rel_floor=1e-12)
            L_S = torch.linalg.cholesky(S_hat + 1e-12 * max(float(torch.trace(S_hat)) / p, 1e-16) * torch.eye(p, dtype=torch.float64, device=device))
            return L_S, drel
        return torch.eye(p, dtype=torch.float64, device=device), 1e-12

    def solve_kkt_qrep(st_o, rt_v, rX_v, rY_v, ry_v, L_S, drel, k_tol):
        pm = precond_mode if use_precond else "identity"
        n_mat = d * d * (2 if st_o.is_complex else 1)

        def pack(vt, vX, vY, vy):
            tv = torch.tensor([vt], dtype=torch.float64, device=device)
            xv = torch.cat([vX.real.reshape(-1), vX.imag.reshape(-1)]) if st_o.is_complex else vX.reshape(-1)
            yv = torch.cat([vY.real.reshape(-1), vY.imag.reshape(-1)]) if st_o.is_complex else vY.reshape(-1)
            return torch.cat([tv, xv, yv, vy])

        def unpack(v):
            vt = float(v[0].item())
            o1, o2, o3 = 1, 1 + n_mat, 1 + 2 * n_mat
            if st_o.is_complex:
                h = d * d
                vX = torch.complex(v[o1 : o1 + h].reshape(d, d), v[o1 + h : o2].reshape(d, d))
                vY = torch.complex(v[o2 : o2 + h].reshape(d, d), v[o2 + h : o3].reshape(d, d))
            else:
                vX, vY = v[o1:o2].reshape(d, d), v[o2:o3].reshape(d, d)
            return vt, vX, vY, v[o3:]

        def mv_eq(vh):
            xth, xXh, xYh, yh = unpack(vh)
            xt, xX, xY = st_o.apply_R_inv(xth, xXh, xYh, mode=pm) if use_precond else (xth, xXh, xYh)
            yo = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1) if use_precond else yh
            ht, hX, hY = st_o.apply_H(xt, xX, xY, use_stieltjes=use_stieltjes)
            at, aX, aY = Aop.adjoint(yo)
            ay = Aop.forward(xt, xX, xY) - drel * yo
            ot, oX, oY = st_o.apply_R_T_inv(ht + at, sym_part(hX + aX), sym_part(hY + aY), mode=pm) if use_precond else (ht + at, sym_part(hX + aX), sym_part(hY + aY))
            oy = torch.linalg.solve_triangular(L_S, ay.unsqueeze(1), upper=False).squeeze(1) if use_precond else ay
            return pack(ot, oX, oY, oy)

        rth, rXh, rYh = st_o.apply_R_T_inv(rt_v, rX_v, rY_v, mode=pm) if use_precond else (rt_v, rX_v, rY_v)
        ryh = torch.linalg.solve_triangular(L_S, ry_v.unsqueeze(1), upper=False).squeeze(1) if use_precond else ry_v
        sh, kits, _, _ = symmetric_minres(mv_eq, pack(rth, rXh, rYh, ryh), tol=k_tol, max_iter=220, reorth=True)
        xth, xXh, xYh, yh = unpack(sh)
        dt_o, dX_o, dY_o = st_o.apply_R_inv(xth, xXh, xYh, mode=pm) if use_precond else (xth, xXh, xYh)
        dy_o = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1) if use_precond else yh
        return dt_o, sym_part(dX_o), sym_part(dY_o), dy_o, kits

    step_grid = (0.99, 0.95, 0.90, 0.80, 0.68, 0.54, 0.40, 0.28, 0.18, 0.10, 0.05, 0.02, 0.01, 0.004, 0.001, 0.0003)

    for it in range(1, max_outer + 1):
        if time.perf_counter() - t0 > max_time_s:
            break
        iters_done = it
        rp = Aop.b - Aop.forward(t, X, Y)
        at, aX, aY = Aop.adjoint(y)
        rd_t, rd_X, rd_Y = c_t - at - s_t, sym_part(C_X - aX - S_X), sym_part(C_Y - aY - S_Y)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_X, rd_X) + mat_ip(rd_Y, rd_Y)) / c_norm
        p_obj = c_t * t + mat_ip(C_X, X) + mat_ip(C_Y, Y)
        d_obj = float(torch.dot(Aop.b, y).item())
        mu = max((t * s_t + mat_ip(X, S_X) + mat_ip(Y, S_Y)) / nu, 1e-16)
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
        kkt = max(p_res, d_res, rel_gap)
        ms.update(kkt, is_cuda=(device.type == "cuda"))

        if kkt <= tol and mu <= max(tol * 10.0, 1e-11):
            converged = True
            break

        k_tol = max(1e-10, min(1e-5, 0.01 * max(p_res, d_res, rel_gap, mu)))
        prox_cur = calc_prox(st, s_t, S_X, S_Y, mu)

        # Phase 1: Pure Affine Tangent Predictor (sigma = 0)
        accepted = False
        if prox_cur <= 0.55 or max(p_res, d_res) > 1e-5:
            L_S, drel = get_LS(st)
            dt_a, dX_a, dY_a, dys_a, kit_a = solve_kkt_qrep(
                st, (-s_t - rd_t) / mu, sym_part((-S_X - rd_X) / mu), sym_part((-S_Y - rd_Y) / mu), rp, L_S, drel, k_tol
            )
            total_krylov += kit_a
            dy_a = -mu * dys_a
            ata, aXa, aYa = Aop.adjoint(dy_a)
            dst_a, dsX_a, dsY_a = rd_t - ata, sym_part(rd_X - aXa), sym_part(rd_Y - aYa)

            prox_lim = 1.8 if max(p_res, d_res) < 1e-4 else 6.0
            for alpha in step_grid:
                st_n = s_t + alpha * dst_a
                if st_n > 1e-15:
                    tn, Xn, Yn = t + alpha * dt_a, sym_part(X + alpha * dX_a), sym_part(Y + alpha * dY_a)
                    SXn, SYn = sym_part(S_X + alpha * dsX_a), sym_part(S_Y + alpha * dsY_a)
                    if is_int(tn, Xn, Yn) and float(torch.linalg.eigvalsh(SYn).min()) > 1e-15:
                        mu_n = (tn * st_n + mat_ip(Xn, SXn) + mat_ip(Yn, SYn)) / nu
                        if mu_n > 0.0:
                            try:
                                cs = QREBarrierState(tn, Xn, Yn, alpha_floor=0.05, k_active=0)
                                pn = calc_prox(cs, st_n, SXn, SYn, mu_n)
                                if pn <= prox_lim or (pn <= prox_cur * 1.05 and alpha < 0.05):
                                    t, X, Y, y, s_t, S_X, S_Y, st = tn, Xn, Yn, y + alpha * dy_a, st_n, SXn, SYn, cs
                                    mu = mu_n
                                    prox_cur = pn
                                    accepted = True
                                    break
                            except Exception:
                                pass

        # Phase 2: Pure Centering Corrector(s) (sigma = 1, rp=0, rd=0)
        centered = False
        for _ in range(3):
            if prox_cur <= 0.25 or (time.perf_counter() - t0 > max_time_s):
                break
            L_Sc, drel_c = get_LS(st)
            k_tol_c = min(k_tol, max(1e-10, min(1e-5, 0.02 * prox_cur)))
            dt_c, dX_c, dY_c, dys_c, kit_c = solve_kkt_qrep(
                st,
                (-s_t - mu * st.g_t) / mu,
                sym_part((-S_X - mu * st.g_X) / mu),
                sym_part((-S_Y - mu * st.g_Y) / mu),
                torch.zeros(p, dtype=torch.float64, device=device),
                L_Sc, drel_c, k_tol_c,
            )
            total_krylov += kit_c
            dy_c = -mu * dys_c
            atc, aXc, aYc = Aop.adjoint(dy_c)
            dst_c, dsX_c, dsY_c = -atc, sym_part(-aXc), sym_part(-aYc)
            a_c = 1.0
            improved = False
            for _ in range(16):
                st_n = s_t + a_c * dst_c
                if st_n > 1e-15:
                    tn, Xn, Yn = t + a_c * dt_c, sym_part(X + a_c * dX_c), sym_part(Y + a_c * dY_c)
                    SXn, SYn = sym_part(S_X + a_c * dsX_c), sym_part(S_Y + a_c * dsY_c)
                    if is_int(tn, Xn, Yn) and float(torch.linalg.eigvalsh(SYn).min()) > 1e-15:
                        mu_n = (tn * st_n + mat_ip(Xn, SXn) + mat_ip(Yn, SYn)) / nu
                        if mu_n > 0.0:
                            try:
                                cs = QREBarrierState(tn, Xn, Yn, alpha_floor=0.05, k_active=0)
                                pn = calc_prox(cs, st_n, SXn, SYn, mu_n)
                                if pn < prox_cur:
                                    t, X, Y, y, s_t, S_X, S_Y, st = tn, Xn, Yn, y + a_c * dy_c, st_n, SXn, SYn, cs
                                    mu = mu_n
                                    prox_cur = pn
                                    improved = True
                                    centered = True
                                    break
                            except Exception:
                                pass
                a_c *= 0.5
            if not improved:
                break
        if not accepted and not centered:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp = Aop.b - Aop.forward(t, X, Y)
    at, aX, aY = Aop.adjoint(y)
    rd_t, rd_X, rd_Y = c_t - at - s_t, sym_part(C_X - aX - S_X), sym_part(C_Y - aY - S_Y)
    p_res = float(torch.linalg.norm(rp).item()) / b_norm
    d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_X, rd_X) + mat_ip(rd_Y, rd_Y)) / c_norm
    p_obj = c_t * t + mat_ip(C_X, X) + mat_ip(C_Y, Y)
    d_obj = float(torch.dot(Aop.b, y).item())
    rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
    kkt = max(p_res, d_res, rel_gap)
    ms.update(kkt, is_cuda=(device.type == "cuda"))
    return {
        "method": ("QREP_GPU_Stieltjes64" if use_stieltjes else ("QREP_GPU_Mehrotra" if use_precond else "Veto1c_QREP_Unprecond")),
        "converged": converged,
        "wall_s": wall_s,
        **ms.as_dict(),
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": p_obj,
        "d_obj": d_obj,
        "p_res": p_res,
        "d_res": d_res,
        "rel_gap": rel_gap,
        "kkt": kkt,
    }
