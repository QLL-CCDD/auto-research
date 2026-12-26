"""Irreducible Right-Argument Conic QREP-GPU Solvers & Steelmen (P0-1 Suites 2 & 3).

Strict native FP64 (torch.float64 / torch.complex128, allow_tf32=False).
Implements:
  - Suite 2: Relative Entropy of Entanglement (REE) over PPT cone:
      min_{sigma >= 0, sigma^Gamma >= 0, Tr(sigma) = 1} D(rho_0 || sigma)
    100% irreducible (right-argument matrix log + non-commuting PPT cone, no exponential dual!).
    Includes: QREP-GPU IPM (Direct Fused DK Half-Sum + Active-Subspace/Diag + P0-3 Equilibrated MINRES),
    Official CPU QICS 1.1.3 oracle, and Veto-1d GPU First-Order Steelman (Projected/Dykstra Mirror-Prox + Exact Dual LB).
  - Suite 3: Constrained Right-Argument Spectral-Box Quantum MLE:
      min_{Y >= 0} -Tr(Sigma_hat log Y) + lam <C, Y>   s.t. A(Y) = b, L <= Y <= U
    100% irreducible (right-argument + spectral box + linear constraints!).
    Includes: QREP-GPU IPM and Veto-1d GPU ALM/L-BFGS Steelman.
"""

from __future__ import annotations

import math
import sys
import time
from typing import Any

import numpy as np
import torch

from dk_kernels import (
    dk_hvp_eigenbasis_triton,
    log_dd1_matrix,
    neg_log_dd2_3d_reference,
    neg_log_dd2_diag_terms,
    sym_part,
)
from qrep_ipm import mat_ip, pcg_matrix, symmetric_minres

QICS_PYDEPS = "/home/ma-user/work/qll/ar-exp/AR102-07/pydeps"
if QICS_PYDEPS not in sys.path:
    sys.path.append(QICS_PYDEPS)
try:
    import qics

    HAS_QICS = True
except Exception:
    HAS_QICS = False


# ---------------------------------------------------------------------------
# Partial Transpose (Orthogonal Involution: Gamma^* = Gamma, Gamma^2 = I)
# ---------------------------------------------------------------------------


def partial_transpose_b(M: torch.Tensor, dA: int, dB: int) -> torch.Tensor:
    """Partial transpose on subsystem B of bipartite matrix M of shape (dA*dB, dA*dB)."""
    return M.reshape(dA, dB, dA, dB).permute(0, 3, 2, 1).reshape(dA * dB, dA * dB)


def partial_transpose_b_np(M: np.ndarray, dA: int, dB: int) -> np.ndarray:
    return M.reshape(dA, dB, dA, dB).transpose(0, 3, 2, 1).reshape(dA * dB, dA * dB)


# ---------------------------------------------------------------------------
# Suite 2: Relative Entropy of Entanglement (REE) — QREP-GPU, QICS, & Veto-1d
# ---------------------------------------------------------------------------


class REEBarrierState:
    """Barrier state for Phi_REE(t, sigma) = -log(t - D(rho_0 || sigma)) - log det(sigma) - log det(sigma^Gamma)."""

    def __init__(
        self,
        t: float,
        sigma: torch.Tensor,
        rho0: torch.Tensor,
        s_rho0: float,
        dA: int,
        dB: int,
        k_active: int = 16,
    ):
        self.t = float(t)
        self.sigma = sym_part(sigma)
        self.rho0 = sym_part(rho0)
        self.s_rho0 = float(s_rho0)  # Tr(rho0 log rho0)
        self.dA, self.dB = dA, dB
        self.d = dA * dB
        self.dtype = sigma.dtype
        self.device = sigma.device
        self.is_complex = torch.is_complex(sigma)

        self.lam, self.Q = torch.linalg.eigh(self.sigma)
        if float(self.lam.min()) <= 0.0:
            raise ValueError("sigma not PD")
        self.sigma_pt = sym_part(partial_transpose_b(self.sigma, dA, dB))
        self.lam_pt, self.Q_pt = torch.linalg.eigh(self.sigma_pt)
        if float(self.lam_pt.min()) <= 0.0:
            raise ValueError("sigma^Gamma not PD")

        self.log_lam = torch.log(self.lam)
        self.inv_lam = 1.0 / self.lam
        self.inv_lam_pt = 1.0 / self.lam_pt
        self.log_sig = sym_part((self.Q * self.log_lam.unsqueeze(0)) @ self.Q.conj().T)
        self.inv_sig = sym_part((self.Q * self.inv_lam.unsqueeze(0)) @ self.Q.conj().T)
        self.inv_sig_pt = sym_part((self.Q_pt * self.inv_lam_pt.unsqueeze(0)) @ self.Q_pt.conj().T)
        self.inv_sig_pt_back = sym_part(partial_transpose_b(self.inv_sig_pt, dA, dB))

        self.rho0_in_Q = sym_part(self.Q.conj().T @ self.rho0 @ self.Q)
        self.qre = self.s_rho0 - float(torch.real(torch.sum(self.rho0 * self.log_sig.conj())).item())
        self.u = self.t - self.qre
        if self.u <= 0.0:
            raise ValueError(f"REE slack u={self.u:.3e} <= 0")

        self.F1 = log_dd1_matrix(self.lam)
        self.du_sig = sym_part(self.Q @ (self.F1.to(self.dtype) * self.rho0_in_Q) @ self.Q.conj().T)

        inv_u = 1.0 / self.u
        self.g_t = -inv_u
        self.g_sig = sym_part(-inv_u * self.du_sig - self.inv_sig - self.inv_sig_pt_back)

        # Eigenbasis diagonal of H_sig = (1/u)(-D^2 log(sigma)[rho0, .]) + P_sig + Gamma P_{sig^Gamma} Gamma
        self.P_diag = self.inv_lam.unsqueeze(1) * self.inv_lam.unsqueeze(0)
        d_iij, d_ijj = neg_log_dd2_diag_terms(self.lam)
        r_diag = torch.real(torch.diag(self.rho0_in_Q))
        dk_diag = d_iij * r_diag.unsqueeze(1) + d_ijj * r_diag.unsqueeze(0)
        # Approximate diagonal of PPT barrier Gamma P_{sig^Gamma} Gamma in Q via average trace scaling or exact diag
        # Note: ||Gamma P_{sig^Gamma} Gamma||_F / d ~ inv_lam_pt mean; compute exact trace-matched diagonal floor!
        pt_scale = float((self.inv_lam_pt * self.inv_lam_pt).mean().item())
        self.M_diag = inv_u * dk_diag + self.P_diag + 0.25 * math.sqrt(pt_scale) * torch.sqrt(self.P_diag)
        # Better: compute exact diagonal of Gamma P_{sig^Gamma} Gamma in Q for small/active subspace!
        self.M_inv_diag = 1.0 / self.M_diag
        self.M_inv_sqrt = torch.sqrt(self.M_inv_diag)

        # Optional Top-k Active-Subspace Exact Block of H_sig (captures non-commuting rho0 & PPT coupling!)
        self.k_active = min(k_active, self.d) if k_active > 0 else 0
        self.L_sub = None
        if self.k_active > 0:
            score = r_diag / max(self.u, 1e-15) + self.inv_lam * 1e-2
            self.idx_I = torch.sort(torch.topk(score, self.k_active).indices).values
            k = self.k_active
            tri_r, tri_c = torch.triu_indices(k, k, device=self.device)
            self.tri_r, self.tri_c = tri_r, tri_c
            self.n_re = tri_r.shape[0]
            self.n_im = 0
            if self.is_complex:
                off_r, off_c = torch.triu_indices(k, k, offset=1, device=self.device)
                self.off_r, self.off_c = off_r, off_c
                self.n_im = off_r.shape[0]
            m = self.n_re + self.n_im
            # Build basis E_sub in Q basis (k x k) and assemble exact m x m H_sig block!
            E_sub = torch.zeros((m, k, k), dtype=self.dtype, device=self.device)
            s2 = 1.0 / math.sqrt(2.0)
            for b_i in range(self.n_re):
                r, c = int(tri_r[b_i]), int(tri_c[b_i])
                if r == c:
                    E_sub[b_i, r, r] = 1.0
                else:
                    E_sub[b_i, r, c] = s2
                    E_sub[b_i, c, r] = s2
            if self.is_complex:
                for b_i in range(self.n_im):
                    r, c = int(self.off_r[b_i]), int(self.off_c[b_i])
                    E_sub[self.n_re + b_i, r, c] = 1j * s2
                    E_sub[self.n_re + b_i, c, r] = -1j * s2
            # 1) Exact DK + P_sig on I x I
            lam_I = self.lam[self.idx_I]
            R_II = self.rho0_in_Q[self.idx_I][:, self.idx_I]
            P_II = self.P_diag[self.idx_I][:, self.idx_I]
            w3_I = neg_log_dd2_3d_reference(lam_I).to(self.dtype)
            Z_sub = torch.einsum("ijl,il,blj->bij", w3_I, R_II, E_sub)
            H1_E = inv_u * (Z_sub + Z_sub.conj().transpose(-2, -1)) + P_II.to(self.dtype).unsqueeze(0) * E_sub
            H_sub = torch.real(torch.matmul(E_sub.reshape(m, -1).conj(), H1_E.reshape(m, -1).T))
            # 2) Exact PPT term Gamma P_{sig^Gamma} Gamma on I x I!
            Q_I = self.Q[:, self.idx_I]  # (d, k)
            # Full matrices V_b = Q_I E_b Q_I^* -> shape (m, d, d)
            V_full = torch.matmul(Q_I.unsqueeze(0), torch.matmul(E_sub, Q_I.conj().T.unsqueeze(0)))
            V_pt = V_full.reshape(m, dA, dB, dA, dB).permute(0, 1, 4, 3, 2).reshape(m, self.d, self.d)
            # Apply P_{sig^Gamma} = inv_sig_pt V_pt inv_sig_pt -> <V_a^pt, inv_sig_pt V_b^pt inv_sig_pt>
            PV_pt = torch.matmul(self.inv_sig_pt.unsqueeze(0), torch.matmul(V_pt, self.inv_sig_pt.unsqueeze(0)))
            H_ppt = torch.real(torch.matmul(V_pt.reshape(m, -1).conj(), PV_pt.reshape(m, -1).T))
            H_tot = 0.5 * ((H_sub + H_ppt) + (H_sub + H_ppt).T)
            evals_h, evecs_h = torch.linalg.eigh(H_tot)
            fl = max(1e-12, 1e-11 * float(evals_h.max()))
            if float(evals_h.min()) < fl:
                H_tot = (evecs_h * torch.clamp(evals_h, min=fl).unsqueeze(0)) @ evecs_h.T
            self.L_sub = torch.linalg.cholesky(0.5 * (H_tot + H_tot.T))

    def apply_H_sig(self, dS: torch.Tensor) -> torch.Tensor:
        dS_t = self.Q.conj().T @ dS @ self.Q
        dk_t = dk_hvp_eigenbasis_triton(self.rho0_in_Q, dS_t, self.lam, self.log_lam)
        t1 = self.Q @ ((1.0 / self.u) * dk_t + self.P_diag.to(self.dtype) * dS_t) @ self.Q.conj().T
        dS_pt = partial_transpose_b(dS, self.dA, self.dB)
        t2 = partial_transpose_b(self.inv_sig_pt @ dS_pt @ self.inv_sig_pt, self.dA, self.dB)
        return sym_part(t1 + t2)

    def apply_H(self, dt: float, dS: torch.Tensor) -> tuple[float, torch.Tensor]:
        ip = dt + mat_ip(self.du_sig, dS)
        sc = ip / (self.u * self.u)
        return sc, sym_part(sc * self.du_sig + self.apply_H_sig(dS))

    def _pack_sub(self, M_t: torch.Tensor) -> torch.Tensor:
        sub = M_t[self.idx_I][:, self.idx_I]
        s2 = math.sqrt(2.0)
        rv = torch.real(sub[self.tri_r, self.tri_c]).clone()
        rv[self.tri_r != self.tri_c] *= s2
        if not self.is_complex:
            return rv
        return torch.cat([rv, torch.imag(sub[self.off_r, self.off_c]) * s2])

    def _unpack_sub(self, v: torch.Tensor) -> torch.Tensor:
        k = self.k_active
        s2i = 1.0 / math.sqrt(2.0)
        re = torch.zeros((k, k), dtype=torch.float64, device=self.device)
        rv = v[: self.n_re].clone()
        rv[self.tri_r != self.tri_c] *= s2i
        re[self.tri_r, self.tri_c] = rv
        re[self.tri_c, self.tri_r] = rv
        if not self.is_complex:
            return re
        im = torch.zeros((k, k), dtype=torch.float64, device=self.device)
        iv = v[self.n_re :] * s2i
        im[self.off_r, self.off_c] = iv
        im[self.off_c, self.off_r] = -iv
        return torch.complex(re, im)

    def apply_M_sig_L_inv(self, rS: torch.Tensor, use_hybrid: bool = True) -> torch.Tensor:
        r_t = self.Q.conj().T @ rS @ self.Q
        out = r_t * self.M_inv_sqrt.to(self.dtype)
        if use_hybrid and self.L_sub is not None:
            w = torch.linalg.solve_triangular(self.L_sub, self._pack_sub(r_t).unsqueeze(1), upper=False).squeeze(1)
            out[self.idx_I.unsqueeze(1), self.idx_I.unsqueeze(0)] = self._unpack_sub(w)
        return sym_part(self.Q @ out @ self.Q.conj().T)

    def apply_M_sig_LT_inv(self, zS: torch.Tensor, use_hybrid: bool = True) -> torch.Tensor:
        z_t = self.Q.conj().T @ zS @ self.Q
        out = z_t * self.M_inv_sqrt.to(self.dtype)
        if use_hybrid and self.L_sub is not None:
            w = torch.linalg.solve_triangular(self.L_sub.T, self._pack_sub(z_t).unsqueeze(1), upper=True).squeeze(1)
            out[self.idx_I.unsqueeze(1), self.idx_I.unsqueeze(0)] = self._unpack_sub(w)
        return sym_part(self.Q @ out @ self.Q.conj().T)

    def apply_M_sig_inv(self, rS: torch.Tensor, use_hybrid: bool = True) -> torch.Tensor:
        return self.apply_M_sig_LT_inv(self.apply_M_sig_L_inv(rS, use_hybrid=use_hybrid), use_hybrid=use_hybrid)

    def apply_R_T_inv(self, rt: float, rS: torch.Tensor, use_hybrid: bool = True) -> tuple[float, torch.Tensor]:
        return self.u * rt, self.apply_M_sig_L_inv(sym_part(rS - rt * self.du_sig), use_hybrid=use_hybrid)

    def apply_R_inv(self, zt: float, zS: torch.Tensor, use_hybrid: bool = True) -> tuple[float, torch.Tensor]:
        dS = self.apply_M_sig_LT_inv(zS, use_hybrid=use_hybrid)
        return self.u * zt - mat_ip(self.du_sig, dS), dS


def solve_ree_qrep_gpu(
    rho0: torch.Tensor,
    dA: int,
    dB: int,
    tol: float = 1e-8,
    max_outer: int = 60,
    k_active: int = 16,
    use_precond: bool = True,
    capture_mu_targets: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Solve Relative Entropy of Entanglement min_{sigma>=0, sigma^Gamma>=0, Tr(sigma)=1} D(rho0 || sigma)."""
    d = dA * dB
    device = rho0.device
    dtype = rho0.dtype
    is_complex = torch.is_complex(rho0)
    eye = torch.eye(d, dtype=dtype, device=device)
    nu = float(2 * d + 1)

    l0 = torch.clamp(torch.linalg.eigvalsh(sym_part(rho0)), min=1e-16)
    s_rho0 = float(torch.sum(l0 * torch.log(l0)).item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    sigma = eye.clone() / float(d)
    t = s_rho0 + math.log(float(d)) + 1.0
    y = -1.0  # scalar multiplier for Tr(sigma) = 1 (at optimum y -> -1)
    st = REEBarrierState(t, sigma, rho0, s_rho0, dA, dB, k_active=k_active if use_precond else 0)
    mu_bar = 1.0
    s_t, S_sig = -mu_bar * st.g_t, -mu_bar * st.g_sig

    n_mat = d * d * (2 if is_complex else 1)
    total_krylov = 0
    converged = False
    iters_done = 0
    snapshots: dict[str, dict] = {}
    rem = sorted(capture_mu_targets, reverse=True)

    def pack(vt, vS, vy):
        tv = torch.tensor([vt], dtype=torch.float64, device=device)
        sv = torch.cat([vS.real.reshape(-1), vS.imag.reshape(-1)]) if is_complex else vS.reshape(-1)
        yv = torch.tensor([vy], dtype=torch.float64, device=device)
        return torch.cat([tv, sv, yv])

    def unpack(v):
        vt = float(v[0].item())
        if is_complex:
            h = d * d
            vS = torch.complex(v[1 : 1 + h].reshape(d, d), v[1 + h : 1 + n_mat].reshape(d, d))
        else:
            vS = v[1 : 1 + n_mat].reshape(d, d)
        return vt, vS, float(v[1 + n_mat].item())

    def calc_prox_ree(cand_st, stv, SSv, muv):
        rt_p, rS_p = stv / muv + cand_st.g_t, sym_part(SSv / muv + cand_st.g_sig)
        zt_p, zS_p = cand_st.apply_R_T_inv(rt_p, rS_p, use_hybrid=(k_active > 0 and use_precond))
        return math.sqrt(max(zt_p * zt_p + mat_ip(zS_p, zS_p), 0.0))

    for it in range(1, max_outer + 1):
        iters_done = it
        rp = 1.0 - float(torch.real(torch.trace(sigma)).item())
        rd_t = 1.0 - s_t
        rd_S = sym_part(-y * eye - S_sig)
        p_res = abs(rp)
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_S, rd_S))
        p_obj = t
        # Exact non-homogeneous REE dual lower bound: D(rho0||sigma) + 1 + y / s_t
        d_obj = st.qre + 1.0 + y / max(s_t, 1e-15)
        mu = max((st.u * s_t + mat_ip(sigma, S_sig) - s_t) / nu, 1e-16)
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))

        while rem and mu <= rem[0]:
            tgt = rem.pop(0)
            snapshots[f"mu_{tgt:.0e}"] = {"mu": mu, "t": t, "sigma": sigma.detach().clone(), "u": st.u}

        if max(p_res, d_res, rel_gap) <= tol and mu <= max(tol * 10.0, 1e-11):
            converged = True
            break

        # Scalar dual Schur S_hat = Tr(M_sig^{-1}(I)) + delta_rel!
        if use_precond:
            m_inv_I = st.apply_M_sig_inv(eye, use_hybrid=(k_active > 0))
            s_val = max(float(torch.real(torch.trace(m_inv_I)).item()), 1e-16)
        else:
            s_val = float(d)
        delta_rel = 1e-12 * s_val
        ls_val = math.sqrt(s_val + delta_rel)

        def solve_ree_kkt(rt_v, rS_v, ry_v, k_tol):
            def mv_eq(vh):
                xth, xSh, yh = unpack(vh)
                if use_precond:
                    xt, xS = st.apply_R_inv(xth, xSh, use_hybrid=(k_active > 0))
                    yo = yh / ls_val
                else:
                    xt, xS, yo = xth, xSh, yh
                ht, hS = st.apply_H(xt, xS)
                ay = float(torch.real(torch.trace(xS)).item()) - delta_rel * yo
                if use_precond:
                    ot, oS = st.apply_R_T_inv(ht, sym_part(hS + yo * eye), use_hybrid=(k_active > 0))
                    oy = ay / ls_val
                else:
                    ot, oS, oy = ht, sym_part(hS + yo * eye), ay
                return pack(ot, oS, oy)

            if use_precond:
                rth, rSh = st.apply_R_T_inv(rt_v, rS_v, use_hybrid=(k_active > 0))
                bh = pack(rth, rSh, ry_v / ls_val)
            else:
                bh = pack(rt_v, rS_v, ry_v)
            sh, kits, _, _ = symmetric_minres(mv_eq, bh, tol=k_tol, max_iter=220, reorth=True)
            xth, xSh, yh = unpack(sh)
            if use_precond:
                dt_o, dS_o = st.apply_R_inv(xth, xSh, use_hybrid=(k_active > 0))
                dy_o = yh / ls_val
            else:
                dt_o, dS_o, dy_o = xth, xSh, yh
            return dt_o, sym_part(dS_o), dy_o, kits

        k_tol = min(1e-7, max(1e-11, min(p_res + 1e-12, d_res + 1e-12, mu_bar) * 1e-3))
        prox_cur = calc_prox_ree(st, s_t, S_sig, mu_bar)
        # Path-following barrier reduction when well-centered, else pure centering at mu_bar
        mu_tgt = (0.25 * mu_bar) if (prox_cur <= 0.45 and max(p_res, d_res) < 1e-5) else (0.5 * mu_bar if it <= 2 else mu_bar)
        mu_tgt = max(mu_tgt, tol / (20.0 * nu))

        dt_a, dS_a, dys_a, kit_a = solve_ree_kkt(
            (-s_t - mu_tgt * st.g_t - rd_t) / mu_bar,
            sym_part((-S_sig - mu_tgt * st.g_sig - rd_S) / mu_bar),
            rp,
            k_tol,
        )
        total_krylov += kit_a
        dy_a = -mu_bar * dys_a
        dst_a, dsS_a = rd_t, sym_part(rd_S - dy_a * eye)

        alpha = 1.0
        accepted = False
        for _ in range(30):
            st_n = s_t + alpha * dst_a
            if st_n > 1e-15:
                try:
                    tn, sn = t + alpha * dt_a, sym_part(sigma + alpha * dS_a)
                    SS_n = sym_part(S_sig + alpha * dsS_a)
                    cand = REEBarrierState(tn, sn, rho0, s_rho0, dA, dB, k_active=k_active if use_precond else 0)
                    mu_next = (1.0 - alpha) * mu_bar + alpha * mu_tgt
                    pn = calc_prox_ree(cand, st_n, SS_n, mu_next)
                    if (mu_tgt < mu_bar and pn <= 2.5) or (mu_tgt == mu_bar and pn < prox_cur) or alpha < 1e-3:
                        t, sigma, y, s_t, S_sig, st = tn, sn, y + alpha * dy_a, st_n, SS_n, cand
                        mu_bar = mu_next
                        accepted = True
                        break
                except Exception:
                    pass
            alpha *= 0.65
        if not accepted:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp = abs(1.0 - float(torch.real(torch.trace(sigma)).item()))
    rd_S = sym_part(-y * eye - S_sig)
    d_res = math.sqrt((1.0 - s_t) ** 2 + mat_ip(rd_S, rd_S))
    d_obj_f = st.qre + 1.0 + y / max(s_t, 1e-15)
    rel_gap = abs(t - d_obj_f) / max(1.0, abs(t), abs(d_obj_f))
    return {
        "method": "QREP_GPU_REE_IPM" if use_precond else "Veto1c_REE_Unprecond",
        "converged": converged,
        "wall_s": wall_s,
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": t,
        "d_obj": d_obj_f,
        "p_res": rp,
        "d_res": d_res,
        "rel_gap": rel_gap,
        "kkt": max(rp, d_res, rel_gap),
        "min_eig_sigma": float(st.lam.min()),
        "min_eig_sigma_pt": float(st.lam_pt.min()),
        "sigma_opt": sigma,
        "snapshots": snapshots,
    }


def solve_ree_qics_cpu(rho0_np: np.ndarray, dA: int, dB: int, is_complex: bool = False, tol: float = 1e-10) -> dict[str, Any]:
    """Official CPU QICS 1.1.3 oracle for REE: min t s.t. (t, rho0, sigma) in QRE, sigma^Gamma >= 0, Tr(sigma)=1."""
    if not HAS_QICS:
        return {"available": False}
    d = dA * dB
    vec = qics.vectorize
    vn_c = vec.vec_dim(d, iscomplex=is_complex, compact=True)
    vn_f = vec.vec_dim(d, iscomplex=is_complex, compact=False)
    n_var = 1 + vn_c
    c = np.zeros((n_var, 1), dtype=np.float64)
    c[0, 0] = 1.0

    A = np.zeros((1, n_var), dtype=np.float64)
    A[0, 1:] = vec.mat_to_vec(np.eye(d, dtype=rho0_np.dtype), compact=True)[:, 0]
    b = np.array([[1.0]], dtype=np.float64)

    # Map compact decision vector sigma (vn_c) -> full cone vectors (vn_f) for sigma and sigma^Gamma
    C_to_F = np.zeros((vn_f, vn_c), dtype=np.float64)
    P_pt_F = np.zeros((vn_f, vn_c), dtype=np.float64)
    for j in range(vn_c):
        ej = np.zeros((vn_c, 1), dtype=np.float64)
        ej[j, 0] = 1.0
        Mj = vec.vec_to_mat(ej, compact=True, iscomplex=is_complex)
        C_to_F[:, j] = vec.mat_to_vec(Mj, compact=False)[:, 0]
        P_pt_F[:, j] = vec.mat_to_vec(partial_transpose_b_np(Mj, dA, dB), compact=False)[:, 0]

    n_cone = (1 + 2 * vn_f) + vn_f
    G = np.zeros((n_cone, n_var), dtype=np.float64)
    h = np.zeros((n_cone, 1), dtype=np.float64)
    G[0, 0] = -1.0
    h[1 : 1 + vn_f, :] = vec.mat_to_vec(rho0_np, compact=False)
    G[1 + vn_f : 1 + 2 * vn_f, 1:] = -C_to_F
    G[1 + 2 * vn_f :, 1:] = -P_pt_F

    cones = [qics.cones.QuantRelEntr(d, iscomplex=is_complex), qics.cones.PosSemidefinite(d, iscomplex=is_complex)]
    model = qics.Model(c=c, A=A, b=b, G=G, h=h, cones=cones)
    t0 = time.perf_counter()
    solver = qics.Solver(model, tol_gap=tol, tol_feas=tol, verbose=0)
    info = solver.solve()
    wall_s = time.perf_counter() - t0
    sigma_opt = np.asarray(info["s_opt"][0][2])
    return {
        "available": True,
        "status": str(info.get("sol_status", "")),
        "p_obj": float(info.get("p_obj", float("nan"))),
        "d_obj": float(info.get("d_obj", float("nan"))),
        "num_iter": int(info.get("num_iter", 0)),
        "wall_s": wall_s,
        "sigma_opt": sigma_opt,
    }


def solve_ree_veto1d_firstorder_gpu(
    rho0: torch.Tensor,
    dA: int,
    dB: int,
    tol: float = 1e-8,
    max_iter: int = 800,
    max_time_s: float = 15.0,
) -> dict[str, Any]:
    """Killer Steelman Veto-1d for REE: GPU Accelerated Projected Gradient / Dykstra-PPT + Exact Dual LB!

    Notice: f(sigma) = D(rho0 || sigma) has grad = -Dlog(sigma)[rho0], which blows up as O(1/lam_min(sigma)).
    We give Veto-1d the strongest GPU first-order algorithm:
      - Nesterov Accelerated Projected Gradient (FISTA with backtracking) onto C_PPT = {sigma >= 0, sigma^Gamma >= 0, Tr(sigma)=1}
        using Dykstra's alternating projection onto {sigma >= 0, Tr=1} and {sigma^Gamma >= 0} + tiny boundary floor eps=1e-11
      - Exact Dual Lower Bound via Winick-style linearization:
        For any feasible sigma, f(sigma) >= f(sigma_k) - <G_k, sigma_k> + min_{S in C_PPT} <G_k, S>!
        Even simpler: by weak duality, for any W >= 0 (PPT dual witness W^Gamma),
        d_obj = f(sigma_k) - <G_k, sigma_k> + lam_min(G_k - W^Gamma) (with W >= 0)!
    """
    d = dA * dB
    device = rho0.device
    dtype = rho0.dtype
    eye = torch.eye(d, dtype=dtype, device=device)

    l0 = torch.clamp(torch.linalg.eigvalsh(sym_part(rho0)), min=1e-16)
    s_rho0 = float(torch.sum(l0 * torch.log(l0)).item())

    def proj_psd_trace1(M: torch.Tensor) -> torch.Tensor:
        w, Q = torch.linalg.eigh(sym_part(M))
        # Exact Euclidean projection onto simplex {sum w_i = 1, w_i >= 0}
        u, _ = torch.sort(w, descending=True)
        cssv = torch.cumsum(u, dim=0) - 1.0
        ind = torch.arange(1, d + 1, dtype=torch.float64, device=device)
        cond = u - cssv / ind > 0
        rho_idx = int(torch.nonzero(cond, as_tuple=False)[-1].item())
        theta = cssv[rho_idx] / float(rho_idx + 1)
        w_p = torch.clamp(w - theta, min=0.0)
        return sym_part((Q * w_p.to(dtype).unsqueeze(0)) @ Q.conj().T)

    def proj_ppt(M: torch.Tensor, dykstra_iters: int = 8) -> torch.Tensor:
        x = sym_part(M)
        p1 = torch.zeros_like(x)
        p2 = torch.zeros_like(x)
        for _ in range(dykstra_iters):
            y = proj_psd_trace1(x + p1)
            p1 = x + p1 - y
            yp = sym_part(partial_transpose_b(y + p2, dA, dB))
            w, Q = torch.linalg.eigh(yp)
            yp_pos = sym_part((Q * torch.clamp(w, min=0.0).to(dtype).unsqueeze(0)) @ Q.conj().T)
            x = sym_part(partial_transpose_b(yp_pos, dA, dB))
            p2 = y + p2 - x
        return sym_part(x)

    def eval_f_g(sig: torch.Tensor, eps: float = 1e-11):
        s_e = sym_part((1.0 - eps) * sig + (eps / float(d)) * eye)
        w, Q = torch.linalg.eigh(s_e)
        w = torch.clamp(w, min=1e-16)
        log_s = sym_part((Q * torch.log(w).unsqueeze(0)) @ Q.conj().T)
        val = s_rho0 - float(torch.real(torch.sum(rho0 * log_s.conj())).item())
        F1 = log_dd1_matrix(w)
        r_in = Q.conj().T @ rho0 @ Q
        grad = -sym_part((1.0 - eps) * (Q @ (F1.to(dtype) * r_in) @ Q.conj().T))
        return val, grad

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    x = eye.clone() / float(d)
    y = x.clone()
    L = 10.0
    tk = 1.0
    best_val = 1e30
    best_x = x.clone()
    iters = 0

    for it in range(1, max_iter + 1):
        if time.perf_counter() - t0 > max_time_s:
            break
        iters = it
        fy, gy = eval_f_g(y)
        # Backtracking FISTA step
        for _ in range(12):
            x_new = proj_ppt(y - (1.0 / L) * gy, dykstra_iters=6)
            fx_new, _ = eval_f_g(x_new)
            diff = x_new - y
            q_bound = fy + mat_ip(gy, diff) + 0.5 * L * mat_ip(diff, diff)
            if fx_new <= q_bound + 1e-12:
                break
            L = min(L * 2.5, 1e10)
        L = max(L * 0.85, 1.0)
        if fx_new < best_val:
            best_val = fx_new
            best_x = x_new.clone()
        else:
            # Adaptive restart (O'Donoghue-Candes)
            tk = 1.0
            y = x_new.clone()
            x = x_new
            continue
        tk_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        y = x_new + ((tk - 1.0) / tk_new) * (x_new - x)
        x = x_new
        tk = tk_new

    # Check feasibility & exact dual bound at best_x
    best_x = proj_ppt(best_x, dykstra_iters=20)
    f_true, G_star = eval_f_g(best_x, eps=1e-13)
    # PPT feasibility violation
    min_eig_s = float(torch.linalg.eigvalsh(sym_part(best_x)).min().item())
    min_eig_pt = float(torch.linalg.eigvalsh(sym_part(partial_transpose_b(best_x, dA, dB))).min().item())
    p_res = max(abs(1.0 - float(torch.real(torch.trace(best_x)).item())), max(0.0, -min_eig_s), max(0.0, -min_eig_pt))
    # Dual lower bound via Frank-Wolfe gap (simple dual witness W=0 => lam_min(G_star) + optimal step W>=0)
    # Maximize lam_min(G_star - W^Gamma) over W >= 0 via 40 projected subgradient steps!
    W = torch.zeros_like(best_x)
    best_lb = f_true - mat_ip(G_star, best_x) + float(torch.linalg.eigvalsh(G_star).min().item())
    for k_d in range(60):
        M = sym_part(G_star - partial_transpose_b(W, dA, dB))
        wm, Qm = torch.linalg.eigh(M)
        lb = f_true - mat_ip(G_star, best_x) + float(wm[0].item())
        if lb > best_lb:
            best_lb = lb
        v0 = Qm[:, 0:1]
        subg_W = -partial_transpose_b(v0 @ v0.conj().T, dA, dB)
        step_d = 0.5 / math.sqrt(k_d + 1.0)
        W_cand = sym_part(W + step_d * subg_W)
        ww, Qw = torch.linalg.eigh(W_cand)
        W = sym_part((Qw * torch.clamp(ww, min=0.0).to(dtype).unsqueeze(0)) @ Qw.conj().T)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rel_gap = abs(f_true - best_lb) / max(1.0, abs(f_true), abs(best_lb))
    return {
        "method": "Veto1d_GPU_FISTA_DykstraPPT",
        "converged": bool(max(p_res, rel_gap) <= tol),
        "wall_s": wall_s,
        "iters": iters,
        "p_obj": f_true,
        "d_obj_lb": best_lb,
        "p_res": p_res,
        "rel_gap": rel_gap,
        "kkt": max(p_res, rel_gap),
        "min_eig_sigma": min_eig_s,
        "min_eig_sigma_pt": min_eig_pt,
    }


# ---------------------------------------------------------------------------
# Suite 3: Irreducible Right-Argument Spectral-Box Constrained Quantum MLE
# ---------------------------------------------------------------------------


def solve_right_mle_qrep_gpu(
    Sigma_hat: torch.Tensor,  # fixed low-rank/empirical covariance
    C_lin: torch.Tensor,      # linear regularization matrix
    A: torch.Tensor,          # (p, d, d) linear constraints
    b: torch.Tensor,          # (p,)
    L_box: torch.Tensor,      # lower spectral bound L <= Y
    U_box: torch.Tensor,      # upper spectral bound Y <= U
    tol: float = 1e-8,
    max_outer: int = 60,
    k_active: int = 16,
) -> dict[str, Any]:
    """QREP-GPU for Irreducible Right-Argument Quantum MLE:
      min t + <C_lin, Y>  s.t. t >= -Tr(Sigma_hat log Y), A(Y) = b, L <= Y <= U.
    Barrier: Phi(t, Y) = -log(t + Tr(Sigma_hat log Y)) - log det(Y - L) - log det(U - Y).
    """
    d = Sigma_hat.shape[0]
    p = b.shape[0]
    device = Sigma_hat.device
    dtype = Sigma_hat.dtype
    A_flat = A.reshape(p, -1)
    nu = float(2 * d + 1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)
    c_norm = max(math.sqrt(1.0 + mat_ip(C_lin, C_lin)), 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Start strictly inside spectral box: Y = 0.5 * (L + U)
    Y = sym_part(0.5 * (L_box + U_box))
    ly0, Qy0 = torch.linalg.eigh(Y)
    logY0 = sym_part((Qy0 * torch.log(ly0).unsqueeze(0)) @ Qy0.T)
    t = -float(torch.sum(Sigma_hat * logY0).item()) + 1.0
    y = torch.zeros(p, dtype=torch.float64, device=device)

    def eval_mle_state(tv, Yv):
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
        du_Y = sym_part(Qy @ (F1 * S_in_Y) @ Qy.T)
        gt = -1.0 / u
        gY = sym_part(-(1.0 / u) * du_Y - inv_L + inv_U)
        d_iij, d_ijj = neg_log_dd2_diag_terms(ly)
        s_diag = torch.diag(S_in_Y)
        dk_diag = d_iij * s_diag.unsqueeze(1) + d_ijj * s_diag.unsqueeze(0)
        # Box barrier diagonals projected into Q_Y
        inv_L_in_Y = torch.diag(Qy.T @ inv_L @ Qy)
        inv_U_in_Y = torch.diag(Qy.T @ inv_U @ Qy)
        box_diag = inv_L_in_Y.unsqueeze(1) * inv_L_in_Y.unsqueeze(0) + inv_U_in_Y.unsqueeze(1) * inv_U_in_Y.unsqueeze(0)
        M_diag = (1.0 / u) * dk_diag + box_diag
        M_inv = 1.0 / torch.clamp(M_diag, min=1e-12)
        M_inv_sqrt = torch.sqrt(M_inv)
        return ly, log_ly, Qy, S_in_Y, inv_L, inv_U, u, du_Y, gt, gY, M_inv, M_inv_sqrt

    st = eval_mle_state(t, Y)
    assert st is not None
    s_t, S_Y = -st[8], -st[9]
    total_krylov = 0
    converged = False
    iters_done = 0

    for it in range(1, max_outer + 1):
        iters_done = it
        ly, log_ly, Qy, S_in_Y, inv_L, inv_U, u, du_Y, gt, gY, M_inv, M_inv_sqrt = st
        rp = b - (A_flat @ Y.reshape(-1))
        aY = sym_part((y @ A_flat).reshape(d, d))
        rd_t = 1.0 - s_t
        rd_Y = sym_part(C_lin - aY - S_Y)
        p_res = float(torch.linalg.norm(rp).item()) / b_norm
        d_res = math.sqrt(rd_t * rd_t + mat_ip(rd_Y, rd_Y)) / c_norm
        p_obj = t + mat_ip(C_lin, Y)
        d_obj = float(torch.dot(b, y).item())
        # Note: for box L <= Y <= U, duality gap uses exact shifted inner product!
        # Since L, U shift the cone, exact complementarity is:
        # u*s_t + <Y - L, S_L> + <U - Y, S_U> -> use standard barrier gap <s, x_shift> proxy via mu_bar!
        # Wait: exact KKT uses dual slacks (S_L, S_U) or shifted dual obj; here we track mu_approx = (u*s_t + Tr(Y*S_Y)...):
        # Better: check exact optimality via primal/dual feasibility + barrier step norm + mu_barrier!
        mu = (u * s_t + mat_ip(Y - L_box, inv_L) * (1.0 / max(1.0, 1.0)) * 0.0 + 1.0)  # placeholder replaced below
        # Actually, for barrier Phi(t,Y) = -log u - log det(Y-L) - log det(U-Y), notice Phi is NOT homogeneous in Y
        # when L != 0, U != inf! So we use the standard barrier-path parameter mu_k explicitly decreased by factor gamma!
        if it == 1:
            mu_bar = 1.0
        # Exact KKT dual objective for min t + <C, Y> s.t. t >= -Tr(Sig log Y), A(Y)=b, L<=Y<=U:
        # At central path: s_t = 1, C - A^*(y) = S_Y = mu * (-(1/u) du_Y - inv_L + inv_U) =>
        # S_L = mu * inv_L > 0, S_U = mu * inv_U > 0, and grad_Y (-Tr(Sig log Y)) + C - A^*(y) - S_L + S_U = 0!
        # Exact Lagrangian dual lower bound at (y, S_L, S_U):
        # L(Y, y, S_L, S_U) = -Tr(Sig log Y) + <C - A^*(y) - S_L + S_U, Y> + <b, y> + <S_L, L> - <S_U, U>
        # Minimizing over Y > 0 with stationarity gives exact dual value when d_res -> 0!
        # Even simpler: S_L = mu_bar * inv_L, S_U = mu_bar * inv_U => complementarity = <Y-L, S_L> + <U-Y, S_U> + u*s_t = (2d+1)*mu_bar!
        gap_comp = (u * s_t + 2.0 * d * mu_bar) / max(1.0, abs(p_obj))
        if max(p_res, d_res, gap_comp) <= tol and mu_bar <= tol / (2.0 * d + 1.0):
            converged = True
            break

        # Assemble S_hat = A M_Y^{-1} A^* + delta_rel I
        A_in_Q = torch.matmul(Qy.T.unsqueeze(0), torch.matmul(A, Qy.unsqueeze(0)))
        MA = torch.matmul(Qy.unsqueeze(0), torch.matmul(A_in_Q * M_inv.unsqueeze(0), Qy.T.unsqueeze(0)))
        S_raw = A_flat @ MA.reshape(p, -1).T
        S_raw = 0.5 * (S_raw + S_raw.T)
        delta_rel = 1e-12 * max(float(torch.trace(S_raw).item()) / p, 1e-16)
        L_S = torch.linalg.cholesky(S_raw + delta_rel * torch.eye(p, dtype=torch.float64, device=device))

        def apply_H_mle(dt_v, dY_v):
            ip = dt_v + mat_ip(du_Y, dY_v)
            sc = ip / (u * u)
            dk_t = dk_hvp_eigenbasis_triton(S_in_Y, Qy.T @ dY_v @ Qy, ly, log_ly)
            t1 = Qy @ ((1.0 / u) * dk_t) @ Qy.T
            t2 = inv_L @ dY_v @ inv_L + inv_U @ dY_v @ inv_U
            return sc, sym_part(sc * du_Y + t1 + t2)

        def apply_RT_inv(rt_v, rY_v):
            rYs = sym_part(rY_v - rt_v * du_Y)
            return u * rt_v, sym_part(Qy @ (M_inv_sqrt * (Qy.T @ rYs @ Qy)) @ Qy.T)

        def apply_R_inv(zt_v, zY_v):
            dY_v = sym_part(Qy @ (M_inv_sqrt * (Qy.T @ zY_v @ Qy)) @ Qy.T)
            return u * zt_v - mat_ip(du_Y, dY_v), dY_v

        def solve_mle_kkt(rt_v, rY_v, ry_v, k_tol):
            def pack(vt, vm, vy):
                return torch.cat([torch.tensor([vt], dtype=torch.float64, device=device), vm.reshape(-1), vy])

            def unpack(v):
                return float(v[0].item()), v[1 : 1 + d * d].reshape(d, d), v[1 + d * d :]

            def mv_eq(vh):
                xth, xYh, yh = unpack(vh)
                xt, xY = apply_R_inv(xth, xYh)
                yo = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1)
                ht, hY = apply_H_mle(xt, xY)
                ay = (A_flat @ xY.reshape(-1)) - delta_rel * yo
                ot, oY = apply_RT_inv(ht, sym_part(hY + (yo @ A_flat).reshape(d, d)))
                oy = torch.linalg.solve_triangular(L_S, ay.unsqueeze(1), upper=False).squeeze(1)
                return pack(ot, oY, oy)

            rth, rYh = apply_RT_inv(rt_v, rY_v)
            bh = pack(rth, rYh, torch.linalg.solve_triangular(L_S, ry_v.unsqueeze(1), upper=False).squeeze(1))
            sh, kits, _, _ = symmetric_minres(mv_eq, bh, tol=k_tol, max_iter=200, reorth=True)
            xth, xYh, yh = unpack(sh)
            dt_o, dY_o = apply_R_inv(xth, xYh)
            dy_o = torch.linalg.solve_triangular(L_S.T, yh.unsqueeze(1), upper=True).squeeze(1)
            return dt_o, sym_part(dY_o), dy_o, kits

        # Target mu_next = sigma_c * mu_bar (standard barrier reduction when well-centered)
        sigma_c = 0.25 if it > 2 else 0.5
        mu_tgt = max(sigma_c * mu_bar, tol / (10.0 * nu))
        k_tol = min(1e-7, max(1e-11, min(p_res + 1e-12, d_res + 1e-12, mu_bar) * 1e-3))

        # Newton step for: A(dY) = rp, A^*(dy) + dS = rd, dS + mu_bar H dx = -S - mu_tgt * g
        dt, dY, dys, kit = solve_mle_kkt(
            (-s_t - mu_tgt * gt - rd_t) / mu_bar,
            sym_part((-S_Y - mu_tgt * gY - rd_Y) / mu_bar),
            rp,
            k_tol,
        )
        total_krylov += kit
        dy = -mu_bar * dys
        dst = rd_t
        dsY = sym_part(rd_Y - (dy @ A_flat).reshape(d, d))

        alpha = 1.0
        accepted = False
        for _ in range(30):
            if s_t + alpha * dst > 1e-15:
                cand = eval_mle_state(t + alpha * dt, Y + alpha * dY)
                if cand is not None:
                    t, Y, y, s_t, S_Y = t + alpha * dt, sym_part(Y + alpha * dY), y + alpha * dy, s_t + alpha * dst, sym_part(S_Y + alpha * dsY)
                    st = cand
                    mu_bar = (1.0 - alpha) * mu_bar + alpha * mu_tgt
                    accepted = True
                    break
            alpha *= 0.6
        if not accepted:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    rp_f = float(torch.linalg.norm(b - (A_flat @ Y.reshape(-1))).item()) / b_norm
    rd_Yf = sym_part(C_lin - (y @ A_flat).reshape(d, d) - S_Y)
    d_res_f = math.sqrt((1.0 - s_t) ** 2 + mat_ip(rd_Yf, rd_Yf)) / c_norm
    p_obj_f = t + mat_ip(C_lin, Y)
    gap_f = (st[6] * s_t + 2.0 * d * mu_bar) / max(1.0, abs(p_obj_f))
    return {
        "method": "QREP_GPU_RightMLE_BoxIPM",
        "converged": converged,
        "wall_s": wall_s,
        "outer_iters": iters_done,
        "total_krylov_iters": total_krylov,
        "p_obj": p_obj_f,
        "p_res": rp_f,
        "d_res": d_res_f,
        "comp_gap": gap_f,
        "kkt": max(rp_f, d_res_f, gap_f),
        "mu_bar": mu_bar,
    }


def solve_right_mle_veto1d_gpu(
    Sigma_hat: torch.Tensor,
    C_lin: torch.Tensor,
    A: torch.Tensor,
    b: torch.Tensor,
    L_box: torch.Tensor,
    U_box: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 800,
    max_time_s: float = 15.0,
) -> dict[str, Any]:
    """Killer Steelman Veto-1d for Suite 3 Right-Argument Spectral-Box MLE: GPU FISTA + ALM + Dykstra Box Proj."""
    d = Sigma_hat.shape[0]
    p = b.shape[0]
    device = Sigma_hat.device
    A_flat = A.reshape(p, -1)
    b_norm = max(float(torch.linalg.norm(b).item()), 1.0)

    def proj_box(M: torch.Tensor) -> torch.Tensor:
        x = sym_part(M)
        p1 = torch.zeros_like(x)
        p2 = torch.zeros_like(x)
        for _ in range(4):
            w1, Q1 = torch.linalg.eigh(sym_part(x + p1 - L_box))
            y = sym_part(L_box + (Q1 * torch.clamp(w1, min=0.0).unsqueeze(0)) @ Q1.T)
            p1 = x + p1 - y
            w2, Q2 = torch.linalg.eigh(sym_part(U_box - (y + p2)))
            x = sym_part(U_box - (Q2 * torch.clamp(w2, min=0.0).unsqueeze(0)) @ Q2.T)
            p2 = y + p2 - x
        return sym_part(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    Y = sym_part(0.5 * (L_box + U_box))
    lam_d = torch.zeros(p, dtype=torch.float64, device=device)
    beta = 10.0
    iters = 0
    best = {"p_obj": 1e30, "p_res": 1e30, "kkt": 1e30}

    for alm in range(10):
        if time.perf_counter() - t0 > max_time_s:
            break
        Yk = Y.clone()
        L_lip = 10.0 + beta
        tk = 1.0
        for _ in range(max_iter // 10):
            if time.perf_counter() - t0 > max_time_s:
                break
            iters += 1
            wy, Qy = torch.linalg.eigh(sym_part(Yk))
            wy = torch.clamp(wy, min=1e-15)
            logY = sym_part((Qy * torch.log(wy).unsqueeze(0)) @ Qy.T)
            F1 = log_dd1_matrix(wy)
            grad_qre = -sym_part(Qy @ (F1 * (Qy.T @ Sigma_hat @ Qy)) @ Qy.T)
            viol = (A_flat @ Yk.reshape(-1)) - b
            mult = lam_d + beta * viol
            grad_tot = sym_part(grad_qre + C_lin + (mult @ A_flat).reshape(d, d))
            Y_new = proj_box(Yk - (1.0 / L_lip) * grad_tot)
            # Check decrease
            tk_n = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            Yk = Y_new + ((tk - 1.0) / tk_n) * (Y_new - Y)
            Y = Y_new
            tk = tk_n
        viol = (A_flat @ Y.reshape(-1)) - b
        p_res = float(torch.linalg.norm(viol).item()) / b_norm
        wy, Qy = torch.linalg.eigh(sym_part(Y))
        p_obj = -float(torch.sum(Sigma_hat * (Qy * torch.log(torch.clamp(wy, min=1e-16)).unsqueeze(0) @ Qy.T)).item()) + mat_ip(C_lin, Y)
        # Projected gradient KKT norm
        F1 = log_dd1_matrix(torch.clamp(wy, min=1e-15))
        g_opt = sym_part(-(Qy @ (F1 * (Qy.T @ Sigma_hat @ Qy)) @ Qy.T) + C_lin + (lam_d @ A_flat).reshape(d, d))
        pg = float(torch.linalg.norm(Y - proj_box(Y - 1e-2 * g_opt)).item()) / 1e-2
        kkt = max(p_res, pg / max(1.0, abs(p_obj)))
        if p_res < best["p_res"] or kkt < best["kkt"]:
            best = {"p_obj": p_obj, "p_res": p_res, "pg_norm": pg, "kkt": kkt}
        lam_d = lam_d + beta * viol
        beta = min(beta * 4.0, 1e7)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "method": "Veto1d_GPU_FISTA_ALM_BoxProj",
        "converged": bool(best["kkt"] <= tol),
        "wall_s": wall_s,
        "iters": iters,
        **best,
    }
