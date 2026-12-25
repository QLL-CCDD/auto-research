"""Core matrix-free Schur operators and BiSchur-IPM preconditioner (FP32 GNN + FP64/FP32 Krylov)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_precision() -> None:
    """Enforce strict FP32 without TF32 per G12."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


@dataclass
class LowRankW:
    """Exact diagonal + low-rank SPD W = diag(d) + F @ F.T (matrix-free Woodbury)."""

    d: torch.Tensor
    F_mat: torch.Tensor
    U: torch.Tensor
    inv_d: torch.Tensor

    @classmethod
    def build(cls, d: torch.Tensor, F_mat: torch.Tensor) -> "LowRankW":
        inv_d = 1.0 / d
        DF = inv_d.unsqueeze(-1) * F_mat
        r = F_mat.shape[1]
        cap = torch.eye(r, device=d.device, dtype=d.dtype) + F_mat.transpose(0, 1) @ DF
        cap = 0.5 * (cap + cap.transpose(0, 1))
        L = torch.linalg.cholesky(cap)
        U = torch.linalg.solve_triangular(L, DF.transpose(0, 1), upper=False).transpose(0, 1)
        return cls(d=d, F_mat=F_mat, U=U, inv_d=inv_d)

    def apply_W(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            return self.d * x + self.F_mat @ (self.F_mat.transpose(0, 1) @ x)
        return self.d.unsqueeze(-1) * x + self.F_mat @ (self.F_mat.transpose(0, 1) @ x)

    def apply_W_inv(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            return self.inv_d * x - self.U @ (self.U.transpose(0, 1) @ x)
        return self.inv_d.unsqueeze(-1) * x - self.U @ (self.U.transpose(0, 1) @ x)


class SaddleSystem:
    """Matrix-free 2x2 symmetric indefinite KKT saddle-point system K = [[W, B^T], [B, -C]]."""

    def __init__(
        self,
        B_coo_indices: torch.Tensor,  # (2, nnz) long
        B_values: torch.Tensor,  # (nnz,)
        shape_mn: Tuple[int, int],
        w_diag: torch.Tensor,  # (N,) > 0
        c_diag: torch.Tensor,  # (M,) > 0
        F_lowrank: Optional[torch.Tensor] = None,
    ) -> None:
        self.M, self.N = shape_mn
        self.device = B_values.device
        self.dtype = B_values.dtype
        self.row = B_coo_indices[0].long()
        self.col = B_coo_indices[1].long()
        self.B_vals = B_values
        self.w_diag = w_diag
        self.c_diag = c_diag

        self.B_coo = torch.sparse_coo_tensor(
            B_coo_indices, B_values, size=(self.M, self.N), device=self.device, dtype=self.dtype
        ).coalesce()
        self.B_csr = self.B_coo.to_sparse_csr()
        self.BT_csr = self.B_coo.transpose(0, 1).coalesce().to_sparse_csr()

        self.lowrank_w: Optional[LowRankW] = None
        if F_lowrank is not None:
            self.lowrank_w = LowRankW.build(w_diag, F_lowrank)
            self.inv_w_diag = self.lowrank_w.inv_d
        else:
            self.inv_w_diag = 1.0 / w_diag

        # Exact Schur diagonal d_i^(S) = c_i + (B W^{-1} B^T)_{ii} in O(nnz(B))
        inv_w_col = self.inv_w_diag[self.col]
        diag_b = torch.zeros(self.M, device=self.device, dtype=self.dtype)
        diag_b.scatter_add_(0, self.row, (self.B_vals * self.B_vals) * inv_w_col)
        if self.lowrank_w is not None:
            BU = torch.sparse.mm(self.B_csr, self.lowrank_w.U)
            diag_b = diag_b - (BU * BU).sum(dim=1)
        floor = 1e-30 if self.dtype == torch.float64 else 1e-12
        self.d_S = (self.c_diag + diag_b).clamp_min(floor)
        self.inv_sqrt_dS = torch.rsqrt(self.d_S)
        self.c_tilde = self.c_diag / self.d_S

        # Normalized sparse bipartite incidence B_tilde = D_S^{-1/2} B W_diag^{-1/2}
        self.inv_sqrt_w = torch.rsqrt(self.w_diag)
        self.B_tilde_vals = self.B_vals * self.inv_sqrt_dS[self.row] * self.inv_sqrt_w[self.col]
        self.B_tilde_coo = torch.sparse_coo_tensor(
            B_coo_indices, self.B_tilde_vals, size=(self.M, self.N), device=self.device, dtype=self.dtype
        ).coalesce()
        self.B_tilde_csr = self.B_tilde_coo.to_sparse_csr()
        self.BT_tilde_csr = self.B_tilde_coo.transpose(0, 1).coalesce().to_sparse_csr()

        self.BU_tilde: Optional[torch.Tensor] = None
        if self.lowrank_w is not None:
            self.BU_tilde = self.inv_sqrt_dS.unsqueeze(-1) * torch.sparse.mm(self.B_csr, self.lowrank_w.U)

    def to_dtype(self, dtype: torch.dtype) -> "SaddleSystem":
        F_lr = self.lowrank_w.F_mat.to(dtype) if self.lowrank_w is not None else None
        idx = torch.stack([self.row, self.col], dim=0)
        return SaddleSystem(
            idx, self.B_vals.to(dtype), (self.M, self.N), self.w_diag.to(dtype), self.c_diag.to(dtype), F_lowrank=F_lr
        )

    def apply_W(self, x: torch.Tensor) -> torch.Tensor:
        if self.lowrank_w is not None:
            return self.lowrank_w.apply_W(x)
        return self.w_diag * x if x.ndim == 1 else self.w_diag.unsqueeze(-1) * x

    def apply_W_inv(self, x: torch.Tensor) -> torch.Tensor:
        if self.lowrank_w is not None:
            return self.lowrank_w.apply_W_inv(x)
        return self.inv_w_diag * x if x.ndim == 1 else self.inv_w_diag.unsqueeze(-1) * x

    def apply_B(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            return torch.sparse.mm(self.B_csr, x.unsqueeze(-1)).squeeze(-1)
        return torch.sparse.mm(self.B_csr, x)

    def apply_BT(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim == 1:
            return torch.sparse.mm(self.BT_csr, y.unsqueeze(-1)).squeeze(-1)
        return torch.sparse.mm(self.BT_csr, y)

    def apply_K(self, z: torch.Tensor) -> torch.Tensor:
        x = z[: self.N]
        y = z[self.N :]
        kx = self.apply_W(x) + self.apply_BT(y)
        ky = self.apply_B(x) - (self.c_diag * y if y.ndim == 1 else self.c_diag.unsqueeze(-1) * y)
        return torch.cat([kx, ky], dim=0)

    def apply_S_tilde(self, v: torch.Tensor) -> torch.Tensor:
        if v.ndim == 1:
            t = torch.sparse.mm(self.BT_tilde_csr, v.unsqueeze(-1))
            out = self.c_tilde * v + torch.sparse.mm(self.B_tilde_csr, t).squeeze(-1)
            if self.BU_tilde is not None:
                out = out - self.BU_tilde @ (self.BU_tilde.transpose(0, 1) @ v)
            return out
        t = torch.sparse.mm(self.BT_tilde_csr, v)
        out = self.c_tilde.unsqueeze(-1) * v + torch.sparse.mm(self.B_tilde_csr, t)
        if self.BU_tilde is not None:
            out = out - self.BU_tilde @ (self.BU_tilde.transpose(0, 1) @ v)
        return out

    def factored_gram(self, Q: torch.Tensor, eps_reg: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute factored SPD Gram E = Q^T S_tilde Q + eps_reg I, U_B = B_tilde^T Q, and Z = S_tilde Q.

        Caching Z = S_tilde Q = C_tilde Q + B_tilde U_B eliminates ALL extra SpMVs from balanced Galerkin projections.
        """
        A1 = torch.sqrt(self.c_tilde.clamp_min(0.0)).unsqueeze(-1) * Q
        U_B = torch.sparse.mm(self.BT_tilde_csr, Q)  # (N, k)
        E = A1.transpose(0, 1) @ A1 + U_B.transpose(0, 1) @ U_B
        Z = self.c_tilde.unsqueeze(-1) * Q + torch.sparse.mm(self.B_tilde_csr, U_B)
        if self.BU_tilde is not None:
            A3 = self.BU_tilde.transpose(0, 1) @ Q
            E = E - A3.transpose(0, 1) @ A3
            Z = Z - self.BU_tilde @ A3
        E = 0.5 * (E + E.transpose(0, 1))
        if eps_reg > 0.0:
            k = Q.shape[1]
            E = E + eps_reg * torch.eye(k, device=Q.device, dtype=Q.dtype)
        return E, Z, U_B


class GershgorinBipartiteSmoother:
    """Single-step 2-SpMV strictly SPD bipartite smoother (Surgical Patch #2).

    M_loc^{-1}(v) = diag(gamma) v - B_theta (diag(omega) (B_theta^T v))
    where B_theta = edge_mod * B_tilde (edge_mod > 0, sign-flip & permutation equivariant).
    Strict SPD is guaranteed unconditionally by local row-Gershgorin lower bound:
      g_i = sum_j |B_{theta,ij}| * (omega_j * sum_k |B_{theta,kj}|)
      gamma_i = g_i + eta_i  (eta_i > 0)
    => v^T M_loc^{-1} v >= sum_i eta_i v_i^2 > 0 for all v != 0.
    Uses ONLY 2 half-SpMVs per call (B_theta^T then B_theta) = 1 Schur-equivalent SpMV!
    """

    def __init__(
        self,
        sys: SaddleSystem,
        edge_mod: torch.Tensor,  # (nnz,) > 0 (cast to sys.dtype)
        omega: torch.Tensor,  # (N,) >= 0
        eta: torch.Tensor,  # (M,) > 0
    ) -> None:
        self.sys = sys
        dt = sys.dtype
        self.omega = omega.to(dt)
        self.eta = eta.to(dt)
        vals = edge_mod.to(dt) * sys.B_tilde_vals
        abs_vals = vals.abs()
        idx = torch.stack([sys.row, sys.col], dim=0)
        coo = torch.sparse_coo_tensor(idx, vals, size=(sys.M, sys.N), device=sys.device, dtype=dt).coalesce()
        self.B_mod_csr = coo.to_sparse_csr()
        self.BT_mod_csr = coo.transpose(0, 1).coalesce().to_sparse_csr()

        # Exact O(nnz) Gershgorin bound g_i = sum_j |B_{theta,ij}| * omega_j * (sum_k |B_{theta,kj}|)
        d_var = torch.zeros(sys.N, device=sys.device, dtype=dt)
        d_var.scatter_add_(0, sys.col, abs_vals)
        w_col = (self.omega * d_var)[sys.col]
        g_row = torch.zeros(sys.M, device=sys.device, dtype=dt)
        g_row.scatter_add_(0, sys.row, abs_vals * w_col)
        self.g_row = g_row
        self.gamma = g_row + self.eta  # strictly > g_row -> M_loc^{-1} >= diag(eta) > 0

    def apply(self, v: torch.Tensor) -> torch.Tensor:
        # Exactly 2 half-SpMVs: B_mod^T v, then B_mod (omega * (.))
        if v.ndim == 1:
            t = self.omega * torch.sparse.mm(self.BT_mod_csr, v.unsqueeze(-1)).squeeze(-1)
            return self.gamma * v - torch.sparse.mm(self.B_mod_csr, t.unsqueeze(-1)).squeeze(-1)
        t = self.omega.unsqueeze(-1) * torch.sparse.mm(self.BT_mod_csr, v)
        return self.gamma.unsqueeze(-1) * v - torch.sparse.mm(self.B_mod_csr, t)


class BalancedTwoLevelPrecond:
    """Strictly SPD balanced two-level Schur + W^{-1} block-diagonal KKT preconditioner.

    S_hat^{-1} = D_S^{-1/2} [ (I - P_c S_tilde) M_loc^{-1} (I - S_tilde P_c) + P_c ] D_S^{-1/2}
    With cached Z = S_tilde Q, applying both projections costs ZERO extra SpMVs.
    """

    def __init__(
        self,
        sys: SaddleSystem,
        smoother_fn: Callable[[torch.Tensor], torch.Tensor],
        V_coarse: Optional[torch.Tensor] = None,
        eps_reg: Optional[float] = None,
    ) -> None:
        self.sys = sys
        self.smoother_fn = smoother_fn
        self.has_coarse = V_coarse is not None and V_coarse.shape[1] > 0
        self.Q: Optional[torch.Tensor] = None
        self.Z: Optional[torch.Tensor] = None
        self.L_E: Optional[torch.Tensor] = None
        self.chol_jitter_used = False
        if eps_reg is None:
            eps_reg = 1e-12 if sys.dtype == torch.float64 else 1e-6
        self.eps_reg = eps_reg

        if self.has_coarse:
            Vc = V_coarse.to(sys.dtype)
            Q, _ = torch.linalg.qr(Vc, mode="reduced")
            E, Z, _ = sys.factored_gram(Q, eps_reg=eps_reg)
            try:
                L_E = torch.linalg.cholesky(E)
            except RuntimeError:
                self.chol_jitter_used = True
                jitter = max(eps_reg * 100.0, 1e-5 if sys.dtype == torch.float32 else 1e-10)
                k = Q.shape[1]
                L_E = torch.linalg.cholesky(E + jitter * torch.eye(k, device=Q.device, dtype=Q.dtype))
            self.Q = Q
            self.Z = Z
            self.L_E = L_E

    def _solve_E(self, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.ndim == 1:
            return torch.cholesky_solve(rhs.unsqueeze(-1), self.L_E).squeeze(-1)
        return torch.cholesky_solve(rhs, self.L_E)

    def apply_S_tilde_inv(self, r: torch.Tensor) -> torch.Tensor:
        if not self.has_coarse:
            return self.smoother_fn(r)
        Q = self.Q
        Z = self.Z
        assert Q is not None and Z is not None
        c1 = self._solve_E(Q.transpose(0, 1) @ r)
        r1 = r - Z @ c1
        u1 = self.smoother_fn(r1)
        c2 = self._solve_E(Z.transpose(0, 1) @ u1)
        return u1 + Q @ (c1 - c2)

    def apply_S_inv(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim == 1:
            r = self.sys.inv_sqrt_dS * y
            u = self.apply_S_tilde_inv(r)
            return self.sys.inv_sqrt_dS * u
        s = self.sys.inv_sqrt_dS.unsqueeze(-1)
        return s * self.apply_S_tilde_inv(s * y)

    def apply_K_precond(self, z: torch.Tensor) -> torch.Tensor:
        x = z[: self.sys.N]
        y = z[self.sys.N :]
        return torch.cat([self.sys.apply_W_inv(x), self.apply_S_inv(y)], dim=0)


class BiSchurGNN(nn.Module):
    """Scale-invariant variable-constraint bipartite GNN (strict FP32).

    Outputs (edge_mod, omega, eta, V_coarse) for the 2-SpMV Gershgorin-SPD smoother
    and balanced Galerkin deflation. Strictly sign-flip and permutation equivariant.
    """

    def __init__(self, hidden_dim: int = 32, n_layers: int = 2, coarse_k: int = 24) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.coarse_k = coarse_k
        self.con_in = nn.Linear(4, hidden_dim)
        self.var_in = nn.Linear(2, hidden_dim)
        self.c2v = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(n_layers)])
        self.v2c = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(n_layers)])

        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.omega_head = nn.Linear(hidden_dim, 1)
        self.eta_head = nn.Linear(hidden_dim, 1)
        self.coarse_head = nn.Linear(hidden_dim, coarse_k)

    def forward(
        self,
        sys_fp32: SaddleSystem,
        is_eq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert sys_fp32.dtype == torch.float32, "GNN forward must run in strict FP32"
        M, N = sys_fp32.M, sys_fp32.N
        device = sys_fp32.device
        abs_b = sys_fp32.B_tilde_vals.abs()
        idx = torch.stack([sys_fp32.row, sys_fp32.col], dim=0)
        deg_c = torch.zeros(M, device=device, dtype=torch.float32).scatter_add_(0, sys_fp32.row, abs_b).clamp_min(1e-6)
        deg_v = torch.zeros(N, device=device, dtype=torch.float32).scatter_add_(0, sys_fp32.col, abs_b).clamp_min(1e-6)
        norm_w = abs_b / torch.sqrt(deg_c[sys_fp32.row] * deg_v[sys_fp32.col])
        adj_c2v = torch.sparse_coo_tensor(
            torch.stack([sys_fp32.col, sys_fp32.row], dim=0), norm_w, size=(N, M), device=device, dtype=torch.float32
        ).coalesce().to_sparse_csr()
        adj_v2c = torch.sparse_coo_tensor(
            idx, norm_w, size=(M, N), device=device, dtype=torch.float32
        ).coalesce().to_sparse_csr()

        con_feat = torch.stack(
            [
                sys_fp32.c_tilde,
                torch.log(sys_fp32.c_diag.clamp_min(1e-12)) * 0.1,
                torch.log(sys_fp32.d_S.clamp_min(1e-12)) * 0.1,
                is_eq.to(torch.float32),
            ],
            dim=-1,
        )
        var_feat = torch.stack(
            [
                torch.log(sys_fp32.w_diag.clamp_min(1e-12)) * 0.1,
                torch.log(deg_v.clamp_min(1e-6)) * 0.1,
            ],
            dim=-1,
        )
        hc = F.silu(self.con_in(con_feat))
        hv = F.silu(self.var_in(var_feat))

        for l_idx in range(self.n_layers):
            msg_v = torch.sparse.mm(adj_c2v, hc)
            hv = hv + F.silu(self.c2v[l_idx](torch.cat([hv, msg_v], dim=-1)))
            msg_c = torch.sparse.mm(adj_v2c, hv)
            hc = hc + F.silu(self.v2c[l_idx](torch.cat([hc, msg_c], dim=-1)))

        edge_in = torch.cat([hc[sys_fp32.row], hv[sys_fp32.col], abs_b.unsqueeze(-1)], dim=-1)
        edge_mod = F.softplus(self.edge_head(edge_in).squeeze(-1)) + 1e-3
        omega = F.softplus(self.omega_head(hv).squeeze(-1)) * 0.25
        eta = F.softplus(self.eta_head(hc).squeeze(-1)) + 0.05
        V_coarse = self.coarse_head(hc)
        return edge_mod, omega, eta, V_coarse
