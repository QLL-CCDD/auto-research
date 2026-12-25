"""PolarCF-WM and Veto-1 baseline models (strict torch.float32, zero simulator resets in training).

Theoretical attribution (honest alignment):
  - Polarization / quadratic covariance identifiability builds on joint diagonalization
    (Pham & Cardoso, IEEE TSP 2001) and auxiliary-conditioned factor identifiability
    (iVAE, Khemakhem et al. AISTATS 2020; ICE-BeeM, Khemakhem et al. NeurIPS 2020),
    specialized here to single-action observational cross-action covariance transport.

Implements (all strictly zero-reset observational training, strict torch.float32):
  - NominalWM: shared nominal delta-state world model f_0(s_t, a_t).
  - ZeroTrainJacScale (Nuclear 3-scalar Veto-1 baseline):
      Uses ONLY frozen f_0's action Jacobian B_t = d f_0 / d a and control increment
      Delta_0(s, a) = f_0(s, a) - f_0(s, 0), fitting only 3 scalar variances
      (sigma_add^2, sigma_mult^2, sigma_scalar^2) via exact Woodbury NLL.
  - PolarCFTransport (Orig / Hybrid / Rank1_GeneralAffine):
      D_add(s) + G(s, a) G(s, a)^T + diag(sigma_obs^2), where
      G(s, a) = [L(s) diag(c(s) + W(s) a),  (v_{0,m}(s) + V_m(s) a)_{m=1}^{r_shared}].
      - Orig: r=16, r_shared=0
      - Hybrid: r=16, r_shared=2 (fixes symmetric cross-axis shared-mass expressivity gap)
      - Rank1_GeneralAffine: r=0, r_shared=1 (identifiable up to +-1, allows asymmetric C(a',a))
  - PolarCFJacAnchor: Jacobian physical basis [B_t diag(a), Delta_0(s,a)] + learned residual factor.
  - TTT_1Step_ActionWeight: 1-step online gradient TTT on per-action FiLM scale/shift on frozen f_0.
  - Additive_RR_2611_24778, Cosine_3Line_GlobalAlpha, PerCoord_DiagRatio_Dom,
    PerCoord_MultiActionRatio, Unconstrained_Hetero_MLP, CaDM_Context_K5.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Standardizer:
    """Elementwise mean/std normalizer computed strictly from training data."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-4) -> None:
        self.mean = mean.to(torch.float32)
        self.std = torch.clamp(std.to(torch.float32), min=eps)

    @classmethod
    def fit(cls, x: torch.Tensor, eps: float = 1e-4) -> "Standardizer":
        x32 = x.to(torch.float32)
        mean = x32.mean(dim=0)
        std = x32.std(dim=0, unbiased=False)
        return cls(mean=mean, std=std, eps=eps)

    def to(self, device: torch.device) -> "Standardizer":
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std + self.mean

    def scale_only(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.std

    def unscale_only(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std


class NominalWM(nn.Module):
    """Nominal world model f_0(s_t, a_t) predicting normalized delta_s = s_{t+1} - s_t."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, state_dim)

    def features(self, s_norm: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s_norm, a], dim=-1))

    def forward(self, s_norm: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(s_norm, a))


def compute_nominal_jacobian_and_delta0(
    nominal: NominalWM,
    ds_std: Standardizer,
    e_std: Standardizer,
    s_norm: torch.Tensor,
    a: torch.Tensor,
    fd_eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute B_t = d f_0_res / d a (B, d_z, d_a) and Delta_0(s, a) = f_0_res(s, a) - f_0_res(s, 0) (B, d_z)
    in standardized residual coordinates (S_e^{-1} * f_0_raw), strictly in float32.
    """
    B, d_a = a.shape
    scale_ratio = ds_std.std / e_std.std  # converts nominal normalized output delta to residual-normalized space

    def f_res(a_in: torch.Tensor) -> torch.Tensor:
        return nominal(s_norm, a_in) * scale_ratio

    with torch.no_grad():
        zeros_a = torch.zeros_like(a)
        f_a = f_res(a)
        f_0 = f_res(zeros_a)
        delta0 = f_a - f_0  # (B, d_z)

        # Exact column-wise JVP (or central finite-diff fallback if jvp unavailable)
        cols = []
        try:
            for j in range(d_a):
                v = torch.zeros_like(a)
                v[:, j] = 1.0
                _, col_j = torch.func.jvp(f_res, (a,), (v,))
                cols.append(col_j)
        except Exception:
            for j in range(d_a):
                v = torch.zeros_like(a)
                v[:, j] = fd_eps
                col_j = (f_res(a + v) - f_res(a - v)) / (2.0 * fd_eps)
                cols.append(col_j)
        B_jac = torch.stack(cols, dim=-1)  # (B, d_z, d_a)
    return B_jac, delta0


def compute_delta0_candidates(
    nominal: NominalWM,
    ds_std: Standardizer,
    e_std: Standardizer,
    s_norm: torch.Tensor,
    a_cf: torch.Tensor,
) -> torch.Tensor:
    """Compute Delta_0(s, a') = f_0_res(s, a') - f_0_res(s, 0) for a_cf of shape (B, d_a) or (B, M, d_a)."""
    scale_ratio = ds_std.std / e_std.std
    with torch.no_grad():
        f_0 = nominal(s_norm, torch.zeros((s_norm.shape[0], nominal.action_dim), dtype=torch.float32, device=s_norm.device)) * scale_ratio
        if a_cf.dim() == 2:
            return nominal(s_norm, a_cf) * scale_ratio - f_0
        B, M, d_a = a_cf.shape
        s_rep = s_norm.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
        f_cf = (nominal(s_rep, a_cf.reshape(B * M, d_a)) * scale_ratio).view(B, M, -1)
        return f_cf - f_0.unsqueeze(1)


class ZeroTrainJacScale(nn.Module):
    """Nuclear 3-scalar Veto-1 baseline: ZERO extra neural networks!

    Sigma_Jac(a_t) = sigma_add^2 I + sigma_mult^2 B_t diag(a_t^2) B_t^T
                     + sigma_scalar^2 Delta_0(a_t) Delta_0(a_t)^T + sigma_0^2 I
    C_Jac(a', a_t) = sigma_add^2 I + sigma_mult^2 B_t diag(a' * a_t) B_t^T
                     + sigma_scalar^2 Delta_0(a') Delta_0(a_t)^T
    """

    def __init__(self, state_dim: int, action_dim: int, sigma0_sq: float = 1e-3, learn_obs_noise: bool = False) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.sigma0_sq_fixed = float(sigma0_sq)
        self.learn_obs_noise = bool(learn_obs_noise)
        # Strictly 3 scalar variance parameters (+ optional scalar obs noise in noisy_obs_lag)
        self.raw_add = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.raw_mult = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.raw_scalar = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.raw_obs = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))
        self.logit_rho = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

    def variances(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_add = F.softplus(self.raw_add) + 1e-6
        s_mult = F.softplus(self.raw_mult) + 1e-6
        s_scal = F.softplus(self.raw_scalar) + 1e-6
        if self.learn_obs_noise:
            s_obs = F.softplus(self.raw_obs) + 1e-5
        else:
            s_obs = torch.tensor(self.sigma0_sq_fixed, dtype=torch.float32, device=self.raw_add.device)
        return s_add, s_mult, s_scal, s_obs

    def _build_U(self, B_jac: torch.Tensor, delta0: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        _, s_mult, s_scal, _ = self.variances()
        U_mult = math.sqrt(1.0) * torch.sqrt(s_mult) * (B_jac * a.unsqueeze(1))  # (B, d_z, d_a)
        U_scal = torch.sqrt(s_scal) * delta0.unsqueeze(-1)  # (B, d_z, 1)
        return torch.cat([U_mult, U_scal], dim=-1)  # (B, d_z, d_a + 1)

    def nll_1step(self, B_jac: torch.Tensor, delta0: torch.Tensor, a: torch.Tensor, e_norm: torch.Tensor) -> torch.Tensor:
        s_add, _, _, s_obs = self.variances()
        U = self._build_U(B_jac, delta0, a)  # (B, d, r_j)
        r_j = U.shape[-1]
        D_val = s_add + s_obs  # scalar
        inv_D = 1.0 / D_val
        eye_r = torch.eye(r_j, dtype=torch.float32, device=e_norm.device).unsqueeze(0)
        M = eye_r + inv_D * torch.bmm(U.transpose(1, 2), U) + 1e-6 * eye_r
        chol_M = torch.linalg.cholesky(M)
        logdet = self.state_dim * torch.log(D_val) + 2.0 * torch.log(torch.diagonal(chol_M, dim1=-2, dim2=-1)).sum(dim=-1)
        Ut_invD_e = inv_D * torch.bmm(U.transpose(1, 2), e_norm.unsqueeze(-1))
        M_inv_g = torch.cholesky_solve(Ut_invD_e, chol_M)
        quad = inv_D * (e_norm * e_norm).sum(dim=-1) - (Ut_invD_e * M_inv_g).sum(dim=(1, 2))
        return (0.5 * (logdet + quad)).mean()

    def nll_2step_lag(
        self,
        B1: torch.Tensor, d01: torch.Tensor, a1: torch.Tensor, e1: torch.Tensor,
        B2: torch.Tensor, d02: torch.Tensor, a2: torch.Tensor, e2: torch.Tensor,
    ) -> torch.Tensor:
        s_add, _, _, s_obs = self.variances()
        U1 = self._build_U(B1, d01, a1)
        U2 = self._build_U(B2, d02, a2)
        r_j = U1.shape[-1]
        rho = torch.sigmoid(self.logit_rho) * 0.99
        s_rho = torch.sqrt(torch.clamp(1.0 - rho * rho, min=1e-5))

        a11 = s_add + s_obs
        a12 = rho * s_add
        det2 = torch.clamp(a11 * a11 - a12 * a12, min=1e-8)
        logdet_base = self.state_dim * torch.log(det2)
        inv11 = a11 / det2
        inv12 = -a12 / det2

        zeros_u = torch.zeros_like(U1)
        U_top = torch.cat([U1, zeros_u], dim=-1)
        U_bot = torch.cat([rho * U2, s_rho * U2], dim=-1)

        invB_U_top = inv11 * U_top + inv12 * U_bot
        invB_U_bot = inv12 * U_top + inv11 * U_bot
        eye_2r = torch.eye(2 * r_j, dtype=torch.float32, device=e1.device).unsqueeze(0)
        M = (
            eye_2r
            + torch.bmm(U_top.transpose(1, 2), invB_U_top)
            + torch.bmm(U_bot.transpose(1, 2), invB_U_bot)
            + 1e-5 * eye_2r
        )
        chol_M = torch.linalg.cholesky(M)
        logdet_M = 2.0 * torch.log(torch.diagonal(chol_M, dim1=-2, dim2=-1)).sum(dim=-1)
        invB_e1 = inv11 * e1 + inv12 * e2
        invB_e2 = inv12 * e1 + inv11 * e2
        quad_base = (e1 * invB_e1 + e2 * invB_e2).sum(dim=-1)
        Ut_invB_e = torch.bmm(U_top.transpose(1, 2), invB_e1.unsqueeze(-1)) + torch.bmm(
            U_bot.transpose(1, 2), invB_e2.unsqueeze(-1)
        )
        M_inv_g = torch.cholesky_solve(Ut_invB_e, chol_M)
        quad = quad_base - (Ut_invB_e * M_inv_g).sum(dim=(1, 2))
        return (0.5 * (logdet_base + logdet_M + quad)).mean()

    @torch.no_grad()
    def transport_1step(
        self,
        B_jac: torch.Tensor,
        delta0_fact: torch.Tensor,
        a_fact: torch.Tensor,
        e_fact_norm: torch.Tensor,
        a_cf: torch.Tensor,
        delta0_cf: torch.Tensor,
    ) -> torch.Tensor:
        s_add, s_mult, s_scal, s_obs = self.variances()
        U_f = self._build_U(B_jac, delta0_fact, a_fact)  # (B, d, d_a+1)
        r_j = U_f.shape[-1]
        D_val = s_add + s_obs
        inv_D = 1.0 / D_val
        eye_r = torch.eye(r_j, dtype=torch.float32, device=e_fact_norm.device).unsqueeze(0)
        M = eye_r + inv_D * torch.bmm(U_f.transpose(1, 2), U_f) + 1e-6 * eye_r
        chol_M = torch.linalg.cholesky(M)

        invD_e = inv_D * e_fact_norm
        Ut_invD_e = torch.bmm(U_f.transpose(1, 2), invD_e.unsqueeze(-1))
        u_hat = torch.cholesky_solve(Ut_invD_e, chol_M).squeeze(-1)  # (B, d_a+1)
        v = invD_e - inv_D * torch.bmm(U_f, u_hat.unsqueeze(-1)).squeeze(-1)
        add_term = s_add * v  # (B, d)

        sq_m = torch.sqrt(s_mult)
        sq_s = torch.sqrt(s_scal)
        u_mult = u_hat[:, : self.action_dim]  # (B, d_a)
        u_scal = u_hat[:, self.action_dim :]  # (B, 1)

        if a_cf.dim() == 2:
            # B_jac * (a_cf * u_mult) + delta0_cf * u_scal
            term_m = sq_m * torch.bmm(B_jac, (a_cf * u_mult).unsqueeze(-1)).squeeze(-1)
            term_s = sq_s * delta0_cf * u_scal
            return add_term + term_m + term_s
        # a_cf: (B, M, d_a), delta0_cf: (B, M, d_z)
        term_m = sq_m * torch.einsum("bda,bma,ba->bmd", B_jac, a_cf, u_mult)
        term_s = sq_s * delta0_cf * u_scal.unsqueeze(1)
        return add_term.unsqueeze(1) + term_m + term_s


class PolarCFTransport(nn.Module):
    """PolarCF-WM: D_add(s) + G(s, a) G(s, a)^T + diag(sigma_obs^2).

    Supports three configurations via (rank, r_shared):
      - PolarCF_WM_Orig:       rank=16, r_shared=0 -> pure commuting-diagonal L(s)diag(c(s)+W(s)a)
      - PolarCF_WM_Hybrid:     rank=16, r_shared=2 -> commuting-diagonal + r_shared general affine channels
      - Rank1_GeneralAffine:   rank=0,  r_shared=1 -> single general affine channel v_0(s) + V(s)a
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        rank: int = 16,
        r_shared: int = 0,
        hidden_dim: int = 256,
        sigma0_sq: float = 1e-3,
        learn_obs_noise: bool = False,
        use_jac_anchor: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.rank = int(rank)
        self.r_shared = int(r_shared)
        self.use_jac_anchor = bool(use_jac_anchor)
        self.jac_rank = (action_dim + 1) if use_jac_anchor else 0
        self.total_rank = self.rank + self.r_shared + self.jac_rank
        self.sigma0_sq_fixed = float(sigma0_sq)
        self.learn_obs_noise = bool(learn_obs_noise)

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.d_add_head = nn.Linear(hidden_dim, state_dim)
        nn.init.zeros_(self.d_add_head.weight)
        nn.init.constant_(self.d_add_head.bias, -2.0)

        if self.rank > 0:
            self.L_head = nn.Linear(hidden_dim, state_dim * self.rank)
            self.c_head = nn.Linear(hidden_dim, self.rank)
            self.W_head = nn.Linear(hidden_dim, self.rank * action_dim)
            nn.init.normal_(self.L_head.weight, std=0.05 / math.sqrt(self.rank))
            nn.init.zeros_(self.L_head.bias)
            nn.init.zeros_(self.c_head.weight)
            nn.init.zeros_(self.c_head.bias)
            nn.init.normal_(self.W_head.weight, std=0.05)
            nn.init.zeros_(self.W_head.bias)

        if self.r_shared > 0:
            # General non-commuting affine channels: v_{0,m}(s) + V_m(s) a, shape (B, d_z, r_shared)
            self.v0_head = nn.Linear(hidden_dim, state_dim * self.r_shared)
            self.V_head = nn.Linear(hidden_dim, state_dim * self.r_shared * action_dim)
            nn.init.zeros_(self.v0_head.weight)
            nn.init.zeros_(self.v0_head.bias)
            nn.init.normal_(self.V_head.weight, std=0.05 / math.sqrt(self.r_shared * action_dim))
            nn.init.zeros_(self.V_head.bias)

        if self.use_jac_anchor:
            self.jac_mult_head = nn.Linear(hidden_dim, action_dim)
            self.jac_scal_head = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(self.jac_mult_head.weight)
            nn.init.constant_(self.jac_mult_head.bias, -0.5)
            nn.init.zeros_(self.jac_scal_head.weight)
            nn.init.constant_(self.jac_scal_head.bias, -0.5)

        self.log_obs_var = nn.Parameter(torch.full((state_dim,), math.log(max(sigma0_sq, 1e-4))))
        self.logit_rho = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

    def get_obs_var(self, device: torch.device) -> torch.Tensor:
        if self.learn_obs_noise:
            return F.softplus(self.log_obs_var) + 1e-5
        return torch.full((self.state_dim,), self.sigma0_sq_fixed, dtype=torch.float32, device=device)

    def encode_state(self, s_norm: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(s_norm)
        B = s_norm.shape[0]
        params: dict[str, torch.Tensor] = {
            "D_add": F.softplus(self.d_add_head(h)) + 1e-5,
        }
        if self.rank > 0:
            params["L"] = self.L_head(h).view(B, self.state_dim, self.rank)
            params["c"] = self.c_head(h)
            params["W"] = self.W_head(h).view(B, self.rank, self.action_dim)
        if self.r_shared > 0:
            params["v0"] = self.v0_head(h).view(B, self.state_dim, self.r_shared)
            params["V"] = self.V_head(h).view(B, self.state_dim, self.r_shared, self.action_dim)
        if self.use_jac_anchor:
            params["jm"] = torch.sqrt(F.softplus(self.jac_mult_head(h)) + 1e-5)  # (B, d_a)
            params["js"] = torch.sqrt(F.softplus(self.jac_scal_head(h)) + 1e-5)  # (B, 1)
        return params

    def factor_G(
        self,
        params: dict[str, torch.Tensor],
        a: torch.Tensor,
        B_jac: torch.Tensor | None = None,
        delta0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute G(s, a) -> (B, d_z, total_rank) for a of shape (B, d_a)."""
        cols = []
        if self.rank > 0:
            g = params["c"] + torch.bmm(params["W"], a.unsqueeze(-1)).squeeze(-1)  # (B, r)
            cols.append(params["L"] * g.unsqueeze(1))
        if self.r_shared > 0:
            # v0 + sum_k V[..., k] * a_k : (B, d_z, r_shared)
            g_sh = params["v0"] + torch.einsum("bdra,ba->bdr", params["V"], a)
            cols.append(g_sh)
        if self.use_jac_anchor:
            assert B_jac is not None and delta0 is not None
            U_m = B_jac * (params["jm"] * a).unsqueeze(1)  # (B, d_z, d_a)
            U_s = delta0.unsqueeze(-1) * params["js"].unsqueeze(1)  # (B, d_z, 1)
            cols.append(U_m)
            cols.append(U_s)
        return torch.cat(cols, dim=-1)

    def nll_1step(
        self,
        s_norm: torch.Tensor,
        a: torch.Tensor,
        e_norm: torch.Tensor,
        B_jac: torch.Tensor | None = None,
        delta0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        params = self.encode_state(s_norm)
        D_add = params["D_add"]
        G = self.factor_G(params, a, B_jac=B_jac, delta0=delta0)
        obs_var = self.get_obs_var(s_norm.device).unsqueeze(0)
        D = D_add + obs_var
        inv_D = 1.0 / D
        invD_G = G * inv_D.unsqueeze(-1)
        eye_r = torch.eye(self.total_rank, dtype=torch.float32, device=s_norm.device).unsqueeze(0)
        M = eye_r + torch.bmm(G.transpose(1, 2), invD_G) + 1e-6 * eye_r
        chol_M = torch.linalg.cholesky(M)
        logdet = torch.log(D).sum(dim=-1) + 2.0 * torch.log(torch.diagonal(chol_M, dim1=-2, dim2=-1)).sum(dim=-1)
        invD_e = inv_D * e_norm
        Gt_invD_e = torch.bmm(G.transpose(1, 2), invD_e.unsqueeze(-1))
        M_inv_g = torch.cholesky_solve(Gt_invD_e, chol_M)
        quad = (e_norm * invD_e).sum(dim=-1) - (Gt_invD_e * M_inv_g).sum(dim=(1, 2))
        return (0.5 * (logdet + quad)).mean()

    def nll_2step_lag(
        self,
        s1: torch.Tensor, a1: torch.Tensor, e1: torch.Tensor,
        s2: torch.Tensor, a2: torch.Tensor, e2: torch.Tensor,
        B1: torch.Tensor | None = None, d01: torch.Tensor | None = None,
        B2: torch.Tensor | None = None, d02: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p1 = self.encode_state(s1)
        p2 = self.encode_state(s2)
        D1, D2 = p1["D_add"], p2["D_add"]
        G1 = self.factor_G(p1, a1, B_jac=B1, delta0=d01)
        G2 = self.factor_G(p2, a2, B_jac=B2, delta0=d02)
        obs_var = self.get_obs_var(s1.device).unsqueeze(0)
        rho = torch.sigmoid(self.logit_rho) * 0.99
        s_rho = torch.sqrt(torch.clamp(1.0 - rho * rho, min=1e-5))

        a11 = D1 + obs_var
        a22 = D2 + obs_var
        a12 = rho * torch.sqrt(D1 * D2 + 1e-10)
        det2 = torch.clamp(a11 * a22 - a12 * a12, min=1e-8)
        logdet_base = torch.log(det2).sum(dim=-1)
        inv11 = a22 / det2
        inv22 = a11 / det2
        inv12 = -a12 / det2

        zeros_g = torch.zeros_like(G1)
        U_top = torch.cat([G1, zeros_g], dim=-1)
        U_bot = torch.cat([rho * G2, s_rho * G2], dim=-1)
        invB_U_top = inv11.unsqueeze(-1) * U_top + inv12.unsqueeze(-1) * U_bot
        invB_U_bot = inv12.unsqueeze(-1) * U_top + inv22.unsqueeze(-1) * U_bot

        eye_2r = torch.eye(2 * self.total_rank, dtype=torch.float32, device=s1.device).unsqueeze(0)
        M = (
            eye_2r
            + torch.bmm(U_top.transpose(1, 2), invB_U_top)
            + torch.bmm(U_bot.transpose(1, 2), invB_U_bot)
            + 1e-5 * eye_2r
        )
        chol_M = torch.linalg.cholesky(M)
        logdet_M = 2.0 * torch.log(torch.diagonal(chol_M, dim1=-2, dim2=-1)).sum(dim=-1)

        invB_e1 = inv11 * e1 + inv12 * e2
        invB_e2 = inv12 * e1 + inv22 * e2
        quad_base = (e1 * invB_e1 + e2 * invB_e2).sum(dim=-1)
        Ut_invB_e = torch.bmm(U_top.transpose(1, 2), invB_e1.unsqueeze(-1)) + torch.bmm(
            U_bot.transpose(1, 2), invB_e2.unsqueeze(-1)
        )
        M_inv_g = torch.cholesky_solve(Ut_invB_e, chol_M)
        quad = quad_base - (Ut_invB_e * M_inv_g).sum(dim=(1, 2))
        return (0.5 * (logdet_base + logdet_M + quad)).mean()

    @torch.no_grad()
    def transport_1step(
        self,
        s_norm: torch.Tensor,
        a_fact: torch.Tensor,
        e_fact_norm: torch.Tensor,
        a_cf: torch.Tensor,
        B_jac: torch.Tensor | None = None,
        delta0_fact: torch.Tensor | None = None,
        delta0_cf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form Woodbury MMSE transport for a_cf of shape (B, d_a) or (B, M, d_a)."""
        params = self.encode_state(s_norm)
        D_add = params["D_add"]
        G = self.factor_G(params, a_fact, B_jac=B_jac, delta0=delta0_fact)
        obs_var = self.get_obs_var(s_norm.device).unsqueeze(0)
        D = D_add + obs_var
        inv_D = 1.0 / D
        invD_G = G * inv_D.unsqueeze(-1)
        eye_r = torch.eye(self.total_rank, dtype=torch.float32, device=s_norm.device).unsqueeze(0)
        M = eye_r + torch.bmm(G.transpose(1, 2), invD_G) + 1e-6 * eye_r
        chol_M = torch.linalg.cholesky(M)

        invD_e = inv_D * e_fact_norm
        Gt_invD_e = torch.bmm(G.transpose(1, 2), invD_e.unsqueeze(-1))
        u_hat = torch.cholesky_solve(Gt_invD_e, chol_M).squeeze(-1)  # (B, total_rank)
        v = invD_e - torch.bmm(invD_G, u_hat.unsqueeze(-1)).squeeze(-1)
        add_term = D_add * v

        if a_cf.dim() == 2:
            G_cf = self.factor_G(params, a_cf, B_jac=B_jac, delta0=delta0_cf)
            return add_term + torch.bmm(G_cf, u_hat.unsqueeze(-1)).squeeze(-1), u_hat

        # Batched over M candidate actions (B, M, d_a)
        B, M_cand, _ = a_cf.shape
        out = add_term.unsqueeze(1).expand(B, M_cand, self.state_dim).clone()
        off = 0
        if self.rank > 0:
            u_p = u_hat[:, off : off + self.rank]
            off += self.rank
            g_cf = params["c"].unsqueeze(1) + torch.einsum("brd,bmd->bmr", params["W"], a_cf)
            lu = params["L"] * u_p.unsqueeze(1)
            out = out + torch.einsum("bdr,bmr->bmd", lu, g_cf)
        if self.r_shared > 0:
            u_s = u_hat[:, off : off + self.r_shared]
            off += self.r_shared
            # v0 * u_s + sum_a V[..., a] * a_cf * u_s
            v0_u = torch.einsum("bdr,br->bd", params["v0"], u_s).unsqueeze(1)
            V_u = torch.einsum("bdra,br->bda", params["V"], u_s)
            out = out + v0_u + torch.einsum("bda,bma->bmd", V_u, a_cf)
        if self.use_jac_anchor:
            assert B_jac is not None and delta0_cf is not None
            u_jm = u_hat[:, off : off + self.action_dim]
            u_js = u_hat[:, off + self.action_dim : off + self.action_dim + 1]
            out = out + torch.einsum("bda,bma,ba->bmd", B_jac, a_cf, params["jm"] * u_jm)
            out = out + delta0_cf * (params["js"] * u_js).unsqueeze(1)
        return out, u_hat


class UnconstrainedHeteroMLP(nn.Module):
    """Veto-1 #3: Unconstrained heteroscedastic G_psi(s, a) without polarization gauge lock."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        rank: int = 16,
        hidden_dim: int = 256,
        sigma0_sq: float = 1e-3,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.rank = rank
        self.sigma0_sq = float(sigma0_sq)
        self.s_enc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.d_add_head = nn.Linear(hidden_dim, state_dim)
        self.sa_enc = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.G_head = nn.Linear(hidden_dim, state_dim * rank)
        nn.init.normal_(self.G_head.weight, std=0.05 / math.sqrt(rank))
        nn.init.zeros_(self.G_head.bias)
        nn.init.zeros_(self.d_add_head.weight)
        nn.init.constant_(self.d_add_head.bias, -2.0)

    def forward_G(self, s_norm: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = s_norm.shape[0]
        D_add = F.softplus(self.d_add_head(self.s_enc(s_norm))) + 1e-5
        G = self.G_head(self.sa_enc(torch.cat([s_norm, a], dim=-1))).view(B, self.state_dim, self.rank)
        return D_add, G

    def nll_1step(self, s_norm: torch.Tensor, a: torch.Tensor, e_norm: torch.Tensor) -> torch.Tensor:
        D_add, G = self.forward_G(s_norm, a)
        D = D_add + self.sigma0_sq
        inv_D = 1.0 / D
        invD_G = G * inv_D.unsqueeze(-1)
        eye_r = torch.eye(self.rank, dtype=torch.float32, device=s_norm.device).unsqueeze(0)
        M = eye_r + torch.bmm(G.transpose(1, 2), invD_G) + 1e-6 * eye_r
        chol_M = torch.linalg.cholesky(M)
        logdet = torch.log(D).sum(dim=-1) + 2.0 * torch.log(torch.diagonal(chol_M, dim1=-2, dim2=-1)).sum(dim=-1)
        invD_e = inv_D * e_norm
        Gt_invD_e = torch.bmm(G.transpose(1, 2), invD_e.unsqueeze(-1))
        M_inv_g = torch.cholesky_solve(Gt_invD_e, chol_M)
        quad = (e_norm * invD_e).sum(dim=-1) - (Gt_invD_e * M_inv_g).sum(dim=(1, 2))
        return (0.5 * (logdet + quad)).mean()

    @torch.no_grad()
    def transport_1step(
        self, s_norm: torch.Tensor, a_fact: torch.Tensor, e_fact_norm: torch.Tensor, a_cf: torch.Tensor
    ) -> torch.Tensor:
        D_add, G = self.forward_G(s_norm, a_fact)
        D = D_add + self.sigma0_sq
        inv_D = 1.0 / D
        invD_G = G * inv_D.unsqueeze(-1)
        eye_r = torch.eye(self.rank, dtype=torch.float32, device=s_norm.device).unsqueeze(0)
        M = eye_r + torch.bmm(G.transpose(1, 2), invD_G) + 1e-6 * eye_r
        chol_M = torch.linalg.cholesky(M)
        invD_e = inv_D * e_fact_norm
        Gt_invD_e = torch.bmm(G.transpose(1, 2), invD_e.unsqueeze(-1))
        u_hat = torch.cholesky_solve(Gt_invD_e, chol_M).squeeze(-1)
        v = invD_e - torch.bmm(invD_G, u_hat.unsqueeze(-1)).squeeze(-1)
        add_term = D_add * v

        if a_cf.dim() == 2:
            _, G_cf = self.forward_G(s_norm, a_cf)
            return add_term + torch.bmm(G_cf, u_hat.unsqueeze(-1)).squeeze(-1)
        B, M_cand, d_a = a_cf.shape
        s_rep = s_norm.unsqueeze(1).expand(B, M_cand, self.state_dim).reshape(B * M_cand, self.state_dim)
        a_rep = a_cf.reshape(B * M_cand, d_a)
        G_cf = self.G_head(self.sa_enc(torch.cat([s_rep, a_rep], dim=-1))).view(B, M_cand, self.state_dim, self.rank)
        return add_term.unsqueeze(1) + torch.einsum("bmdr,br->bmd", G_cf, u_hat)


class CaDMContextWM(nn.Module):
    """History-conditioned context world model (CaDM-style, K=5 past transitions)."""

    def __init__(self, state_dim: int, action_dim: int, ctx_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ctx_dim = ctx_dim
        self.trans_enc = nn.Sequential(
            nn.Linear(2 * state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, ctx_dim),
        )
        self.pred_net = nn.Sequential(
            nn.Linear(state_dim + action_dim + ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def encode_history(self, s_hist_norm: torch.Tensor, a_hist: torch.Tensor, ds_hist_norm: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s_hist_norm, a_hist, ds_hist_norm], dim=-1)
        return self.trans_enc(x).mean(dim=1)

    def forward(
        self,
        s_norm: torch.Tensor,
        a: torch.Tensor,
        s_hist_norm: torch.Tensor,
        a_hist: torch.Tensor,
        ds_hist_norm: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self.encode_history(s_hist_norm, a_hist, ds_hist_norm)
        if a.dim() == 2:
            return self.pred_net(torch.cat([s_norm, a, ctx], dim=-1))
        B, M_cand, _ = a.shape
        s_rep = s_norm.unsqueeze(1).expand(B, M_cand, -1)
        c_rep = ctx.unsqueeze(1).expand(B, M_cand, -1)
        return self.pred_net(torch.cat([s_rep, a, c_rep], dim=-1))


class ThreeLineHeuristics:
    """Zero-reset observational 3-line baselines:
      1. Global-Alpha + Cosine-Scaled Residual
      2. Per-Coordinate Diagonal Action-Ratio (dominant action dim)
      3. Per-Coordinate Multi-Action Diagonal Ratio
    """

    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = float(eps)
        self.g_v0: float = 0.0
        self.g_v1: float = 1.0
        self.pc_v0: torch.Tensor | None = None
        self.pc_v1: torch.Tensor | None = None
        self.pc_dom_idx: torch.Tensor | None = None
        self.pc_dom_v1: torch.Tensor | None = None

    def fit(self, a_train: torch.Tensor, e_train_norm: torch.Tensor) -> None:
        a_np = a_train.detach().cpu().numpy().astype(np.float64)
        e_np = e_train_norm.detach().cpu().numpy().astype(np.float64)
        n, d_a = a_np.shape
        d_z = e_np.shape[1]

        y_glob = (e_np ** 2).mean(axis=1)
        a_sq_norm = (a_np ** 2).sum(axis=1)
        X_glob = np.stack([np.ones(n), a_sq_norm], axis=1)
        coef_g, _, _, _ = np.linalg.lstsq(X_glob, y_glob, rcond=None)
        self.g_v0 = float(max(coef_g[0], 0.0))
        self.g_v1 = float(max(coef_g[1], 0.0))
        if self.g_v0 + self.g_v1 < 1e-8:
            self.g_v0 = 1.0

        X_pc = np.concatenate([np.ones((n, 1)), a_np ** 2], axis=1)
        XtX = X_pc.T @ X_pc + 1e-3 * np.eye(1 + d_a)
        Xty = X_pc.T @ (e_np ** 2)
        W_pc = np.maximum(np.linalg.solve(XtX, Xty).T, 0.0)
        v0, v1 = W_pc[:, 0], W_pc[:, 1:]
        dom_idx = np.argmax(v1, axis=1)
        dom_v1 = v1[np.arange(d_z), dom_idx]

        device = a_train.device
        self.pc_v0 = torch.tensor(v0, dtype=torch.float32, device=device)
        self.pc_v1 = torch.tensor(v1, dtype=torch.float32, device=device)
        self.pc_dom_idx = torch.tensor(dom_idx, dtype=torch.long, device=device)
        self.pc_dom_v1 = torch.tensor(dom_v1, dtype=torch.float32, device=device)

    @torch.no_grad()
    def transport_cosine(self, a_fact: torch.Tensor, e_fact_norm: torch.Tensor, a_cf: torch.Tensor) -> torch.Tensor:
        a_norm2 = (a_fact * a_fact).sum(dim=-1, keepdim=True)
        denom = self.g_v0 + self.g_v1 * a_norm2 + self.eps
        if a_cf.dim() == 2:
            dot = (a_cf * a_fact).sum(dim=-1, keepdim=True)
            return ((self.g_v0 + self.g_v1 * dot) / denom) * e_fact_norm
        dot = torch.einsum("bmd,bd->bm", a_cf, a_fact).unsqueeze(-1)
        return ((self.g_v0 + self.g_v1 * dot) / denom.unsqueeze(1)) * e_fact_norm.unsqueeze(1)

    @torch.no_grad()
    def transport_percoord_dom(self, a_fact: torch.Tensor, e_fact_norm: torch.Tensor, a_cf: torch.Tensor) -> torch.Tensor:
        assert self.pc_v0 is not None and self.pc_dom_idx is not None and self.pc_dom_v1 is not None
        af_dom = a_fact[:, self.pc_dom_idx]
        denom = self.pc_v0.unsqueeze(0) + self.pc_dom_v1.unsqueeze(0) * (af_dom * af_dom) + self.eps
        if a_cf.dim() == 2:
            acf_dom = a_cf[:, self.pc_dom_idx]
            num = self.pc_v0.unsqueeze(0) + self.pc_dom_v1.unsqueeze(0) * (acf_dom * af_dom)
            return (num / denom) * e_fact_norm
        acf_dom = a_cf[:, :, self.pc_dom_idx]
        num = self.pc_v0.view(1, 1, -1) + self.pc_dom_v1.view(1, 1, -1) * (acf_dom * af_dom.unsqueeze(1))
        return (num / denom.unsqueeze(1)) * e_fact_norm.unsqueeze(1)

    @torch.no_grad()
    def transport_percoord_multi(self, a_fact: torch.Tensor, e_fact_norm: torch.Tensor, a_cf: torch.Tensor) -> torch.Tensor:
        assert self.pc_v0 is not None and self.pc_v1 is not None
        denom = self.pc_v0.unsqueeze(0) + torch.matmul(a_fact * a_fact, self.pc_v1.T) + self.eps
        if a_cf.dim() == 2:
            num = self.pc_v0.unsqueeze(0) + torch.matmul(a_cf * a_fact, self.pc_v1.T)
            return (num / denom) * e_fact_norm
        prod = a_cf * a_fact.unsqueeze(1)
        num = self.pc_v0.view(1, 1, -1) + torch.einsum("bma,da->bmd", prod, self.pc_v1)
        return (num / denom.unsqueeze(1)) * e_fact_norm.unsqueeze(1)


def transport_ttt_1step_action_weight(
    nominal: NominalWM,
    ds_std: Standardizer,
    e_std: Standardizer,
    s_norm: torch.Tensor,
    a_fact: torch.Tensor,
    ds_fact_obs: torch.Tensor,
    a_cf: torch.Tensor,
    ds_nom_cf: torch.Tensor,
    lr_gamma: float = 0.25,
    lr_delta: float = 0.25,
    reg_lambda: float = 0.05,
    n_steps: int = 3,
) -> torch.Tensor:
    """Rung-3 1-Step/Few-Step Online Action-Weight / FiLM TTT on frozen f_0.

    Adapts per-action multiplicative gain gamma in R^{d_a} and output shift delta in R^{d_z}
    on the single factual observation (s_t, a_t, ds_t^{obs}) via batched autograd!
    Returns predicted counterfactual residual e_cf_norm in standardized residual coordinates.
    """
    B, d_a = a_fact.shape
    d_z = s_norm.shape[1]
    device = s_norm.device
    scale_ratio = ds_std.std / e_std.std
    ds_nom_fact_raw = ds_std.decode(nominal(s_norm, a_fact).detach())
    e_fact_n = e_std.scale_only(ds_fact_obs - ds_nom_fact_raw)

    gamma = torch.ones((B, d_a), dtype=torch.float32, device=device, requires_grad=True)
    delta = torch.zeros((B, d_z), dtype=torch.float32, device=device, requires_grad=True)

    for _ in range(n_steps):
        pred_raw = ds_std.decode(nominal(s_norm, gamma * a_fact))
        pred_e_n = e_std.scale_only(pred_raw - ds_nom_fact_raw) + delta
        # Sum over batch so gradients are exact per-sample!
        err = ((pred_e_n - e_fact_n) ** 2).mean(dim=-1).sum()
        reg = reg_lambda * (((gamma - 1.0) ** 2).sum() + (delta ** 2).sum())
        loss = err + reg
        g_gam, g_del = torch.autograd.grad(loss, (gamma, delta))
        gamma = (gamma - lr_gamma * g_gam).clamp(0.1, 2.5).detach().requires_grad_(True)
        delta = (delta - lr_delta * g_del).detach().requires_grad_(True)

    with torch.no_grad():
        if a_cf.dim() == 2:
            pred_cf_raw = ds_std.decode(nominal(s_norm, gamma * a_cf))
            return e_std.scale_only(pred_cf_raw - ds_nom_cf) + delta
        M_cand = a_cf.shape[1]
        s_rep = s_norm.unsqueeze(1).expand(B, M_cand, -1).reshape(B * M_cand, -1)
        a_scaled = (a_cf * gamma.unsqueeze(1)).reshape(B * M_cand, d_a)
        pred_cf_raw = ds_std.decode(nominal(s_rep, a_scaled)).view(B, M_cand, -1)
        return e_std.scale_only(pred_cf_raw - ds_nom_cf) + delta.unsqueeze(1)
