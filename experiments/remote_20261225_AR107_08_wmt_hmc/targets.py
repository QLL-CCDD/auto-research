"""Target distributions for AR107-08 WMT-HMC (native FP64, PyTorch GPU/CPU).

All targets operate strictly in float64 on batched tensors q of shape (B, d),
returning potential energy U(q) of shape (B,) and exact gradient grad_U(q) of
shape (B, d). Zero autograd overhead for analytical targets; exactness verified
against finite differences / autograd in the microscope suite.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch


def _haar_orthogonal(d: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic Haar-distributed orthogonal matrix R in O(d) in float64."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    A = torch.randn((d, d), generator=gen, dtype=torch.float64)
    Q, R_tri = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R_tri))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    Q = Q * signs.unsqueeze(0)
    return Q.to(device=device, dtype=torch.float64).contiguous()


class RotatedMultiscaleFunnel:
    """High-dimensional densely rotated Neal's funnel.

    Latent coordinates u = (v, x) with:
        v ~ N(0, sigma_v^2)
        x_i | v ~ N(0, exp(v)), i = 1, ..., d - 1
    Observed coordinates:
        q = R @ u,   R in O(d) dense Haar orthogonal matrix.

    Exact potential (up to additive constant):
        U(v, x) = v^2 / (2 sigma_v^2) + ((d - 1) / 2) * v + 0.5 * exp(-v) * ||x||^2.
    """

    def __init__(
        self,
        d: int,
        sigma_v: float = 3.0,
        seed: int = 42,
        rotated: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        self.d = int(d)
        self.sigma_v = float(sigma_v)
        self.inv_var_v = 1.0 / (self.sigma_v ** 2)
        self.seed = int(seed)
        self.rotated = bool(rotated)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.rotated:
            self.R = _haar_orthogonal(self.d, seed=self.seed + 10007, device=self.device)
            self.R_T = self.R.T.contiguous()
        else:
            self.R = None
            self.R_T = None
        self.name = f"{'rotated' if rotated else 'axis'}_funnel_d{d}_sv{sigma_v:g}"

    def to_latent(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.rotated:
            u = q @ self.R  # since q_col = R u_col => q_row = u_row R^T => u_row = q_row R
        else:
            u = q
        return u[..., 0], u[..., 1:]

    def from_latent(self, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        u = torch.cat([v.unsqueeze(-1), x], dim=-1)
        if self.rotated:
            return u @ self.R_T
        return u

    def potential_and_grad(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert q.dtype == torch.float64, f"Expected float64, got {q.dtype}"
        v, x = self.to_latent(q)
        # Clamp exponent slightly only for overflow protection during bad proposals
        v_safe = torch.clamp(v, min=-60.0, max=60.0)
        exp_neg_v = torch.exp(-v_safe)
        x_sq = torch.sum(x * x, dim=-1)

        U = 0.5 * self.inv_var_v * (v * v) + 0.5 * (self.d - 1) * v + 0.5 * exp_neg_v * x_sq

        # Exact gradient in latent coordinates
        dU_dv = self.inv_var_v * v + 0.5 * (self.d - 1) - 0.5 * exp_neg_v * x_sq
        dU_dx = exp_neg_v.unsqueeze(-1) * x
        grad_u = torch.cat([dU_dv.unsqueeze(-1), dU_dx], dim=-1)

        # Mark overflowed states cleanly as inf without host-device sync
        bad = (v < -60.0) | (v > 60.0) | (~torch.isfinite(U))
        U = torch.where(bad, torch.full_like(U, float("inf")), U)

        if self.rotated:
            grad_q = grad_u @ self.R_T
        else:
            grad_q = grad_u
        return U, grad_q

    def exact_hessian(self, q_single: torch.Tensor) -> torch.Tensor:
        """Exact d x d Hessian at a single point q_single (for microscope diagnostics, d<=1024)."""
        assert q_single.ndim == 1 and q_single.dtype == torch.float64
        v, x = self.to_latent(q_single.unsqueeze(0))
        v0 = v[0]
        x0 = x[0]
        exp_neg_v = torch.exp(-v0)
        x_sq = torch.sum(x0 * x0)

        H_u = torch.zeros((self.d, self.d), dtype=torch.float64, device=self.device)
        H_u[0, 0] = self.inv_var_v + 0.5 * exp_neg_v * x_sq
        H_u[0, 1:] = -exp_neg_v * x0
        H_u[1:, 0] = -exp_neg_v * x0
        H_u[1:, 1:].diagonal().fill_(exp_neg_v.item())
        if self.rotated:
            return self.R @ H_u @ self.R_T
        return H_u

    def sample_exact(self, n: int, seed: int = 0) -> torch.Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        v = torch.randn((n,), generator=gen, dtype=torch.float64) * self.sigma_v
        z = torch.randn((n, self.d - 1), generator=gen, dtype=torch.float64)
        x = z * torch.exp(0.5 * v).unsqueeze(-1)
        v = v.to(self.device)
        x = x.to(self.device)
        return self.from_latent(v, x)

    def true_scale_coord(self, q: torch.Tensor) -> torch.Tensor:
        v, _ = self.to_latent(q)
        return v

    def exact_quantiles_v(self, probs=(0.01, 0.05, 0.50, 0.95, 0.99)) -> Dict[str, float]:
        from scipy.stats import norm
        return {f"q{int(round(p * 100)):02d}": float(norm.ppf(p, loc=0.0, scale=self.sigma_v)) for p in probs}


class CoupledCurvedValley:
    """High-dimensional coupled curved-valley / rotating factor-ridge posterior.

    Constructed via an exact volume-preserving rotating orthogonal frame Q(u) so that
    marginal and conditional ground truth are analytically known (exact i.i.d. sampling
    is possible for unbiasedness / tail-quantile audits) while the local Hessian exhibits
    a rank-r_stiff stiff eigenspace (condition number kappa_stiff) that rotates smoothly
    through O(pi/2) principal angles along a k_macro-dimensional nonlinear curved ridge,
    followed by a dense global rotation R in O(d).

    Latent split: u in R^{k_macro}, y in R^{d - k_macro}.
      - u ~ N(0, I_{k_macro})
      - Curved ridge center: m(u) = A_curv @ (u^2 - 1) + B_lin @ u  in R^{d - k_macro}
      - Rotating orthonormal r-frame:
        Pair each stiff index j in {0, ..., r_stiff - 1} with a companion index
        r_stiff + j in R^{d - k_macro} (requires d - k_macro >= 2 * r_stiff), and rotate
        the 2D plane (j, r_stiff + j) by angle theta_j(u) = omega * (C_rot[j] @ u).
        Then the rotated coordinates are:
          w_stiff_j(u, y) = cos(theta_j(u)) * r_j + sin(theta_j(u)) * r_{r+j}
          w_comp_j(u, y)  = -sin(theta_j(u)) * r_j + cos(theta_j(u)) * r_{r+j}
        where r = y - m(u).
      - Because each 2D Givens rotation has det = +1 independently of u, the conditional
        distribution of y | u is Gaussian with exact constant log-det, so:
          U(u, y) = 0.5 ||u||^2
                    + 0.5 * sum_{j=0}^{r-1} kappa_j * w_stiff_j(u, y)^2
                    + 0.5 * sum_{j=0}^{r-1} w_comp_j(u, y)^2
                    + 0.5 * ||r_{2r:}||^2
        gives EXACT marginal u ~ N(0, I_{k_macro}) and exact conditional standardized
        residuals sqrt(kappa_j) * w_stiff_j ~ N(0, 1), w_comp_j ~ N(0, 1)!
      - Finally apply a dense Haar orthogonal rotation q = R @ [u, y].
    """

    def __init__(
        self,
        d: int,
        k_macro: int = 4,
        r_stiff: int = 16,
        kappa_max: float = 1e4,
        rot_freq: float = 1.2,
        curv_strength: float = 0.6,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> None:
        assert d - k_macro >= 2 * r_stiff, "Need d - k_macro >= 2 * r_stiff"
        self.d = int(d)
        self.k_macro = int(k_macro)
        self.r_stiff = int(r_stiff)
        self.d_y = self.d - self.k_macro
        self.kappa_max = float(kappa_max)
        self.rot_freq = float(rot_freq)
        self.curv_strength = float(curv_strength)
        self.seed = int(seed)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 20011)

        # Log-spaced stiffness spectrum from kappa_max / 10 to kappa_max
        if r_stiff > 1:
            kappas = torch.logspace(
                math.log10(max(kappa_max / 10.0, 10.0)),
                math.log10(kappa_max),
                steps=r_stiff,
                dtype=torch.float64,
            )
        else:
            kappas = torch.tensor([kappa_max], dtype=torch.float64)
        self.kappas = kappas.to(self.device)  # (r_stiff,)

        # Rotation coupling matrix C_rot: (r_stiff, k_macro) with unit-norm rows
        C_rot = torch.randn((r_stiff, k_macro), generator=gen, dtype=torch.float64)
        C_rot = C_rot / torch.linalg.norm(C_rot, dim=1, keepdim=True)
        self.C_rot = (self.rot_freq * C_rot).to(self.device).contiguous()

        # Ridge curvature map into the 2*r_stiff active subspace (keeps ||m(u)|| O(1))
        A_curv = torch.randn((2 * r_stiff, k_macro), generator=gen, dtype=torch.float64)
        A_curv = A_curv / math.sqrt(k_macro * 2 * r_stiff) * self.curv_strength * math.sqrt(2 * r_stiff)
        self.A_curv = A_curv.to(self.device).contiguous()  # (2r, k)

        # Dense global Haar rotation R in O(d)
        self.R = _haar_orthogonal(self.d, seed=self.seed + 20023, device=self.device)
        self.R_T = self.R.T.contiguous()
        self.name = f"curved_valley_d{d}_k{k_macro}_r{r_stiff}_kap{kappa_max:.0e}"

    def to_latent(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = q @ self.R
        return z[..., : self.k_macro], z[..., self.k_macro :]

    def from_latent(self, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = torch.cat([u, y], dim=-1)
        return z @ self.R_T

    def potential_and_grad(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert q.dtype == torch.float64, f"Expected float64, got {q.dtype}"
        u, y = self.to_latent(q)
        r_stiff = self.r_stiff

        # Ridge center m(u) on first 2*r coords of y
        u2_centered = u * u - 1.0  # (B, k)
        m_act = u2_centered @ self.A_curv.T  # (B, 2r)

        y_act = y[..., : 2 * r_stiff]
        y_rest = y[..., 2 * r_stiff :]
        res_act = y_act - m_act  # (B, 2r)
        r1 = res_act[..., :r_stiff]  # (B, r)
        r2 = res_act[..., r_stiff:]  # (B, r)

        # Angles theta(u) = u @ C_rot^T  (B, r)
        theta = u @ self.C_rot.T
        c = torch.cos(theta)
        s = torch.sin(theta)

        w_stiff = c * r1 + s * r2
        w_comp = -s * r1 + c * r2

        # Potential U
        U_u = 0.5 * torch.sum(u * u, dim=-1)
        U_stiff = 0.5 * torch.sum(self.kappas.unsqueeze(0) * (w_stiff * w_stiff), dim=-1)
        U_comp = 0.5 * torch.sum(w_comp * w_comp, dim=-1)
        U_rest = 0.5 * torch.sum(y_rest * y_rest, dim=-1)
        U = U_u + U_stiff + U_comp + U_rest

        # Exact analytical gradients w.r.t. (w_stiff, w_comp)
        dU_dw_stiff = self.kappas.unsqueeze(0) * w_stiff  # (B, r)
        dU_dw_comp = w_comp  # (B, r)

        # Backprop through Givens rotation to (r1, r2) and theta
        # w_stiff = c*r1 + s*r2, w_comp = -s*r1 + c*r2
        # dw_stiff/dtheta = -s*r1 + c*r2 = w_comp
        # dw_comp/dtheta  = -c*r1 - s*r2 = -w_stiff
        dU_dr1 = c * dU_dw_stiff - s * dU_dw_comp
        dU_dr2 = s * dU_dw_stiff + c * dU_dw_comp
        dU_dtheta = dU_dw_stiff * w_comp - dU_dw_comp * w_stiff  # = (kappa - 1) * w_stiff * w_comp

        dU_dres_act = torch.cat([dU_dr1, dU_dr2], dim=-1)  # (B, 2r)
        dU_dy_act = dU_dres_act
        dU_dy_rest = y_rest
        dU_dy = torch.cat([dU_dy_act, dU_dy_rest], dim=-1)

        # Backprop to u: direct u + theta(u) + m_act(u)
        dU_du_theta = dU_dtheta @ self.C_rot  # (B, k)
        dU_dm_act = -dU_dres_act  # (B, 2r)
        dU_du_m = 2.0 * u * (dU_dm_act @ self.A_curv)  # (B, k)
        dU_du = u + dU_du_theta + dU_du_m

        grad_z = torch.cat([dU_du, dU_dy], dim=-1)
        grad_q = grad_z @ self.R_T
        return U, grad_q

    def exact_hessian(self, q_single: torch.Tensor) -> torch.Tensor:
        """Exact d x d Hessian at q_single via autograd in FP64 (microscope only)."""
        q_req = q_single.detach().clone().to(dtype=torch.float64, device=self.device).requires_grad_(True)

        def grad_fn(x):
            _, g = self.potential_and_grad(x.unsqueeze(0))
            return g.squeeze(0)

        H = torch.autograd.functional.jacobian(grad_fn, q_req)
        return 0.5 * (H + H.T)

    def sample_exact(self, n: int, seed: int = 0) -> torch.Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        u = torch.randn((n, self.k_macro), generator=gen, dtype=torch.float64).to(self.device)
        z_stiff = torch.randn((n, self.r_stiff), generator=gen, dtype=torch.float64).to(self.device)
        z_comp = torch.randn((n, self.r_stiff), generator=gen, dtype=torch.float64).to(self.device)
        y_rest = torch.randn((n, self.d_y - 2 * self.r_stiff), generator=gen, dtype=torch.float64).to(self.device)

        w_stiff = z_stiff / torch.sqrt(self.kappas).unsqueeze(0)
        w_comp = z_comp

        theta = u @ self.C_rot.T
        c = torch.cos(theta)
        s = torch.sin(theta)
        # Inverse Givens rotation
        r1 = c * w_stiff - s * w_comp
        r2 = s * w_stiff + c * w_comp
        res_act = torch.cat([r1, r2], dim=-1)
        m_act = (u * u - 1.0) @ self.A_curv.T
        y_act = res_act + m_act
        y = torch.cat([y_act, y_rest], dim=-1)
        return self.from_latent(u, y)

    def macro_coords(self, q: torch.Tensor) -> torch.Tensor:
        u, _ = self.to_latent(q)
        return u

    def exact_quantiles_u(self, probs=(0.01, 0.05, 0.50, 0.95, 0.99)) -> Dict[str, float]:
        from scipy.stats import norm
        return {f"q{int(round(p * 100)):02d}": float(norm.ppf(p, loc=0.0, scale=1.0)) for p in probs}


class NonlinearDarcy2D:
    """High-contrast 2D nonlinear Darcy / elliptic PDE inverse problem in native FP64.

    PDE on 2D unit square [0, 1]^2 discretized on an n x n interior grid (d = n * n):
        -div( a(x; q) grad u(x) ) = f(x)   in (0, 1)^2,   u = 0 on boundary,
    with high-contrast log-permeability field a(x; q) = exp(contrast * q(x)), where
    q has a Matérn-like discrete Laplacian Gaussian prior:
        q ~ N(0, C_pr),   C_pr^{-1} = tau_pr * (kappa_pr^2 I - Delta_h)^2   (or alpha_pr * (-Delta_h + kappa_pr^2 I)).
    Observations y_obs = u(q)[obs_idx] + eps, eps ~ N(0, sigma_obs^2 I_{n_obs}).

    Because u(q) = A(q)^{-1} f is strongly nonlinear in q under high contrast, the local
    Gauss-Newton / Fisher eigenspace J_u(q)^T J_u(q) / sigma_obs^2 both rescales strongly
    and rotates through large principal angles (50-85 deg) across the posterior!

    Uses batched LU factorization (torch.linalg.lu_factor / lu_solve) + exact discrete
    adjoint method for machine-precision (~1e-15) analytical gradients on GPU.
    """

    def __init__(
        self,
        n_grid: int = 16,
        n_obs: int = 25,
        contrast: float = 1.5,
        sigma_obs: float = 0.015,
        prior_alpha: float = 1.0,
        prior_kappa2: float = 4.0,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> None:
        self.n = int(n_grid)
        self.d = self.n * self.n
        self.n_obs = int(n_obs)
        self.contrast = float(contrast)
        self.sigma_obs = float(sigma_obs)
        self.inv_var_obs = 1.0 / (self.sigma_obs ** 2)
        self.h = 1.0 / float(self.n + 1)
        self.inv_h2 = 1.0 / (self.h * self.h)
        self.seed = int(seed)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Build 2D discrete negative Laplacian L_2d of shape (d, d) on interior grid
        I_1d = torch.eye(self.n, dtype=torch.float64, device=self.device)
        T_1d = 2.0 * I_1d - torch.diag(torch.ones(self.n - 1, dtype=torch.float64, device=self.device), 1) \
                          - torch.diag(torch.ones(self.n - 1, dtype=torch.float64, device=self.device), -1)
        L_2d = (torch.kron(I_1d, T_1d) + torch.kron(T_1d, I_1d)) * self.inv_h2

        # Smooth Gaussian prior precision: C_pr^{-1} = prior_alpha * (kappa^2 I + L_2d)
        # Scale by h^2 so marginal variance is O(1) independently of grid resolution!
        self.P_prior = (prior_alpha * (self.h ** 2) * (prior_kappa2 * torch.eye(self.d, dtype=torch.float64, device=self.device) + L_2d)).contiguous()
        # Factor prior covariance for generating synthetic ground-truth q_true
        evals_p, evecs_p = torch.linalg.eigh(self.P_prior)
        self.prior_L_cov = (evecs_p * torch.rsqrt(torch.clamp(evals_p, min=1e-12)).unsqueeze(0)) @ evecs_p.T

        # Precompute interior neighbor index maps for fast vectorized matrix assembly
        idx_grid = torch.arange(self.d, dtype=torch.long, device=self.device).view(self.n, self.n)
        # Horizontal edges (i, j) <-> (i, j+1)
        self.h_left = idx_grid[:, :-1].reshape(-1)
        self.h_right = idx_grid[:, 1:].reshape(-1)
        # Vertical edges (i, j) <-> (i+1, j)
        self.v_top = idx_grid[:-1, :].reshape(-1)
        self.v_bot = idx_grid[1:, :].reshape(-1)
        # Boundary cells (for Dirichlet u=0 boundary flux)
        b_cnt = torch.zeros((self.n, self.n), dtype=torch.float64, device=self.device)
        b_cnt[0, :] += 1.0
        b_cnt[-1, :] += 1.0
        b_cnt[:, 0] += 1.0
        b_cnt[:, -1] += 1.0
        self.b_cnt = b_cnt.reshape(-1)  # (d,)

        # Smooth spatially varying forcing f(x, y)
        xs = torch.linspace(self.h, 1.0 - self.h, self.n, dtype=torch.float64, device=self.device)
        XX, YY = torch.meshgrid(xs, xs, indexing="ij")
        f_field = 10.0 * (torch.sin(math.pi * XX) * torch.sin(math.pi * YY) + 0.5 * torch.sin(2.0 * math.pi * XX))
        self.rhs = f_field.reshape(-1).contiguous()  # (d,)

        # Sensor observation indices (regular subgrid inside interior)
        m_side = int(round(math.sqrt(self.n_obs)))
        if m_side * m_side == self.n_obs and m_side <= self.n:
            coords = torch.linspace(1, self.n - 2, m_side, dtype=torch.float64).round().long().to(self.device)
            oi, oj = torch.meshgrid(coords, coords, indexing="ij")
            self.obs_idx = (oi * self.n + oj).reshape(-1).contiguous()
        else:
            gen_o = torch.Generator(device="cpu")
            gen_o.manual_seed(self.seed + 30001)
            self.obs_idx = torch.randperm(self.d, generator=gen_o)[: self.n_obs].to(self.device)

        # Generate synthetic ground-truth permeability & noisy observations deterministically
        gen_d = torch.Generator(device="cpu")
        gen_d.manual_seed(self.seed + 30007)
        z_true = torch.randn((self.d,), generator=gen_d, dtype=torch.float64).to(self.device)
        self.q_true = (self.prior_L_cov @ z_true).contiguous()
        u_true = self._solve_forward(self.q_true.unsqueeze(0))[0]
        noise = torch.randn((self.obs_idx.numel(),), generator=gen_d, dtype=torch.float64).to(self.device) * self.sigma_obs
        self.y_obs = (u_true[self.obs_idx] + noise).contiguous()
        self.name = f"nonlinear_darcy_2d_{n_grid}x{n_grid}_d{self.d}_c{contrast:g}_s{sigma_obs:g}"

    def _assemble_A(self, a: torch.Tensor) -> torch.Tensor:
        """Assemble batched symmetric SPD elliptic matrix A(a) of shape (B, d, d) via harmonic/arithmetic face conductivity."""
        B = a.shape[0]
        d = self.d
        A = torch.zeros((B, d, d), dtype=torch.float64, device=self.device)
        # Arithmetic face averages: a_face = 0.5 * (a_i + a_j) -> linear in a, exact simple adjoint!
        ah = 0.5 * (a[:, self.h_left] + a[:, self.h_right]) * self.inv_h2
        av = 0.5 * (a[:, self.v_top] + a[:, self.v_bot]) * self.inv_h2

        # Off-diagonals
        A[:, self.h_left, self.h_right] = -ah
        A[:, self.h_right, self.h_left] = -ah
        A[:, self.v_top, self.v_bot] = -av
        A[:, self.v_bot, self.v_top] = -av

        # Diagonals: sum of incident face conductances + Dirichlet boundary conductance
        diag = self.b_cnt.unsqueeze(0) * a * self.inv_h2
        diag = diag.index_add(1, self.h_left, ah)
        diag = diag.index_add(1, self.h_right, ah)
        diag = diag.index_add(1, self.v_top, av)
        diag = diag.index_add(1, self.v_bot, av)
        idx_d = torch.arange(d, device=self.device)
        A[:, idx_d, idx_d] = diag
        return A

    def _solve_forward(self, q: torch.Tensor) -> torch.Tensor:
        q_safe = torch.clamp(self.contrast * q, min=-12.0, max=12.0)
        a = torch.exp(q_safe)
        A = self._assemble_A(a)
        rhs_b = self.rhs.unsqueeze(0).unsqueeze(-1).expand(q.shape[0], self.d, 1)
        u = torch.linalg.solve(A, rhs_b).squeeze(-1)
        return u

    def potential_and_grad(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact potential U(q) and analytical adjoint gradient grad_U(q) in native FP64."""
        assert q.dtype == torch.float64
        B, d = q.shape
        cq = self.contrast * q
        bad_q = torch.any((cq < -12.0) | (cq > 12.0) | (~torch.isfinite(q)), dim=-1)
        cq_safe = torch.clamp(cq, min=-12.0, max=12.0)
        a = torch.exp(cq_safe)

        A = self._assemble_A(a)
        LU, pivots = torch.linalg.lu_factor(A)

        rhs_b = self.rhs.unsqueeze(0).unsqueeze(-1).expand(B, d, 1)
        u = torch.linalg.lu_solve(LU, pivots, rhs_b).squeeze(-1)  # (B, d)

        # Data misfit
        resid = u[:, self.obs_idx] - self.y_obs.unsqueeze(0)  # (B, n_obs)
        U_data = 0.5 * self.inv_var_obs * torch.sum(resid * resid, dim=-1)

        # Prior energy
        Pq = q @ self.P_prior  # (B, d)
        U_prior = 0.5 * torch.sum(q * Pq, dim=-1)
        U = U_data + U_prior

        # Exact discrete adjoint: A^T lam = dU_data/du  (A is symmetric!)
        adj_rhs = torch.zeros((B, d), dtype=torch.float64, device=self.device)
        adj_rhs[:, self.obs_idx] = self.inv_var_obs * resid
        lam = torch.linalg.lu_solve(LU, pivots, adj_rhs.unsqueeze(-1)).squeeze(-1)  # (B, d)

        # Since A u = f => dU_data/da_k = -lam^T (dA/da_k) u.
        # Each edge (i, j) contributes 0.5 * inv_h2 * (a_i + a_j) * (u_i - u_j) * (lam_i - lam_j) to lam^T A u!
        # Wait: check sign! lam^T A u = sum_{edges} a_face * (lam_i - lam_j)(u_i - u_j) + sum_i b_cnt_i a_i inv_h2 lam_i u_i.
        # Therefore d(lam^T A u)/da_i = b_cnt_i inv_h2 lam_i u_i + sum_{j~i} 0.5 * inv_h2 * (lam_i - lam_j)(u_i - u_j).
        # And dU_data/da_i = -d(lam^T A u)/da_i!
        du_h = (u[:, self.h_left] - u[:, self.h_right]) * (lam[:, self.h_left] - lam[:, self.h_right]) * (0.5 * self.inv_h2)
        du_v = (u[:, self.v_top] - u[:, self.v_bot]) * (lam[:, self.v_top] - lam[:, self.v_bot]) * (0.5 * self.inv_h2)

        d_lamAu_da = self.b_cnt.unsqueeze(0) * self.inv_h2 * (lam * u)
        d_lamAu_da = d_lamAu_da.index_add(1, self.h_left, du_h)
        d_lamAu_da = d_lamAu_da.index_add(1, self.h_right, du_h)
        d_lamAu_da = d_lamAu_da.index_add(1, self.v_top, du_v)
        d_lamAu_da = d_lamAu_da.index_add(1, self.v_bot, du_v)

        # Chain rule: a = exp(contrast * q) => da/dq = contrast * a
        grad_data = -d_lamAu_da * (self.contrast * a)
        grad_q = grad_data + Pq

        U = torch.where(bad_q | (~torch.isfinite(U)), torch.full_like(U, float("inf")), U)
        return U, grad_q

    def sample_prior(self, n: int, seed: int = 0) -> torch.Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        z = torch.randn((n, self.d), generator=gen, dtype=torch.float64).to(self.device)
        return z @ self.prior_L_cov.T

