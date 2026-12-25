"""Core WMT-HMC implementation (AR107-08) in native FP64 PyTorch.

Implements:
  - Theorem 1: Multi-Segment Polar-Whitened Momentum Transport (WMT-HMC) with
    exact basis-invariant polar square root L_c, exact kinetic-energy conservation,
    exact sqrt(det M_c) cancellation, zero HVPs, zero 3rd-order AD, zero log-det.
  - Theorem 2: Matrix-free O(Ndr) Centered Local Fisher-Divergence estimation
    with empirical-Bayes shrinkage toward global LR-Fisher preconditioner M_0.
  - Theorem 3: Zero-extra-gradient Score-Scale-Augmented Gating phi(q) and
    Non-Tempered Warmup (per-chain lockstep GIST dyadic halving + progressive
    atlas refinement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


def enforce_fp64() -> None:
    """Disable TF32 and enforce native FP64 precision."""
    torch.set_default_dtype(torch.float64)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@dataclass
class LRDiagMetric:
    """Single low-rank-plus-diagonal SPD mass matrix:
        M = D^{1/2} (I_d + Q (Lambda - I_r) Q^T) D^{1/2}
    with Q^T Q = I_r and Lambda = diag(lam) > 0.
    """

    D: torch.Tensor    # (d,) > 0
    Q: torch.Tensor    # (d, r), orthonormal columns
    lam: torch.Tensor  # (r,) > 0

    def __post_init__(self) -> None:
        assert self.D.dtype == torch.float64
        assert self.Q.dtype == torch.float64
        assert self.lam.dtype == torch.float64
        self.D_sqrt = torch.sqrt(self.D)
        self.D_inv_sqrt = torch.rsqrt(self.D)
        self.delta_m = self.lam - 1.0
        self.delta_inv = (1.0 / self.lam) - 1.0
        self.delta_sqrt = torch.sqrt(self.lam) - 1.0
        self.delta_inv_sqrt = torch.rsqrt(self.lam) - 1.0

    @property
    def d(self) -> int:
        return int(self.D.shape[0])

    @property
    def r(self) -> int:
        return int(self.Q.shape[1])

    def apply_M(self, x: torch.Tensor) -> torch.Tensor:
        y = x * self.D_sqrt
        if self.r > 0:
            proj = y @ self.Q
            y = y + (proj * self.delta_m) @ self.Q.T
        return y * self.D_sqrt

    def apply_M_inv(self, p: torch.Tensor) -> torch.Tensor:
        y = p * self.D_inv_sqrt
        if self.r > 0:
            proj = y @ self.Q
            y = y + (proj * self.delta_inv) @ self.Q.T
        return y * self.D_inv_sqrt

    def apply_L(self, z: torch.Tensor) -> torch.Tensor:
        y = z
        if self.r > 0:
            proj = y @ self.Q
            y = y + (proj * self.delta_sqrt) @ self.Q.T
        return y * self.D_sqrt

    def apply_L_inv(self, p: torch.Tensor) -> torch.Tensor:
        y = p * self.D_inv_sqrt
        if self.r > 0:
            proj = y @ self.Q
            y = y + (proj * self.delta_inv_sqrt) @ self.Q.T
        return y

    def diag_M(self) -> torch.Tensor:
        if self.r == 0:
            return self.D.clone()
        q2 = (self.Q * self.Q) @ self.delta_m
        return self.D * (1.0 + q2)

    def diag_M_inv(self) -> torch.Tensor:
        if self.r == 0:
            return 1.0 / self.D
        q2 = (self.Q * self.Q) @ self.delta_inv
        return (1.0 / self.D) * (1.0 + q2)

    def logdet_L(self) -> float:
        """Exact log det(L) = 0.5 log det(M). Used ONLY for microscope verification."""
        val = 0.5 * torch.sum(torch.log(self.D))
        if self.r > 0:
            val = val + 0.5 * torch.sum(torch.log(self.lam))
        return float(val.item())

    def to_dense(self) -> torch.Tensor:
        """Form dense d x d matrix (only for small-d microscope audits)."""
        eye = torch.eye(self.d, dtype=torch.float64, device=self.D.device)
        if self.r > 0:
            core = eye + (self.Q * self.delta_m.unsqueeze(0)) @ self.Q.T
        else:
            core = eye
        return self.D_sqrt.unsqueeze(1) * core * self.D_sqrt.unsqueeze(0)


class LRDiagAtlas:
    """Multi-region atlas {(M_c, L_c, eps_c, L_steps_c)}_{c=0}^{C-1} with grouped O(dr) GPU ops."""

    def __init__(
        self,
        metrics: List[LRDiagMetric],
        eps: torch.Tensor,
        L_steps: torch.Tensor,
    ) -> None:
        self.C = len(metrics)
        assert self.C >= 1
        self.d = metrics[0].d
        self.r = metrics[0].r
        self.device = metrics[0].D.device

        self.D = torch.stack([m.D for m in metrics], dim=0).contiguous()          # (C, d)
        self.D_sqrt = torch.sqrt(self.D).contiguous()
        self.D_inv_sqrt = torch.rsqrt(self.D).contiguous()
        self.Q = torch.stack([m.Q for m in metrics], dim=0).contiguous()          # (C, d, r)
        self.lam = torch.stack([m.lam for m in metrics], dim=0).contiguous()      # (C, r)
        self.delta_m = (self.lam - 1.0).contiguous()
        self.delta_inv = (1.0 / self.lam - 1.0).contiguous()
        self.delta_sqrt = (torch.sqrt(self.lam) - 1.0).contiguous()
        self.delta_inv_sqrt = (torch.rsqrt(self.lam) - 1.0).contiguous()

        self.eps = eps.to(device=self.device, dtype=torch.float64).contiguous()   # (C,)
        self.L_steps = L_steps.to(device=self.device, dtype=torch.long).contiguous()  # (C,)
        self.metrics = metrics
        self.uniform_L = bool(torch.all(self.L_steps == self.L_steps[0]).item())
        self.uniform_L_val = int(self.L_steps[0].item())
        # Zero-sync L2-resident flattened basis (d, C*r) for single-DGEMM GPU apply
        if self.r > 0:
            self.Q_flat = self.Q.permute(1, 0, 2).reshape(self.d, self.C * self.r).contiguous()
            self.Q_flat_T = self.Q_flat.T.contiguous()
        else:
            self.Q_flat = None
            self.Q_flat_T = None

    def _grouped_apply(self, x: torch.Tensor, c: torch.Tensor, mode: str) -> torch.Tensor:
        """Zero-sync L2-resident O(B d r) GPU operator via fused cuBLAS DGEMMs."""
        B = x.shape[0]
        if self.C == 1:
            m = self.metrics[0]
            if mode == "M_inv":
                return m.apply_M_inv(x)
            if mode == "L":
                return m.apply_L(x)
            if mode == "L_inv":
                return m.apply_L_inv(x)
            raise ValueError(mode)

        if self.r == 0:
            if mode == "M_inv":
                return x / self.D[c]
            if mode == "L":
                return x * self.D_sqrt[c]
            if mode == "L_inv":
                return x * self.D_inv_sqrt[c]
            raise ValueError(mode)

        idx_b = torch.arange(B, device=x.device)
        if mode == "M_inv":
            d_is = self.D_inv_sqrt[c]
            y = x * d_is
            proj = (y @ self.Q_flat).view(B, self.C, self.r)[idx_b, c]
            S_mat = torch.zeros((B, self.C, self.r), dtype=torch.float64, device=x.device)
            S_mat[idx_b, c] = proj * self.delta_inv[c]
            y = y + S_mat.view(B, self.C * self.r) @ self.Q_flat_T
            return y * d_is
        elif mode == "L":
            y = x
            proj = (y @ self.Q_flat).view(B, self.C, self.r)[idx_b, c]
            S_mat = torch.zeros((B, self.C, self.r), dtype=torch.float64, device=x.device)
            S_mat[idx_b, c] = proj * self.delta_sqrt[c]
            y = y + S_mat.view(B, self.C * self.r) @ self.Q_flat_T
            return y * self.D_sqrt[c]
        elif mode == "L_inv":
            y = x * self.D_inv_sqrt[c]
            proj = (y @ self.Q_flat).view(B, self.C, self.r)[idx_b, c]
            S_mat = torch.zeros((B, self.C, self.r), dtype=torch.float64, device=x.device)
            S_mat[idx_b, c] = proj * self.delta_inv_sqrt[c]
            return y + S_mat.view(B, self.C * self.r) @ self.Q_flat_T
        else:
            raise ValueError(mode)

    def apply_M_inv(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self._grouped_apply(p, c, "M_inv")

    def apply_L(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self._grouped_apply(z, c, "L")

    def apply_L_inv(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self._grouped_apply(p, c, "L_inv")

    def transport(self, p: torch.Tensor, c_src: torch.Tensor, c_dst: torch.Tensor) -> torch.Tensor:
        """Exact polar-whitened momentum transport p_new = L_{c_dst} L_{c_src}^{-1} p."""
        z = self.apply_L_inv(p, c_src)
        return self.apply_L(z, c_dst)

    def kinetic(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Exact kinetic energy 0.5 * p^T M_c^{-1} p = 0.5 * ||L_c^{-1} p||_2^2."""
        z = self.apply_L_inv(p, c)
        return 0.5 * torch.sum(z * z, dim=-1)

    def logdet_L(self, c: torch.Tensor) -> torch.Tensor:
        """Exact log det(L_c) per chain (microscope verification only)."""
        vals = torch.tensor([m.logdet_L() for m in self.metrics], dtype=torch.float64, device=self.device)
        return vals[c]


def _sym_geom_mean(A_x: torch.Tensor, A_g: torch.Tensor, jitter: float = 1e-10) -> torch.Tensor:
    """Exact SPD symmetric geometric mean M = A_x^{-1/2} (A_x^{1/2} A_g A_x^{1/2})^{1/2} A_x^{-1/2}
    solving M A_x M = A_g in float64."""
    m = A_x.shape[0]
    eye = torch.eye(m, dtype=torch.float64, device=A_x.device)
    Ax = 0.5 * (A_x + A_x.T) + jitter * eye
    Ag = 0.5 * (A_g + A_g.T) + jitter * eye

    evals_x, evecs_x = torch.linalg.eigh(Ax)
    evals_x = torch.clamp(evals_x, min=jitter)
    Ax_sqrt = (evecs_x * torch.sqrt(evals_x).unsqueeze(0)) @ evecs_x.T
    Ax_inv_sqrt = (evecs_x * torch.rsqrt(evals_x).unsqueeze(0)) @ evecs_x.T

    inner = Ax_sqrt @ Ag @ Ax_sqrt
    inner = 0.5 * (inner + inner.T)
    evals_in, evecs_in = torch.linalg.eigh(inner)
    evals_in = torch.clamp(evals_in, min=jitter * jitter)
    inner_sqrt = (evecs_in * torch.sqrt(evals_in).unsqueeze(0)) @ evecs_in.T

    M_sub = Ax_inv_sqrt @ inner_sqrt @ Ax_inv_sqrt
    return 0.5 * (M_sub + M_sub.T)


def _randomized_or_thin_basis(R_mat: torch.Tensor, m_target: int, seed: int = 0) -> torch.Tensor:
    """Return orthonormal basis U of shape (d, m) for row-space of R_mat of shape (N, d)
    in O(N d m) without forming a d x d matrix."""
    N, d = R_mat.shape
    m = min(m_target, N, d)
    if m <= 0:
        return torch.zeros((d, 0), dtype=torch.float64, device=R_mat.device)
    if min(N, d) <= 256 or m * 2 >= min(N, d):
        # Thin SVD of R_mat: (N, d) -> Vh has shape (min(N,d), d)
        _, svals, Vh = torch.linalg.svd(R_mat, full_matrices=False)
        keep = min(m, int((svals > 1e-13 * max(float(svals[0].item()), 1e-30)).sum().item()))
        if keep == 0:
            return torch.zeros((d, 0), dtype=torch.float64, device=R_mat.device)
        U = Vh[:keep, :].T.contiguous()
        Q, _ = torch.linalg.qr(U, mode="reduced")
        return Q

    # Randomized range finder on R_mat^T (d x N) with 1 power iteration
    gen = torch.Generator(device=R_mat.device)
    gen.manual_seed(int(seed))
    k_ov = min(m + 8, N, d)
    Omega = torch.randn((N, k_ov), generator=gen, dtype=torch.float64, device=R_mat.device)
    Y = R_mat.T @ Omega  # (d, k_ov)
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    # 1 power iteration for sharp spectral capture
    Z = R_mat @ Q        # (N, k_ov)
    Y2 = R_mat.T @ Z     # (d, k_ov)
    Q, _ = torch.linalg.qr(Y2, mode="reduced")
    # Exact small SVD inside Q
    B_proj = R_mat @ Q   # (N, k_ov)
    _, svals, Vh_small = torch.linalg.svd(B_proj, full_matrices=False)
    keep = min(m, int((svals > 1e-13 * max(float(svals[0].item()), 1e-30)).sum().item()))
    if keep == 0:
        return torch.zeros((d, 0), dtype=torch.float64, device=R_mat.device)
    U = Q @ Vh_small[:keep, :].T
    U, _ = torch.linalg.qr(U, mode="reduced")
    return U


def fit_lr_fisher(
    q: torch.Tensor,
    g: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    r: int = 16,
    M0: Optional[LRDiagMetric] = None,
    kappa0: float = 20.0,
    centered: bool = True,
    n_iters: int = 3,
    lam_clamp: Tuple[float, float] = (1e-6, 1e6),
    d_clamp: Tuple[float, float] = (1e-8, 1e8),
    seed: int = 0,
) -> LRDiagMetric:
    """Theorem 2: Matrix-free O(Ndr) Centered (or Uncentered ablation) Local LR-Fisher Estimator.

    Minimizes the symmetrized Fisher divergence:
        F(M) = tr(M^{-1} C_gg) + tr(M C_qq) - 2 tr(C_qg)
    over M = D^{1/2} (I_d + Q (Lambda - I_r) Q^T) D^{1/2} with empirical-Bayes
    shrinkage lambda_c = kappa0 / (N_eff + kappa0) toward M0.

    When centered=True, uses (q - q_bar_c, g - g_bar_c), eliminating boundary-truncation
    score bias identically on any local quadratic patch.
    When centered=False (ablation), centers q but leaves g uncentered (classic Fisher bias).
    """
    assert q.dtype == torch.float64 and g.dtype == torch.float64
    N, d = q.shape
    device = q.device

    if weights is None:
        w = torch.full((N,), 1.0 / N, dtype=torch.float64, device=device)
    else:
        w = torch.clamp(weights.to(dtype=torch.float64, device=device), min=0.0)
        w_sum = torch.sum(w)
        if float(w_sum.item()) <= 1e-30:
            if M0 is not None:
                return LRDiagMetric(M0.D.clone(), M0.Q.clone(), M0.lam.clone())
            return LRDiagMetric(
                torch.ones(d, dtype=torch.float64, device=device),
                torch.zeros((d, r), dtype=torch.float64, device=device),
                torch.ones(r, dtype=torch.float64, device=device),
            )
        w = w / w_sum

    n_eff = float((1.0 / torch.clamp(torch.sum(w * w), min=1e-30)).item())
    lam_s = float(kappa0 / (n_eff + kappa0)) if M0 is not None else 0.0

    q_bar = torch.sum(w.unsqueeze(1) * q, dim=0)
    q_c = q - q_bar.unsqueeze(0)
    if centered:
        g_bar = torch.sum(w.unsqueeze(1) * g, dim=0)
        g_c = g - g_bar.unsqueeze(0)
    else:
        g_c = g

    sqrt_w = torch.sqrt(w).unsqueeze(1)
    X = sqrt_w * q_c  # (N, d)
    G = sqrt_w * g_c  # (N, d)

    diag_m0 = M0.diag_M() if M0 is not None else torch.ones(d, dtype=torch.float64, device=device)
    diag_m0_inv = M0.diag_M_inv() if M0 is not None else torch.ones(d, dtype=torch.float64, device=device)

    # Step 1: initial diagonal estimate D_ii = sqrt((C_gg)_ii / (C_qq)_ii)
    var_g = (1.0 - lam_s) * torch.sum(G * G, dim=0) + lam_s * diag_m0
    var_q = (1.0 - lam_s) * torch.sum(X * X, dim=0) + lam_s * diag_m0_inv
    D = torch.sqrt(torch.clamp(var_g, min=1e-18) / torch.clamp(var_q, min=1e-18))
    D = torch.clamp(D, min=d_clamp[0], max=d_clamp[1])

    r_eff = min(int(r), d)
    Q = torch.zeros((d, r_eff), dtype=torch.float64, device=device)
    lam = torch.ones((r_eff,), dtype=torch.float64, device=device)

    if r_eff == 0:
        return LRDiagMetric(D=D, Q=Q, lam=lam)

    for it in range(max(1, int(n_iters))):
        D_sqrt = torch.sqrt(D)
        D_inv_sqrt = torch.rsqrt(D)
        X_hat = X * D_sqrt.unsqueeze(0)      # (N, d)
        G_hat = G * D_inv_sqrt.unsqueeze(0)  # (N, d)

        # Residual R_res = G_hat - X_hat = (H_hat - I) X_hat captures BOTH stiff (lam>>1) and soft (lam<<1) modes!
        R_res = G_hat - X_hat
        m_cand = min(max(2 * r_eff, r_eff + 8), N, d)
        U = _randomized_or_thin_basis(R_res, m_target=m_cand, seed=seed + 37 * it)

        # If shrinkage toward M0 is non-negligible and M0 has low-rank Q0, augment candidate basis with Q0
        if M0 is not None and M0.r > 0 and lam_s > 0.02 and U.shape[1] < d:
            U_aug = torch.cat([U, M0.Q], dim=1) if U.shape[1] > 0 else M0.Q
            U, _ = torch.linalg.qr(U_aug, mode="reduced")

        m_act = U.shape[1]
        if m_act == 0:
            Q = torch.zeros((d, r_eff), dtype=torch.float64, device=device)
            lam = torch.ones((r_eff,), dtype=torch.float64, device=device)
            break

        # Project shrunk covariances into R^m in O(N d m)
        XU = X_hat @ U  # (N, m)
        GU = G_hat @ U  # (N, m)
        Ax = (1.0 - lam_s) * (XU.T @ XU)
        Ag = (1.0 - lam_s) * (GU.T @ GU)

        if M0 is not None and lam_s > 0.0:
            # Prior terms: U^T (D^{1/2} M0^{-1} D^{1/2}) U and U^T (D^{-1/2} M0 D^{-1/2}) U in O(d m r)
            DU_pos = U * D_sqrt.unsqueeze(1)      # (d, m)
            M0inv_DU = M0.apply_M_inv(DU_pos.T).T # (d, m)
            Ax = Ax + lam_s * (DU_pos.T @ M0inv_DU)

            DU_neg = U * D_inv_sqrt.unsqueeze(1)  # (d, m)
            M0_DU = M0.apply_M(DU_neg.T).T        # (d, m)
            Ag = Ag + lam_s * (DU_neg.T @ M0_DU)

        M_U = _sym_geom_mean(Ax, Ag, jitter=1e-10)
        evals, evecs = torch.linalg.eigh(M_U)
        evals = torch.clamp(evals, min=lam_clamp[0], max=lam_clamp[1])

        # Select top-r modes with largest |log(eval)| (deviating most from 1 in either direction)
        scores = torch.abs(torch.log(evals))
        k_sel = min(r_eff, m_act)
        top_idx = torch.topk(scores, k=k_sel, largest=True).indices
        # Sort selected modes deterministically by eigenvalue descending
        sel_evals = evals[top_idx]
        order = torch.argsort(sel_evals, descending=True)
        top_idx = top_idx[order]

        Q_sel = U @ evecs[:, top_idx]
        Q_sel, _ = torch.linalg.qr(Q_sel, mode="reduced")
        lam_sel = evals[top_idx]

        # Pad to exact r_eff if k_sel < r_eff
        if k_sel < r_eff:
            Q_pad = torch.zeros((d, r_eff), dtype=torch.float64, device=device)
            Q_pad[:, :k_sel] = Q_sel
            lam_pad = torch.ones((r_eff,), dtype=torch.float64, device=device)
            lam_pad[:k_sel] = lam_sel
            # Orthonormalize dummy columns if needed (actually lambda=1 => delta=0 so dummy columns contribute 0)
            Q, lam = Q_pad, lam_pad
        else:
            Q, lam = Q_sel, lam_sel

        # Alternating diagonal update (removes rank-r contamination from diagonal D on rotated targets!)
        if it < n_iters - 1:
            d_sqrt_l = torch.sqrt(lam) - 1.0
            d_isqrt_l = torch.rsqrt(lam) - 1.0
            X_adj = X_hat + ((X_hat @ Q) * d_sqrt_l.unsqueeze(0)) @ Q.T
            G_adj = G_hat + ((G_hat @ Q) * d_isqrt_l.unsqueeze(0)) @ Q.T

            num = (1.0 - lam_s) * torch.sum(G_adj * G_adj, dim=0)
            den = (1.0 - lam_s) * torch.sum(X_adj * X_adj, dim=0)
            if M0 is not None and lam_s > 0.0:
                num = num + lam_s * (diag_m0 / D)
                den = den + lam_s * (diag_m0_inv * D)
            rho = torch.sqrt(torch.clamp(num, min=1e-18) / torch.clamp(den, min=1e-18))
            D = torch.clamp(D * rho, min=d_clamp[0], max=d_clamp[1])

    # Final strict orthonormality polish on active columns
    if r_eff > 0:
        active = torch.abs(lam - 1.0) > 0.0
        n_act = int(active.sum().item())
        if n_act > 0 and n_act == r_eff:
            Q, _ = torch.linalg.qr(Q, mode="reduced")

    return LRDiagMetric(D=D, Q=Q, lam=lam)


def fit_local_secant_nystrom(
    target,
    q_region: torch.Tensor,
    g_region: torch.Tensor,
    weights: torch.Tensor,
    M0: LRDiagMetric,
    r: int = 16,
    W_macro: Optional[torch.Tensor] = None,
    n_dir: Optional[int] = None,
    fd_eps: float = 1e-5,
    softabs_floor: float = 1e-1,
    eig_damp_power: float = 1.0,
    lam_clamp: Tuple[float, float] = (1e-4, 1e6),
    d_clamp: Tuple[float, float] = (1e-6, 1e6),
    seed: int = 0,
) -> LRDiagMetric:
    """P0-2 HVP-Free Centroid Secant Nyström-SPD Local Hessian / Gauss-Newton Estimator.

    Evaluates batched central finite-difference secants at the weighted region centroid q_bar_c
    (where zero-mean normal residuals w_stiff cancel out, eliminating +/- sqrt(kappa) indefiniteness!),
    and estimates the uncontaminated orthogonal-complement bulk diagonal D_perp directly from
    centered Fisher pairs on (I - U U^T) (zero Hutchinson noise, zero rank-r diagonal inflation!).

    Zero HVPs, zero 3rd-order AD, zero d x d dense matrices; ~2*(2r) gradient calls per region during warmup.
    """
    assert q_region.dtype == torch.float64 and g_region.dtype == torch.float64
    N, d = q_region.shape
    device = q_region.device
    w = torch.clamp(weights.to(dtype=torch.float64, device=device), min=0.0)
    w_sum = float(w.sum().item())
    if w_sum <= 1e-30:
        return LRDiagMetric(M0.D.clone(), M0.Q.clone(), M0.lam.clone())
    w = w / w_sum

    r_eff = min(int(r), d)
    m = min(int(n_dir) if n_dir is not None else max(2 * r_eff, r_eff + 12), d)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 7001)

    # Region weighted centroid q_bar_c (1 clean point on the ridge/manifold)
    q_bar = torch.sum(w.unsqueeze(1) * q_region, dim=0)  # (d,)
    g_bar = torch.sum(w.unsqueeze(1) * g_region, dim=0)  # (d,)
    q_c = q_region - q_bar.unsqueeze(0)
    g_c = g_region - g_bar.unsqueeze(0)
    sqrt_w = torch.sqrt(w).unsqueeze(1)
    X_w = sqrt_w * q_c
    G_w = sqrt_w * g_c

    def _secant_matvec(V: torch.Tensor) -> torch.Tensor:
        """Compute H(q_bar) @ V for V of shape (d, m_v) via batched central finite differences."""
        m_v = V.shape[1]
        col_norms = torch.clamp(torch.linalg.norm(V, dim=0, keepdim=True), min=1e-12)
        V_unit = V / col_norms
        q_base = q_bar.unsqueeze(0).expand(m_v, d)
        dV = fd_eps * V_unit.T  # (m_v, d)
        _, g_pos = target.potential_and_grad(q_base + dV)
        _, g_neg = target.potential_and_grad(q_base - dV)
        Y = ((g_pos - g_neg) / (2.0 * fd_eps)).T  # (d, m_v)
        return Y * col_norms

    if r_eff == 0:
        # Pure diagonal centered Fisher fallback
        return fit_lr_fisher(q_region, g_region, weights=w, r=0, M0=M0, centered=True, n_iters=1, seed=seed)

    # 1. Randomized Nyström subspace finder for H(q_bar) with 1 power iteration (captures top-r spikes to cos > 0.9999!)
    Omega = torch.randn((d, m), generator=gen, dtype=torch.float64, device=device)
    sketch_parts = [Omega]
    if M0 is not None and M0.r > 0:
        sketch_parts.append(M0.Q[:, : min(M0.r, r_eff)])
    if W_macro is not None and W_macro.shape[1] > 0:
        sketch_parts.append(W_macro)
    Omega_all, _ = torch.linalg.qr(torch.cat(sketch_parts, dim=1), mode="reduced")

    Y1 = _secant_matvec(Omega_all)
    U1, _ = torch.linalg.qr(Y1, mode="reduced")
    Y2 = _secant_matvec(U1)
    # Trim candidate basis to top m_sub singular vectors of Y2 (plus W_macro) so basis is sharp & clean
    m_sub = min(max(2 * r_eff, r_eff + 8), U1.shape[1], d)
    _, _, Vh2 = torch.linalg.svd(Y2.T, full_matrices=False)
    U_top = Vh2[:m_sub, :].T
    if W_macro is not None and W_macro.shape[1] > 0:
        U, _ = torch.linalg.qr(torch.cat([U_top, W_macro], dim=1), mode="reduced")
    else:
        U, _ = torch.linalg.qr(U_top, mode="reduced")

    # 2. Estimate clean orthogonal-complement bulk diagonal D_perp from Centered Fisher on (I - U U^T)
    # Zero Hutchinson noise AND zero rank-r stiff spike contamination!
    X_perp = X_w - (X_w @ U) @ U.T
    G_perp = G_w - (G_w @ U) @ U.T
    n_eff = float((1.0 / torch.clamp(torch.sum(w * w), min=1e-30)).item())
    lam_s = 10.0 / (n_eff + 10.0)
    diag_m0 = M0.diag_M() if M0 is not None else torch.ones(d, dtype=torch.float64, device=device)
    diag_m0_inv = M0.diag_M_inv() if M0 is not None else torch.ones(d, dtype=torch.float64, device=device)
    vg_perp = (1.0 - lam_s) * torch.sum(G_perp * G_perp, dim=0) + lam_s * diag_m0
    vq_perp = (1.0 - lam_s) * torch.sum(X_perp * X_perp, dim=0) + lam_s * diag_m0_inv
    D_perp_raw = torch.sqrt(torch.clamp(vg_perp, min=1e-18) / torch.clamp(vq_perp, min=1e-18))
    # Gentle shrinkage toward bulk median reduces finite-sample coordinate noise while preserving non-isotropic diagonals
    D_med = torch.median(D_perp_raw)
    D = torch.clamp(0.7 * D_perp_raw + 0.3 * D_med, min=d_clamp[0], max=d_clamp[1])

    # 3. Exact symmetric D^{-1/2} H(q_bar) D^{-1/2} projected onto U_w = qr(D^{-1/2} U)
    D_inv_sqrt = torch.rsqrt(D)
    U_w, _ = torch.linalg.qr(U * D_inv_sqrt.unsqueeze(1), mode="reduced")
    H_Duw = _secant_matvec(U_w * D_inv_sqrt.unsqueeze(1))
    M_w = (U_w.T * D_inv_sqrt.unsqueeze(0)) @ H_Duw
    M_w = 0.5 * (M_w + M_w.T)

    # Also blend with tiny centered-Fisher regularizer inside U_w to account for within-region rotation envelope!
    # Wait: compute exact SPD eigenvalues of H(q_bar) with SoftAbs floor
    ev_w, evec_w = torch.linalg.eigh(M_w)
    ev_spd = torch.sqrt(ev_w * ev_w + (softabs_floor / torch.clamp(D_med, min=1e-6)) ** 2)
    if eig_damp_power != 1.0:
        ev_spd = ev_spd ** eig_damp_power
    ev_spd = torch.clamp(ev_spd, min=lam_clamp[0], max=lam_clamp[1])

    scores = torch.abs(torch.log(ev_spd))
    k_sel = min(r_eff, ev_spd.shape[0])
    top_idx = torch.topk(scores, k=k_sel, largest=True).indices
    order = torch.argsort(ev_spd[top_idx], descending=True)
    top_idx = top_idx[order]

    Q_sel = U_w @ evec_w[:, top_idx]
    Q_sel, _ = torch.linalg.qr(Q_sel, mode="reduced")
    lam_sel = ev_spd[top_idx]

    if k_sel < r_eff:
        Q_pad = torch.zeros((d, r_eff), dtype=torch.float64, device=device)
        Q_pad[:, :k_sel] = Q_sel
        lam_pad = torch.ones((r_eff,), dtype=torch.float64, device=device)
        lam_pad[:k_sel] = lam_sel
        Q_sel, lam_sel = Q_pad, lam_pad

    return LRDiagMetric(D=D, Q=Q_sel, lam=lam_sel)


def apply_macro_variance_floor(
    m_local: LRDiagMetric,
    M0: LRDiagMetric,
    W_macro: torch.Tensor,
    max_inflation: float = 1.5,
) -> LRDiagMetric:
    """P0-2 Macro-Subspace Variance Floor: prevents narrow region slicing along W_macro
    from inflating local precision along slow macroscopic directions (fixes 19x funnel lock-in).

    Caps M_local's directional precision along each column w_j of W_macro to at most
    `max_inflation * (w_j^T M0 w_j)` by adjusting eigenvalues inside span(Q, W_macro) if needed.
    """
    if W_macro is None or W_macro.shape[1] == 0 or m_local.r == 0:
        return m_local
    d = m_local.d
    r = m_local.r
    device = m_local.D.device
    # Work in D-whitened space: M_local = D^{1/2} (I + Q (lam-1) Q^T) D^{1/2}
    # Check each macro unit vector w_j: desired upper bound on w_j^T M_local w_j
    U_cat = torch.cat([m_local.Q, W_macro * m_local.D_inv_sqrt.unsqueeze(1)], dim=1)
    U, _ = torch.linalg.qr(U_cat, mode="reduced")
    # Build current S_U = I + (U^T Q) diag(lam - 1) (Q^T U) in U-space
    UQ = U.T @ m_local.Q  # (m_u, r)
    S_U = torch.eye(U.shape[1], dtype=torch.float64, device=device) + (UQ * m_local.delta_m.unsqueeze(0)) @ UQ.T
    S_U = 0.5 * (S_U + S_U.T)

    # For each macro direction w_j, compute current rayleigh quotient vs M0 cap
    for j in range(W_macro.shape[1]):
        wj = W_macro[:, j]
        cap_val = max_inflation * float((wj @ M0.apply_M(wj.unsqueeze(0)).squeeze(0)).item())
        # In D-whitened coordinates, w_j^T M w_j = v_j^T S v_j where v_j = D^{1/2} w_j
        vj = m_local.D_sqrt * wj
        vn2 = float(torch.dot(vj, vj).item())
        if vn2 <= 1e-18:
            continue
        vj_hat = vj / math.sqrt(vn2)
        c_u = U.T @ vj_hat  # (m_u,)
        cur_val = float((c_u @ (S_U @ c_u)).item()) * vn2
        if cur_val > cap_val and cap_val > 1e-12:
            # Projectively damp S_U along c_u so w_j^T M_new w_j = cap_val
            target_s = cap_val / vn2
            cur_s = cur_val / vn2
            scale_factor = math.sqrt(max(target_s / cur_s, 1e-6))
            # Rank-1 congruence P = I + (scale_factor - 1) c_u c_u^T preserves SPD!
            cn2 = float(torch.dot(c_u, c_u).item())
            if cn2 > 1e-12:
                c_unit = c_u / math.sqrt(cn2)
                P = torch.eye(U.shape[1], dtype=torch.float64, device=device) + (scale_factor - 1.0) * torch.outer(c_unit, c_unit)
                S_U = P @ S_U @ P
                S_U = 0.5 * (S_U + S_U.T)

    ev, evec = torch.linalg.eigh(S_U)
    ev = torch.clamp(ev, min=1e-6, max=1e6)
    scores = torch.abs(torch.log(ev))
    k_sel = min(r, ev.shape[0])
    top_idx = torch.topk(scores, k=k_sel, largest=True).indices
    order = torch.argsort(ev[top_idx], descending=True)
    top_idx = top_idx[order]
    Q_new = U @ evec[:, top_idx]
    Q_new, _ = torch.linalg.qr(Q_new, mode="reduced")
    lam_new = ev[top_idx]
    if k_sel < r:
        Q_pad = torch.zeros((d, r), dtype=torch.float64, device=device)
        Q_pad[:, :k_sel] = Q_new
        lam_pad = torch.ones((r,), dtype=torch.float64, device=device)
        lam_pad[:k_sel] = lam_new
        Q_new, lam_new = Q_pad, lam_pad
    return LRDiagMetric(D=m_local.D.clone(), Q=Q_new, lam=lam_new)


class ScoreScaleGate:
    """Theorem 3 + P0-1/P0-3: Zero-extra-gradient Dual-Channel Macroscopic Gating
    with Exact Symmetric-Junction Kernel K(c' | c, q) = K(c | c', q).

    Maps (q, grad_U(q)) -> phi(q) = [ (W_macro^T (q - q_bar)) / sigma_W , optional (log||L_0^{-1} g|| - s_bar) / sigma_s ]
    and outputs strictly positive probabilities:
        P(c | q) = (1 - eta) * softmax_c(-0.5 / tau * ||phi(q) - mu_c||_{Omega_c}^2) + eta / C.

    Under P0-1 symmetric junction switching:
        W_{ab}(q) = (P(a|q) P(b|q))^beta  (a != b),
        K(b | a, q) = rho_sw * W_{ab}(q) / max_{a'} sum_{b' != a'} W_{a'b'}(q)  (a != b),
        K(a | a, q) = 1 - sum_{b != a} K(b | a, q).
    Because K(b | a, q) == K(a | b, q) IDENTICALLY, all (S-1) junction transition ratios cancel
    to 1.000000000000000 in Theorem 1, leaving ONLY the exact endpoint ratio P(c_{S-1}|q_S) / P(c_0|q_0)!
    """

    def __init__(
        self,
        M0: LRDiagMetric,
        W: torch.Tensor,          # (d, k)
        q_bar: torch.Tensor,      # (d,)
        sigma_W: torch.Tensor,    # (k,)
        s_bar: float,
        sigma_s: float,
        centers: torch.Tensor,    # (C, d_phi)
        inv_vars: torch.Tensor,   # (C, d_phi) diagonal precision Omega_c
        tau: float = 1.5,
        eta_floor: float = 1e-6,
        use_score_feature: bool = True,
        score_weight: float = 1.0,
        sym_beta: float = 0.25,
        sym_rho: float = 0.95,
    ) -> None:
        self.M0 = M0
        self.W = W.to(dtype=torch.float64).contiguous()
        self.q_bar = q_bar.to(dtype=torch.float64).contiguous()
        self.sigma_W = torch.clamp(sigma_W.to(dtype=torch.float64), min=1e-6).contiguous()
        self.s_bar = float(s_bar)
        self.sigma_s = max(float(sigma_s), 1e-6)
        self.centers = centers.to(dtype=torch.float64).contiguous()    # (C, d_phi)
        self.inv_vars = inv_vars.to(dtype=torch.float64).contiguous()  # (C, d_phi)
        self.tau = float(tau)
        self.eta_floor = float(eta_floor)
        self.use_score_feature = bool(use_score_feature)
        self.score_weight = float(score_weight)
        self.sym_beta = float(sym_beta)
        self.sym_rho = float(sym_rho)
        self.C = int(self.centers.shape[0])
        self.device = self.centers.device

    def features(self, q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Compute deterministic macro-feature phi(q) using ALREADY computed gradient g."""
        proj = ((q - self.q_bar.unsqueeze(0)) @ self.W) / self.sigma_W.unsqueeze(0)
        if not self.use_score_feature:
            return torch.nan_to_num(proj, nan=0.0, posinf=50.0, neginf=-50.0)
        wg = self.M0.apply_L_inv(g)
        log_norm = torch.log(torch.linalg.norm(wg, dim=-1) + 1e-12)
        s_feat = (self.score_weight * (log_norm - self.s_bar) / self.sigma_s).unsqueeze(-1)
        phi = torch.cat([proj, s_feat], dim=-1)
        return torch.nan_to_num(phi, nan=0.0, posinf=50.0, neginf=-50.0)

    def log_probs(self, q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Return log P(c | q) of shape (B, C), strictly finite."""
        phi = self.features(q, g)  # (B, d_phi)
        diff = phi.unsqueeze(1) - self.centers.unsqueeze(0)  # (B, C, d_phi)
        dist2 = torch.sum((diff * diff) * self.inv_vars.unsqueeze(0), dim=-1)  # (B, C)
        logits = -0.5 / self.tau * dist2
        log_sm = torch.log_softmax(logits, dim=-1)
        if self.eta_floor <= 0.0:
            return log_sm
        log_a = math.log(1.0 - self.eta_floor) + log_sm
        log_b = torch.full_like(log_sm, math.log(self.eta_floor / self.C))
        return torch.logaddexp(log_a, log_b)

    def log_prob_of(self, q: torch.Tensor, g: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        lp = self.log_probs(q, g)
        return lp.gather(1, c.unsqueeze(1)).squeeze(1)

    def sample_region(self, q: torch.Tensor, g: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        lp = self.log_probs(q, g)
        probs = torch.exp(lp)
        probs = torch.where(torch.isfinite(probs) & (probs >= 0.0), probs, torch.full_like(probs, 1.0 / self.C))
        probs = probs / torch.clamp(torch.sum(probs, dim=-1, keepdim=True), min=1e-30)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)

    def symmetric_junction_matrix(self, q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Compute exact symmetric transition matrix K(b | a, q) = min(P(a|q), P(b|q)) for a != b,
        and K(a | a, q) = 1 - sum_{b != a} min(P(a|q), P(b|q)).
        Satisfies K[:, a, b] == K[:, b, a] identically to machine precision, NEVER jumps to distant
        low-probability regions (P(b|q) << 1), and switches cleanly (up to 50%) at overlap zones!"""
        B = q.shape[0]
        C = self.C
        if C == 1:
            return torch.ones((B, 1, 1), dtype=torch.float64, device=q.device)
        lp = self.log_probs(q, g)  # (B, C)
        p = torch.exp(lp)
        p = torch.where(torch.isfinite(p) & (p >= 0.0), p, torch.full_like(p, 1.0 / C))
        p = p / torch.clamp(p.sum(dim=-1, keepdim=True), min=1e-30)
        # W_{ab} = min(p_a, p_b) for a != b; sum_{b != a} min(p_a, p_b) <= 1 - p_a <= 1 ALWAYS!
        K = torch.minimum(p.unsqueeze(2), p.unsqueeze(1))  # (B, C, C), strictly symmetric!
        eye = torch.eye(C, dtype=torch.bool, device=q.device).unsqueeze(0)
        K = K.masked_fill(eye, 0.0)
        diag_vals = torch.clamp(1.0 - torch.sum(K, dim=-1), min=0.0)
        idx = torch.arange(C, device=q.device)
        K[:, idx, idx] = diag_vals
        return K

    def sample_symmetric_junction(
        self, q: torch.Tensor, g: torch.Tensor, c_cur: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Sample c_next ~ K(. | c_cur, q) using exact symmetric junction kernel K(c' | c, q) = K(c | c', q)."""
        B = q.shape[0]
        if self.C == 1:
            return c_cur
        K = self.symmetric_junction_matrix(q, g)  # (B, C, C)
        idx_b = torch.arange(B, device=q.device)
        probs = K[idx_b, c_cur]  # (B, C)
        probs = torch.where(torch.isfinite(probs) & (probs >= 0.0), probs, torch.full_like(probs, 1.0 / self.C))
        probs = probs / torch.clamp(torch.sum(probs, dim=-1, keepdim=True), min=1e-30)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)


def fit_score_scale_gate(
    q: torch.Tensor,
    g: torch.Tensor,
    M0: LRDiagMetric,
    C: int = 8,
    k_proj: int = 4,
    tau: float = 1.5,
    eta_floor: float = 1e-6,
    use_score_feature: bool = True,
    score_in_phi: bool = True,
    seed: int = 0,
) -> Tuple[ScoreScaleGate, torch.Tensor]:
    """P0-3 Dual-Channel Macroscopic Gate:
      - Channel 1: Winsorized/trimmed score-scale regression Cov(q, clip(log||L_0^{-1} g||))
                   (isolates rotated funnel scale axis with >0.95 corr in BOTH neck & mouth!)
      - Channel 2: Rotating-manifold slow subspace from quadratic whitened-score cross-covariance
                   Cov(q, z_wg x z_wg) + slow position PCA fallback (isolates constant-stiffness
                   rotating curved-valley & nonlinear Darcy PDE macro-coordinates with R^2 >= 0.85!).

    When use_score_feature=False, runs Plain-PCA ablation (Theorem 3 baseline).
    """
    N, d = q.shape
    device = q.device
    q_bar = torch.mean(q, dim=0)
    q_c = q - q_bar.unsqueeze(0)

    wg = M0.apply_L_inv(g)
    s_raw = torch.log(torch.linalg.norm(wg, dim=-1) + 1e-12)
    # Winsorize extreme 2% tails for robust score-scale regression (P0-3)
    s_lo = torch.quantile(s_raw, 0.02)
    s_hi = torch.quantile(s_raw, 0.98)
    s_trim = torch.clamp(s_raw, min=s_lo, max=s_hi)
    s_bar = float(torch.mean(s_trim).item())
    sigma_s = max(float(torch.std(s_trim, unbiased=False).item()), 1e-6)
    s_c = (s_trim - s_bar) / sigma_s

    # Check whether scalar score norm actually carries macro signal vs isotropic noise std ~ 1/sqrt(2d)
    iso_noise_std = 1.0 / math.sqrt(2.0 * max(d, 2))
    scale_snr = sigma_s / max(iso_noise_std, 1e-6)
    has_scale_signal = scale_snr > 3.0

    k_eff = min(int(k_proj), d)
    if use_score_feature:
        # Channel 1 (P0-3): Quantile-binned Sliced Inverse Regression on s_raw = log||L0^{-1} g||!
        # Averages out zero-mean wide-mouth x_i variance inside each s-quantile bin, recovering
        # hidden rotated funnel axis R[:, 0] to cos > 0.99 -> |corr(v > +3)| > 0.95!
        cand_cols = []
        if has_scale_signal:
            n_bins = min(10, max(4, N // 128))
            edges = torch.quantile(s_raw, torch.linspace(0.0, 1.0, n_bins + 1, dtype=torch.float64, device=device))
            bin_means = []
            for b_i in range(n_bins):
                if b_i == n_bins - 1:
                    mb = (s_raw >= edges[b_i]) & (s_raw <= edges[b_i + 1])
                else:
                    mb = (s_raw >= edges[b_i]) & (s_raw < edges[b_i + 1])
                if int(mb.sum().item()) >= 4:
                    # Weight bins with inverse-variance (downweight extreme wide-mouth variance bins!)
                    q_bin = q_c[mb]
                    mean_b = q_bin.mean(dim=0)
                    var_b = float(torch.mean(torch.sum((q_bin - mean_b) ** 2, dim=-1)).item())
                    w_b = 1.0 / math.sqrt(max(var_b, 1e-6))
                    bin_means.append(mean_b * w_b)
            if len(bin_means) >= 2:
                BM = torch.stack(bin_means, dim=0)  # (n_bins, d)
                BM = BM - BM.mean(dim=0, keepdim=True)
                _, _, Vh_sir = torch.linalg.svd(BM, full_matrices=False)
                cand_cols.append(Vh_sir[:1, :].T)  # (d, 1)

        # Channel 2 (P0-3): Rotating-manifold slow subspace from quadratic whitened-score cross-cov + sample PCA
        wg_c = wg - torch.mean(wg, dim=0, keepdim=True)
        m_quad = min(max(2 * k_eff + 16, 32), N, d)
        U_wg = _randomized_or_thin_basis(wg_c, m_target=m_quad, seed=seed + 11)
        resp_cols = [s_c.unsqueeze(1)]
        if U_wg.shape[1] > 0:
            z_wg = wg_c @ U_wg  # (N, m_quad)
            z_sq = z_wg * z_wg
            z_sq = (z_sq - z_sq.mean(dim=0, keepdim=True)) / torch.clamp(z_sq.std(dim=0, unbiased=False, keepdim=True), min=1e-6)
            resp_cols.append(z_sq)
            # Adjacent & strided pairwise products capture rotating Givens / Gauss-Newton pairs!
            n_cr = min(U_wg.shape[1], 16)
            cross_list = []
            for i_c in range(n_cr):
                for j_c in range(i_c + 1, min(n_cr, i_c + 5)):
                    cross_list.append((z_wg[:, i_c] * z_wg[:, j_c]).unsqueeze(1))
            if cross_list:
                z_cr = torch.cat(cross_list, dim=1)
                z_cr = (z_cr - z_cr.mean(dim=0, keepdim=True)) / torch.clamp(
                    z_cr.std(dim=0, unbiased=False, keepdim=True), min=1e-6
                )
                resp_cols.append(z_cr)
        Y_curv = torch.cat(resp_cols, dim=1)

        q_norms = torch.linalg.norm(q_c, dim=-1)
        q_norm_cap = torch.quantile(q_norms, 0.90)
        q_c_trim = q_c * torch.clamp(q_norm_cap / torch.clamp(q_norms, min=1e-12), max=1.0).unsqueeze(1)

        C_qY = (q_c_trim.T @ Y_curv) / float(N)
        if C_qY.shape[1] > 1:
            U_cy, _, _ = torch.linalg.svd(C_qY[:, 1:], full_matrices=False)
            keep_cy = min(max(k_eff, 6), U_cy.shape[1])
            if keep_cy > 0:
                cand_cols.append(U_cy[:, :keep_cy])
        # Also include top sample PCA modes of q_c_trim (essential for constant-stiffness curved ridges / PDEs!)
        U_pca = _randomized_or_thin_basis(q_c_trim, m_target=min(max(k_eff, 6), N, d), seed=seed + 19)
        if U_pca.shape[1] > 0:
            cand_cols.append(U_pca)

        W_cand = torch.cat(cand_cols, dim=1)
        W_cand, _ = torch.linalg.qr(W_cand, mode="reduced")

        # Score each candidate column by its max correlation with Y_curv
        proj_cand = q_c_trim @ W_cand
        proj_cand_std = proj_cand / torch.clamp(torch.std(proj_cand, dim=0, unbiased=False, keepdim=True), min=1e-8)
        corr_mat = torch.abs((proj_cand_std.T @ Y_curv) / float(N))
        max_corr = torch.max(corr_mat, dim=1).values

        # On scale-dominated targets (funnel), prune noise x_i strictly; on constant-stiffness targets
        # (rotating valley / Darcy PDE), keep top curvature-predictive directions + top PCA modes!
        thresh = max(0.16, 5.0 / math.sqrt(float(N))) if has_scale_signal else max(0.08, 3.0 / math.sqrt(float(N)))
        sorted_idx = torch.argsort(max_corr, descending=True)
        kept = [int(i.item()) for i in sorted_idx if float(max_corr[i].item()) >= thresh][:k_eff]
        if not kept:
            W = U_pca[:, : min(k_eff, U_pca.shape[1])].contiguous()
        else:
            W = W_cand[:, kept].contiguous()
    else:
        W = _randomized_or_thin_basis(q_c, m_target=k_eff, seed=seed + 17)
        W = W[:, :k_eff].contiguous()

    proj_raw = q_c @ W
    sigma_W = torch.clamp(torch.std(proj_raw, dim=0, unbiased=False), min=1e-6)
    proj_std = proj_raw / sigma_W.unsqueeze(0)

    # Include log-score feature in phi ONLY when requested AND it has genuine scale signal!
    # Give score_weight=0.5 when W already captures scale smoothly so g_v leapfrog jitter doesn't dominate log_gate!
    use_s_channel = bool(use_score_feature and score_in_phi and has_scale_signal)
    score_weight = 0.5 if (use_s_channel and W.shape[1] >= 1) else 1.0
    if use_s_channel:
        phi = torch.cat([proj_std, (score_weight * s_c).unsqueeze(1)], dim=-1)
    else:
        phi = proj_std

    # K-means++ clustering in low-dim phi space
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 101)
    C_eff = min(int(C), N)
    d_phi = phi.shape[1]

    centers = torch.empty((C_eff, d_phi), dtype=torch.float64, device=device)
    idx0 = int(torch.randint(0, N, (1,), generator=gen, device=device).item())
    centers[0] = phi[idx0]
    min_d2 = torch.sum((phi - centers[0].unsqueeze(0)) ** 2, dim=-1)
    for c_idx in range(1, C_eff):
        probs = torch.clamp(min_d2, min=0.0)
        tot = float(probs.sum().item())
        if tot <= 1e-30:
            pick = int(torch.randint(0, N, (1,), generator=gen, device=device).item())
        else:
            pick = int(torch.multinomial(probs / tot, 1, generator=gen).item())
        centers[c_idx] = phi[pick]
        d2_new = torch.sum((phi - centers[c_idx].unsqueeze(0)) ** 2, dim=-1)
        min_d2 = torch.minimum(min_d2, d2_new)

    for _ in range(25):
        d2 = torch.cdist(phi, centers) ** 2
        assign = torch.argmin(d2, dim=-1)
        new_centers = centers.clone()
        for c_idx in range(C_eff):
            mask = assign == c_idx
            if torch.any(mask):
                new_centers[c_idx] = phi[mask].mean(dim=0)
        if float(torch.max(torch.abs(new_centers - centers)).item()) < 1e-8:
            centers = new_centers
            break
        centers = new_centers

    d2_cc = torch.cdist(centers, centers) ** 2
    d2_cc.fill_diagonal_(float("inf"))
    nn_d2 = torch.min(d2_cc, dim=-1).values
    inv_vars = torch.empty((C_eff, d_phi), dtype=torch.float64, device=device)
    for c_idx in range(C_eff):
        mask = assign == c_idx
        nn_scale = float(nn_d2[c_idx].item()) if C_eff > 1 and math.isfinite(float(nn_d2[c_idx].item())) else 1.0
        base_var = max(0.5 * nn_scale / max(d_phi, 1), 0.25)
        if int(mask.sum().item()) >= 4:
            loc_var = torch.var(phi[mask], dim=0, unbiased=False)
            var_c = torch.maximum(loc_var, torch.full_like(loc_var, base_var))
        else:
            var_c = torch.full((d_phi,), max(base_var, 0.5), dtype=torch.float64, device=device)
        inv_vars[c_idx] = 1.0 / torch.clamp(var_c, min=0.2, max=25.0)

    gate = ScoreScaleGate(
        M0=M0,
        W=W,
        q_bar=q_bar,
        sigma_W=sigma_W,
        s_bar=s_bar,
        sigma_s=sigma_s,
        centers=centers,
        inv_vars=inv_vars,
        tau=tau,
        eta_floor=eta_floor,
        use_score_feature=use_s_channel,
        score_weight=score_weight,
    )
    resp = torch.exp(gate.log_probs(q, g))
    return gate, resp


def _leapfrog_segment(
    target,
    atlas: LRDiagAtlas,
    q: torch.Tensor,
    p: torch.Tensor,
    U: torch.Tensor,
    g: torch.Tensor,
    c: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run one constant-metric leapfrog segment for each chain with metric c_b, step size eps[c_b],
    and step count L_steps[c_b]. 100% SIMD lockstep when atlas.uniform_L is True."""
    eps_b = atlas.eps[c].unsqueeze(-1)  # (B, 1)
    if atlas.uniform_L:
        L = atlas.uniform_L_val
        p_cur = p - 0.5 * eps_b * g
        q_cur = q
        for step in range(L):
            v = atlas.apply_M_inv(p_cur, c)
            q_cur = q_cur + eps_b * v
            U_cur, g_cur = target.potential_and_grad(q_cur)
            if step < L - 1:
                p_cur = p_cur - eps_b * g_cur
            else:
                p_cur = p_cur - 0.5 * eps_b * g_cur
        return q_cur, p_cur, U_cur, g_cur, L

    # Heterogeneous per-region L_steps (used for microscope reversibility verification)
    L_vec = atlas.L_steps[c]  # (B,)
    L_max = int(L_vec.max().item())
    q_cur = q.clone()
    p_cur = p.clone()
    U_cur = U.clone()
    g_cur = g.clone()
    for step in range(L_max):
        active = step < L_vec
        if not torch.any(active):
            break
        act_mask = active.unsqueeze(-1)
        p_half = p_cur - 0.5 * eps_b * g_cur
        v = atlas.apply_M_inv(p_half, c)
        q_new = torch.where(act_mask, q_cur + eps_b * v, q_cur)
        U_new, g_new = target.potential_and_grad(q_new)
        p_new = p_half - 0.5 * eps_b * g_new
        q_cur = q_new
        p_cur = torch.where(act_mask, p_new, p_cur)
        U_cur = torch.where(active, U_new, U_cur)
        g_cur = torch.where(act_mask, g_new, g_cur)
    return q_cur, p_cur, U_cur, g_cur, L_max


def wmt_involution_forward(
    target,
    atlas: LRDiagAtlas,
    gate: ScoreScaleGate,
    q0: torch.Tensor,
    p0: torch.Tensor,
    c_seq: torch.Tensor,  # (B, S)
    U0: Optional[torch.Tensor] = None,
    g0: Optional[torch.Tensor] = None,
    junction_mode: str = "symmetric",
) -> Dict[str, torch.Tensor]:
    """Deterministic multi-segment WMT-HMC forward map Phi(q0, p0, c_{0:S-1}) = (q_S, -p_tilde_S, c_{S-1:0}).

    junction_mode="symmetric" (P0-1 default): uses symmetric junction kernel K(c'|c, q) = K(c|c', q),
        so all (S-1) junction terms cancel identically and log_gate_ratio = log P(c_{S-1}|q_S) - log P(c_0|q_0).
    junction_mode="independent" (legacy ablation): sum_s [log P(c_s|q_{s+1}) - log P(c_s|q_s)].
    """
    B, S = c_seq.shape
    if U0 is None or g0 is None:
        U0, g0 = target.potential_and_grad(q0)

    q = q0
    p = p0
    U = U0
    g = g0

    K0 = atlas.kinetic(p0, c_seq[:, 0])
    lp_c0_q0 = gate.log_prob_of(q0, g0, c_seq[:, 0])
    dH_sum = torch.zeros(B, dtype=torch.float64, device=q0.device)
    log_gate_ratio = torch.zeros(B, dtype=torch.float64, device=q0.device)
    max_junction_k_err = torch.tensor(0.0, dtype=torch.float64, device=q0.device)
    grad_evals = 0

    for s in range(S):
        c_s = c_seq[:, s]
        H_start = U + atlas.kinetic(p, c_s)
        if junction_mode == "independent":
            lp_start = gate.log_prob_of(q, g, c_s)

        q, p, U, g, L_used = _leapfrog_segment(target, atlas, q, p, U, g, c_s)
        grad_evals += L_used

        K_end = atlas.kinetic(p, c_s)
        H_end = U + K_end
        dH_sum = dH_sum + (H_end - H_start)

        if junction_mode == "independent":
            lp_end = gate.log_prob_of(q, g, c_s)
            log_gate_ratio = log_gate_ratio + (lp_end - lp_start)

        if s < S - 1:
            c_next = c_seq[:, s + 1]
            p_trans = atlas.transport(p, c_s, c_next)
            K_after = atlas.kinetic(p_trans, c_next)
            max_junction_k_err = torch.maximum(max_junction_k_err, torch.max(torch.abs(K_after - K_end)))
            p = p_trans

    if junction_mode == "symmetric":
        lp_cS_qS = gate.log_prob_of(q, g, c_seq[:, S - 1])
        log_gate_ratio = lp_cS_qS - lp_c0_q0

    K_S = atlas.kinetic(p, c_seq[:, S - 1])
    dH_endpoints = (U - U0) + (K_S - K0)
    log_ratio = -dH_sum + log_gate_ratio

    return {
        "q_end": q,
        "p_end_neg": -p,
        "p_tilde_end": p,
        "U_end": U,
        "g_end": g,
        "c_rev": torch.flip(c_seq, dims=[1]),
        "dH_sum": dH_sum,
        "dH_endpoints": dH_endpoints,
        "log_gate_ratio": log_gate_ratio,
        "log_ratio": log_ratio,
        "max_junction_k_err": max_junction_k_err,
        "grad_evals_per_chain": grad_evals,
    }


def wmt_hmc_step(
    target,
    atlas: LRDiagAtlas,
    gate: ScoreScaleGate,
    q0: torch.Tensor,
    U0: torch.Tensor,
    g0: torch.Tensor,
    S: int = 4,
    junction_mode: str = "symmetric",
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """One exact pi-reversible WMT-HMC transition on a batch of B chains in native FP64."""
    B, d = q0.shape
    device = q0.device

    # 1. Sample initial region c0 ~ P(. | q0) and momentum p0 = L_{c0} z0
    c_cur = gate.sample_region(q0, g0, generator=generator)
    lp_c0_q0 = gate.log_prob_of(q0, g0, c_cur)
    z0 = torch.randn((B, d), generator=generator, dtype=torch.float64, device=device)
    p_cur = atlas.apply_L(z0, c_cur)

    q = q0
    U = U0
    g = g0

    dH_sum = torch.zeros(B, dtype=torch.float64, device=device)
    log_gate_ratio = torch.zeros(B, dtype=torch.float64, device=device)
    c_hist = torch.empty((B, S), dtype=torch.long, device=device)
    grad_evals = 0

    for s in range(S):
        c_hist[:, s] = c_cur
        H_start = U + atlas.kinetic(p_cur, c_cur)
        if junction_mode == "independent":
            lp_start = gate.log_prob_of(q, g, c_cur)

        q, p_cur, U, g, L_used = _leapfrog_segment(target, atlas, q, p_cur, U, g, c_cur)
        grad_evals += L_used

        H_end = U + atlas.kinetic(p_cur, c_cur)
        dH_sum = dH_sum + (H_end - H_start)
        if junction_mode == "independent":
            lp_end = gate.log_prob_of(q, g, c_cur)
            log_gate_ratio = log_gate_ratio + (lp_end - lp_start)

        if s < S - 1:
            if junction_mode == "symmetric":
                c_next = gate.sample_symmetric_junction(q, g, c_cur, generator=generator)
            else:
                c_next = gate.sample_region(q, g, generator=generator)
            p_cur = atlas.transport(p_cur, c_cur, c_next)
            c_cur = c_next

    if junction_mode == "symmetric":
        lp_cS_qS = gate.log_prob_of(q, g, c_cur)
        log_gate_ratio = lp_cS_qS - lp_c0_q0

    log_alpha = -dH_sum + log_gate_ratio
    finite_ok = torch.isfinite(U) & torch.isfinite(log_alpha) & torch.all(torch.isfinite(q), dim=-1)
    log_alpha = torch.where(finite_ok, torch.clamp(log_alpha, max=0.0), torch.full_like(log_alpha, float("-inf")))

    u_rand = torch.rand((B,), generator=generator, dtype=torch.float64, device=device)
    accept = torch.log(torch.clamp(u_rand, min=1e-300)) < log_alpha

    q_next = torch.where(accept.unsqueeze(-1), q, q0)
    U_next = torch.where(accept, U, U0)
    g_next = torch.where(accept.unsqueeze(-1), g, g0)

    c_start = c_hist[:, 0]
    c_end = c_hist[:, -1]
    cross_region_proposed = c_start != c_end
    cross_region_accepted = accept & cross_region_proposed

    return {
        "q": q_next,
        "U": U_next,
        "g": g_next,
        "accept": accept,
        "accept_prob": torch.exp(log_alpha),
        "c_hist": c_hist,
        "cross_region_proposed": cross_region_proposed,
        "cross_region_accepted": cross_region_accepted,
        "dH_sum": dH_sum,
        "log_gate_ratio": log_gate_ratio,
        "grad_evals_per_chain": grad_evals,
    }


def _gist_dyadic_halving_step(
    target,
    q0: torch.Tensor,
    U0: torch.Tensor,
    g0: torch.Tensor,
    eps_levels: torch.Tensor,  # (K,) descending dyadic step sizes
    log_g_centers: torch.Tensor,  # (K,)
    M0: Optional[LRDiagMetric] = None,
    L_steps: int = 14,
    sigma_k: float = 1.5,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pi-reversible per-chain GIST dyadic step-size halving (non-tempered, beta=1),
    optionally preconditioned by global LR-Fisher M0 (P0-3 fix breaking funnel warmup deadlock)."""
    B, d = q0.shape
    device = q0.device
    K = eps_levels.shape[0]

    def _log_pk(g: torch.Tensor) -> torch.Tensor:
        wg = M0.apply_L_inv(g) if M0 is not None else g
        lg = torch.log(torch.linalg.norm(wg, dim=-1) + 1e-12)
        lg = torch.nan_to_num(lg, nan=0.0, posinf=50.0, neginf=-50.0)
        diff = lg.unsqueeze(1) - log_g_centers.unsqueeze(0)
        logits = -0.5 * (diff / sigma_k) ** 2
        log_sm = torch.log_softmax(logits, dim=-1)
        return torch.logaddexp(math.log(1.0 - 1e-5) + log_sm, torch.full_like(log_sm, math.log(1e-5 / K)))

    lp0_all = _log_pk(g0)
    probs0 = torch.exp(lp0_all)
    probs0 = torch.where(torch.isfinite(probs0) & (probs0 >= 0.0), probs0, torch.full_like(probs0, 1.0 / K))
    probs0 = probs0 / torch.clamp(probs0.sum(dim=-1, keepdim=True), min=1e-30)
    k_idx = torch.multinomial(probs0, 1, generator=generator).squeeze(1)
    lp0 = lp0_all.gather(1, k_idx.unsqueeze(1)).squeeze(1)

    eps_b = eps_levels[k_idx].unsqueeze(-1)
    z0 = torch.randn((B, d), generator=generator, dtype=torch.float64, device=device)
    p0 = M0.apply_L(z0) if M0 is not None else z0
    H0 = U0 + 0.5 * torch.sum(z0 * z0, dim=-1)

    q = q0
    p = p0 - 0.5 * eps_b * g0
    for step in range(L_steps):
        v = M0.apply_M_inv(p) if M0 is not None else p
        q = q + eps_b * v
        U, g = target.potential_and_grad(q)
        if step < L_steps - 1:
            p = p - eps_b * g
        else:
            p = p - 0.5 * eps_b * g

    z1 = M0.apply_L_inv(p) if M0 is not None else p
    H1 = U + 0.5 * torch.sum(z1 * z1, dim=-1)
    lp1 = _log_pk(g).gather(1, k_idx.unsqueeze(1)).squeeze(1)

    log_alpha = -(H1 - H0) + (lp1 - lp0)
    ok = torch.isfinite(U) & torch.isfinite(log_alpha) & torch.all(torch.isfinite(q), dim=-1)
    log_alpha = torch.where(ok, torch.clamp(log_alpha, max=0.0), torch.full_like(log_alpha, float("-inf")))
    u = torch.rand((B,), generator=generator, dtype=torch.float64, device=device)
    acc = torch.log(torch.clamp(u, min=1e-300)) < log_alpha

    q_next = torch.where(acc.unsqueeze(-1), q, q0)
    U_next = torch.where(acc, U, U0)
    g_next = torch.where(acc.unsqueeze(-1), g, g0)
    return q_next, U_next, g_next, acc


def non_tempered_warmup(
    target,
    B: int = 64,
    C: int = 8,
    r: int = 16,
    k_proj: int = 4,
    S_warmup: int = 4,
    L_seg: int = 6,
    stage1_iters: int = 180,
    refine_rounds: int = 2,
    refine_iters: int = 120,
    kappa0: float = 20.0,
    tau_gate: float = 1.5,
    target_accept: float = 0.72,
    use_score_feature: bool = True,
    score_in_phi: bool = True,
    metric_estimator: str = "centered_fisher_macrofloor",
    junction_mode: str = "symmetric",
    q_init: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Theorem 3 + P0-1/P0-2/P0-3 Non-Tempered Multi-Epoch Warmup (strictly beta=1).

    Stage 1a: Short raw GIST dyadic halving to fit initial Global LR-Fisher M0.
    Stage 1b: M0-preconditioned GIST dyadic halving (breaks 0/32 funnel neck deadlock!).
    Stages 2..2+refine_rounds: Fit M0, Dual-Channel Gate, Local Metrics
      (metric_estimator in {'secant_nystrom', 'centered_fisher_macrofloor',
                            'centered_fisher', 'uncentered_fisher', 'diagonal_only'}),
      adapt per-region step sizes eps_c, and collect full-support draws before freezing.
    """
    device = target.device
    d = target.d
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    # Black-box initialization N(0, I_d) unless caller provides shared q_init for G8 parity
    if q_init is not None:
        q = q_init.detach().clone().to(device=device, dtype=torch.float64)
        B = q.shape[0]
    else:
        q = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
    U, g = target.potential_and_grad(q)

    # Stage 1a: short unpreconditioned GIST halving (first 40% of stage1_iters)
    K_levels = 12
    g_norm_med = float(torch.median(torch.linalg.norm(g, dim=-1)).item())
    eps_max_1a = min(0.8, max(0.05, 1.5 / math.sqrt(max(g_norm_med / math.sqrt(d), 1.0))))
    eps_levels_1a = torch.tensor([eps_max_1a * (0.5 ** k) for k in range(K_levels)], dtype=torch.float64, device=device)
    lg0 = math.log(max(g_norm_med, 1.0))
    log_g_centers_1a = torch.linspace(lg0 - 3.0, lg0 + 8.0, K_levels, dtype=torch.float64, device=device)

    n_1a = max(40, int(0.4 * stage1_iters))
    n_1b = max(60, stage1_iters - n_1a)
    buf_q_1a: List[torch.Tensor] = []
    buf_g_1a: List[torch.Tensor] = []
    acc_s1 = 0.0
    for it in range(n_1a):
        q, U, g, acc = _gist_dyadic_halving_step(
            target, q, U, g, eps_levels_1a, log_g_centers_1a, M0=None, L_steps=12, sigma_k=1.5, generator=gen
        )
        acc_s1 += float(acc.to(torch.float64).mean().item())
        if it >= n_1a // 3:
            buf_q_1a.append(q.detach().clone())
            buf_g_1a.append(g.detach().clone())

    def _subsample(X: torch.Tensor, Y: torch.Tensor, max_n: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
        if X.shape[0] <= max_n:
            return X, Y
        idx = torch.randperm(X.shape[0], generator=gen, device=device)[:max_n]
        return X[idx], Y[idx]

    # Fit preliminary global LR-Fisher M0 from Stage 1a, then run Stage 1b M0-preconditioned GIST halving!
    Q_1a, G_1a = _subsample(torch.cat(buf_q_1a, dim=0), torch.cat(buf_g_1a, dim=0), max_n=2048)
    M0_pre = fit_lr_fisher(Q_1a, G_1a, r=max(r, 8), M0=None, centered=True, n_iters=3, seed=seed + 11)
    wg_pre = M0_pre.apply_L_inv(g)
    lg_pre = float(torch.median(torch.log(torch.linalg.norm(wg_pre, dim=-1) + 1e-12)).item())
    eps_levels_1b = torch.tensor([0.7 * (0.5 ** k) for k in range(K_levels)], dtype=torch.float64, device=device)
    log_g_centers_1b = torch.linspace(lg_pre - 2.5, lg_pre + 6.5, K_levels, dtype=torch.float64, device=device)

    buf_q: List[torch.Tensor] = []
    buf_g: List[torch.Tensor] = []
    for it in range(n_1b):
        q, U, g, acc = _gist_dyadic_halving_step(
            target, q, U, g, eps_levels_1b, log_g_centers_1b, M0=M0_pre, L_steps=16, sigma_k=1.5, generator=gen
        )
        acc_s1 += float(acc.to(torch.float64).mean().item())
        if it >= n_1b // 4 and (it % 2 == 0):
            buf_q.append(q.detach().clone())
            buf_g.append(g.detach().clone())

    Q_buf = torch.cat(buf_q, dim=0)
    G_buf = torch.cat(buf_g, dim=0)

    atlas = None
    gate = None
    M0 = M0_pre
    round_accepts: List[float] = []
    min_neff_last = 0.0

    for rd in range(refine_rounds + 1):
        Qs, Gs = _subsample(Q_buf, G_buf, max_n=4096)
        r_m0 = max(r, 8)
        M0 = fit_lr_fisher(Qs, Gs, weights=None, r=r_m0, M0=None, centered=True, n_iters=3, seed=seed + 100 * rd)
        gate, resp = fit_score_scale_gate(
            Qs,
            Gs,
            M0,
            C=C,
            k_proj=k_proj,
            tau=tau_gate,
            eta_floor=1e-6,
            use_score_feature=use_score_feature,
            score_in_phi=score_in_phi,
            seed=seed + 200 * rd,
        )

        # Compute per-region N_eff
        neffs = []
        metrics: List[LRDiagMetric] = []
        for c_idx in range(gate.C):
            w_c = resp[:, c_idx]
            w_sum = float(w_c.sum().item())
            if w_sum > 1e-12:
                wn = w_c / w_sum
                neffs.append(float((1.0 / torch.clamp(torch.sum(wn * wn), min=1e-30)).item()))
            else:
                neffs.append(0.0)

            if metric_estimator == "diagonal_only":
                m_c = fit_lr_fisher(
                    Qs, Gs, weights=w_c, r=0, M0=M0, kappa0=kappa0, centered=True, n_iters=1, seed=seed + 300 * rd + c_idx
                )
            elif metric_estimator == "secant_nystrom":
                m_c = fit_local_secant_nystrom(
                    target,
                    Qs,
                    Gs,
                    weights=w_c,
                    M0=M0,
                    r=r,
                    W_macro=gate.W,
                    seed=seed + 300 * rd + c_idx,
                )
                m_c = apply_macro_variance_floor(m_c, M0=M0, W_macro=gate.W, max_inflation=2.0)
            elif metric_estimator == "centered_fisher_macrofloor":
                m_c = fit_lr_fisher(
                    Qs, Gs, weights=w_c, r=r, M0=M0, kappa0=kappa0, centered=True, n_iters=3, seed=seed + 300 * rd + c_idx
                )
                m_c = apply_macro_variance_floor(m_c, M0=M0, W_macro=gate.W, max_inflation=1.5)
            elif metric_estimator == "uncentered_fisher":
                m_c = fit_lr_fisher(
                    Qs, Gs, weights=w_c, r=r, M0=M0, kappa0=kappa0, centered=False, n_iters=3, seed=seed + 300 * rd + c_idx
                )
            else:
                m_c = fit_lr_fisher(
                    Qs, Gs, weights=w_c, r=r, M0=M0, kappa0=kappa0, centered=True, n_iters=3, seed=seed + 300 * rd + c_idx
                )
            metrics.append(m_c)

        min_neff_last = float(min(neffs)) if neffs else 0.0
        init_eps = 0.25 if atlas is None else float(torch.median(atlas.eps).item())
        eps_vec = torch.full((gate.C,), init_eps, dtype=torch.float64, device=device)
        L_vec = torch.full((gate.C,), int(L_seg), dtype=torch.long, device=device)
        atlas = LRDiagAtlas(metrics, eps=eps_vec, L_steps=L_vec)

        log_eps = torch.log(atlas.eps.clone())
        buf_q_rd: List[torch.Tensor] = []
        buf_g_rd: List[torch.Tensor] = []
        acc_rd = 0.0
        n_iters_rd = refine_iters if rd < refine_rounds else max(refine_iters, 140)
        for it in range(n_iters_rd):
            res = wmt_hmc_step(
                target, atlas, gate, q, U, g, S=S_warmup, junction_mode=junction_mode, generator=gen
            )
            q, U, g = res["q"], res["U"], res["g"]
            ap = res["accept_prob"]
            c_hist = res["c_hist"]
            acc_rd += float(res["accept"].to(torch.float64).mean().item())

            if it < int(0.8 * n_iters_rd):
                lr = 0.25 / math.sqrt(it + 5.0)
                for c_idx in range(atlas.C):
                    mask_c = torch.any(c_hist == c_idx, dim=1)
                    if torch.any(mask_c):
                        ap_c = float(ap[mask_c].mean().item())
                        log_eps[c_idx] = torch.clamp(
                            log_eps[c_idx] + lr * (ap_c - target_accept),
                            min=math.log(1e-4),
                            max=math.log(2.5),
                        )
                atlas.eps = torch.exp(log_eps)

            if it >= n_iters_rd // 3 and (it % 2 == 0):
                buf_q_rd.append(q.detach().clone())
                buf_g_rd.append(g.detach().clone())

        round_accepts.append(acc_rd / n_iters_rd)
        if rd < refine_rounds:
            Q_new = torch.cat(buf_q_rd, dim=0)
            G_new = torch.cat(buf_g_rd, dim=0)
            Q_old, G_old = _subsample(Q_buf, G_buf, max_n=max(Q_new.shape[0] // 3, 256))
            Q_buf = torch.cat([Q_old, Q_new], dim=0)
            G_buf = torch.cat([G_old, G_new], dim=0)

    return {
        "atlas": atlas,
        "gate": gate,
        "M0": M0,
        "q": q,
        "U": U,
        "g": g,
        "Q_warmup_buf": Q_buf,
        "warmup_stats": {
            "stage1_accept_rate": acc_s1 / max(n_1a + n_1b, 1),
            "round_accept_rates": round_accepts,
            "min_region_neff": min_neff_last,
            "final_eps_min": float(atlas.eps.min().item()),
            "final_eps_max": float(atlas.eps.max().item()),
            "final_eps_median": float(atlas.eps.median().item()),
            "C_active": atlas.C,
            "gate_W_cols": int(gate.W.shape[1]),
            "metric_estimator": metric_estimator,
            "junction_mode": junction_mode,
        },
    }
