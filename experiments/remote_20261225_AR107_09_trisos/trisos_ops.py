"""Core native-FP64 matrix-free GPU operators, Dual-Tier Bombieri certification,
and Primal-SOS / Dual-Moment BM-ALM solver for TriSOS (AR107-09).

Strictly native FP64 (torch.float64, allow_tf32=False). Zero O(N^2) dense storage.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import load as load_cpp_extension

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_EXT_CACHE = None


def get_trisos_ext(build_dir: Optional[str] = None):
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    src = str(Path(__file__).resolve().parent / "trisos_kernels.cu")
    if build_dir is None:
        build_dir = str(Path(__file__).resolve().parent / "build_ext")
    os.makedirs(build_dir, exist_ok=True)
    _EXT_CACHE = load_cpp_extension(
        name="trisos_kernels_ext",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "--prec-div=true", "--prec-sqrt=true", "-lineinfo"],
        verbose=False,
    )
    return _EXT_CACHE


# =============================================================================
# Indexing helpers (host-side O(N) table generation, tiny < 400 KB)
# =============================================================================

def build_nonstrict_tables(M: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Build O(N) pair tables and O(M^3) triple tables for 0 <= i <= j <= k <= l < M."""
    pairs_i = []
    pairs_j = []
    counts = []
    for i in range(M):
        for j in range(i, M):
            pairs_i.append(i)
            pairs_j.append(j)
            L = M - j
            counts.append((L * (L + 1)) // 2)
    N = len(pairs_i)
    pair_off_np = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(counts, out=pair_off_np[1:])
    m = int(pair_off_np[-1])

    # Horizontal 32-lane warp tiles for Pass 2 & Hybrid Kernel B
    tile_p = []
    tile_q0 = []
    for p in range(M):
        for q0 in range(p, M, 32):
            tile_p.append(p)
            tile_q0.append(q0)

    # Triples (i <= j <= k < M) for Forward kernel (size binom(M+2, 3))
    # Construct vectorized in numpy for speed (at M=301, T=4.59M -> ~0.15s)
    idx_i = []
    idx_j = []
    idx_k = []
    for i in range(M):
        for j in range(i, M):
            cnt = M - j
            idx_i.append(np.full(cnt, i, dtype=np.int32))
            idx_j.append(np.full(cnt, j, dtype=np.int32))
            idx_k.append(np.arange(j, M, dtype=np.int32))
    tri_i = np.concatenate(idx_i)
    tri_j = np.concatenate(idx_j)
    tri_k = np.concatenate(idx_k)

    return {
        "M": M,
        "N": N,
        "m": m,
        "pair_off": torch.from_numpy(pair_off_np).to(device),
        "pair_i": torch.tensor(pairs_i, dtype=torch.int32, device=device),
        "pair_j": torch.tensor(pairs_j, dtype=torch.int32, device=device),
        "tile_p": torch.tensor(tile_p, dtype=torch.int32, device=device),
        "tile_q0": torch.tensor(tile_q0, dtype=torch.int32, device=device),
        "tri_i": torch.from_numpy(tri_i).to(device),
        "tri_j": torch.from_numpy(tri_j).to(device),
        "tri_k": torch.from_numpy(tri_k).to(device),
    }


def build_strict_tables(n: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Build O(n^2) strict pair tables and O(n^3) triple tables for BQP (0 <= i < j < k < l < n)."""
    sp_i = []
    sp_j = []
    counts4 = []
    for i in range(n):
        for j in range(i + 1, n):
            sp_i.append(i)
            sp_j.append(j)
            L = n - (j + 1)
            counts4.append((L * (L - 1)) // 2 if L >= 2 else 0)
    N2 = len(sp_i)
    spair_off_np = np.zeros(N2 + 1, dtype=np.int64)
    np.cumsum(counts4, out=spair_off_np[1:])
    m4 = int(spair_off_np[-1])

    counts3 = []
    for i in range(n):
        L = n - 1 - i
        counts3.append((L * (L - 1)) // 2 if L >= 2 else 0)
    s3_off_np = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts3, out=s3_off_np[1:])
    m3 = int(s3_off_np[-1])

    tile_p = []
    tile_q0 = []
    for p in range(n - 1):
        for q0 in range(p + 1, n, 32):
            tile_p.append(p)
            tile_q0.append(q0)

    idx_i, idx_j, idx_k = [], [], []
    for i in range(n - 3):
        for j in range(i + 1, n - 2):
            cnt = (n - 1) - (j + 1)
            if cnt > 0:
                idx_i.append(np.full(cnt, i, dtype=np.int32))
                idx_j.append(np.full(cnt, j, dtype=np.int32))
                idx_k.append(np.arange(j + 1, n - 1, dtype=np.int32))
    if idx_i:
        tri_i = np.concatenate(idx_i)
        tri_j = np.concatenate(idx_j)
        tri_k = np.concatenate(idx_k)
    else:
        tri_i = np.zeros(0, dtype=np.int32)
        tri_j = np.zeros(0, dtype=np.int32)
        tri_k = np.zeros(0, dtype=np.int32)

    return {
        "n": n,
        "N2": N2,
        "m3": m3,
        "m4": m4,
        "spair_off": torch.from_numpy(spair_off_np).to(device),
        "s3_off": torch.from_numpy(s3_off_np).to(device),
        "spair_i": torch.tensor(sp_i, dtype=torch.int32, device=device),
        "spair_j": torch.tensor(sp_j, dtype=torch.int32, device=device),
        "tile_p": torch.tensor(tile_p, dtype=torch.int32, device=device),
        "tile_q0": torch.tensor(tile_q0, dtype=torch.int32, device=device),
        "tri_i": torch.from_numpy(tri_i).to(device),
        "tri_j": torch.from_numpy(tri_j).to(device),
        "tri_k": torch.from_numpy(tri_k).to(device),
    }


def pair_idx_host(i: int, j: int, M: int) -> int:
    return (i * (2 * M - i + 1)) // 2 + (j - i)


def idx4_host(i: int, j: int, k: int, l: int, M: int, pair_off_np: np.ndarray) -> int:
    p = pair_idx_host(i, j, M)
    L = M - j
    a = k - j
    return int(pair_off_np[p]) + (a * (2 * L - a + 1)) // 2 + (l - k)


# =============================================================================
# 1. HomSphereOperator: Supports both homogeneous (M=n, tau=1) and
#    inhomogeneous sphere/ball (M=n+1, tau=3, S_sph ideal operator)
# =============================================================================

class HomSphereOperator:
    def __init__(
        self,
        n: int,
        homogeneous: bool = False,
        device: str | torch.device = "cuda",
        adjoint_mode: str = "gather",  # "gather" (0-atomic) | "hybrid" (2-read) | "naive"
    ):
        self.n = n
        self.homogeneous = homogeneous
        self.M = n if homogeneous else (n + 1)
        self.device = torch.device(device)
        self.adjoint_mode = adjoint_mode
        self.ext = get_trisos_ext()
        self.tbl = build_nonstrict_tables(self.M, self.device)
        self.N: int = self.tbl["N"]
        self.m: int = self.tbl["m"]
        self.tau: float = 1.0 if homogeneous else 3.0

        # Bombieri pair scaling c_pair[N]:
        #   homogeneous (0..n-1 are x_1..x_n): c_{ii}=1, c_{ij}=sqrt(2) (i<j)
        #   inhomogeneous (0 is 1, 1..n are x_1..x_n):
        #     c_{00}=1, c_{0i}=1, c_{ii}=1, c_{ij}=sqrt(2) (1 <= i < j <= n)
        pi = self.tbl["pair_i"]
        pj = self.tbl["pair_j"]
        if homogeneous:
            off_diag = (pi != pj)
        else:
            off_diag = (pi > 0) & (pi != pj)
        self.c_pair = torch.where(
            off_diag,
            torch.full((self.N,), math.sqrt(2.0), dtype=torch.float64, device=self.device),
            torch.ones((self.N,), dtype=torch.float64, device=self.device),
        )

        # Compute exact W = diag(M* M) in 1 forward pass, then invert IN-PLACE to self.w_inv
        # (eliminates 2.79 GB dense self.w at n=300!)
        w_buf = torch.empty((self.m,), dtype=torch.float64, device=self.device)
        r_w = (self.c_pair * self.c_pair).unsqueeze(0).contiguous()  # [1, N]
        self.ext.hom_forward(
            r_w, self.tbl["pair_off"],
            self.tbl["tri_i"], self.tbl["tri_j"], self.tbl["tri_k"],
            w_buf, self.M
        )
        self.w_mean = float(w_buf.mean().item())
        self.w_min = float(w_buf.min().item())
        self.w_max = float(w_buf.max().item())
        w_buf.reciprocal_()
        self.w_inv = w_buf

        # Sparse representation of d_gamma (eliminates 2.79 GB dense self.d_gamma at n=300!)
        self.d_gamma_idx, self.d_gamma_val = self._build_d_gamma_sparse()

        # Precompute Jacobi preconditioner and u_0 for Sphere Ideal elimination if inhomogeneous
        if not homogeneous:
            self.h_sph_diag = self._compute_hsph_diag(weighted=True)
            self.h_sph_diag_unw = self._compute_hsph_diag(weighted=False)
            # For inhomogeneous sphere, d_gamma = e_0, and (S_sph(alpha * e_0))[beta] = -alpha if beta==0 else 0
            rhs_u0 = torch.zeros((self.N,), dtype=torch.float64, device=self.device)
            rhs_u0[0] = -float(self.w_inv[0].item())
            buf_init = torch.empty((self.m,), dtype=torch.float64, device=self.device)
            self.u0_w, self.u0_cg_iters = self.solve_hsph(rhs_u0, weighted=True, tol=1e-13, buf_m=buf_init)
            rhs_u0_unw = torch.zeros((self.N,), dtype=torch.float64, device=self.device)
            rhs_u0_unw[0] = -1.0
            self.u0_unw, _ = self.solve_hsph(rhs_u0_unw, weighted=False, tol=1e-13, buf_m=buf_init)
            del buf_init
            self.gamma_denom_w = float(
                float(self.w_inv[0].item()) - torch.dot(rhs_u0, self.u0_w).item()
            )
            self.gamma_denom_unw = float(
                1.0 - torch.dot(rhs_u0_unw, self.u0_unw).item()
            )
        else:
            self.gamma_denom_w = float(
                (self.w_inv[self.d_gamma_idx] * self.d_gamma_val * self.d_gamma_val).sum().item()
            )
            self.gamma_denom_unw = float((self.d_gamma_val * self.d_gamma_val).sum().item())

    @property
    def w(self) -> torch.Tensor:
        """Lazy dense W = 1 / w_inv (only for legacy callers; solver never materializes this)."""
        return 1.0 / self.w_inv

    @property
    def d_gamma(self) -> torch.Tensor:
        """Lazy dense d_gamma (only for legacy callers; solver uses sparse dot_d_gamma/add_d_gamma_)."""
        d = torch.zeros((self.m,), dtype=torch.float64, device=self.device)
        d[self.d_gamma_idx] = self.d_gamma_val
        return d

    def _build_d_gamma_sparse(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.homogeneous:
            return (
                torch.tensor([0], dtype=torch.long, device=self.device),
                torch.tensor([1.0], dtype=torch.float64, device=self.device),
            )
        pair_off_np = self.tbl["pair_off"].cpu().numpy()
        idxs_1 = [idx4_host(i, i, i, i, self.M, pair_off_np) for i in range(self.M)]
        idxs_2 = [
            idx4_host(i, i, j, j, self.M, pair_off_np)
            for i in range(self.M) for j in range(i + 1, self.M)
        ]
        idx_all = idxs_1 + idxs_2
        val_all = [1.0] * len(idxs_1) + [2.0] * len(idxs_2)
        return (
            torch.tensor(idx_all, dtype=torch.long, device=self.device),
            torch.tensor(val_all, dtype=torch.float64, device=self.device),
        )

    def dot_d_gamma(self, vec: torch.Tensor) -> float:
        if not self.homogeneous:
            return float(vec[0].item())
        return float(torch.dot(vec[self.d_gamma_idx], self.d_gamma_val).item())

    def add_d_gamma_(self, vec: torch.Tensor, alpha: float) -> torch.Tensor:
        if alpha == 0.0:
            return vec
        if not self.homogeneous:
            vec[0].add_(alpha)
        else:
            vec.index_add_(0, self.d_gamma_idx, self.d_gamma_val, alpha=alpha)
        return vec

    def mul_w_inv(self, src: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            return src * self.w_inv
        torch.mul(src, self.w_inv, out=out)
        return out

    def mul_sqrt_w_(self, vec: torch.Tensor, chunk: int = 16_000_000) -> torch.Tensor:
        """In-place multiply vec by sqrt(W) = 1 / sqrt(w_inv) in chunks (<= 128 MB scratch)."""
        for s in range(0, self.m, chunk):
            e = min(self.m, s + chunk)
            vec[s:e].div_(torch.sqrt(self.w_inv[s:e]))
        return vec

    def w_inv_dot(self, a: torch.Tensor, b: torch.Tensor, chunk: int = 16_000_000) -> float:
        """Compute <a, W^-1 b> in chunks with <= 128 MB peak scratch (zero O(m) temp allocation!)."""
        total = 0.0
        for s in range(0, self.m, chunk):
            e = min(self.m, s + chunk)
            total += float((a[s:e] * b[s:e] * self.w_inv[s:e]).sum().item())
        return total

    def kernel_res_fro(self, m_LL: torch.Tensor, w_bar: torch.Tensor, chunk: int = 16_000_000) -> float:
        """Compute ||W^-1/2 (m_LL - W w_bar)||_2 in chunks with zero O(m) temporary allocation."""
        total = 0.0
        for s in range(0, self.m, chunk):
            e = min(self.m, s + chunk)
            wi = self.w_inv[s:e]
            diff = m_LL[s:e] - w_bar[s:e] / wi
            total += float((wi * diff * diff).sum().item())
        return math.sqrt(max(0.0, total))

    def _compute_hsph_diag(self, weighted: bool = True, unweighted: bool = False) -> torch.Tensor:
        if unweighted:
            weighted = False
        if not weighted:
            return torch.full((self.N,), float(self.n + 1), dtype=torch.float64, device=self.device)
        # Exact diagonal of S_sph W^-1 S_sph^T:
        # (H)_{beta, beta} = w_inv[0,0,i,j] + sum_{t=1}^n w_inv[sort(t,t,i,j)]
        # Since S_sph(z)_beta = sum_{t=1}^n z[sort(t,t,i,j)] - z[0,0,i,j], add back 2 * z[0,0,i,j]!
        diag = self.S_sph(self.w_inv)
        diag = diag + 2.0 * self.w_inv[: self.N]
        return diag

    def M_star(self, R: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute u = M*(R R^T) where R has shape [r, N] (SoA layout)."""
        if out is None:
            out = torch.empty((self.m,), dtype=torch.float64, device=self.device)
        R_tilde = (R * self.c_pair.unsqueeze(0)).contiguous()
        self.ext.hom_forward(
            R_tilde, self.tbl["pair_off"],
            self.tbl["tri_i"], self.tbl["tri_j"], self.tbl["tri_k"],
            out, self.M
        )
        return out

    def M_adj(
        self, y: torch.Tensor, R: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        mode: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute G = M(y) R where R, G have shape [r, N] (SoA layout)."""
        use_mode = self.adjoint_mode if mode is None else mode
        if out is None:
            out = torch.empty_like(R)
        R_tilde = (R * self.c_pair.unsqueeze(0)).contiguous()
        if use_mode == "1pass":
            self.ext.hom_adjoint_1pass(
                y, R_tilde, self.tbl["pair_off"],
                self.tbl["pair_i"], self.tbl["pair_j"],
                out, self.M
            )
        elif use_mode == "gather":
            self.ext.hom_adjoint_gather(
                y, R_tilde, self.tbl["pair_off"],
                self.tbl["pair_i"], self.tbl["pair_j"],
                self.tbl["tile_p"], self.tbl["tile_q0"],
                out, self.M
            )
        elif use_mode == "hybrid":
            self.ext.hom_adjoint_hybrid(
                y, R_tilde, self.tbl["pair_off"],
                self.tbl["pair_i"], self.tbl["pair_j"],
                self.tbl["tile_p"], self.tbl["tile_q0"],
                out, self.M
            )
        elif use_mode == "naive":
            self.ext.hom_adjoint_naive_atomic(
                y, R_tilde, self.tbl["pair_off"],
                self.tbl["tri_i"], self.tbl["tri_j"], self.tbl["tri_k"],
                out, self.M
            )
        else:
            raise ValueError(f"Unknown adjoint_mode: {use_mode}")
        out.mul_(self.c_pair.unsqueeze(0))
        return out

    def S_sph(self, z: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        assert not self.homogeneous
        if out is None:
            out = torch.empty((self.N,), dtype=torch.float64, device=self.device)
        self.ext.sphere_ideal_S(
            z, self.tbl["pair_off"], self.tbl["pair_i"], self.tbl["pair_j"], out, self.M
        )
        return out

    def S_sph_T(self, lam: torch.Tensor, out: Optional[torch.Tensor] = None, add: bool = False) -> torch.Tensor:
        assert not self.homogeneous
        if out is None:
            out = torch.zeros((self.m,), dtype=torch.float64, device=self.device)
        elif not add:
            out.zero_()
        self.ext.sphere_ideal_ST(
            lam, self.tbl["pair_off"], self.tbl["pair_i"], self.tbl["pair_j"], out, self.M
        )
        return out

    def apply_hsph(self, v: torch.Tensor, weighted: bool = True, buf_m: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply H_sph v = S_sph (W^-1 or I) S_sph^T v."""
        tmp = self.S_sph_T(v, out=buf_m, add=False)
        if weighted:
            tmp.mul_(self.w_inv)
        return self.S_sph(tmp)

    def solve_hsph(
        self, rhs: torch.Tensor, weighted: bool = True,
        tol: float = 1e-12, max_iters: int = 50,
        x0: Optional[torch.Tensor] = None,
        buf_m: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Matrix-free Jacobi-preconditioned CG for (S_sph W^-1 S_sph^T) x = rhs."""
        if buf_m is None:
            buf_m = torch.empty((self.m,), dtype=torch.float64, device=self.device)
        diag_inv = 1.0 / (self.h_sph_diag if weighted else self.h_sph_diag_unw)
        x = torch.zeros_like(rhs) if x0 is None else x0.clone()
        r = rhs - self.apply_hsph(x, weighted=weighted, buf_m=buf_m) if x0 is not None else rhs.clone()
        rhs_norm = float(torch.linalg.norm(rhs).item())
        if rhs_norm < 1e-30:
            return x, 0
        z = diag_inv * r
        p = z.clone()
        rz = float(torch.dot(r, z).item())
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            Ap = self.apply_hsph(p, weighted=weighted, buf_m=buf_m)
            pAp = float(torch.dot(p, Ap).item())
            if pAp <= 1e-30:
                break
            alpha = rz / pAp
            x.add_(p, alpha=alpha)
            r.add_(Ap, alpha=-alpha)
            if float(torch.linalg.norm(r).item()) <= tol * rhs_norm:
                break
            z = diag_inv * r
            rz_new = float(torch.dot(r, z).item())
            p.mul_(rz_new / rz).add_(z)
            rz = rz_new
        return x, iters

    def gershgorin_norm(self, z: torch.Tensor) -> float:
        """Compute ||M(z)||_inf = max_a sum_b |M(z)_{ab}| in ONE r=1 adjoint pass."""
        ones = torch.ones((1, self.N), dtype=torch.float64, device=self.device)
        row_sums = self.M_adj(z.abs(), ones, mode="gather")
        return float(row_sums.max().item())

    def eval_basis(self, X: torch.Tensor) -> torch.Tensor:
        """Evaluate Bombieri basis v(x) for batch X of shape [B, n] -> [B, N]."""
        B = X.shape[0]
        if self.homogeneous:
            XH = X
        else:
            XH = torch.cat([torch.ones((B, 1), dtype=torch.float64, device=X.device), X], dim=1)
        pi = self.tbl["pair_i"].long()
        pj = self.tbl["pair_j"].long()
        V = XH[:, pi] * XH[:, pj] * self.c_pair.unsqueeze(0)
        return V

    def eval_poly(self, p: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Evaluate p(x) for batch X [B, n] via p_val = <p, M*(v(x) v(x)^T) / ...> — NO!
        Direct evaluation: p(x) = sum_alpha p_alpha x^alpha.
        For small n or validation, note that for any x, M*(v(x) v(x)^T) has
        (M*(v v^T))_alpha = w_alpha? No: v(x)^T Q v(x) = <M*(Q), coeff_vector(x)>
        Wait: for any vector x, the monomial vector m(x)_alpha = x^alpha satisfies:
        v(x)^T M(p) v(x) = <p, M*(v(x) v(x)^T)>!
        Wait: M*(v(x) v(x)^T)_alpha = sum_{(a,b)->alpha} c_a c_b v_a(x) v_b(x) = w_alpha x^alpha!
        THEREFORE: p(x) = <p * w_inv, M*(v(x) v(x)^T)> = v(x)^T M(W^-1 p) v(x)!!
        """
        V = self.eval_basis(X)  # [B, N]
        # v(x)^T M(W^-1 p) v(x) = sum_a V[b, a] * (M(W^-1 p) V^T)[b, a]
        MV = self.M_adj(self.w_inv * p, V, mode="gather")  # [B, N]
        return (V * MV).sum(dim=1)


# =============================================================================
# 2. BQPOperator: Exact Square-Free Quotient (x_i^2 = 1) on {-1, 1}^n
#    Supports both Scaled Hypercube Bombieri Basis (tau = 3 - 1/n)
#    and Unscaled Quotient Basis (tau = N) for Veto-1a isolation!
# =============================================================================

class BQPOperator:
    def __init__(
        self,
        n: int,
        scaled: bool = True,
        norm_coords: bool = True,
        adjoint_mode: str = "1pass",
        device: str | torch.device = "cuda",
    ):
        """Square-free BQP quotient operator (x_i^2 = 1) on {-1, 1}^n.
        When scaled=True and norm_coords=True (P0-3 patch), monomials are stored in
        normalized coordinates x_tilde^alpha = n^{-|alpha|/2} x^alpha so that
        w_d in [1, 24] (kappa(W) ~ 24, eliminating the artificial 3.4e8 strawman for Veto-1a!).
        """
        self.n = n
        self.scaled = scaled
        self.norm_coords = norm_coords and scaled
        self.adjoint_mode = adjoint_mode
        self.device = torch.device(device)
        self.ext = get_trisos_ext()
        self.tbl = build_strict_tables(n, self.device)
        self.N2: int = self.tbl["N2"]
        self.N: int = 1 + n + self.N2
        self.m0 = 1
        self.m1 = n
        self.m2 = self.N2
        self.m3 = self.tbl["m3"]
        self.m4 = self.tbl["m4"]
        self.m = self.m0 + self.m1 + self.m2 + self.m3 + self.m4

        # Offsets in flat vector u of length m
        self.off0 = 0
        self.off1 = 1
        self.off2 = 1 + n
        self.off3 = 1 + n + self.N2
        self.off4 = 1 + n + self.N2 + self.m3

        if scaled:
            self.c0 = 1.0
            self.c1 = 1.0 / math.sqrt(float(n))
            self.c2 = math.sqrt(2.0) / float(n)
            self.tau = 3.0 - 1.0 / float(n)
        else:
            self.c0 = 1.0
            self.c1 = 1.0
            self.c2 = 1.0
            self.tau = float(self.N)

        # Degree-block output coordinate scaling s_d:
        # In normalized coordinates x_tilde^alpha = n^{-d/2} x^alpha, a coefficient p_raw
        # in raw x^alpha corresponds to p_norm = n^{d/2} * p_raw, and M*_norm = D M*_raw with D_d = n^{d/2}.
        if self.norm_coords:
            self.d_scales = (1.0, math.sqrt(float(n)), float(n), float(n) ** 1.5, float(n) ** 2)
        else:
            self.d_scales = (1.0, 1.0, 1.0, 1.0, 1.0)

        self.c_vec = torch.empty((self.N,), dtype=torch.float64, device=self.device)
        self.c_vec[0] = self.c0
        self.c_vec[1 : 1 + n] = self.c1
        self.c_vec[1 + n :] = self.c2

        # Exact diagonal W = M* M per degree block (including d_scales^2)
        s0, s1, s2, s3, s4 = self.d_scales
        w0 = (s0**2) * (self.c0**4 + n * (self.c1**4) + self.N2 * (self.c2**4))
        w1 = (s1**2) * (2.0 * (self.c0 * self.c1) ** 2 + 2.0 * (n - 1) * (self.c1 * self.c2) ** 2)
        w2 = (s2**2) * (
            2.0 * (self.c0 * self.c2) ** 2
            + 2.0 * (self.c1**4)
            + 2.0 * max(0, n - 2) * (self.c2**4)
        )
        w3 = (s3**2) * (6.0 * (self.c1 * self.c2) ** 2)
        w4 = (s4**2) * (6.0 * (self.c2**4))

        self.w_blocks = (w0, w1, w2, w3, w4)
        self.w_inv_blocks = (1.0 / w0, 1.0 / w1, 1.0 / w2, 1.0 / w3, 1.0 / w4)
        self.w_mean = float(
            (self.m0 * w0 + self.m1 * w1 + self.m2 * w2 + self.m3 * w3 + self.m4 * w4) / max(1, self.m)
        )
        self.w_min = float(min(self.w_blocks))
        self.w_max = float(max(self.w_blocks))
        self.gamma_denom_w = float(1.0 / w0)
        self.gamma_denom_unw = 1.0

        self.sp_i_long = self.tbl["spair_i"].long()
        self.sp_j_long = self.tbl["spair_j"].long()

    @property
    def w(self) -> torch.Tensor:
        w0, w1, w2, w3, w4 = self.w_blocks
        out = torch.empty((self.m,), dtype=torch.float64, device=self.device)
        out[self.off0 : self.off1] = w0
        out[self.off1 : self.off2] = w1
        out[self.off2 : self.off3] = w2
        out[self.off3 : self.off4] = w3
        out[self.off4 :] = w4
        return out

    @property
    def w_inv(self) -> torch.Tensor:
        i0, i1, i2, i3, i4 = self.w_inv_blocks
        out = torch.empty((self.m,), dtype=torch.float64, device=self.device)
        out[self.off0 : self.off1] = i0
        out[self.off1 : self.off2] = i1
        out[self.off2 : self.off3] = i2
        out[self.off3 : self.off4] = i3
        out[self.off4 :] = i4
        return out

    @property
    def d_gamma(self) -> torch.Tensor:
        d = torch.zeros((self.m,), dtype=torch.float64, device=self.device)
        d[0] = 1.0
        return d

    def dot_d_gamma(self, vec: torch.Tensor) -> float:
        return float(vec[0].item())

    def add_d_gamma_(self, vec: torch.Tensor, alpha: float) -> torch.Tensor:
        if alpha != 0.0:
            vec[0].add_(alpha)
        return vec

    def mul_w_inv(self, src: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply diagonal W^-1 per degree block (zero O(m) w_inv storage!)."""
        if out is None:
            out = torch.empty_like(src)
        i0, i1, i2, i3, i4 = self.w_inv_blocks
        torch.mul(src[self.off0 : self.off1], i0, out=out[self.off0 : self.off1])
        torch.mul(src[self.off1 : self.off2], i1, out=out[self.off1 : self.off2])
        torch.mul(src[self.off2 : self.off3], i2, out=out[self.off2 : self.off3])
        if self.m3 > 0:
            torch.mul(src[self.off3 : self.off4], i3, out=out[self.off3 : self.off4])
        if self.m4 > 0:
            torch.mul(src[self.off4 :], i4, out=out[self.off4 :])
        return out

    def w_inv_dot(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """Compute <a, W^-1 b> using block-constant w_inv with ZERO O(m) temporary allocation."""
        i0, i1, i2, i3, i4 = self.w_inv_blocks
        tot = (
            i0 * float(torch.dot(a[self.off0 : self.off1], b[self.off0 : self.off1]).item())
            + i1 * float(torch.dot(a[self.off1 : self.off2], b[self.off1 : self.off2]).item())
            + i2 * float(torch.dot(a[self.off2 : self.off3], b[self.off2 : self.off3]).item())
        )
        if self.m3 > 0:
            tot += i3 * float(torch.dot(a[self.off3 : self.off4], b[self.off3 : self.off4]).item())
        if self.m4 > 0:
            tot += i4 * float(torch.dot(a[self.off4 :], b[self.off4 :]).item())
        return tot

    def kernel_res_fro(self, m_LL: torch.Tensor, w_bar: torch.Tensor, chunk: int = 16_000_000) -> float:
        """Compute ||W^-1/2 (m_LL - W w_bar)||_2 per degree block with <= 128 MB scratch."""
        w0, w1, w2, w3, w4 = self.w_blocks
        i0, i1, i2, i3, i4 = self.w_inv_blocks
        slices = [
            (self.off0, self.off1, w0, i0),
            (self.off1, self.off2, w1, i1),
            (self.off2, self.off3, w2, i2),
            (self.off3, self.off4, w3, i3),
            (self.off4, self.m, w4, i4),
        ]
        tot = 0.0
        for a0, a1, wk, ik in slices:
            for s in range(a0, a1, chunk):
                e = min(a1, s + chunk)
                if e <= s:
                    continue
                diff = m_LL[s:e] - wk * w_bar[s:e]
                tot += ik * float(torch.dot(diff, diff).item())
        return math.sqrt(max(0.0, tot))

    def raw_poly_to_coords(self, p_raw: torch.Tensor) -> torch.Tensor:
        """Convert polynomial coefficients from raw x^alpha to operator's internal coordinates."""
        if not self.norm_coords:
            return p_raw.clone()
        p = p_raw.clone()
        s0, s1, s2, s3, s4 = self.d_scales
        p[self.off0 : self.off1].mul_(s0)
        p[self.off1 : self.off2].mul_(s1)
        p[self.off2 : self.off3].mul_(s2)
        p[self.off3 : self.off4].mul_(s3)
        p[self.off4 :].mul_(s4)
        return p

    def _split_R_tilde(self, R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        R0 = (R[:, :1] * self.c0).contiguous()                     # [r, 1]
        R1 = (R[:, 1 : 1 + self.n] * self.c1).contiguous()         # [r, n]
        R2 = (R[:, 1 + self.n :] * self.c2).contiguous()           # [r, N2]
        return R0, R1, R2

    def M_star(self, R: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute u = M_BQP*(R R^T) where R has shape [r, N]."""
        r = R.shape[0]
        if out is None:
            out = torch.empty((self.m,), dtype=torch.float64, device=self.device)
        R0, R1, R2 = self._split_R_tilde(R)

        # Degree 0: ||R_tilde||_F^2
        out[0] = (R0 * R0).sum() + (R1 * R1).sum() + (R2 * R2).sum()

        # Build symmetric [r, n, n] tensor A from R2 for fast O(n^3 r) deg-1 & deg-2 contractions
        A = torch.zeros((r, self.n, self.n), dtype=torch.float64, device=self.device)
        A[:, self.sp_i_long, self.sp_j_long] = R2
        A[:, self.sp_j_long, self.sp_i_long] = R2

        # Degree 1: 2 <R0, R1_i> + 2 sum_{k!=i} <R1_k, A_{ik}>
        # sum_{k!=i} R1[c, k] * A[c, i, k] = einsum('ck,cik->i', R1, A)
        u1 = 2.0 * (R0 * R1).sum(dim=0) + 2.0 * torch.einsum("ck,cik->i", R1, A)
        out[self.off1 : self.off2] = u1

        # Degree 2: 2 <R0, R2_{ij}> + 2 <R1_i, R1_j> + 2 sum_{k!=i,j} <A_{ik}, A_{jk}>
        # sum_c (A_c @ A_c^T)_{ij} (since A_{ii}=0, k=i and k=j contribute 0!)
        AA = torch.bmm(A, A).sum(dim=0)  # [n, n]
        R1R1 = R1.t() @ R1               # [n, n]
        u2 = (
            2.0 * (R0 * R2).sum(dim=0)
            + 2.0 * R1R1[self.sp_i_long, self.sp_j_long]
            + 2.0 * AA[self.sp_i_long, self.sp_j_long]
        )
        out[self.off2 : self.off3] = u2

        # Degree 3: CUDA kernel
        if self.m3 > 0:
            self.ext.bqp3_forward(
                R1, R2, self.tbl["s3_off"],
                self.tbl["spair_i"], self.tbl["spair_j"],
                out[self.off3 : self.off4], self.n
            )

        # Degree 4: 3-split CUDA kernel
        if self.m4 > 0:
            self.ext.bqp4_forward(
                R2, self.tbl["spair_off"],
                self.tbl["tri_i"], self.tbl["tri_j"], self.tbl["tri_k"],
                out[self.off4 :], self.n
            )

        if self.norm_coords:
            s0, s1, s2, s3, s4 = self.d_scales
            out[self.off0 : self.off1].mul_(s0)
            out[self.off1 : self.off2].mul_(s1)
            out[self.off2 : self.off3].mul_(s2)
            out[self.off3 : self.off4].mul_(s3)
            out[self.off4 :].mul_(s4)
        return out

    def M_adj(
        self, y: torch.Tensor, R: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        mode: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute G = M_BQP(y) R where R, G have shape [r, N]."""
        r = R.shape[0]
        use_mode = self.adjoint_mode if mode is None else mode
        if out is None:
            out = torch.empty_like(R)
        R0, R1, R2 = self._split_R_tilde(R)

        s0, s1, s2, s3, s4 = self.d_scales
        y0 = y[0] * s0
        y1 = y[self.off1 : self.off2] * s1
        y2 = y[self.off2 : self.off3] * s2
        y3 = y[self.off3 : self.off4] * s3
        y4 = y[self.off4 :] * s4

        # Degree-4 adjoint
        G2 = torch.zeros((r, self.N2), dtype=torch.float64, device=self.device)
        if self.m4 > 0:
            if use_mode == "1pass":
                self.ext.bqp4_adjoint_1pass(
                    y4, R2, self.tbl["spair_off"],
                    self.tbl["spair_i"], self.tbl["spair_j"],
                    G2, self.n
                )
            else:
                self.ext.bqp4_adjoint_gather(
                    y4, R2, self.tbl["spair_off"],
                    self.tbl["spair_i"], self.tbl["spair_j"],
                    self.tbl["tile_p"], self.tbl["tile_q0"],
                    G2, self.n
                )

        G0 = y0 * R0 + (R1 * y1.unsqueeze(0)).sum(dim=1, keepdim=True) + (R2 * y2.unsqueeze(0)).sum(dim=1, keepdim=True)
        G1 = y0 * R1 + R0 * y1.unsqueeze(0)

        # Degree-1 coupling between R1 and R2: <y1, 2 sum_{k!=i} R1_k R2_{ik}>
        # d/dR1[c, k] += sum_{i!=k} y1[i] * A[c, i, k]
        # d/dR2[c, (i,j)] += y1[i] * R1[c, j] + y1[j] * R1[c, i]
        A = torch.zeros((r, self.n, self.n), dtype=torch.float64, device=self.device)
        A[:, self.sp_i_long, self.sp_j_long] = R2
        A[:, self.sp_j_long, self.sp_i_long] = R2
        G1.add_(torch.einsum("i,cik->ck", y1, A))
        G2.add_(R1[:, self.sp_j_long] * y1[self.sp_i_long].unsqueeze(0))
        G2.add_(R1[:, self.sp_i_long] * y1[self.sp_j_long].unsqueeze(0))

        # Degree-2 coupling:
        # 2 <R0, R2_{ij}> y2_{ij} -> G2 += R0 * y2
        G2.add_(R0 * y2.unsqueeze(0))
        # Build symmetric Y2 [n, n]
        Y2 = torch.zeros((self.n, self.n), dtype=torch.float64, device=self.device)
        Y2[self.sp_i_long, self.sp_j_long] = y2
        Y2[self.sp_j_long, self.sp_i_long] = y2
        # 2 <R1_i, R1_j> y2_{ij} -> G1 += R1 @ Y2
        G1.add_(R1 @ Y2)
        # 2 sum_{k} A_{ik} A_{jk} y2_{ij} -> d/dA[c] = Y2 @ A[c] + A[c] @ Y2,
        # and since A is symmetric and each (i<j) appears twice in A:
        # d/dR2[c, (i,j)] = (Y2 @ A[c])_{ij} + (Y2 @ A[c])_{ji}
        # Note: <y2, 2 AA_{i<j}> = <Y2, AA> = tr(Y2 A^2), so grad wrt symmetric A is Y2 A + A Y2,
        # and since A_{ij} = A_{ji} = R2_{ij}, grad wrt R2_{ij} is (Y2 A + A Y2)_{ij} = (Y2 A)_{ij} + (Y2 A)_{ji}!
        # Wait: check factor of 2!
        # L = sum_{i<j} y2_{ij} * 2 sum_k A_{ik} A_{jk} = sum_{i,j} Y2_{ij} sum_k A_{ik} A_{jk} = tr(Y2 A^2).
        # dL/dA_{pq} = 2 * (Y2 A + A Y2)_{pq}? NO: d/dA tr(Y2 A^2) = Y2 A + A Y2 (for general A),
        # and since R2_{ij} sets BOTH A_{ij} and A_{ji}, dL/dR2_{ij} = (Y2 A + A Y2)_{ij} + (Y2 A + A Y2)_{ji} = 2 * ((Y2 A)_{ij} + (Y2 A)_{ji})!
        # Wait: we want M(y) R (WITHOUT the factor of 2 from d/dR of R R^T)!
        # Let's check: M*(R R^T) has coeff 2 for (i<j), so <y, M*(R R^T)> = 2 sum_{i<j} y2_{ij} sum_k A_{ik} A_{jk} = tr(Y2 A^2).
        # Meanwhile <R, M(y) R> = <y, M*(R R^T)> = tr(Y2 A^2), and since M(y) is symmetric bilinear in R:
        # (M(y) R)_{ij} = 0.5 * d/dR_{ij} <R, M(y) R> = 0.5 * 2 * ((Y2 A)_{ij} + (Y2 A)_{ji}) = (Y2 A)_{ij} + (Y2 A)_{ji}!
        YA = torch.matmul(Y2.unsqueeze(0), A)  # [r, n, n]
        G2.add_(YA[:, self.sp_i_long, self.sp_j_long] + YA[:, self.sp_j_long, self.sp_i_long])
        G2.add_(y0 * R2)

        # Degree-3 adjoint: CUDA kernel (adds into G1, G2)
        if self.m3 > 0:
            self.ext.bqp3_adjoint(
                y3, R1, R2, self.tbl["s3_off"],
                self.tbl["spair_i"], self.tbl["spair_j"],
                G1, G2, self.n
            )

        # Post-scale by c_vec
        out[:, :1] = G0 * self.c0
        out[:, 1 : 1 + self.n] = G1 * self.c1
        out[:, 1 + self.n :] = G2 * self.c2
        return out

    def gershgorin_norm(self, z: torch.Tensor) -> float:
        ones = torch.ones((1, self.N), dtype=torch.float64, device=self.device)
        row_sums = self.M_adj(z.abs(), ones)
        return float(row_sums.max().item())

    def eval_basis(self, X: torch.Tensor) -> torch.Tensor:
        """Evaluate v_BQP(x) for X in {-1, 1}^{B x n} -> [B, N]."""
        B = X.shape[0]
        V0 = torch.full((B, 1), self.c0, dtype=torch.float64, device=X.device)
        V1 = X * self.c1
        V2 = (X[:, self.sp_i_long] * X[:, self.sp_j_long]) * self.c2
        return torch.cat([V0, V1, V2], dim=1)

    def eval_poly(self, p: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        V = self.eval_basis(X)
        MV = self.M_adj(self.mul_w_inv(p), V)
        return (V * MV).sum(dim=1)


# =============================================================================
# 3. Full-Reorthogonalized Block-Lanczos (Native FP64, Matrix-Free)
# =============================================================================

def block_lanczos_min_eig(
    matvec_fn,
    N: int,
    device: torch.device,
    block_size: int = 4,
    max_steps: int = 30,
    tol: float = 1e-10,
    seed: int = 12345,
) -> Dict[str, object]:
    """Full-reorthogonalized Block-Lanczos for algebraic minimum eigenvalue of symmetric operator A.
    matvec_fn(V) takes V of shape [b, N] and returns A V of shape [b, N].
    Returns min_eig, min_vec [N], ritz_residual, steps, matvecs.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    b = min(block_size, N)
    Q0 = torch.randn((b, N), dtype=torch.float64, device=device, generator=gen)
    # Orthonormalize rows of Q0 via thin QR on Q0^T [N, b]
    Q_cur, _ = torch.linalg.qr(Q0.t(), mode="reduced")  # [N, b]
    Q_cur = Q_cur.t().contiguous()  # [b, N]

    Q_list = [Q_cur]
    A_blocks = []
    B_blocks = []
    matvecs = 0
    best_eig = float("inf")
    best_vec = None
    best_res = float("inf")
    steps_done = 0

    for step in range(max_steps):
        steps_done = step + 1
        W = matvec_fn(Q_cur)  # [b, N]
        matvecs += b

        # Alpha_k = Q_cur @ W^T [b, b]
        Alpha = Q_cur @ W.t()
        Alpha = 0.5 * (Alpha + Alpha.t())
        A_blocks.append(Alpha)

        # Full double Gram-Schmidt reorthogonalization against ALL previous Q_list
        for _ in range(2):
            for Q_prev in Q_list:
                proj = Q_prev @ W.t()  # [b, b]
                W = W - proj.t() @ Q_prev

        # Build block tridiagonal T of size (k*b, k*b)
        k = len(A_blocks)
        dim = k * b
        T = torch.zeros((dim, dim), dtype=torch.float64, device=device)
        for idx, Al in enumerate(A_blocks):
            T[idx * b : (idx + 1) * b, idx * b : (idx + 1) * b] = Al
        for idx, Be in enumerate(B_blocks):
            T[(idx + 1) * b : (idx + 2) * b, idx * b : (idx + 1) * b] = Be
            T[idx * b : (idx + 1) * b, (idx + 1) * b : (idx + 2) * b] = Be.t()

        evals, evecs = torch.linalg.eigh(T)
        lam0 = float(evals[0].item())
        y0 = evecs[:, 0]  # [dim]

        # QR of W^T to get Beta_k and Q_{k+1}
        Q_next_T, R_next = torch.linalg.qr(W.t(), mode="reduced")  # [N, b], [b, b]
        # Ritz residual norm: ||R_next @ y0[-b:]||_2
        res_norm = float(torch.linalg.norm(R_next @ y0[-b:]).item())

        best_eig = lam0
        best_res = res_norm
        # Reconstruct Ritz vector when converged or at final step
        if res_norm <= tol * max(1.0, abs(lam0)) or dim >= N or step == max_steps - 1:
            v = torch.zeros((N,), dtype=torch.float64, device=device)
            for idx, Q_i in enumerate(Q_list):
                v.add_(y0[idx * b : (idx + 1) * b] @ Q_i)
            v_norm = float(torch.linalg.norm(v).item())
            if v_norm > 0:
                v.div_(v_norm)
            best_vec = v
            break

        # Check rank deficiency of W
        if float(torch.linalg.norm(R_next).item()) < 1e-14:
            v = torch.zeros((N,), dtype=torch.float64, device=device)
            for idx, Q_i in enumerate(Q_list):
                v.add_(y0[idx * b : (idx + 1) * b] @ Q_i)
            v.div_(torch.linalg.norm(v).clamp_min(1e-30))
            best_vec = v
            best_res = 0.0
            break

        B_blocks.append(R_next)
        Q_cur = Q_next_T.t().contiguous()
        Q_list.append(Q_cur)

    # Exact explicit residual check on best_vec: ||A v - lam v||_2
    Av = matvec_fn(best_vec.unsqueeze(0)).squeeze(0)
    matvecs += 1
    rayleigh = float(torch.dot(best_vec, Av).item())
    explicit_res = float(torch.linalg.norm(Av - rayleigh * best_vec).item())

    return {
        "min_eig": rayleigh,
        "min_vec": best_vec,
        "ritz_residual": best_res,
        "explicit_residual": explicit_res,
        "steps": steps_done,
        "matvecs": matvecs,
    }


# =============================================================================
# 4. Dual-Tier Native FP64 Bombieri Certification (Theorem 2)
# =============================================================================

def certify_dual_tier(
    op,
    R: torch.Tensor,
    gamma: float,
    p: torch.Tensor,
    lam: Optional[torch.Tensor] = None,
    lanczos_steps: int = 30,
    lanczos_block: int = 4,
) -> Dict[str, float]:
    """Compute both Tier-A (100% deterministic, zero Lanczos) and
    Tier-B (full-reorthogonalized Block-Lanczos spectral) global lower bounds
    with explicit Higham FP64 backward rounding error delta_fp64.
    """
    t0 = time.perf_counter()
    r = R.shape[0]
    u_mach = float(np.finfo(np.float64).eps) * 0.5  # 2^-53 ~ 1.11e-16

    # Residual r_res = M*(R R^T) + gamma d_gamma + S^T lam - p
    m_star = op.M_star(R)
    r_res = m_star + gamma * op.d_gamma - p
    if lam is not None:
        op.S_sph_T(lam, out=r_res, add=True)

    # Rigorous Higham IEEE-754 FP64 backward error bound per monomial entry:
    # |fl(M*(RR^T)) - M*(RR^T)| <= gamma_{r+2} * M*(|R||R|^T)
    gamma_r = ((r + 2) * u_mach) / (1.0 - (r + 2) * u_mach)
    abs_m_star = op.M_star(R.abs())
    err_entry = gamma_r * abs_m_star + u_mach * (p.abs() + abs(gamma) * op.d_gamma.abs())
    if lam is not None:
        gamma_s = ((op.n + 2) * u_mach) / (1.0 - (op.n + 2) * u_mach)
        abs_s = torch.zeros_like(r_res)
        op.S_sph_T(lam.abs(), out=abs_s, add=True)
        # Note S_sph_T has -1 on (0,0,i,j) and +1 elsewhere, so |S^T||lam| <= |S^T(|lam|)| + 2|lam| on first N
        abs_s.abs_()
        abs_s[: op.N].add_(2.0 * lam.abs())
        err_entry.add_(abs_s, alpha=gamma_s)

    delta_fp64 = op.tau * float(torch.sqrt((op.w_inv * err_entry * err_entry).sum()).item())

    # E = M(W^-1 r_res): ||E||_F = ||W^-1/2 r_res||_2
    z_res = op.w_inv * r_res
    norm_E_fro = float(torch.sqrt((r_res * z_res).sum().clamp_min(0.0)).item())
    norm_E_inf = op.gershgorin_norm(z_res)
    tier_a_penalty = op.tau * min(norm_E_fro, norm_E_inf)
    gamma_tier_a = gamma - tier_a_penalty - delta_fp64
    t_tier_a = time.perf_counter() - t0

    # Tier B: Full-reorthogonalized Block-Lanczos on -E = M(-W^-1 r_res)
    t1 = time.perf_counter()
    neg_z = -z_res
    lanc = block_lanczos_min_eig(
        lambda V: op.M_adj(neg_z, V),
        N=op.N,
        device=op.device,
        block_size=lanczos_block,
        max_steps=lanczos_steps,
        tol=1e-10,
    )
    lam_min_negE = lanc["min_eig"]
    # Subtract explicit residual as conservative spectral margin
    lam_min_safe = min(0.0, lam_min_negE - lanc["explicit_residual"])
    gamma_tier_b = gamma + op.tau * lam_min_safe - delta_fp64
    t_tier_b = time.perf_counter() - t1

    return {
        "gamma_raw": float(gamma),
        "gamma_tier_a": float(gamma_tier_a),
        "gamma_tier_b": float(gamma_tier_b),
        "norm_E_fro": float(norm_E_fro),
        "norm_E_inf": float(norm_E_inf),
        "tier_a_penalty": float(tier_a_penalty),
        "lam_min_negE": float(lam_min_negE),
        "lanczos_explicit_res": float(lanc["explicit_residual"]),
        "lanczos_steps": int(lanc["steps"]),
        "delta_fp64": float(delta_fp64),
        "time_tier_a_s": float(t_tier_a),
        "time_tier_b_s": float(t_tier_b),
        "r_res_l2": float(torch.linalg.norm(r_res).item()),
    }


# =============================================================================
# 5. Primal-SOS / Dual-Moment BM-ALM Solver (TriSOS + Same-Kernel Veto-1a Arms)
# =============================================================================

class TriSOSSolver:
    """Matrix-free Primal-SOS / Dual-Moment BM-ALM solver in native FP64.
    Supports:
      - precond="W_inv" (TriSOS) vs precond="unweighted" (matched-rho_eff Veto-1a)
      - sphere_elim="cg" (exact O(1)-conditioned PCG elimination) vs "penalty"
      - rank_adaptive=True (matrix-free Block-Lanczos negative-curvature escape)
    """

    def __init__(
        self,
        op,
        precond: str = "W_inv",
        rank_init: int = 8,
        rank_max: int = 64,
        rho_init: float = 1.0,
        rho_max: float = 1e6,
        lbfgs_m: int = 10,
        rank_adaptive: bool = True,
        seed: int = 42,
    ):
        self.op = op
        self.precond = precond
        self.weighted = (precond == "W_inv")
        self.rank_init = rank_init
        self.rank_max = rank_max
        self.rho_init = rho_init
        self.rho_max = rho_max
        self.lbfgs_m = lbfgs_m
        self.rank_adaptive = rank_adaptive
        self.seed = seed

    def _eval_obj_and_grad(
        self,
        R: torch.Tensor,
        p: torch.Tensor,
        y: torch.Tensor,
        rho: float,
        lam_warm: Optional[torch.Tensor] = None,
        buf_m: Optional[torch.Tensor] = None,
    ) -> Tuple[float, torch.Tensor, float, Optional[torch.Tensor], torch.Tensor]:
        """Evaluate reduced ALM objective Phi(R) = min_{gamma, lam} L_rho(R, gamma, lam; y)
        and exact Envelope-Theorem gradient grad_R Phi(R) = 2 M(y + rho W_eff r*) R.
        """
        op = self.op
        is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)
        w_eff = op.w_inv if self.weighted else None

        # s = M*(R R^T) - p
        s = op.M_star(R)
        s.sub_(p)

        # Shifted residual base: b_vec = s + (1/rho) * (W_eff^-1 y)
        # Wait! Check carefully:
        # L_rho = -gamma + <y, r> + (rho/2) <r, W_eff r>
        #       = -gamma + (rho/2) <r + (1/rho) W_eff^-1 y, W_eff (r + (1/rho) W_eff^-1 y)> - const
        # For weighted (W_eff = W^-1): W_eff^-1 y = W y.
        # For unweighted (W_eff = I): W_eff^-1 y = y.
        # Even cleaner: keep gradient directly without inverting W_eff!
        # Let g_base = y + rho * W_eff * s.
        # Optimality wrt (gamma, lam):
        #   dL/dgamma = -1 + <d_gamma, g_base + rho W_eff (gamma d_gamma + S^T lam)> = 0
        #   dL/dlam   = S (g_base + rho W_eff (gamma d_gamma + S^T lam)) = 0
        if self.weighted:
            g_base = y + rho * (op.w_inv * s)
        else:
            g_base = y + rho * s

        if is_inhom_sph:
            # S (W_eff S^T lam) = -(1/rho) S g_base - gamma (S W_eff d_gamma)
            # Let lam0 solve H_sph lam0 = -(1/rho) S g_base.
            # Then lam(gamma) = lam0 - gamma * u0.
            rhs_lam = -(1.0 / rho) * op.S_sph(g_base)
            # Warm-start PCG
            lam0, _ = op.solve_hsph(rhs_lam, weighted=self.weighted, tol=1e-12, max_iters=40, buf_m=buf_m)
            u0 = op.u0_w if self.weighted else op.u0_unw
            denom = op.gamma_denom_w if self.weighted else op.gamma_denom_unw
            # Substitute lam = lam0 - gamma * u0 into dL/dgamma = 0:
            # -1 + <d_gamma, g_base> + rho * <S W_eff d_gamma, lam0> + rho * gamma * denom = 0
            # Note <d_gamma, W_eff S^T lam0> = <S W_eff d_gamma, lam0>.
            # For sphere, d_gamma = e_0, so <d_gamma, g_base> = g_base[0]!
            # And S W_eff e_0 is exact: (S W_eff e_0)[0] = -w_eff[0] (and 0 elsewhere? Check!)
            # Wait: e_0 is index 0 = (0,0,0,0). Which beta=(i,j) maps to (0,0,0,0)?
            # ONLY beta=(0,0) via the -1 term! So (S z)[0] has -z[0], all other beta never touch (0,0,0,0)!
            # Let's compute <d_gamma, W_eff S^T lam0> explicitly via -w_eff[0] * lam0[0] (exact!)
            w0_eff = float(op.w_inv[0].item()) if self.weighted else 1.0
            dg_dot_gbase = float(g_base[0].item())
            dg_dot_S_lam0 = -w0_eff * float(lam0[0].item())
            gamma = (1.0 - dg_dot_gbase - rho * dg_dot_S_lam0) / (rho * denom)
            lam = lam0 - gamma * u0
            # Form r_res = s + gamma * d_gamma + S^T lam
            r_res = s
            r_res[0] += gamma
            op.S_sph_T(lam, out=r_res, add=True)
        else:
            lam = None
            denom = op.gamma_denom_w if self.weighted else op.gamma_denom_unw
            dg_dot_gbase = float(torch.dot(op.d_gamma, g_base).item())
            gamma = (1.0 - dg_dot_gbase) / (rho * denom)
            r_res = s
            r_res.add_(op.d_gamma, alpha=gamma)

        # Objective L_rho = -gamma + <y, r_res> + 0.5 * rho * <r_res, W_eff r_res>
        if self.weighted:
            wr = op.w_inv * r_res
            quad = float(torch.dot(r_res, wr).item())
            eff_dual = y + rho * wr
        else:
            quad = float(torch.dot(r_res, r_res).item())
            eff_dual = y + rho * r_res

        obj = -gamma + float(torch.dot(y, r_res).item()) + 0.5 * rho * quad
        grad_R = 2.0 * op.M_adj(eff_dual, R)
        return obj, grad_R, gamma, lam, r_res

    def solve(
        self,
        p: torch.Tensor,
        max_outer: int = 30,
        max_inner: int = 60,
        tol_res: float = 1e-6,
        tol_dual: float = 1e-5,
        time_budget_s: float = 300.0,
        verbose: bool = False,
    ) -> Dict[str, object]:
        t_start = time.perf_counter()
        op = self.op
        gen = torch.Generator(device=op.device)
        gen.manual_seed(self.seed)

        r = min(self.rank_init, op.N)
        p_norm = max(1.0, float(torch.linalg.norm(p).item()))
        # Initialize R with small scale matching sqrt(||p||)
        R = torch.randn((r, op.N), dtype=torch.float64, device=op.device, generator=gen)
        R.mul_(math.sqrt(p_norm / (op.N * r)) * 0.5)

        y = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
        rho = float(self.rho_init)
        buf_m = torch.empty((op.m,), dtype=torch.float64, device=op.device)

        lam = None
        gamma = 0.0
        history = []
        total_inner = 0
        total_escapes = 0
        prev_res_metric = float("inf")

        for outer in range(1, max_outer + 1):
            if time.perf_counter() - t_start > time_budget_s:
                break

            # Inner L-BFGS on R
            s_hist, y_hist, rho_hist = [], [], []
            obj, grad, gamma, lam, r_res = self._eval_obj_and_grad(R, p, y, rho, lam_warm=lam, buf_m=buf_m)
            grad_tol = max(1e-9, 1e-5 * p_norm / max(1.0, math.sqrt(rho)))

            for inner in range(1, max_inner + 1):
                total_inner += 1
                gnorm = float(torch.linalg.norm(grad).item())
                if gnorm <= grad_tol:
                    break

                # L-BFGS two-loop recursion
                q = grad.clone()
                m_hist = len(s_hist)
                alphas = [0.0] * m_hist
                for idx in range(m_hist - 1, -1, -1):
                    al = rho_hist[idx] * float((s_hist[idx] * q).sum().item())
                    alphas[idx] = al
                    q.add_(y_hist[idx], alpha=-al)
                if m_hist > 0:
                    yy = float((y_hist[-1] * y_hist[-1]).sum().item())
                    sy = float((s_hist[-1] * y_hist[-1]).sum().item())
                    h0 = sy / max(yy, 1e-30)
                else:
                    h0 = 1.0 / max(gnorm, 1.0)
                q.mul_(h0)
                for idx in range(m_hist):
                    be = rho_hist[idx] * float((y_hist[idx] * q).sum().item())
                    q.add_(s_hist[idx], alpha=(alphas[idx] - be))
                d = -q
                dg = float((d * grad).sum().item())
                if dg >= 0.0:
                    d = -grad
                    dg = -gnorm * gnorm
                    s_hist.clear()
                    y_hist.clear()
                    rho_hist.clear()

                # Armijo backtracking line search
                step = 1.0
                c1 = 1e-4
                accepted = False
                for _ls in range(15):
                    R_try = R + step * d
                    obj_try, grad_try, gamma_try, lam_try, r_res_try = self._eval_obj_and_grad(
                        R_try, p, y, rho, lam_warm=lam, buf_m=buf_m
                    )
                    if obj_try <= obj + c1 * step * dg:
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    break

                s_vec = R_try - R
                y_vec = grad_try - grad
                sy = float((s_vec * y_vec).sum().item())
                if sy > 1e-20 * float(torch.linalg.norm(s_vec).item()) * float(torch.linalg.norm(y_vec).item()):
                    if len(s_hist) >= self.lbfgs_m:
                        s_hist.pop(0)
                        y_hist.pop(0)
                        rho_hist.pop(0)
                    s_hist.append(s_vec)
                    y_hist.append(y_vec)
                    rho_hist.append(1.0 / sy)

                R = R_try
                obj, grad, gamma, lam, r_res = obj_try, grad_try, gamma_try, lam_try, r_res_try

            # ALM dual update: y <- y + rho * W_eff * r_res
            if self.weighted:
                wr = op.w_inv * r_res
                res_metric = float(torch.sqrt((r_res * wr).sum().clamp_min(0.0)).item())
                y.add_(wr, alpha=rho)
            else:
                res_metric = float(torch.sqrt((r_res * (op.w_inv * r_res)).sum().clamp_min(0.0)).item())
                y.add_(r_res, alpha=rho)

            res_l2 = float(torch.linalg.norm(r_res).item())
            elapsed = time.perf_counter() - t_start

            # Adaptive penalty update
            if res_metric > 0.5 * prev_res_metric:
                rho = min(self.rho_max, rho * 2.5)
            elif res_metric < 0.1 * prev_res_metric:
                rho = min(self.rho_max, rho * 1.2)
            prev_res_metric = res_metric

            # Negative-curvature rank-adaptive escape on dual slack Z = -M(y)
            lam_min_Z = 0.0
            if self.rank_adaptive and outer >= 2 and (outer % 2 == 0 or res_metric < tol_res * 10):
                # Dual slack in primal-SOS: stationarity requires M(y) >= 0?
                # CHECK SIGN!
                # Our Lagrangian is L(R, gamma, lam; y) = -gamma + <y, M*(RR^T) + gamma d_gamma + S^T lam - p>
                # = -gamma(1 - <y, d_gamma>) + <R, M(y) R> + <lam, S y> - <y, p>.
                # For inf_R <R, M(y) R> > -inf, the DUAL SLACK IS Z = +M(y) >= 0!!
                # CHECK: If M(y) has a negative eigenvalue v^T M(y) v < 0, then adding alpha * v to R
                # strictly decreases <R, M(y) R> and escapes the saddle!
                lanc = block_lanczos_min_eig(
                    lambda V: op.M_adj(y, V),
                    N=op.N,
                    device=op.device,
                    block_size=2,
                    max_steps=15,
                    tol=1e-5,
                    seed=self.seed + outer,
                )
                lam_min_Z = lanc["min_eig"]
                if lam_min_Z < -tol_dual * max(1.0, p_norm) and R.shape[0] < self.rank_max:
                    v = lanc["min_vec"]
                    # Optimal step alpha along v via 1D line search or small step
                    alpha_lift = math.sqrt(max(1e-10, -lam_min_Z / max(rho, 1.0))) * 0.5
                    R = torch.cat([R, (alpha_lift * v).unsqueeze(0)], dim=0).contiguous()
                    total_escapes += 1

            history.append({
                "outer": outer,
                "time_s": elapsed,
                "gamma": float(gamma),
                "norm_E_fro": float(res_metric),
                "res_l2": float(res_l2),
                "rho": float(rho),
                "rank": int(R.shape[0]),
                "lam_min_Z": float(lam_min_Z),
            })
            if verbose:
                print(
                    f"[{self.precond:10s} o={outer:02d}] t={elapsed:6.2f}s gamma={gamma:+.7f} "
                    f"||E||_F={res_metric:.3e} rho={rho:.2e} r={R.shape[0]} lminZ={lam_min_Z:+.2e}"
                )

            if res_metric <= tol_res * max(1.0, p_norm) and lam_min_Z >= -tol_dual * max(1.0, p_norm):
                break

        cert = certify_dual_tier(op, R, gamma, p, lam=lam)
        return {
            "R": R,
            "gamma": float(gamma),
            "lam": lam,
            "y": y,
            "cert": cert,
            "history": history,
            "total_time_s": float(time.perf_counter() - t_start),
            "total_outer": len(history),
            "total_inner": total_inner,
            "final_rank": int(R.shape[0]),
            "total_escapes": total_escapes,
        }


# =============================================================================
# 6. P1-4 Unfolding Spectral Bound (10ms Baseline for Family 1 4-Tensors)
# =============================================================================

def unfolding_spectral_bound(
    op, p: torch.Tensor, lanczos_steps: int = 35, lanczos_block: int = 4,
    buf_z: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute the canonical symmetric-unfolding spectral lower bound on min_{x in K} p(x):
      Q_0 = M(W^-1 p)  =>  v(x)^T Q_0 v(x) = p(x) identically,
      so min_{x in K} p(x) >= tau * lambda_min(Q_0).
    For symmetric 4-tensors (p = -T, tau = 1), -gamma_unfold = lambda_max(Mat_sym(T)).
    """
    t0 = time.perf_counter()
    z0 = op.mul_w_inv(p, out=buf_z)
    lanc = block_lanczos_min_eig(
        lambda V: op.M_adj(z0, V),
        N=op.N,
        device=op.device,
        block_size=lanczos_block,
        max_steps=lanczos_steps,
        tol=1e-10,
    )
    elapsed = time.perf_counter() - t0
    gamma_unfold = op.tau * (lanc["min_eig"] - lanc["explicit_residual"])
    return {
        "gamma_unfolding": float(gamma_unfold),
        "tensor_spectral_ub": float(-gamma_unfold),
        "lam_min_Q0": float(lanc["min_eig"]),
        "explicit_res": float(lanc["explicit_residual"]),
        "time_s": float(elapsed),
        "min_vec": lanc["min_vec"],
    }


# =============================================================================
# 7. TriSOS-Dual Certification (P0-1 + P0-3: Full-Rank Implicit Q_cert)
# =============================================================================

def certify_dual_moment(
    op,
    p: torch.Tensor,
    gamma: float,
    lam: Optional[torch.Tensor],
    L_mat: Optional[torch.Tensor],
    w_bar: torch.Tensor,
    lanczos_steps: int = 45,
    lanczos_block: int = 4,
    check_kernel_residual: bool = True,
    buf_z: Optional[torch.Tensor] = None,
    buf_u: Optional[torch.Tensor] = None,
    n_restarts: int = 1,
) -> Dict[str, object]:
    """Certify global lower bound via the full-rank implicit SOS Gram operator:
        Q_cert = M(W^-1 (p - gamma d_gamma - S^T lam) - w_bar) + L^T L.
    By construction M*(L^T L - M(w_bar)) = 0 identically, so
        v(x)^T Q_cert v(x) = p(x) - gamma  for all x in K (zero polynomial residual!),
    and for every x in K (||v(x)||_2^2 == tau):
        p(x) >= gamma + tau * (lambda_min(Q_cert) - explicit_res) - delta_fp64.
    Reuses buf_z / buf_u in-place when supplied (zero extra O(m) VRAM!).
    """
    t0 = time.perf_counter()
    u_mach = float(np.finfo(np.float64).eps) * 0.5

    # Optional exact empirical verification of ||W^-1/2 M*(L^T L - M(w_bar))||_2
    ker_res_fro = 0.0
    if check_kernel_residual and L_mat is not None and L_mat.shape[0] > 0:
        m_LL = op.M_star(L_mat, out=buf_u)
        ker_res_fro = op.kernel_res_fro(m_LL, w_bar)
        if buf_u is None:
            del m_LL

    # Build z_cert = W^-1 (p - gamma d_gamma - S^T lam) - w_bar IN-PLACE!
    if buf_z is not None:
        z_cert = buf_z
        z_cert.copy_(p)
    else:
        z_cert = p.clone()
    op.add_d_gamma_(z_cert, -gamma)
    if lam is not None:
        op.S_sph_T(-lam, out=z_cert, add=True)
    op.mul_w_inv(z_cert, out=z_cert)
    z_cert.sub_(w_bar)

    # Conservative Higham FP64 backward error bound (chunked, zero O(m) temp!)
    p_wnorm = math.sqrt(max(0.0, op.w_inv_dot(p, p)))
    L_fnorm = float((L_mat @ L_mat.t()).pow(2).sum().sqrt().item()) if (L_mat is not None and L_mat.shape[0] > 0) else 0.0
    r_hist = int(L_mat.shape[0]) if L_mat is not None else 0
    delta_fp64 = op.tau * (ker_res_fro + u_mach * (16.0 * p_wnorm + (r_hist + 8) * 4.0 * L_fnorm))

    def matvec_Q(V: torch.Tensor) -> torch.Tensor:
        out = op.M_adj(z_cert, V)
        if L_mat is not None and L_mat.shape[0] > 0:
            out.add_(torch.mm(torch.mm(V, L_mat.t()), L_mat))
        return out

    lanc = None
    best_safe_eig = float("inf")
    for r_i in range(max(1, n_restarts)):
        cur_lanc = block_lanczos_min_eig(
            matvec_Q,
            N=op.N,
            device=op.device,
            block_size=lanczos_block,
            max_steps=lanczos_steps,
            tol=1e-10,
            seed=12345 + 54321 * r_i,
        )
        safe_eig = cur_lanc["min_eig"] - cur_lanc["explicit_residual"]
        if safe_eig < best_safe_eig:
            best_safe_eig = safe_eig
            lanc = cur_lanc
    lam_min = lanc["min_eig"]
    exp_res = lanc["explicit_residual"]
    gamma_cert = gamma + op.tau * (lam_min - exp_res) - delta_fp64
    elapsed = time.perf_counter() - t0

    return {
        "gamma_dual_raw": float(gamma),
        "gamma_cert_spec": float(gamma_cert),
        "lam_min_Qcert": float(lam_min),
        "lanczos_explicit_res": float(exp_res),
        "lanczos_steps": int(lanc["steps"]),
        "kernel_residual_fro": float(ker_res_fro),
        "delta_fp64": float(delta_fp64),
        "time_cert_s": float(elapsed),
        "min_vec": lanc["min_vec"],
    }


# =============================================================================
# 8. TriSOS-Dual Solver (P0-1 Surgical Flip: Dual-Moment Oblique BM-ALM
#    with Exact Implicit Kernel Multiplier Z_perp = L^T L - M(w_bar) in ker(M*))
# =============================================================================

class TriSOSDualSolver:
    """Matrix-free Dual-Moment Oblique BM-ALM in native FP64.
    Decision variable: U in R^{r_X x N} (r_X = 2..8, <= 2.9 MB L2-resident!) on ||U||_F^2 = tau.
    Moment vector: y(U) = W^-1 M*(U^T U).
    Moment-subspace residual: H_perp(U) = (I - P_M)(U^T U),
      ||H_perp(U)||_F^2 = ||U U^T||_F^2 - <M*(U^T U), W^-1 M*(U^T U)>.
    Exact implicit kernel multiplier: Z_perp^(k) = L_k^T L_k - M(w_bar_k) in ker(M*) identically!
    Supports:
      - precond_mode="W_inv" (TriSOS-Dual: exact partial-orthogonality projection P_M = M W^-1 M*
        and H_sph^-1-preconditioned sphere constraint)
      - precond_mode="unweighted" (Veto-1a matched-rho_eff unweighted moment-subspace / sphere penalty)
    """

    def __init__(
        self,
        op,
        precond_mode: str = "W_inv",
        use_zperp: bool = True,
        rank_init: int = 4,
        rank_max: int = 16,
        rho_init: Optional[float] = None,
        rho_max: float = 1e6,
        lbfgs_m: int = 10,
        rank_adaptive: bool = True,
        spectral_init: bool = True,
        seed: int = 42,
    ):
        self.op = op
        self.precond_mode = precond_mode
        self.weighted = (precond_mode == "W_inv")
        self.use_zperp = use_zperp
        self.rank_init = rank_init
        self.rank_max = rank_max
        self.rho_init = rho_init
        self.rho_max = rho_max
        self.lbfgs_m = lbfgs_m
        self.rank_adaptive = rank_adaptive
        self.spectral_init = spectral_init
        self.seed = seed

    def _retract_sphere(self, U: torch.Tensor) -> torch.Tensor:
        norm = float(torch.linalg.norm(U).item())
        return U * (math.sqrt(self.op.tau) / max(norm, 1e-30))

    def _proj_tangent(self, U: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        dot = float((U * G).sum().item())
        return G - (dot / self.op.tau) * U

    def _eval_alm(
        self,
        U: torch.Tensor,
        p: torch.Tensor,
        L_mat: Optional[torch.Tensor],
        w_bar: torch.Tensor,
        gamma: float,
        lam: Optional[torch.Tensor],
        rho_perp: float,
        rho_0: float,
        rho_s: float,
        buf_u: torch.Tensor,
        buf_z: torch.Tensor,
    ):
        """Memory-efficient in-place evaluation of Augmented Lagrangian and gradient.
        Reuses ONLY two m-length scratch buffers (buf_u, buf_z) — cuts n=300 VRAM >50%!
        """
        op = self.op
        is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)

        # 1. Forward 3-split: buf_u = u = M*(U^T U)
        op.M_star(U, out=buf_u)

        # 2. buf_z = y = W^-1 * u (in-place!)
        op.mul_w_inv(buf_u, out=buf_z)

        # ||U^T U||_F^2 = ||U U^T||_F^2
        GU = torch.mm(U, U.t())
        norm_X_sq = float((GU * GU).sum().item())
        norm_PM_sq = float(torch.dot(buf_u, buf_z).item())
        perp_sq = max(0.0, norm_X_sq - norm_PM_sq)

        # Linear objective <p, y>
        lin_obj = float(torch.dot(p, buf_z).item())

        # Kernel multiplier <Z_perp, U^T U> = ||L U^T||_F^2 - <w_bar, u>
        if L_mat is not None and L_mat.shape[0] > 0:
            LU = torch.mm(L_mat, U.t())
            zperp_term = float((LU * LU).sum().item()) - float(torch.dot(w_bar, buf_u).item())
        else:
            LU = None
            zperp_term = 0.0

        # Scalar constraint h_0 = 1 - <d_gamma, y> (sparse!)
        dg_y = op.dot_d_gamma(buf_z)
        h0 = 1.0 - dg_y
        gamma_eff = gamma + rho_0 * h0

        # Sphere ideal constraint h_s = -S_sph y
        if is_inhom_sph:
            hs = -op.S_sph(buf_z)
            if self.weighted:
                vs, _ = op.solve_hsph(hs, weighted=True, tol=1e-11, max_iters=30, buf_m=buf_u)
            else:
                vs = hs
            sph_lin = float(torch.dot(lam, hs).item())
            sph_quad = 0.5 * rho_s * float(torch.dot(hs, vs).item())
            lam_eff = lam + rho_s * vs
            sph_res_norm = float(torch.linalg.norm(hs).item())
        else:
            hs = None
            vs = None
            sph_lin = 0.0
            sph_quad = 0.0
            lam_eff = None
            sph_res_norm = 0.0

        obj = (
            lin_obj
            + zperp_term
            + 0.5 * rho_perp * perp_sq
            + gamma * h0
            + 0.5 * rho_0 * (h0 * h0)
            + sph_lin
            + sph_quad
        )

        # Build z_tot IN-PLACE into buf_u (while buf_z still holds y!):
        # z_tot = W^-1 (p - gamma_eff d_gamma - S^T lam_eff) - w_bar - rho_perp y
        buf_u.copy_(p)
        op.add_d_gamma_(buf_u, -gamma_eff)
        if is_inhom_sph:
            op.S_sph_T(-lam_eff, out=buf_u, add=True)
        op.mul_w_inv(buf_u, out=buf_u)
        if L_mat is not None and L_mat.shape[0] > 0:
            buf_u.sub_(w_bar)
        buf_u.add_(buf_z, alpha=-rho_perp)

        grad = op.M_adj(buf_u, U)
        if LU is not None:
            grad.add_(torch.mm(LU.t(), L_mat))
        grad.add_(torch.mm(GU, U), alpha=rho_perp)
        grad.mul_(2.0)

        return obj, grad, {
            "lin_obj": lin_obj,
            "perp_norm": math.sqrt(perp_sq),
            "h0": h0,
            "sph_res_norm": sph_res_norm,
            "gamma_eff": gamma_eff,
            "lam_eff": lam_eff,
        }

    def solve(
        self,
        p: torch.Tensor,
        max_outer: int = 28,
        max_inner: int = 80,
        tol_perp: float = 1e-6,
        tol_gap: float = 1e-5,
        time_budget_s: float = 300.0,
        verbose: bool = False,
    ) -> Dict[str, object]:
        t_start = time.perf_counter()
        op = self.op
        is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)
        gen = torch.Generator(device=op.device)
        gen.manual_seed(self.seed)

        # Natural scale of cost matrix C = M(W^-1 p): ||C||_F = ||W^-1/2 p||_2 (chunked, zero O(m) temp!)
        c_fro = max(1e-6, math.sqrt(max(0.0, op.w_inv_dot(p, p))))

        # Allocate ONLY two m-length scratch buffers (buf_u, buf_z) reused everywhere (incl. init & cert!)
        buf_u = torch.empty((op.m,), dtype=torch.float64, device=op.device)
        buf_z = torch.empty((op.m,), dtype=torch.float64, device=op.device)

        # Initialize U on Frobenius sphere ||U||_F^2 = tau
        r = min(self.rank_init, op.N)
        U = torch.randn((r, op.N), dtype=torch.float64, device=op.device, generator=gen)
        if self.spectral_init:
            # 10ms Block-Lanczos warm start on C = M(W^-1 p) reusing buf_z!
            op.mul_w_inv(p, out=buf_z)
            lanc0 = block_lanczos_min_eig(
                lambda V: op.M_adj(buf_z, V),
                N=op.N, device=op.device, block_size=min(r, 4), max_steps=12, tol=1e-4, seed=self.seed
            )
            U[0].copy_(lanc0["min_vec"] * math.sqrt(op.tau * 0.9))
            if r > 1:
                U[1:].mul_(math.sqrt(op.tau * 0.1 / max(1e-30, float(U[1:].pow(2).sum().item()))))
        U = self._retract_sphere(U)

        # Initialize ALM multipliers
        L_list = []
        L_mat = None
        w_bar = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
        gamma = 0.0
        lam = torch.zeros((op.N,), dtype=torch.float64, device=op.device) if is_inhom_sph else None

        base_rho = (c_fro / op.tau) * 1.0 if self.rho_init is None else float(self.rho_init)
        rho_cap = min(self.rho_max, max(80.0, base_rho * 80.0))
        rho_perp = base_rho
        rho_0 = base_rho * 2.0
        rho_s = base_rho * 2.0

        # Initialize gamma from initial primal objective
        op.M_star(U, out=buf_u)
        op.mul_w_inv(buf_u, out=buf_z)
        gamma = float(torch.dot(p, buf_z).item())

        history = []
        total_inner = 0
        total_escapes = 0
        prev_viol = float("inf")
        best_cert_val = -float("inf")
        best_cert_meta = None

        def eval_obj_only(U_cand: torch.Tensor) -> float:
            op.M_star(U_cand, out=buf_u)
            op.mul_w_inv(buf_u, out=buf_z)
            GU_c = torch.mm(U_cand, U_cand.t())
            perp_sq_c = max(0.0, float((GU_c * GU_c).sum().item()) - float(torch.dot(buf_u, buf_z).item()))
            val_c = float(torch.dot(p, buf_z).item()) + 0.5 * rho_perp * perp_sq_c
            if L_mat is not None and L_mat.shape[0] > 0:
                LU_c = torch.mm(L_mat, U_cand.t())
                val_c += float((LU_c * LU_c).sum().item()) - float(torch.dot(w_bar, buf_u).item())
            h0_c = 1.0 - op.dot_d_gamma(buf_z)
            val_c += gamma * h0_c + 0.5 * rho_0 * (h0_c * h0_c)
            if is_inhom_sph:
                hs_c = -op.S_sph(buf_z)
                vs_c, _ = op.solve_hsph(hs_c, weighted=self.weighted, tol=1e-10, max_iters=25, buf_m=buf_u) if self.weighted else (hs_c, 0)
                val_c += float(torch.dot(lam, hs_c).item()) + 0.5 * rho_s * float(torch.dot(hs_c, vs_c).item())
            return val_c

        def compress_U(U_in: torch.Tensor, max_r: int) -> torch.Tensor:
            if U_in.shape[0] <= 1:
                return self._retract_sphere(U_in)
            GU_c = torch.mm(U_in, U_in.t())
            ev, evec = torch.linalg.eigh(0.5 * (GU_c + GU_c.t()))
            # Keep eigenvalues > 1e-10 * tau, up to max_r
            order = torch.argsort(ev, descending=True)
            ev = ev[order]
            evec = evec[:, order]
            keep = ev > (1e-10 * op.tau)
            k_keep = max(1, min(int(keep.sum().item()), max_r))
            # New U rows = evec[:, :k_keep]^T @ U_in  (has same U^T U!)
            U_new = torch.mm(evec[:, :k_keep].t(), U_in).contiguous()
            return self._retract_sphere(U_new)

        for outer in range(1, max_outer + 1):
            if time.perf_counter() - t_start > time_budget_s:
                break

            # Riemannian L-BFGS on Frobenius sphere ||U||_F^2 = tau
            s_hist, y_hist, rho_hist = [], [], []
            obj, grad_e, info = self._eval_alm(U, p, L_mat, w_bar, gamma, lam, rho_perp, rho_0, rho_s, buf_u, buf_z)
            grad = self._proj_tangent(U, grad_e)
            grad_tol = max(1e-9, 1e-6 * c_fro)
            steps_taken = 0

            for inner in range(1, max_inner + 1):
                total_inner += 1
                gnorm = float(torch.linalg.norm(grad).item())
                if gnorm <= grad_tol:
                    break

                # Two-loop L-BFGS in tangent space
                q = grad.clone()
                mh = len(s_hist)
                alphas = [0.0] * mh
                for idx in range(mh - 1, -1, -1):
                    al = rho_hist[idx] * float((s_hist[idx] * q).sum().item())
                    alphas[idx] = al
                    q.add_(y_hist[idx], alpha=-al)
                if mh > 0:
                    yy = float((y_hist[-1] * y_hist[-1]).sum().item())
                    sy = float((s_hist[-1] * y_hist[-1]).sum().item())
                    h0_sc = sy / max(yy, 1e-30)
                else:
                    h0_sc = min(1.0 / max(gnorm, 1e-12), 0.5 / max(rho_perp * op.tau, 1.0))
                q.mul_(h0_sc)
                for idx in range(mh):
                    be = rho_hist[idx] * float((y_hist[idx] * q).sum().item())
                    q.add_(s_hist[idx], alpha=(alphas[idx] - be))
                d = self._proj_tangent(U, -q)
                dg = float((d * grad).sum().item())
                if dg >= 0.0:
                    d = -grad
                    dg = -gnorm * gnorm
                    s_hist.clear()
                    y_hist.clear()
                    rho_hist.clear()

                # Armijo backtracking along sphere retraction (up to 25 halvings)
                step = 1.0
                c1 = 1e-4
                accepted = False
                for _ls in range(25):
                    U_try = self._retract_sphere(U + step * d)
                    obj_try, grad_e_try, info_try = self._eval_alm(
                        U_try, p, L_mat, w_bar, gamma, lam, rho_perp, rho_0, rho_s, buf_u, buf_z
                    )
                    if obj_try <= obj + c1 * step * dg:
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    if mh > 0:
                        s_hist.clear()
                        y_hist.clear()
                        rho_hist.clear()
                        continue
                    break

                steps_taken += 1
                grad_try = self._proj_tangent(U_try, grad_e_try)
                s_vec = self._proj_tangent(U_try, U_try - U)
                y_vec = grad_try - self._proj_tangent(U_try, grad)
                sy = float((s_vec * y_vec).sum().item())
                if sy > 1e-18 * float(torch.linalg.norm(s_vec).item()) * float(torch.linalg.norm(y_vec).item()):
                    if len(s_hist) >= self.lbfgs_m:
                        s_hist.pop(0)
                        y_hist.pop(0)
                        rho_hist.pop(0)
                    s_hist.append(s_vec)
                    y_hist.append(y_vec)
                    rho_hist.append(1.0 / sy)

                U = U_try
                obj, grad_e, grad, info = obj_try, grad_e_try, grad_try, info_try

            gnorm_end = float(torch.linalg.norm(grad).item())
            viol = max(info["perp_norm"], abs(info["h0"]), info["sph_res_norm"])

            # Inner convergence guard (Bertsekas ALM): dampen dual step & avoid aggressive rho
            # growth if inner L-BFGS hit max_inner without reducing gradient!
            sub_ok = (gnorm_end <= 1e-2 * c_fro) or (steps_taken >= 2)
            inner_conv = (steps_taken < max_inner) or (gnorm_end <= 5e-3 * c_fro)
            if sub_ok:
                alpha_d = 1.0 if inner_conv else 0.5
                gamma = gamma + alpha_d * (float(info["gamma_eff"]) - gamma)
                if is_inhom_sph:
                    lam = lam + alpha_d * (info["lam_eff"] - lam)
                if self.use_zperp:
                    L_list.append(U.clone() * math.sqrt(alpha_d * rho_perp))
                    L_mat = torch.cat(L_list, dim=0).contiguous()
                    # Recompute y(U) in-place into buf_z for w_bar update (zero extra VRAM!)
                    op.M_star(U, out=buf_u)
                    op.mul_w_inv(buf_u, out=buf_z)
                    w_bar.add_(buf_z, alpha=alpha_d * rho_perp)

                # Gentle adaptive penalty growth (only escalate 1.6x when inner subproblem converged!)
                if viol > 0.65 * prev_viol:
                    grow = 1.6 if inner_conv else 1.15
                    rho_perp = min(rho_cap, rho_perp * grow)
                    rho_0 = min(rho_cap * 2.0, rho_0 * grow)
                    rho_s = min(rho_cap * 2.0, rho_s * grow)
                elif viol < 0.2 * prev_viol:
                    rho_perp = min(rho_cap, rho_perp * 1.05)
                prev_viol = min(prev_viol, viol) if outer == 1 else viol
            else:
                # Subproblem stalled -> reduce rho slightly to restore conditioning
                rho_perp = max(base_rho, rho_perp * 0.5)
                rho_0 = max(base_rho * 2.0, rho_0 * 0.5)
                rho_s = max(base_rho * 2.0, rho_s * 0.5)

            elapsed = time.perf_counter() - t_start

            # Certificate check + 1D Frank-Wolfe negative-curvature escape (active from outer=1!)
            # Always check_kernel_residual=True (reuses buf_u in-place, zero extra VRAM) so
            # every candidate best_sound_lb has its OWN verified kernel_res & delta_fp64!
            cert_val = float("nan")
            lmin_Q = float("nan")
            do_check = (outer in (1, 2, 4) or outer % 3 == 0 or viol <= tol_perp * 5.0 or outer == max_outer or not sub_ok)
            if do_check:
                if self.use_zperp:
                    L_cert = L_mat
                    w_cert = w_bar
                else:
                    # Pure-penalty dual certificate for NoZperp: Z_perp = rho_perp * (U^T U - M(y))
                    op.M_star(U, out=buf_u)
                    op.mul_w_inv(buf_u, out=w_bar)
                    w_bar.mul_(rho_perp)
                    L_cert = U * math.sqrt(rho_perp)
                    w_cert = w_bar
                cdict = certify_dual_moment(
                    op, p, gamma, lam, L_cert, w_cert,
                    lanczos_steps=40, lanczos_block=4, check_kernel_residual=True,
                    buf_z=buf_z, buf_u=buf_u,
                )
                if not self.use_zperp:
                    w_bar.zero_()
                cert_val = cdict["gamma_cert_spec"]
                lmin_Q = cdict["lam_min_Qcert"]
                if cert_val > best_cert_val:
                    best_cert_val = cert_val
                    best_cert_meta = {
                        "outer": outer,
                        "gamma_cert_spec": float(cert_val),
                        "kernel_residual_fro": float(cdict["kernel_residual_fro"]),
                        "delta_fp64": float(cdict["delta_fp64"]),
                        "lam_min_Qcert": float(lmin_Q),
                        "lanczos_explicit_res": float(cdict["lanczos_explicit_res"]),
                    }

                # 1D Frank-Wolfe line search along v_min of Q_cert (NO viol lockout!)
                if self.rank_adaptive and lmin_Q < -tol_gap * max(1.0, c_fro) / op.tau:
                    v_min = cdict["min_vec"]
                    cur_obj_fw = eval_obj_only(U)
                    best_theta = 0.0
                    best_fw_obj = cur_obj_fw
                    v_scaled = (math.sqrt(op.tau) * v_min).unsqueeze(0)
                    for theta in [0.03, 0.1, 0.25, 0.5, 0.85, 1.2, 0.5 * math.pi]:
                        if theta >= 1.5:
                            U_cand = v_scaled
                        else:
                            U_cand = torch.cat([math.cos(theta) * U, math.sin(theta) * v_scaled], dim=0)
                        val_cand = eval_obj_only(U_cand)
                        if val_cand < best_fw_obj - 1e-10 * max(1.0, abs(cur_obj_fw)):
                            best_fw_obj = val_cand
                            best_theta = theta
                    if best_theta > 0.0:
                        if best_theta >= 1.5:
                            U = v_scaled.clone()
                        else:
                            U_aug = torch.cat([math.cos(best_theta) * U, math.sin(best_theta) * v_scaled], dim=0)
                            U = compress_U(U_aug, self.rank_max)
                        total_escapes += 1

            history.append({
                "outer": outer,
                "time_s": elapsed,
                "primal_moment_obj": float(info["lin_obj"]),
                "gamma": float(gamma),
                "gamma_cert": float(cert_val) if not math.isnan(cert_val) else None,
                "perp_norm": float(info["perp_norm"]),
                "h0": float(info["h0"]),
                "sph_res_norm": float(info["sph_res_norm"]),
                "rho_perp": float(rho_perp),
                "rank_X": int(U.shape[0]),
                "L_cols": int(L_mat.shape[0]) if L_mat is not None else 0,
                "lam_min_Qcert": float(lmin_Q) if not math.isnan(lmin_Q) else None,
                "steps_taken": steps_taken,
                "sub_ok": sub_ok,
            })
            if verbose:
                c_str = f"cert={cert_val:+.7f}" if not math.isnan(cert_val) else "cert=   N/A   "
                print(
                    f"[TriSOS-Dual o={outer:02d}] t={elapsed:6.2f}s obj={info['lin_obj']:+.7f} {c_str} "
                    f"perp={info['perp_norm']:.2e} h0={info['h0']:+.2e} sph={info['sph_res_norm']:.2e} "
                    f"rX={U.shape[0]} Lc={L_mat.shape[0] if L_mat is not None else 0} st={steps_taken} rho={rho_perp:.1e}"
                )

            if not math.isnan(cert_val):
                duality_gap = abs(info["lin_obj"] - best_cert_val) / max(1.0, abs(info["lin_obj"]))
                if viol <= tol_perp and duality_gap <= tol_gap:
                    break

        # Final full-precision certification reusing buf_z & buf_u IN-PLACE (zero extra O(m) VRAM!)
        if self.use_zperp:
            L_final = L_mat
            w_final = w_bar
        else:
            op.M_star(U, out=buf_u)
            op.mul_w_inv(buf_u, out=w_bar)
            w_bar.mul_(rho_perp)
            L_final = U * math.sqrt(rho_perp)
            w_final = w_bar
        final_cert = certify_dual_moment(
            op, p, gamma, lam, L_final, w_final,
            lanczos_steps=55, lanczos_block=4, check_kernel_residual=True,
            buf_z=buf_z, buf_u=buf_u, n_restarts=2,
        )
        del buf_u, buf_z
        # Keep the tighter of final vs best verified intermediate, AND record its exact matched metadata!
        if final_cert["gamma_cert_spec"] >= best_cert_val or best_cert_meta is None:
            final_cert["best_sound_lb"] = float(final_cert["gamma_cert_spec"])
            final_cert["best_kernel_residual_fro"] = float(final_cert["kernel_residual_fro"])
            final_cert["best_delta_fp64"] = float(final_cert["delta_fp64"])
            final_cert["best_cert_outer"] = len(history)
        else:
            final_cert["best_sound_lb"] = float(best_cert_meta["gamma_cert_spec"])
            final_cert["best_kernel_residual_fro"] = float(best_cert_meta["kernel_residual_fro"])
            final_cert["best_delta_fp64"] = float(best_cert_meta["delta_fp64"])
            final_cert["best_cert_outer"] = int(best_cert_meta["outer"])

        return {
            "U": U,
            "gamma": float(gamma),
            "primal_moment_obj": float(history[-1]["primal_moment_obj"]) if history else float(gamma),
            "lam": lam,
            "L_mat": L_mat,
            "w_bar": w_bar,
            "cert": final_cert,
            "history": history,
            "total_time_s": float(time.perf_counter() - t_start),
            "total_outer": len(history),
            "total_inner": total_inner,
            "final_rank_X": int(U.shape[0]),
            "final_L_cols": int(L_mat.shape[0]) if L_mat is not None else 0,
            "total_escapes": total_escapes,
        }
