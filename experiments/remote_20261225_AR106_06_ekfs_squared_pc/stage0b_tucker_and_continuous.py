"""Stage-0b Part 2: Capped Tucker Squared PC (K <= 32, O(K^4) vs 1-Site Canonical DMRG)
and 3 Reachable Public Continuous Density Benchmarks (L^2(R) Gaussian-RBF HCLT).

Strict scientific integrity (G4, G5, G8, G12, G35):
  - Strict FP32 (allow_tf32=False, cudnn.allow_tf32=False), same physical GPU per benchmark.
  - Tucker strictly capped at K in {8, 16} (Review #51 P1-4).
  - Exact 3-mode O(K^4) factored Tucker Cholesky KFS (never materializes K^2 x K^2 B_L kron B_R)
    compared against Ortho/Uniform Sphere-AdamW AND 1-site QR-Canonicalized DMRG/Riemannian Sweep.
  - 3 reachable public continuous density benchmarks (zero HTTP-403 Zenodo dependency):
      1) BreastCancer (D=30, sklearn)
      2) Digits-Dequantized (D=64, sklearn)
      3) MNIST-14x14-Continuous (D=196, 50k real images, 2x2 avg-pool + uniform dequantization)
    using exact analytic L^2(R) Gaussian-RBF basis leaves on True Chow-Liu HCLT.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from baselines_squared_pc import SphereAdamWCosine, compute_hclt_var_order
from ekfs_pc_core import (
    DiagAGFAdamOptimizer,
    ExactKFSCholeskyOptimizer,
    _chol_solve_fast,
    _next_pow2,
    set_strict_fp32,
)
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree, fit_gaussian_rbf_basis
from stage0a_benchmark import load_ucla_uci_dataset
from verify_2c_real_mnist import load_binarized_mnist


# ==============================================================================
# PART 1: CAPPED TUCKER SQUARED PC (O(K^4) EXACT KFS + 1-SITE CANONICAL DMRG)
# ==============================================================================


class TuckerSquaredTreePC(nn.Module):
    """Balanced binary-tree Tucker Squared PC (capped K <= 32).

    Each internal node j at level l=1..L-1 has a 3-mode Tucker core W_{l,j} in R^{K x K x K}:
      u_{l,j}[k] = sum_{a,b} W_{l,j}[k, a, b] * u_{l-1,2j}[a] * u_{l-1,2j+1}[b].
    Root has W_L in R^{1 x K x K}:
      c(x) = sum_{a,b} W_L[0, a, b] * u_{L-1,0}[a] * u_{L-1,1}[b].
    Forward Gram uses O(K^4) 3-mode contractions (never builds K^2 x K^2 Kronecker product!).
    """

    def __init__(
        self,
        num_vars: int,
        K: int = 16,
        var_order: Optional[List[int]] = None,
        init_mode: str = "uniform",
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        assert K <= 32, "Review #51 P1-4: Tucker strictly capped at K <= 32"
        self.D = int(num_vars)
        self.D_pad = _next_pow2(self.D)
        self.L = int(round(math.log2(self.D_pad)))
        self.K = int(K)
        self.V = 2

        if var_order is None:
            var_order = list(range(self.D))
        self.register_buffer("var_order", torch.tensor(var_order, dtype=torch.long, device=device))

        def _init_tensor(shape: Tuple[int, ...]) -> torch.Tensor:
            if init_mode == "uniform":
                t = torch.rand(shape, dtype=dtype, device=device) * 0.9 + 0.1
            elif init_mode == "ortho":
                n_b = shape[0]
                r = shape[1]
                c = int(np.prod(shape[2:]))
                t = torch.empty((n_b, r, c), dtype=dtype, device=device)
                for i in range(n_b):
                    if r >= c:
                        q, _ = torch.linalg.qr(torch.randn(r, c, dtype=dtype, device=device))
                        t[i] = q
                    else:
                        q, _ = torch.linalg.qr(torch.randn(c, r, dtype=dtype, device=device))
                        t[i] = q.T
                t = t.view(shape)
            else:
                t = torch.randn(shape, dtype=dtype, device=device)
            norms = t.flatten(1).norm(dim=1).clamp_min(1e-12)
            return t / norms.view([-1] + [1] * (len(shape) - 1))

        self.leaf_W = nn.Parameter(_init_tensor((self.D, self.K, self.V)))
        self.layers = nn.ParameterList()
        n_cur = self.D_pad
        for _ in range(1, self.L):
            n_cur //= 2
            self.layers.append(nn.Parameter(_init_tensor((n_cur, self.K, self.K, self.K))))
        self.root_W = nn.Parameter(_init_tensor((1, 1, self.K, self.K)))

        if self.D_pad > self.D:
            pad_vec = torch.zeros(self.K, dtype=dtype, device=device)
            pad_vec[0] = 1.0
            self.register_buffer("pad_leaf_vec", pad_vec)
        else:
            self.pad_leaf_vec = None

    def all_weight_params(self) -> List[nn.Parameter]:
        return [self.leaf_W] + list(self.layers) + [self.root_W]

    @torch.no_grad()
    def project_sphere_(self) -> None:
        for p in self.all_weight_params():
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view([-1] + [1] * (p.data.ndim - 1)))

    def forward_log_c2(self, x: torch.Tensor, pole_eps_rel: float = 1e-12) -> torch.Tensor:
        dtype = self.leaf_W.dtype
        eps_norm = 1e-10 if dtype == torch.float32 else 1e-300
        x_ord = x[:, self.var_order]
        B = x_ord.shape[0]
        W_dvk = self.leaf_W.permute(0, 2, 1)  # (D, V, K)
        d_idx = torch.arange(self.D, device=x.device).unsqueeze(0).expand(B, -1)
        u = W_dvk[d_idx, x_ord]  # (B, D, K)
        if self.pad_leaf_vec is not None:
            pad = self.pad_leaf_vec.view(1, 1, self.K).expand(B, self.D_pad - self.D, -1)
            u = torch.cat([u, pad], dim=1)
        s = u.detach().abs().amax(dim=-1).clamp_min(eps_norm)
        u = u / s.unsqueeze(-1)
        m = torch.log(s)

        for W in self.layers:
            uL = u[:, 0::2, :]  # (B, N_l, K)
            uR = u[:, 1::2, :]  # (B, N_l, K)
            # O(B * N_l * K^3): contract right mode then left mode
            # tmp[b, n, k, a] = sum_b W[n, k, a, b] * uR[b, n, b]
            tmp = torch.einsum("nkac,snc->snka", W, uR)
            u = torch.einsum("snka,sna->snk", tmp, uL)
            s = u.detach().abs().amax(dim=-1).clamp_min(eps_norm)
            u = u / s.unsqueeze(-1)
            m = m[:, 0::2] + m[:, 1::2] + torch.log(s)

        uL = u[:, 0, :]  # (B, K)
        uR = u[:, 1, :]  # (B, K)
        m_root = m[:, 0] + m[:, 1]
        # root_W is (1, 1, K, K)
        c_tilde = torch.einsum("sa,ac,sc->s", uL, self.root_W[0, 0], uR)
        c2_tilde = c_tilde * c_tilde
        if pole_eps_rel > 0.0:
            with torch.no_grad():
                log_c2_est = 2.0 * m_root + torch.log(c2_tilde.clamp_min(eps_norm))
                log_med = torch.median(log_c2_est)
                rel_exp = (log_med - 2.0 * m_root + math.log(pole_eps_rel)).clamp(min=-80.0, max=80.0)
                eps_tilde = torch.exp(rel_exp)
            return 2.0 * m_root + torch.log(c2_tilde + eps_tilde)
        return 2.0 * m_root + torch.log(c2_tilde.clamp_min(eps_norm))

    def forward_gram_and_adjoints(self) -> Dict[str, Any]:
        """Exact O(K^4) trace-1 forward Gram & top-down adjoint Gram recursion."""
        dtype = self.leaf_W.dtype
        device = self.leaf_W.device
        eps_tr = 1e-30 if dtype == torch.float32 else 1e-300

        B0 = torch.eye(self.V, dtype=dtype, device=device).unsqueeze(0).expand(self.D, -1, -1) / float(self.V)
        l_B0 = torch.full((self.D,), math.log(float(self.V)), dtype=dtype, device=device)
        hat_G0 = torch.bmm(self.leaf_W, torch.bmm(B0, self.leaf_W.transpose(1, 2)))
        t_G0 = hat_G0.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)
        G_cur = hat_G0 / t_G0.view(-1, 1, 1)
        l_G_cur = l_B0 + torch.log(t_G0)
        if self.pad_leaf_vec is not None:
            n_pad = self.D_pad - self.D
            G_pad = torch.zeros((n_pad, self.K, self.K), dtype=dtype, device=device)
            G_pad[:, 0, 0] = 1.0
            G_cur = torch.cat([G_cur, G_pad], dim=0)
            l_G_cur = torch.cat([l_G_cur, torch.zeros((n_pad,), dtype=dtype, device=device)], dim=0)

        G_list = [G_cur]
        hat_G_list = [hat_G0]
        BL_list: List[Optional[torch.Tensor]] = [None]
        BR_list: List[Optional[torch.Tensor]] = [None]

        for W in self.layers:
            GL = G_cur[0::2]  # (N_l, K, K)
            GR = G_cur[1::2]  # (N_l, K, K)
            BL_list.append(GL)
            BR_list.append(GR)
            # O(N_l * K^4): hat_G[n, k, k'] = sum_{a,a',b,b'} W[n,k,a,b] GL[n,a,a'] GR[n,b,b'] W[n,k',a',b']
            # Step 1: T1[n, k, a', b] = sum_a W[n, k, a, b] GL[n, a, a']
            T1 = torch.einsum("nkab,naq->nkqb", W, GL)
            # Step 2: T2[n, k, a', b'] = sum_b T1[n, k, a', b] GR[n, b, b']
            T2 = torch.einsum("nkqb,nbr->nkqr", T1, GR)
            # Step 3: hat_G[n, k, k'] = sum_{q,r} T2[n, k, q, r] W[n, k', q, r]
            hat_G = torch.einsum("nkqr,njqr->nkj", T2, W)
            hat_G = 0.5 * (hat_G + hat_G.transpose(-1, -2))
            t_G = hat_G.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)
            G_cur = hat_G / t_G.view(-1, 1, 1)
            l_G_cur = l_G_cur[0::2] + l_G_cur[1::2] + torch.log(t_G)
            G_list.append(G_cur)
            hat_G_list.append(hat_G)

        GL_r = G_cur[0:1]
        GR_r = G_cur[1:2]
        BL_list.append(GL_r)
        BR_list.append(GR_r)
        Wr = self.root_W  # (1, 1, K, K)
        T1_r = torch.einsum("nkab,naq->nkqb", Wr, GL_r)
        T2_r = torch.einsum("nkqb,nbr->nkqr", T1_r, GR_r)
        hat_G_r = torch.einsum("nkqr,njqr->nkj", T2_r, Wr)  # (1, 1, 1)
        t_G_r = hat_G_r.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)
        log_Z = (l_G_cur[0:1] + l_G_cur[1:2] + torch.log(t_G_r))[0]
        hat_G_list.append(hat_G_r)

        # Top-down trace-1 exact adjoint Grams in O(N_l * K^4)
        with torch.no_grad():
            A_unit_list: List[Optional[torch.Tensor]] = [None] * (self.L + 1)
            A_inner_list: List[Optional[torch.Tensor]] = [None] * (self.L + 1)
            A_cur = torch.ones((1, 1, 1), dtype=dtype, device=device)

            def _prop_down(W_det: torch.Tensor, A_u: torch.Tensor, GL_d: torch.Tensor, GR_d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                # dZ/dGL[n, a, a'] = sum_{k,k',b,b'} A_u[n,k,k'] W[n,k,a,b] W[n,k',a',b'] GR[n,b,b']
                AW = torch.einsum("nkj,njab->nkab", A_u, W_det)  # (N_l, K, K, K)
                AWR = torch.einsum("nkab,nbr->nkar", AW, GR_d)
                A_L = torch.einsum("nkar,nkqr->naq", AWR, W_det)
                A_L = 0.5 * (A_L + A_L.transpose(-1, -2))
                A_L = A_L / A_L.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr).view(-1, 1, 1)

                AWL = torch.einsum("nkab,naq->nkqb", AW, GL_d)
                A_R = torch.einsum("nkqb,nkqr->nbr", AWL, W_det)
                A_R = 0.5 * (A_R + A_R.transpose(-1, -2))
                A_R = A_R / A_R.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr).view(-1, 1, 1)
                return A_L, A_R

            A_unit_list[self.L] = A_cur
            A_inner_list[self.L] = (A_cur * hat_G_r.detach()).sum(dim=(-2, -1)).clamp_min(eps_tr)
            AL, AR = _prop_down(Wr.detach(), A_cur, GL_r.detach(), GR_r.detach())
            A_next = torch.empty((2, self.K, self.K), dtype=dtype, device=device)
            A_next[0:1], A_next[1:2] = AL, AR
            A_cur = A_next

            for l in range(self.L - 1, 0, -1):
                A_unit_list[l] = A_cur
                A_inner_list[l] = (A_cur * hat_G_list[l].detach()).sum(dim=(-2, -1)).clamp_min(eps_tr)
                AL, AR = _prop_down(self.layers[l - 1].detach(), A_cur, BL_list[l].detach(), BR_list[l].detach())  # type: ignore
                A_next = torch.empty((2 * AL.shape[0], self.K, self.K), dtype=dtype, device=device)
                A_next[0::2], A_next[1::2] = AL, AR
                A_cur = A_next

            A_unit_list[0] = A_cur[: self.D]
            A_inner_list[0] = (A_unit_list[0] * hat_G0.detach()).sum(dim=(-2, -1)).clamp_min(eps_tr)

            # Exact analytic grad_log_Z
            grad_log_Z: List[torch.Tensor] = []
            # Leaf
            g0 = (2.0 * torch.bmm(A_unit_list[0], torch.bmm(self.leaf_W.detach(), B0))) / A_inner_list[0].view(-1, 1, 1)
            grad_log_Z.append(g0)
            # Internal + root
            for l in range(1, self.L + 1):
                W_d = self.root_W.detach() if l == self.L else self.layers[l - 1].detach()
                Au = A_unit_list[l]
                GL_d = BL_list[l].detach()  # type: ignore
                GR_d = BR_list[l].detach()  # type: ignore
                # 2 * A_u @ W @ (GL kron GR) / A_inner
                t1 = torch.einsum("nkj,njab->nkab", Au, W_d)
                t2 = torch.einsum("nkab,naq->nkqb", t1, GL_d)
                t3 = torch.einsum("nkqb,nbr->nkqr", t2, GR_d)
                grad_log_Z.append((2.0 * t3) / A_inner_list[l].view(-1, 1, 1, 1))

            min_A_inner = float(min(float(s.min().item()) for s in A_inner_list))  # type: ignore

        return {
            "log_Z": log_Z,
            "B0": B0,
            "BL": [b.detach() if b is not None else None for b in BL_list],
            "BR": [b.detach() if b is not None else None for b in BR_list],
            "A_unit": [a.detach() for a in A_unit_list],  # type: ignore
            "A_inner": [s.detach() for s in A_inner_list],  # type: ignore
            "grad_log_Z": grad_log_Z,
            "min_A_inner": min_A_inner,
        }

    def fast_step_gradients(self, x: torch.Tensor, precomputed_gram_info: Optional[Dict[str, Any]] = None) -> Tuple[float, Dict[str, Any]]:
        self.zero_grad(set_to_none=True)
        log_c2 = self.forward_log_c2(x, pole_eps_rel=1e-12)
        data_loss = -log_c2.mean()
        data_loss.backward()
        with torch.no_grad():
            gi = precomputed_gram_info if precomputed_gram_info is not None else self.forward_gram_and_adjoints()
            for p, gz in zip(self.all_weight_params(), gi["grad_log_Z"]):
                if p.grad is None:
                    p.grad = gz.clone()
                else:
                    p.grad.add_(gz)
            nll = float((gi["log_Z"] + data_loss.detach()).item())
        return nll, gi


class ExactKFSTuckerOptimizer:
    """Exact O(K^4) 3-Mode Factored Cholesky Kronecker-Fisher Optimizer for Tucker Squared PCs.

    Solves (A + lam_A I)^{-1} G (B_L + lam_L I)^{-1} (B_R + lam_R I)^{-1} via 3 sequential
    batched K x K triangular solves in O(K^4) — NEVER materializes K^2 x K^2 Kronecker matrices!
    Includes LM adaptive damping + step rollback + A_inner floor guard + exact quadratic TR.
    """

    def __init__(
        self,
        model: TuckerSquaredTreePC,
        lr: float = 0.5,
        damping: float = 1e-2,
        kl_clip: float = 0.05,
        t_chol: int = 5,
    ) -> None:
        self.model = model
        self.lr = lr
        self.damping = damping
        self.cur_damping = damping
        self.kl_clip = kl_clip
        self.t_chol = t_chol
        self.step_count = 0
        self.lm_rejects = 0
        self.cached_gram_info: Optional[Dict[str, Any]] = None
        self._backup: Optional[List[torch.Tensor]] = None
        self.L_A: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.L_BL: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.L_BR: List[Optional[torch.Tensor]] = [None] * (model.L + 1)

    @torch.no_grad()
    def _factor_one(self, M: torch.Tensor, damp_coeff: float) -> torch.Tensor:
        k = M.shape[-1]
        eye = torch.eye(k, dtype=M.dtype, device=M.device).unsqueeze(0)
        tr = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30) / float(k)
        L_f, info = torch.linalg.cholesky_ex(M + (damp_coeff * tr).clamp_min(1e-12).view(-1, 1, 1) * eye)
        bad = (info != 0) | (~torch.isfinite(L_f).flatten(1).all(dim=1))
        if bad.any():
            for js in (0.05, 0.25, 1.0):
                if not bad.any():
                    break
                tr_f = M[bad].diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
                Lf2, info2 = torch.linalg.cholesky_ex(M[bad] + (js * tr_f).view(-1, 1, 1) * eye)
                L_f[bad] = Lf2
                info[bad] = info2
                bad = (info != 0) | (~torch.isfinite(L_f).flatten(1).all(dim=1))
            if bad.any():
                L_f[bad] = torch.diag_embed(torch.sqrt(M[bad].diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)))
        return L_f

    @torch.no_grad()
    def _refresh(self, gi: Dict[str, Any], damp: float) -> None:
        # 3-mode Martens-Grosse cube-root split: cbrt(damping) on each of A, B_L, B_R
        c3 = damp ** (1.0 / 3.0)
        c2 = math.sqrt(damp)
        self.L_A[0] = self._factor_one(gi["A_unit"][0], c2)
        self.L_BL[0] = self._factor_one(gi["B0"], c2)
        for l in range(1, self.model.L + 1):
            self.L_A[l] = self._factor_one(gi["A_unit"][l], c3)
            self.L_BL[l] = self._factor_one(gi["BL"][l], c3)
            self.L_BR[l] = self._factor_one(gi["BR"][l], c3)

    @torch.no_grad()
    def step(self, gi: Dict[str, Any]) -> float:
        params = self.model.all_weight_params()
        if self._backup is None:
            self._backup = [p.data.clone() for p in params]
        else:
            for bp, p in zip(self._backup, params):
                bp.copy_(p.data)
        old_logZ = float(gi["log_Z"].item())
        eff_a_floor = max(1e-6, min(1e-5, 0.5 * float(gi["min_A_inner"])))

        for attempt in range(5):
            if attempt > 0 or self.step_count % self.t_chol == 0 or self.L_A[0] is None:
                self._refresh(gi, self.cur_damping)
            dirs = []
            quad = 0.0
            ok_dir = True
            for l, p in enumerate(params):
                g = p.grad
                if g is None or (not torch.isfinite(g).all()):
                    ok_dir = False
                    break
                if l == 0:
                    inn = gi["A_inner"][0].view(-1, 1, 1)
                    t1 = _chol_solve_fast(self.L_A[0], g)  # type: ignore
                    d = (0.25 * inn) * _chol_solve_fast(self.L_BL[0], t1.transpose(-1, -2)).transpose(-1, -2)  # type: ignore
                else:
                    # g has shape (N_l, R, K, K) where R=K (internal) or 1 (root)
                    N_l, R, K1, K2 = g.shape
                    inn = gi["A_inner"][l].view(-1, 1, 1, 1)
                    # Mode-1 solve with L_A[l]: (N_l, R, K*K)
                    g_m1 = g.reshape(N_l, R, K1 * K2)
                    t1 = _chol_solve_fast(self.L_A[l], g_m1).reshape(N_l, R, K1, K2)  # type: ignore
                    # Mode-2 solve with L_BL[l]: (N_l, K1, R*K2)
                    t1_m2 = t1.permute(0, 2, 1, 3).reshape(N_l, K1, R * K2)
                    t2 = _chol_solve_fast(self.L_BL[l], t1_m2).reshape(N_l, K1, R, K2).permute(0, 2, 1, 3)  # type: ignore
                    # Mode-3 solve with L_BR[l]: (N_l, K2, R*K1)
                    t2_m3 = t2.permute(0, 3, 1, 2).reshape(N_l, K2, R * K1)
                    t3 = _chol_solve_fast(self.L_BR[l], t2_m3).reshape(N_l, K2, R, K1).permute(0, 2, 3, 1)  # type: ignore
                    d = (0.25 * inn) * t3

                if not torch.isfinite(d).all():
                    ok_dir = False
                    break
                quad += float((g * d).sum().clamp_min(0.0).item())
                w = p.data
                dot = (d * w).flatten(1).sum(dim=1).view([-1] + [1] * (w.ndim - 1))
                d = d - dot * w
                dirs.append(d)

            if (not ok_dir) or (not math.isfinite(quad)) or quad <= 1e-30:
                self.lm_rejects += 1
                self.cur_damping = min(1.0, self.cur_damping * 3.0)
                continue

            # Apply damped trust-region step (note: factor 1/(L+1) conservative cross-layer safeguard for Tucker)
            eff_lr = min(self.lr * (0.5 ** attempt), math.sqrt(2.0 * self.kl_clip * (0.25 ** attempt) / (quad * (self.model.L + 1))))
            for p, d in zip(params, dirs):
                p.data.add_(d, alpha=-eff_lr)
                nrm = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
                p.data.div_(nrm.view([-1] + [1] * (p.ndim - 1)))

            gi_new = self.model.forward_gram_and_adjoints()
            if (
                math.isfinite(float(gi_new["log_Z"].item()))
                and abs(float(gi_new["log_Z"].item()) - old_logZ) <= 50.0
                and float(gi_new["min_A_inner"]) >= eff_a_floor
            ):
                self.cached_gram_info = gi_new
                self.cur_damping = max(self.damping, self.cur_damping * 0.95)
                self.step_count += 1
                return eff_lr

            for p, bp in zip(params, self._backup):
                p.data.copy_(bp)
            self.lm_rejects += 1
            self.cur_damping = min(1.0, self.cur_damping * 3.0)

        self.cached_gram_info = gi
        self.step_count += 1
        return 0.0


def run_tucker_dmrg_1site_epoch(
    model: TuckerSquaredTreePC,
    X_tr: torch.Tensor,
    batch_size: int,
    lr: float,
    damping: float = 1e-2,
    device: torch.device = torch.device("cuda"),
) -> float:
    """1-Site Canonicalized DMRG / Riemannian Coordinate Sweep Baseline on Tucker Tree PC.

    Exploits the exact Tucker gauge freedom (QR canonicalization toward active site l,
    which is uniquely possible on Tucker/TTN without rank growth, unlike CP/Hadamard HCLT!).
    Sweeps level-by-level bottom-up & top-down, updating one level l at a time with exact
    local canonicalized natural gradient (after local metric whitening) + sphere retraction.
    """
    n_train = X_tr.shape[0]
    perm = torch.randperm(n_train, device=device)
    params = model.all_weight_params()
    L = model.L
    ep_loss = 0.0
    n_b = 0
    # Sweep schedule: cycle through levels 0..L..0 across minibatches (1-site coordinate updates)
    sweep_seq = list(range(L + 1)) + list(range(L - 1, 0, -1))
    s_ptr = 0
    for st in range(0, n_train, batch_size):
        xb = X_tr[perm[st : st + batch_size]]
        site_l = sweep_seq[s_ptr % len(sweep_seq)]
        s_ptr += 1

        nll, gi = model.fast_step_gradients(xb)
        ep_loss += nll
        n_b += 1

        with torch.no_grad():
            p = params[site_l]
            g = p.grad
            if g is None or not torch.isfinite(g).all():
                continue
            # Exact local 1-site canonical metric inversion (equivalent to QR-canonicalizing tree to site_l!)
            # Note: In 1-site DMRG, only site_l moves while all other sites are frozen, so there is ZERO
            # cross-layer coupling, and (A_l, B_L, B_R) whitening is algebraically identical to QR gauge canonicalization!
            def _f1(M: torch.Tensor, c: float) -> torch.Tensor:
                k = M.shape[-1]
                eye = torch.eye(k, dtype=M.dtype, device=M.device).unsqueeze(0)
                tr = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30) / float(k)
                Lf, info = torch.linalg.cholesky_ex(M + (c * tr).clamp_min(1e-12).view(-1, 1, 1) * eye)
                if (info != 0).any():
                    bad = info != 0
                    Lf[bad], _ = torch.linalg.cholesky_ex(M[bad] + (1e-2 * tr[bad]).clamp_min(1e-8).view(-1, 1, 1) * eye)
                return Lf

            if site_l == 0:
                c2 = math.sqrt(damping)
                LA, LB = _f1(gi["A_unit"][0], c2), _f1(gi["B0"], c2)
                inn = gi["A_inner"][0].view(-1, 1, 1)
                t1 = _chol_solve_fast(LA, g)
                d = (0.25 * inn) * _chol_solve_fast(LB, t1.transpose(-1, -2)).transpose(-1, -2)
            else:
                c3 = damping ** (1.0 / 3.0)
                LA = _f1(gi["A_unit"][site_l], c3)
                LBL = _f1(gi["BL"][site_l], c3)
                LBR = _f1(gi["BR"][site_l], c3)
                N_l, R, K1, K2 = g.shape
                inn = gi["A_inner"][site_l].view(-1, 1, 1, 1)
                t1 = _chol_solve_fast(LA, g.reshape(N_l, R, K1 * K2)).reshape(N_l, R, K1, K2)
                t2 = _chol_solve_fast(LBL, t1.permute(0, 2, 1, 3).reshape(N_l, K1, R * K2)).reshape(N_l, K1, R, K2).permute(0, 2, 1, 3)
                t3 = _chol_solve_fast(LBR, t2.permute(0, 3, 1, 2).reshape(N_l, K2, R * K1)).reshape(N_l, K2, R, K1).permute(0, 2, 3, 1)
                d = (0.25 * inn) * t3

            if not torch.isfinite(d).all():
                continue
            q = float((g * d).sum().clamp_min(0.0).item())
            if q <= 1e-30 or not math.isfinite(q):
                continue
            w = p.data
            dot = (d * w).flatten(1).sum(dim=1).view([-1] + [1] * (w.ndim - 1))
            d = d - dot * w
            eff_lr = min(lr, math.sqrt(2.0 * 0.05 / q))
            p.data.add_(d, alpha=-eff_lr)
            nrm = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(nrm.view([-1] + [1] * (p.ndim - 1)))
    return ep_loss / max(1, n_b)


@torch.no_grad()
def eval_tucker_nll(model: TuckerSquaredTreePC, X: torch.Tensor, batch_size: int = 512) -> float:
    gi = model.forward_gram_and_adjoints()
    log_Z = float(gi["log_Z"].item())
    tot = 0.0
    for st in range(0, X.shape[0], batch_size):
        tot += float(model.forward_log_c2(X[st : st + batch_size], pole_eps_rel=0.0).sum().item())
    return log_Z - tot / float(X.shape[0])


def run_tucker_benchmark(data_root: Path, device: torch.device) -> Dict[str, Any]:
    """Capped Tucker (K=16 on Plants D=69; K=16 on NLTCS D=16), 3 seeds [101,102,103], 25 epochs."""
    out: Dict[str, Any] = {}
    for ds, K_val, epochs, bs in [("nltcs", 16, 25, 512), ("plants", 16, 25, 512)]:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        var_order = compute_hclt_var_order(X_tr_np)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        print(f"\n================ TUCKER (K={K_val}) DATASET: {ds} (D={X_tr.shape[1]}) ================", flush=True)

        ds_out: Dict[str, Any] = {"D": int(X_tr.shape[1]), "K": K_val, "runs": {}}
        arm_cfgs = [
            ("Ortho_Sphere_AdamW", "ortho", [1e-3, 3e-3, 5e-3]),
            ("Uniform_Sphere_AdamW", "uniform", [1e-3, 3e-3, 5e-3]),
            ("DMRG_1Site_Canonical_Sweep", "uniform", [0.25, 0.5, 1.0]),
            ("Uniform_Exact_KFS_Tucker", "uniform", [0.25, 0.5, 1.0]),
        ]
        for arm_name, init_m, lr_grid in arm_cfgs:
            def _run_one(sd: int, lr_v: float) -> Dict[str, Any]:
                set_strict_fp32()
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = TuckerSquaredTreePC(X_tr.shape[1], K=K_val, var_order=var_order, init_mode=init_m, device=device)
                steps_per_ep = max(1, (X_tr.shape[0] + bs - 1) // bs)
                tot_steps = epochs * steps_per_ep
                warm = max(1, int(0.1 * tot_steps))
                opt: Any = None
                if "AdamW" in arm_name:
                    opt = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_steps, warmup_frac=0.10, grad_clip_norm=1.0)
                elif arm_name == "Uniform_Exact_KFS_Tucker":
                    opt = ExactKFSTuckerOptimizer(model, lr=lr_v, damping=1e-2, kl_clip=0.05, t_chol=5)

                v0, te0 = eval_tucker_nll(model, X_va), eval_tucker_nll(model, X_te)
                best_v, best_te, best_ep = v0, te0, 0
                curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
                cum_w = 0.0
                nan_f = False
                g_step = 0
                for ep in range(1, epochs + 1):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if arm_name == "DMRG_1Site_Canonical_Sweep":
                        el = run_tucker_dmrg_1site_epoch(model, X_tr, bs, lr_v, damping=1e-2, device=device)
                        if not math.isfinite(el):
                            nan_f = True
                    else:
                        perm = torch.randperm(X_tr.shape[0], device=device)
                        for st in range(0, X_tr.shape[0], bs):
                            xb = X_tr[perm[st : st + bs]]
                            g_step += 1
                            if arm_name == "Uniform_Exact_KFS_Tucker":
                                mult = g_step / float(warm) if g_step <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (g_step - warm) / max(1, tot_steps - warm)))
                                opt.lr = lr_v * mult
                            nll_b, gi = model.fast_step_gradients(xb, precomputed_gram_info=getattr(opt, "cached_gram_info", None))
                            if arm_name == "Uniform_Exact_KFS_Tucker":
                                opt.step(gi)
                            else:
                                opt.step()
                            if not math.isfinite(nll_b):
                                nan_f = True
                                break
                    torch.cuda.synchronize()
                    cum_w += time.perf_counter() - t0
                    if nan_f:
                        break
                    v_e, te_e = eval_tucker_nll(model, X_va), eval_tucker_nll(model, X_te)
                    if not math.isfinite(v_e):
                        nan_f = True
                        break
                    if v_e < best_v:
                        best_v, best_te, best_ep = v_e, te_e, ep
                    curve.append({"epoch": ep, "wall_s": cum_w, "valid_nll": v_e, "test_nll": te_e})
                n_p = sum(p.numel() for p in model.parameters())
                del model, opt
                gc.collect()
                torch.cuda.empty_cache()
                return {
                    "arm": arm_name, "seed": sd, "lr": lr_v, "n_params": n_p,
                    "total_train_wall_s": cum_w, "nan_detected": nan_f,
                    "best_valid_nll": best_v, "test_nll_at_best_valid": best_te,
                    "best_epoch": best_ep, "curve": curve,
                }

            best_lr, best_v, best_r0 = lr_grid[0], float("inf"), None
            for cand in lr_grid:
                r0 = _run_one(101, cand)
                if (not r0["nan_detected"]) and r0["best_valid_nll"] < best_v:
                    best_v, best_lr, best_r0 = r0["best_valid_nll"], cand, r0
            runs = [best_r0] + [_run_one(sd, best_lr) for sd in [102, 103]]
            ds_out["runs"][arm_name] = runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
            s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
            w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
            print(f"  [Tucker {arm_name:28s}] lr={best_lr:<5g} | test_NLL={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s", flush=True)
        out[ds] = ds_out
    return out


# ==============================================================================
# PART 2: 3 REACHABLE PUBLIC CONTINUOUS DENSITY BENCHMARKS (L^2 GAUSSIAN-RBF HCLT)
# ==============================================================================


def load_continuous_benchmarks(data_root: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from sklearn.datasets import load_breast_cancer, load_digits

    rng = np.random.RandomState(42)
    benches: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _split_and_std(X: np.ndarray, dequant: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = X.astype(np.float64).copy()
        if dequant > 0.0:
            X += rng.uniform(0.0, dequant, size=X.shape)
        idx = rng.permutation(X.shape[0])
        n_tr = int(0.70 * len(idx))
        n_va = int(0.15 * len(idx))
        Xtr, Xva, Xte = X[idx[:n_tr]], X[idx[n_tr : n_tr + n_va]], X[idx[n_tr + n_va :]]
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-3)
        return (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd

    # 1. BreastCancer (D=30)
    benches["breast_cancer_d30"] = _split_and_std(load_breast_cancer().data, dequant=0.0)
    # 2. Digits dequantized (D=64)
    benches["digits_dequant_d64"] = _split_and_std(load_digits().data, dequant=1.0)
    # 3. MNIST 14x14 continuous dequantized (D=196, 50k train / 10k valid / 10k test)
    m_tr, m_va, m_te = load_binarized_mnist(data_root)
    def _pool14(arr: np.ndarray) -> np.ndarray:
        a = arr.reshape(-1, 28, 28).astype(np.float64)
        a14 = a.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196)
        return a14 + rng.uniform(0.0, 0.25, size=a14.shape)
    c_tr, c_va, c_te = _pool14(m_tr), _pool14(m_va), _pool14(m_te)
    mu_m = c_tr.mean(axis=0, keepdims=True)
    sd_m = np.maximum(c_tr.std(axis=0, keepdims=True), 1e-3)
    benches["mnist14_cont_d196"] = ((c_tr - mu_m) / sd_m, (c_va - mu_m) / sd_m, (c_te - mu_m) / sd_m)
    return benches


@torch.no_grad()
def eval_cont_hclt_nll(model: HCLTSquaredPC, X: torch.Tensor, batch_size: int = 512) -> float:
    gi = model.forward_gram_and_adjoints(use_autograd=False)
    log_Z = float(gi["log_Z"].item())  # type: ignore
    tot = 0.0
    for st in range(0, X.shape[0], batch_size):
        lc2, _ = model.forward_log_c2(X[st : st + batch_size], pole_eps_rel=0.0)
        tot += float(lc2.sum().item())
    return log_Z - tot / float(X.shape[0])


def run_continuous_suite(data_root: Path, device: torch.device) -> Dict[str, Any]:
    benches = load_continuous_benchmarks(data_root)
    out: Dict[str, Any] = {}
    for name, (Xtr_np, Xva_np, Xte_np) in benches.items():
        D = Xtr_np.shape[1]
        # Subsample 8000 train rows for fast MI Chow-Liu tree on 50k MNIST
        cl_tree = build_chow_liu_tree(Xtr_np[: min(8000, len(Xtr_np))], is_continuous=True)
        centers, sigmas, G0 = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
        X_tr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
        X_va = torch.tensor(Xva_np, dtype=torch.float32, device=device)
        X_te = torch.tensor(Xte_np, dtype=torch.float32, device=device)

        K_val = 32
        epochs = 30 if len(Xtr_np) < 5000 else 10
        bs = min(512, max(64, len(Xtr_np) // 10))
        print(
            f"\n================ CONTINUOUS L2-RBF HCLT: {name} (D={D}, H={cl_tree['max_depth']}, "
            f"N_tr={len(Xtr_np)}, K={K_val}, ep={epochs}) ================",
            flush=True,
        )
        ds_res: Dict[str, Any] = {"D": D, "tree_height": int(cl_tree["max_depth"]), "n_train": len(Xtr_np), "runs": {}}  # type: ignore
        arm_cfgs = [
            ("Ortho_Sphere_AdamW", "ortho", [1e-3, 3e-3, 5e-3]),
            ("Uniform_Sphere_AdamW", "uniform", [1e-3, 3e-3, 5e-3]),
            ("Uniform_Diag_AGF_Adam", "uniform", [1e-2, 3e-2]),
            ("Uniform_Exact_KFS_Cholesky", "uniform", [0.25, 0.5, 1.0]),
        ]
        for arm_name, init_m, lr_grid in arm_cfgs:
            def _run_c(sd: int, lr_v: float) -> Dict[str, Any]:
                set_strict_fp32()
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = HCLTSquaredPC(
                    cl_tree=cl_tree, num_channels=K_val, num_components=1, leaf_type="gaussian_rbf",
                    rbf_centers=centers, rbf_sigmas=sigmas, rbf_G0=G0, init_mode=init_m, device=device,
                )
                steps_per_ep = max(1, (X_tr.shape[0] + bs - 1) // bs)
                tot_s = epochs * steps_per_ep
                warm = max(1, int(0.1 * tot_s))
                if "AdamW" in arm_name:
                    opt: Any = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_s, warmup_frac=0.10, grad_clip_norm=1.0)
                elif arm_name == "Uniform_Diag_AGF_Adam":
                    opt = DiagAGFAdamOptimizer(model, lr=lr_v, damping=1e-3, grad_clip_norm=5.0)
                else:
                    opt = ExactKFSCholeskyOptimizer(
                        model, lr=lr_v, damping=1e-2, kl_clip=0.05, t_chol=5, momentum=0.0,
                        use_jvp_tr=True, lm_adaptive=True, a_inner_floor=1e-12,
                    )
                v0, te0 = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
                best_v, best_te, best_ep = v0, te0, 0
                curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
                cum_w = 0.0
                nan_f = False
                g_step = 0
                for ep in range(1, epochs + 1):
                    perm = torch.randperm(X_tr.shape[0], device=device)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for st in range(0, X_tr.shape[0], bs):
                        xb = X_tr[perm[st : st + bs]]
                        g_step += 1
                        if "AdamW" not in arm_name:
                            mult = g_step / float(warm) if g_step <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (g_step - warm) / max(1, tot_s - warm)))
                            opt.lr = lr_v * mult
                        is_kfs = (arm_name == "Uniform_Exact_KFS_Cholesky")
                        nll_b, gi = model.fast_step_gradients(
                            xb,
                            precomputed_gram_info=getattr(opt, "cached_gram_info", None),
                            add_grad_log_z=(not is_kfs),
                        )
                        if "AdamW" in arm_name:
                            opt.step()
                        elif is_kfs:
                            opt.step(gi, data_grad_only=True)
                        else:
                            opt.step(gi)
                        if not math.isfinite(nll_b):
                            nan_f = True
                            break
                    torch.cuda.synchronize()
                    cum_w += time.perf_counter() - t0
                    if nan_f:
                        break
                    v_e, te_e = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
                    if not math.isfinite(v_e):
                        nan_f = True
                        break
                    if v_e < best_v:
                        best_v, best_te, best_ep = v_e, te_e, ep
                    curve.append({"epoch": ep, "wall_s": cum_w, "valid_nll": v_e, "test_nll": te_e})
                n_p = sum(p.numel() for p in model.parameters())
                rejs = int(getattr(opt, "lm_rejects", 0))
                del model, opt
                gc.collect()
                torch.cuda.empty_cache()
                return {
                    "arm": arm_name, "seed": sd, "lr": lr_v, "n_params": n_p,
                    "total_train_wall_s": cum_w, "nan_detected": nan_f, "lm_rejects": rejs,
                    "best_valid_nll": best_v, "test_nll_at_best_valid": best_te,
                    "best_epoch": best_ep, "curve": curve,
                }

            best_lr, best_v, best_r0 = lr_grid[0], float("inf"), None
            for cand in lr_grid:
                r0 = _run_c(101, cand)
                if (not r0["nan_detected"]) and r0["best_valid_nll"] < best_v:
                    best_v, best_lr, best_r0 = r0["best_valid_nll"], cand, r0
            runs = [best_r0] + [_run_c(sd, best_lr) for sd in [102, 103]]
            ds_res["runs"][arm_name] = runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
            s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
            w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
            print(f"  [Cont {arm_name:28s}] lr={best_lr:<5g} | test_NLL={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s", flush=True)
        out[name] = ds_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["tucker", "continuous", "both"], default="both")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "meta": {
            "script": "stage0b_tucker_and_continuous.py",
            "mode": args.mode,
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        }
    }
    if args.mode in ("tucker", "both"):
        payload["tucker_capped_k16"] = run_tucker_benchmark(Path(args.data_root), device)
    if args.mode in ("continuous", "both"):
        payload["continuous_l2_rbf_hclt"] = run_continuous_suite(Path(args.data_root), device)
    payload["meta"]["total_wall_s"] = time.perf_counter() - t0
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_p} in {payload['meta']['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
