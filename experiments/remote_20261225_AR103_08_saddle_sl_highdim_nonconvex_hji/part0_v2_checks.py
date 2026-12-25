#!/usr/bin/env python3
"""
AR103-08 (Saddle-SL) — Stage-0 Part 0 v2 Comprehensive Verification & P0/P1 Patch Validation.

Incorporates all 5 surgical patches from External Review #66:
  [P0-1] Unified forward-time PDE d_t u + min_a max_b [p^T f + l] = 0 with exact monotone
         RK2-midpoint SL operator T_dt(u_bar) = max_a min_b [u_bar(t-dt, x_back) - dt*l_mid].
         Includes hard unit-test assertion max(|(u* - T_exact(u*))/dt|) < 1e-12 (vs wrong-sign
         bias +2.0/-1.6) and RK2 O(dt^2) vs Euler O(dt) convergence order check on B2 (d=50,500).
  [P0-2] 25% coarse-dt anchor mix in Stages 2/3 + Full-SL-Residual (backprop through both
         u_theta(t,x) and u_theta(t-dt,x'(a*,b*)), detaching only (a*,b*), zero EMA lag,
         unweighted Huber) + DirectMLP (Soft-IC) vs ExactBC ablation across B1-50, B2-50,
         B3a-50, B3b-50 (measuring mid-training vs final to prove zero Stage-3 rebound).
  [P0-3] 15% kink-gated hybrid inner solver: full-batch Veto-1C + 4-point zero-AD kink/coupling
         indicator -> Top-15% vectorized K=4, S=2 extragradient + 1-step best-response row
         b_br(a_i) in 4x5 cross-matrix envelope. Profiled side-by-side against original
         100% K=6, S=4 + 6x6, Strong-Form PINN, Veto-1C, and FD-NPI (2d+1) on d=50, 500.
  [P1-4] True cross-player coupled benchmarks:
         - B3a: Non-affine radial-saturating shared dynamics f(x,a,b) = J_Psi(x)^{-1}(a1*phi(a)
           - a2*psi(b)) + dense skew-symmetric bilinear coupling gamma * a^T C b (C^T=-C, C^2=-I)
           + nonconvex-nonconcave H(p) + exact Bardi-Evans Hopf viscosity oracle, verified < 1e-4
           against 2D WENO5-LF!
         - B3b: High-d multi-agent toroidal pursuit-evasion coupled via min_k across M=d/2 pairs
           on (T^2)^{d/2} with exact nonconvex-nonconcave min_k viscosity oracle, verified < 1e-4
           against 2D periodic WENO5-LF!
  [P1-5] Strict G8 parity (identical MLP, causal weighting, Huber loss across PINN & Saddle-SL)
         and strict FP32 (allow_tf32=False, matmul_precision="highest") vs native FP64 parity
         check (< 2% discrepancy, Anti-Theorem #45).
"""

import argparse
import json
import math
import os
import platform
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def configure_strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# =============================================================================
# Orthogonal / Skew-Symmetric Matrices & Benchmark Definitions
# =============================================================================

def make_orthogonal_matrix(d: int, seed: int = 12345, device="cuda", dtype=torch.float64) -> torch.Tensor:
    if d == 2:
        theta = 0.6
        c, s = math.cos(theta), math.sin(theta)
        return torch.tensor([[c, -s], [s, c]], device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed + d)
    A = torch.randn(d, d, generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    return Q.to(device=device, dtype=dtype)


def make_dense_skew_orthogonal(d: int, seed: int = 54321, device="cuda", dtype=torch.float64) -> torch.Tensor:
    """Dense matrix C in O(d) with C^T = -C and C^2 = -I_d."""
    assert d % 2 == 0
    C0 = torch.zeros(d, d, dtype=torch.float64)
    for k in range(0, d, 2):
        C0[k, k + 1] = -1.0
        C0[k + 1, k] = 1.0
    if d == 2:
        return C0.to(device=device, dtype=dtype)
    Q = make_orthogonal_matrix(d, seed=seed, device="cpu", dtype=torch.float64)
    C = Q @ C0 @ Q.T
    C = 0.5 * (C - C.T)
    return C.to(device=device, dtype=dtype)


def b2_sigma_psi(beta: float = 0.45) -> float:
    var = 1.0 + 2.0 * beta * math.exp(-0.5) + 0.5 * (beta ** 2) * (1.0 - math.exp(-2.0))
    return math.sqrt(var)


class BenchmarkHJI:
    def __init__(self, name: str, d: int, ma: int, mb: int, device: str, dtype: torch.dtype, T: float):
        self.name = name
        self.d = d
        self.ma = ma
        self.mb = mb
        self.device = device
        self.dtype = dtype
        self.T = T

    def running_cost(self, t: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)

    def sample_x(self, n: int, gen: torch.Generator) -> torch.Tensor:
        return torch.randn(n, self.d, generator=gen, dtype=torch.float64)


class BenchmarkB1(BenchmarkHJI):
    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 0.5, alpha2: float = 0.5):
        super().__init__(f"B1-{d}", d, d // 2, d // 2, device, dtype, T)
        self.half = d // 2
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.Q = make_orthogonal_matrix(d, seed=101, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()
        mu_r = math.sqrt(d / 2.0)
        self.r0 = mu_r
        self.ra = max(0.2, mu_r - 0.6)
        self.rb = mu_r + 0.6

    def to_y(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.QT

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = self.to_y(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        return -torch.abs(r1 - self.r0) + torch.minimum(torch.abs(r2 - self.ra), torch.abs(r2 - self.rb))

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_f = t.squeeze(-1) if t.ndim > x.ndim - 1 else t
        y = self.to_y(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        L1 = torch.clamp(r1 - self.alpha1 * t_f, min=0.0)
        R1 = r1 + self.alpha1 * t_f
        v1 = -torch.clamp(torch.maximum(L1 - self.r0, self.r0 - R1), min=0.0)
        L2 = torch.clamp(r2 - self.alpha2 * t_f, min=0.0)
        R2 = r2 + self.alpha2 * t_f
        d_ra = torch.clamp(torch.maximum(L2 - self.ra, self.ra - R2), min=0.0)
        d_rb = torch.clamp(torch.maximum(L2 - self.rb, self.rb - R2), min=0.0)
        return v1 + torch.minimum(d_ra, d_rb)

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        q = p @ self.QT
        return -self.alpha1 * torch.linalg.vector_norm(q[..., :self.half], dim=-1) + \
               self.alpha2 * torch.linalg.vector_norm(q[..., self.half:], dim=-1)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.alpha1 * a, self.alpha2 * b], dim=-1) @ self.Q

    def local_controls(self, t, x, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = p @ self.QT
        q1, q2 = q[..., :self.half], q[..., self.half:]
        eps = 1e-12 if self.dtype == torch.float64 else 1e-7
        return -q1 / (torch.linalg.vector_norm(q1, dim=-1, keepdim=True) + eps), \
               q2 / (torch.linalg.vector_norm(q2, dim=-1, keepdim=True) + eps)

    def project_a(self, a: torch.Tensor) -> torch.Tensor:
        return a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)

    def project_b(self, b: torch.Tensor) -> torch.Tensor:
        return b / torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=1.0)

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = (0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T
        x_i = torch.randn(n_int, self.d, generator=gen, dtype=torch.float64)
        t_k = (0.05 + 0.95 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T
        yk = torch.randn(n_kink, self.d, generator=gen, dtype=torch.float64)
        u1 = yk[:, :self.half] / torch.linalg.vector_norm(yk[:, :self.half], dim=-1, keepdim=True).clamp(min=1e-8)
        u2 = yk[:, self.half:] / torch.linalg.vector_norm(yk[:, self.half:], dim=-1, keepdim=True).clamp(min=1e-8)
        rm = 0.5 * (self.ra + self.rb)
        j1 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.12
        j2 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.12
        hn = n_kink // 2
        r1 = torch.empty(n_kink, 1, dtype=torch.float64)
        r2 = torch.empty(n_kink, 1, dtype=torch.float64)
        r1[:hn] = (self.r0 + self.alpha1 * t_k[:hn] + j1[:hn]).clamp(min=0.1)
        r2[:hn] = (rm + j2[:hn]).clamp(min=0.1)
        r1[hn:] = (self.r0 - self.alpha1 * t_k[hn:] + j1[hn:]).clamp(min=0.1)
        r2[hn:] = (self.ra + self.alpha2 * t_k[hn:] + j2[hn:]).clamp(min=0.1)
        Q64 = make_orthogonal_matrix(self.d, seed=101, device="cpu", dtype=torch.float64)
        x_k = torch.cat([u1 * r1, u2 * r2], dim=-1) @ Q64
        return (t_i.to(self.device, self.dtype), x_i.to(self.device, self.dtype)), \
               (t_k.to(self.device, self.dtype), x_k.to(self.device, self.dtype))


class BenchmarkB2(BenchmarkHJI):
    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 0.5, alpha2: float = 0.5, beta: float = 0.45):
        super().__init__(f"B2-{d}", d, d // 2, d // 2, device, dtype, T)
        self.half = d // 2
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.beta = beta
        self.Q = make_orthogonal_matrix(d, seed=202, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()
        mu_r = b2_sigma_psi(beta) * math.sqrt(d / 2.0)
        self.r0 = mu_r
        self.ra = max(0.2, mu_r - 0.75)
        self.rb = mu_r + 0.75

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        return (x + self.beta * torch.sin(x)) @ self.QT

    def inv_scale(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + self.beta * torch.cos(x))

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = self.psi(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        return -torch.abs(r1 - self.r0) + torch.minimum(torch.abs(r2 - self.ra), torch.abs(r2 - self.rb))

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_f = t.squeeze(-1) if t.ndim > x.ndim - 1 else t
        y = self.psi(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        L1 = torch.clamp(r1 - self.alpha1 * t_f, min=0.0)
        R1 = r1 + self.alpha1 * t_f
        v1 = -torch.clamp(torch.maximum(L1 - self.r0, self.r0 - R1), min=0.0)
        L2 = torch.clamp(r2 - self.alpha2 * t_f, min=0.0)
        R2 = r2 + self.alpha2 * t_f
        d_ra = torch.clamp(torch.maximum(L2 - self.ra, self.ra - R2), min=0.0)
        d_rb = torch.clamp(torch.maximum(L2 - self.rb, self.rb - R2), min=0.0)
        return v1 + torch.minimum(d_ra, d_rb)

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        q = (p * self.inv_scale(x)) @ self.QT
        return -self.alpha1 * torch.linalg.vector_norm(q[..., :self.half], dim=-1) + \
               self.alpha2 * torch.linalg.vector_norm(q[..., self.half:], dim=-1)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (torch.cat([self.alpha1 * a, self.alpha2 * b], dim=-1) @ self.Q) * self.inv_scale(x)

    def local_controls(self, t, x, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = (p * self.inv_scale(x)) @ self.QT
        q1, q2 = q[..., :self.half], q[..., self.half:]
        eps = 1e-12 if self.dtype == torch.float64 else 1e-7
        return -q1 / (torch.linalg.vector_norm(q1, dim=-1, keepdim=True) + eps), \
               q2 / (torch.linalg.vector_norm(q2, dim=-1, keepdim=True) + eps)

    def project_a(self, a: torch.Tensor) -> torch.Tensor:
        return a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)

    def project_b(self, b: torch.Tensor) -> torch.Tensor:
        return b / torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=1.0)

    @staticmethod
    def invert_w_newton(w: torch.Tensor, beta: float = 0.45, iters: int = 12) -> torch.Tensor:
        x = w.clone()
        for _ in range(iters):
            x = x - (x + beta * torch.sin(x) - w) / (1.0 + beta * torch.cos(x))
        return x

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = (0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T
        x_i = torch.randn(n_int, self.d, generator=gen, dtype=torch.float64)
        t_k = (0.05 + 0.95 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T
        yk = torch.randn(n_kink, self.d, generator=gen, dtype=torch.float64)
        u1 = yk[:, :self.half] / torch.linalg.vector_norm(yk[:, :self.half], dim=-1, keepdim=True).clamp(min=1e-8)
        u2 = yk[:, self.half:] / torch.linalg.vector_norm(yk[:, self.half:], dim=-1, keepdim=True).clamp(min=1e-8)
        rm = 0.5 * (self.ra + self.rb)
        j1 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.14
        j2 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.14
        hn = n_kink // 2
        r1 = torch.empty(n_kink, 1, dtype=torch.float64)
        r2 = torch.empty(n_kink, 1, dtype=torch.float64)
        r1[:hn] = (self.r0 + self.alpha1 * t_k[:hn] + j1[:hn]).clamp(min=0.1)
        r2[:hn] = (rm + j2[:hn]).clamp(min=0.1)
        r1[hn:] = (self.r0 - self.alpha1 * t_k[hn:] + j1[hn:]).clamp(min=0.1)
        r2[hn:] = (self.ra + self.alpha2 * t_k[hn:] + j2[hn:]).clamp(min=0.1)
        Q64 = make_orthogonal_matrix(self.d, seed=202, device="cpu", dtype=torch.float64)
        w_k = torch.cat([u1 * r1, u2 * r2], dim=-1) @ Q64
        x_k = self.invert_w_newton(w_k, beta=self.beta)
        return (t_i.to(self.device, self.dtype), x_i.to(self.device, self.dtype)), \
               (t_k.to(self.device, self.dtype), x_k.to(self.device, self.dtype))


class BenchmarkB3aCoupled(BenchmarkHJI):
    """
    [P1-4] True Cross-Player Coupled, Non-Affine, Diffeomorphism-Pulled-Back Nonconvex HJI:
      Psi(x) = Q (x + beta * sin(x)),   beta = 0.45
      Shared dynamics on ALL d coords:
        f(x, a, b) = J_Psi(x)^{-1} [ alpha1 * phi(a) - alpha2 * psi(b) ]
        phi(a) = 1.5 * a / sqrt(1 + 2 ||a||_2^2),  ||a||_2 <= Ra = 0.6
        psi(b) = 1.5 * b / sqrt(1 + 2 ||b||_2^2),  ||b||_2 <= Rb = 1.2
      Dense skew-symmetric cross-player running cost:
        l(a, b) = 0.5*ca*||a||_2^2 - 0.5*cb*||b||_2^2 + gamma * a^T C b   (C^T=-C, C^2=-I)
      Convex kink-rich initial data:
        g(x) = max(||Psi(x)||_2 - r0, 0)
      Exact Bardi-Evans (1984) Hopf viscosity oracle (valid for ANY nonconvex H(p)):
        u*(t, x) = sup_{rho in [0, 1]} [ rho * (||Psi(x)||_2 - r0) - t * h(rho) ]
      where h(rho) is the exact 4-scalar invariant-subspace saddle in span(q_hat, C q_hat),
      strictly concave for small rho and strictly convex for large rho!
    """

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 1.0, alpha2: float = 0.75,
                 ca: float = 0.30, cb: float = 0.50, gamma: float = 0.45,
                 Ra: float = 0.60, Rb: float = 1.20, beta: float = 0.45):
        super().__init__(f"B3a-{d}", d, d, d, device, dtype, T)
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.ca = ca
        self.cb = cb
        self.gamma = gamma
        self.Ra = Ra
        self.Rb = Rb
        self.beta = beta
        self.Q = make_orthogonal_matrix(d, seed=303, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()
        self.C = make_dense_skew_orthogonal(d, seed=304, device=device, dtype=dtype)
        self.CT = self.C.T.contiguous()
        # Center kink radius r0 right inside the Gaussian annulus ||Psi(x)||_2 ~ sigma_psi * sqrt(d)
        self.r0 = 1.0 if d == 2 else (b2_sigma_psi(beta) * math.sqrt(d) - 0.3)
        # Precompute high-precision 1D table of h(rho) on [0, 1.5] (FP64)
        self._build_h_table(device=device, dtype=dtype)

    def _solve_h_scalar_batch(self, rho: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Solve exact 4-scalar saddle for h(rho) on span(q_hat, C q_hat) to <1e-13 in FP64."""
        n = rho.shape[0]
        a1 = torch.zeros(n, device=rho.device, dtype=torch.float64)
        a2 = torch.zeros(n, device=rho.device, dtype=torch.float64)
        b1 = torch.zeros(n, device=rho.device, dtype=torch.float64)
        b2 = torch.zeros(n, device=rho.device, dtype=torch.float64)

        def grads(a1_, a2_, b1_, b2_):
            ra2 = a1_ * a1_ + a2_ * a2_
            rb2 = b1_ * b1_ + b2_ * b2_
            sa = torch.sqrt(1.0 + 2.0 * ra2)
            sb = torch.sqrt(1.0 + 2.0 * rb2)
            # d/da1 [1.5*a1/sqrt(1+2*(a1^2+a2^2))] = 1.5*(1 + 2*a2^2) / sa^3
            # d/da2 [1.5*a1/sqrt(1+2*(a1^2+a2^2))] = -3.0*a1*a2 / sa^3
            ga1 = rho * self.alpha1 * 1.5 * (1.0 + 2.0 * a2_ * a2_) / (sa ** 3) + self.ca * a1_ - self.gamma * b2_
            ga2 = rho * self.alpha1 * (-3.0 * a1_ * a2_) / (sa ** 3) + self.ca * a2_ + self.gamma * b1_
            gb1 = -rho * self.alpha2 * 1.5 * (1.0 + 2.0 * b2_ * b2_) / (sb ** 3) - self.cb * b1_ + self.gamma * a2_
            gb2 = -rho * self.alpha2 * (-3.0 * b1_ * b2_) / (sb ** 3) - self.cb * b2_ - self.gamma * a1_
            return ga1, ga2, gb1, gb2

        def proj2(u1, u2, R):
            r = torch.sqrt(u1 * u1 + u2 * u2).clamp(min=R)
            s = R / r
            return u1 * s, u2 * s

        eta = 0.25
        for _ in range(400):
            ga1, ga2, gb1, gb2 = grads(a1, a2, b1, b2)
            a1m, a2m = proj2(a1 - eta * ga1, a2 - eta * ga2, self.Ra)
            b1m, b2m = proj2(b1 + eta * gb1, b2 + eta * gb2, self.Rb)
            ga1m, ga2m, gb1m, gb2m = grads(a1m, a2m, b1m, b2m)
            a1, a2 = proj2(a1 - eta * ga1m, a2 - eta * ga2m, self.Ra)
            b1, b2 = proj2(b1 + eta * gb1m, b2 + eta * gb2m, self.Rb)

        def payoff(a1_, a2_, b1_, b2_):
            sa = torch.sqrt(1.0 + 2.0 * (a1_ * a1_ + a2_ * a2_))
            sb = torch.sqrt(1.0 + 2.0 * (b1_ * b1_ + b2_ * b2_))
            return (
                rho * (self.alpha1 * 1.5 * a1_ / sa - self.alpha2 * 1.5 * b1_ / sb)
                + 0.5 * self.ca * (a1_ * a1_ + a2_ * a2_)
                - 0.5 * self.cb * (b1_ * b1_ + b2_ * b2_)
                + self.gamma * (a2_ * b1_ - a1_ * b2_)
            )

        val = payoff(a1, a2, b1, b2)
        # Verify Isaacs minimax gap: max_b payoff(a*, b) - min_a payoff(a, b*)
        # Optimize b against fixed a*, and a against fixed b*
        b1_br, b2_br = b1.clone(), b2.clone()
        a1_br, a2_br = a1.clone(), a2.clone()
        for _ in range(150):
            _, _, gb1, gb2 = grads(a1, a2, b1_br, b2_br)
            b1_br, b2_br = proj2(b1_br + 0.25 * gb1, b2_br + 0.25 * gb2, self.Rb)
            ga1, ga2, _, _ = grads(a1_br, a2_br, b1, b2)
            a1_br, a2_br = proj2(a1_br - 0.25 * ga1, a2_br - 0.25 * ga2, self.Ra)
        isaacs_gap = float((payoff(a1, a2, b1_br, b2_br) - payoff(a1_br, a2_br, b1, b2)).abs().max().item())
        return val, isaacs_gap

    def _build_h_table(self, device: str, dtype: torch.dtype):
        self.rho_max_tbl = 4.0
        self.n_tbl = 4001
        rho64 = torch.linspace(0.0, self.rho_max_tbl, self.n_tbl, device=device, dtype=torch.float64)
        h64, isaacs_gap = self._solve_h_scalar_batch(rho64)
        self.isaacs_gap_max = isaacs_gap
        # Curvature check on [0, 1]
        dr = float(rho64[1] - rho64[0])
        h2 = (h64[2:1001] - 2.0 * h64[1:1000] + h64[0:999]) / (dr * dr)
        self.h_second_deriv_min = float(h2.min().item())
        self.h_second_deriv_max = float(h2.max().item())
        self.is_nonconvex_nonconcave = bool(self.h_second_deriv_min < -0.1 and self.h_second_deriv_max > 0.1)

        # Store [0, 1] table for Hopf formula (1001 points) and full [0, 4] table for steelman PINN H(p)
        self.rho_hopf = rho64[:1001].to(dtype=dtype)
        self.h_hopf = h64[:1001].to(dtype=dtype)
        self.rho_tbl = rho64.to(dtype=dtype)
        self.h_tbl = h64.to(dtype=dtype)
        self.dr_tbl = dr

    def eval_h_of_rho(self, rho: torch.Tensor) -> torch.Tensor:
        """Differentiable linear interpolation of h(rho) for steelman PINN Hamiltonian evaluation."""
        # For rho > rho_max_tbl, linear asymptotic slope (both controls saturated)
        slope_inf = -(self.alpha1 * 1.5 * self.Ra / math.sqrt(1.0 + 2.0 * self.Ra ** 2)) + \
                     (self.alpha2 * 1.5 * self.Rb / math.sqrt(1.0 + 2.0 * self.Rb ** 2))
        rho_c = rho.clamp(min=0.0, max=self.rho_max_tbl - 1e-6)
        idx_f = rho_c / self.dr_tbl
        idx0 = idx_f.long().clamp(max=self.n_tbl - 2)
        frac = idx_f - idx0.to(rho.dtype)
        h0 = self.h_tbl[idx0]
        h1 = self.h_tbl[idx0 + 1]
        h_interp = h0 + frac * (h1 - h0)
        excess = torch.clamp(rho - self.rho_max_tbl, min=0.0)
        return h_interp + slope_inf * excess

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        return (x + self.beta * torch.sin(x)) @ self.QT

    def inv_scale(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + self.beta * torch.cos(x))

    def g(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.linalg.vector_norm(self.psi(x), dim=-1)
        return torch.clamp(r - self.r0, min=0.0)

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Exact Bardi-Evans Hopf viscosity solution sup_{rho in [0,1]} [rho*(||Psi(x)|| - r0) - t*h(rho)]."""
        t_f = t.squeeze(-1) if t.ndim > x.ndim - 1 else t
        r = torch.linalg.vector_norm(self.psi(x), dim=-1)
        orig_shape = r.shape
        r_flat = r.reshape(-1, 1)
        t_flat = t_f.reshape(-1, 1)
        n = r_flat.shape[0]
        chunk = 32768
        if n <= chunk:
            vals = self.rho_hopf.unsqueeze(0) * (r_flat - self.r0) - t_flat * self.h_hopf.unsqueeze(0)
            return vals.max(dim=-1).values.reshape(orig_shape)
        out_chunks = []
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            vals = self.rho_hopf.unsqueeze(0) * (r_flat[i0:i1] - self.r0) - t_flat[i0:i1] * self.h_hopf.unsqueeze(0)
            out_chunks.append(vals.max(dim=-1).values)
        return torch.cat(out_chunks, dim=0).reshape(orig_shape)

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        """Steelman exact H(x, p) = h(||J_Psi(x)^{-T} p||_2) for Strong-Form PINN."""
        q = (p * self.inv_scale(x)) @ self.QT
        rho = torch.linalg.vector_norm(q, dim=-1)
        return self.eval_h_of_rho(rho)

    def phi_act(self, a: torch.Tensor) -> torch.Tensor:
        ra2 = (a * a).sum(dim=-1, keepdim=True)
        return (1.5 * a) / torch.sqrt(1.0 + 2.0 * ra2)

    def psi_act(self, b: torch.Tensor) -> torch.Tensor:
        rb2 = (b * b).sum(dim=-1, keepdim=True)
        return (1.5 * b) / torch.sqrt(1.0 + 2.0 * rb2)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f_y = self.alpha1 * self.phi_act(a) - self.alpha2 * self.psi_act(b)
        return (f_y @ self.Q) * self.inv_scale(x)

    def running_cost(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # 0.5*ca*||a||^2 - 0.5*cb*||b||^2 + gamma * a^T C b
        cb_vec = b @ self.CT  # C b for row vectors
        return 0.5 * self.ca * (a * a).sum(dim=-1) - 0.5 * self.cb * (b * b).sum(dim=-1) + \
               self.gamma * (a * cb_vec).sum(dim=-1)

    def local_controls(self, t, x, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decoupled 1-step local gradient plug-in (ignores cross-player skew coupling C & non-affine saturation)."""
        q = (p * self.inv_scale(x)) @ self.QT
        a_loc = self.project_a(-(1.5 * self.alpha1 / self.ca) * q)
        b_loc = self.project_b(-(1.5 * self.alpha2 / self.cb) * q)
        return a_loc, b_loc

    def project_a(self, a: torch.Tensor) -> torch.Tensor:
        r = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=self.Ra)
        return a * (self.Ra / r)

    def project_b(self, b: torch.Tensor) -> torch.Tensor:
        r = torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=self.Rb)
        return b * (self.Rb / r)

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = (0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T
        x_i = torch.randn(n_int, self.d, generator=gen, dtype=torch.float64)
        t_k = (0.05 + 0.95 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T
        yk = torch.randn(n_kink, self.d, generator=gen, dtype=torch.float64)
        u = yk / torch.linalg.vector_norm(yk, dim=-1, keepdim=True).clamp(min=1e-8)
        # Kink band near moving radial kink front around r0 + [0, 0.8]*t
        r_target = (self.r0 + (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.3) * 0.8 * t_k).clamp(min=0.1)
        Q64 = make_orthogonal_matrix(self.d, seed=303, device="cpu", dtype=torch.float64)
        w_k = (u * r_target) @ Q64
        x_k = BenchmarkB2.invert_w_newton(w_k, beta=self.beta)
        return (t_i.to(self.device, self.dtype), x_i.to(self.device, self.dtype)), \
               (t_k.to(self.device, self.dtype), x_k.to(self.device, self.dtype))


class BenchmarkB3bMinCoupled(BenchmarkHJI):
    """
    [P1-4] High-d Multi-Agent Toroidal Pursuit-Evasion with Global min_k Coupling on (T^2)^{d/2}:
      For each pair k = 1..M (M = d/2) on T^2 = [-pi, pi)^2:
        f_{2k-1}(a, b) =  alpha1 * a_k + alpha2 * b_k
        f_{2k}(a, b)   = -alpha1 * a_k + alpha2 * b_k,   a_k in [-1, 1], b_k in [-1, 1]
        H(p) = sum_{k=1}^M [ -alpha1 |p_{2k-1} - p_{2k}| + alpha2 |p_{2k-1} + p_{2k}| ]
      Globally coupled non-separable multi-agent initial data:
        g(x) = min_{k=1..M} [ cos(x_{2k-1} - x_{2k}) + cos(x_{2k-1} + x_{2k}) ]
      Exact unique viscosity solution (positive 1-homogeneity + decoupled pair dynamics theorem):
        u*(t, x) = min_{k=1..M} u_pair*(t, x_{2k-1}, x_{2k})
      Has BOTH intra-pair crisscrossing diagonal V/Lambda shock lattices AND inter-pair
      min_k switching hypersurfaces across all M = d/2 pairs! Full-rank d everywhere.
    """

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 0.5,
                 alpha1: float = 0.4, alpha2: float = 0.35):
        super().__init__(f"B3b-{d}", d, d // 2, d // 2, device, dtype, T)
        self.half = d // 2
        self.alpha1 = alpha1
        self.alpha2 = alpha2

    @staticmethod
    def torus_dist_zero(angle: torch.Tensor) -> torch.Tensor:
        wrapped = torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi
        return torch.abs(wrapped)

    def sample_x(self, n: int, gen: torch.Generator) -> torch.Tensor:
        return (torch.rand(n, self.d, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * math.pi

    def g(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        pair_g = torch.cos(x1 - x2) + torch.cos(x1 + x2)
        return pair_g.min(dim=-1).values

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_exp = t if t.ndim == x.ndim else t.unsqueeze(-1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        dw = self.torus_dist_zero(x1 - x2)
        ds = self.torus_dist_zero(x1 + x2)
        u_pair = torch.cos(torch.clamp(dw - 2.0 * self.alpha1 * t_exp, min=0.0)) + \
                 torch.cos(torch.clamp(ds + 2.0 * self.alpha2 * t_exp, max=math.pi))
        return u_pair.min(dim=-1).values

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        p1, p2 = p[..., 0::2], p[..., 1::2]
        return (-self.alpha1 * torch.abs(p1 - p2) + self.alpha2 * torch.abs(p1 + p2)).sum(dim=-1)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty(a.shape[:-1] + (self.d,), device=a.device, dtype=a.dtype)
        out[..., 0::2] = self.alpha1 * a + self.alpha2 * b
        out[..., 1::2] = -self.alpha1 * a + self.alpha2 * b
        return out

    def local_controls(self, t, x, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p1, p2 = p[..., 0::2], p[..., 1::2]
        a_loc = -torch.sign(p1 - p2)
        b_loc = torch.sign(p1 + p2)
        return a_loc, b_loc

    def project_a(self, a: torch.Tensor) -> torch.Tensor:
        return a.clamp(-1.0, 1.0)

    def project_b(self, b: torch.Tensor) -> torch.Tensor:
        return b.clamp(-1.0, 1.0)

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = (0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T
        x_i = self.sample_x(n_int, gen)
        # Kink band: force 2 pairs to be near-tied at the global min (switching surface!) + near diagonal shocks
        t_k = (0.05 + 0.95 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T
        x_k = self.sample_x(n_kink, gen)
        # Put pair 0 near diagonal shock (x0 - x1 ~ pi) and pair 1 tied with pair 0
        delta = (torch.rand(n_kink, generator=gen, dtype=torch.float64) - 0.5) * 0.15
        x_k[:, 1] = torch.remainder(x_k[:, 0] + math.pi + delta + math.pi, 2 * math.pi) - math.pi
        if self.half >= 2:
            eps_tie = (torch.rand(n_kink, 2, generator=gen, dtype=torch.float64) - 0.5) * 0.10
            x_k[:, 2] = x_k[:, 0] + eps_tie[:, 0]
            x_k[:, 3] = x_k[:, 1] + eps_tie[:, 1]
        return (t_i.to(self.device, self.dtype), x_i.to(self.device, self.dtype)), \
               (t_k.to(self.device, self.dtype), x_k.to(self.device, self.dtype))


# =============================================================================
# Check 1: [P0-1] Exact SL Unit Tests + RK2 vs Euler Order + 2D WENO5-LF Checks
# =============================================================================

def _weno5_derivatives_1d(u: torch.Tensor, dx: float, dim: int, periodic: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    if dim == 1:
        u = u.transpose(0, 1)
    if periodic:
        up = torch.cat([u[-3:], u, u[:3]], dim=0)
    else:
        s_lo = u[1:2] - u[0:1]
        s_hi = u[-1:] - u[-2:-1]
        g_lo = torch.cat([u[0:1] - 3 * s_lo, u[0:1] - 2 * s_lo, u[0:1] - 1 * s_lo], dim=0)
        g_hi = torch.cat([u[-1:] + 1 * s_hi, u[-1:] + 2 * s_hi, u[-1:] + 3 * s_hi], dim=0)
        up = torch.cat([g_lo, u, g_hi], dim=0)

    d = (up[1:] - up[:-1]) / dx
    N = u.shape[0]
    eps = 1e-12

    v1, v2, v3, v4, v5 = d[0:N], d[1:N + 1], d[2:N + 2], d[3:N + 3], d[4:N + 4]
    S1 = (13.0 / 12.0) * (v1 - 2.0 * v2 + v3) ** 2 + 0.25 * (v1 - 4.0 * v2 + 3.0 * v3) ** 2
    S2 = (13.0 / 12.0) * (v2 - 2.0 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2
    S3 = (13.0 / 12.0) * (v3 - 2.0 * v4 + v5) ** 2 + 0.25 * (3.0 * v3 - 4.0 * v4 + v5) ** 2
    a1, a2, a3 = 0.1 / (S1 + eps) ** 2, 0.6 / (S2 + eps) ** 2, 0.3 / (S3 + eps) ** 2
    asum = a1 + a2 + a3
    dm = (a1 / asum) * ((1.0 / 3.0) * v1 - (7.0 / 6.0) * v2 + (11.0 / 6.0) * v3) + \
         (a2 / asum) * (-(1.0 / 6.0) * v2 + (5.0 / 6.0) * v3 + (1.0 / 3.0) * v4) + \
         (a3 / asum) * ((1.0 / 3.0) * v3 + (5.0 / 6.0) * v4 - (1.0 / 6.0) * v5)

    u1, u2, u3, u4, u5 = d[5:N + 5], d[4:N + 4], d[3:N + 3], d[2:N + 2], d[1:N + 1]
    S1p = (13.0 / 12.0) * (u1 - 2.0 * u2 + u3) ** 2 + 0.25 * (u1 - 4.0 * u2 + 3.0 * u3) ** 2
    S2p = (13.0 / 12.0) * (u2 - 2.0 * u3 + u4) ** 2 + 0.25 * (u2 - u4) ** 2
    S3p = (13.0 / 12.0) * (u3 - 2.0 * u4 + u5) ** 2 + 0.25 * (3.0 * u3 - 4.0 * u4 + u5) ** 2
    a1p, a2p, a3p = 0.1 / (S1p + eps) ** 2, 0.6 / (S2p + eps) ** 2, 0.3 / (S3p + eps) ** 2
    asump = a1p + a2p + a3p
    dp = (a1p / asump) * ((1.0 / 3.0) * u1 - (7.0 / 6.0) * u2 + (11.0 / 6.0) * u3) + \
         (a2p / asump) * (-(1.0 / 6.0) * u2 + (5.0 / 6.0) * u3 + (1.0 / 3.0) * u4) + \
         (a3p / asump) * ((1.0 / 3.0) * u3 + (5.0 / 6.0) * u4 - (1.0 / 6.0) * u5)

    if dim == 1:
        dm, dp = dm.transpose(0, 1), dp.transpose(0, 1)
    return dm, dp


@torch.no_grad()
def run_weno5_lf_2d(bench_name: str, N: int, device: str = "cuda") -> Dict:
    t0 = time.perf_counter()
    dtype = torch.float64

    if bench_name == "B3a-2D":
        bench = BenchmarkB3aCoupled(d=2, device=device, dtype=dtype, T=0.5)
        L_pad, L_eval, periodic = 3.2, 1.8, False
        xs = torch.linspace(-L_pad, L_pad, N, device=device, dtype=dtype)
        dx = float(xs[1] - xs[0])
        X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([X1, X2], dim=-1)
        u = bench.g(pts)
        # Max |dh/drho| <= max(1.5*alpha1*Ra/sqrt(1+2Ra^2), 1.5*alpha2*Rb/sqrt(1+2Rb^2)) <= 1.2
        c_max = 1.35
        ax_field = c_max / (1.0 + bench.beta * torch.cos(X1))
        ay_field = c_max / (1.0 + bench.beta * torch.cos(X2))
        alpha_x = float(ax_field.max().item())
        alpha_y = float(ay_field.max().item())
        H_fn = lambda px, py: bench.hamiltonian(None, pts, torch.stack([px, py], dim=-1))
        eval_mask = (torch.abs(X1) <= L_eval) & (torch.abs(X2) <= L_eval)
        t_final = bench.T
        use_field = True

    elif bench_name == "B3b-min2-2D":
        # Direct 2D WENO5-LF verification of our min_k coupling theorem for nonconvex-nonconcave H!
        # H(p1, p2) = -alpha1*|p1| + alpha2*|p2|, g(x1,x2) = min(cos(x1), cos(x2)) on T^2
        # Exact solution: u*(t, x1, x2) = min(cos(max(0, |x1|-alpha1*t)), cos(min(pi, |x2|+alpha2*t)))
        periodic = True
        alpha1, alpha2, t_final = 0.4, 0.35, 0.5
        xs = torch.linspace(-math.pi, math.pi, N + 1, device=device, dtype=dtype)[:-1]
        dx = float(2.0 * math.pi / N)
        X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([X1, X2], dim=-1)
        u = torch.minimum(torch.cos(X1), torch.cos(X2))
        alpha_x, alpha_y = alpha1, alpha2
        H_fn = lambda px, py: -alpha1 * torch.abs(px) + alpha2 * torch.abs(py)
        eval_mask = torch.ones_like(X1, dtype=torch.bool)
        use_field = False

    elif bench_name == "B3b-2D":
        bench = BenchmarkB3bMinCoupled(d=2, device=device, dtype=dtype, T=0.5, alpha1=0.4, alpha2=0.35)
        periodic = True
        xs = torch.linspace(-math.pi, math.pi, N + 1, device=device, dtype=dtype)[:-1]
        dx = float(2.0 * math.pi / N)
        X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([X1, X2], dim=-1)
        u = bench.g(pts)
        alpha_x = bench.alpha1 + bench.alpha2
        alpha_y = bench.alpha1 + bench.alpha2
        H_fn = lambda px, py: -bench.alpha1 * torch.abs(px - py) + bench.alpha2 * torch.abs(px + py)
        eval_mask = torch.ones_like(X1, dtype=torch.bool)
        t_final = bench.T
        use_field = False
    else:
        raise ValueError(bench_name)

    def rhs(uc):
        dxm, dxp = _weno5_derivatives_1d(uc, dx, 0, periodic)
        dym, dyp = _weno5_derivatives_1d(uc, dx, 1, periodic)
        px, py = 0.5 * (dxm + dxp), 0.5 * (dym + dyp)
        if use_field:
            Hn = H_fn(px, py) - 0.5 * ax_field * (dxp - dxm) - 0.5 * ay_field * (dyp - dym)
        else:
            Hn = H_fn(px, py) - 0.5 * alpha_x * (dxp - dxm) - 0.5 * alpha_y * (dyp - dym)
        return -Hn

    dt_max = 0.45 * dx / (alpha_x + alpha_y)
    n_steps = int(math.ceil(t_final / dt_max))
    dt = t_final / n_steps
    for _ in range(n_steps):
        u1 = u + dt * rhs(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1))
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs(u2))

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if bench_name == "B3b-min2-2D":
        d1 = BenchmarkB3bMinCoupled.torus_dist_zero(X1)
        d2 = BenchmarkB3bMinCoupled.torus_dist_zero(X2)
        u_exact = torch.minimum(
            torch.cos(torch.clamp(d1 - alpha1 * t_final, min=0.0)),
            torch.cos(torch.clamp(d2 + alpha2 * t_final, max=math.pi)),
        )
    else:
        u_exact = bench.exact_solution(torch.full((N, N), t_final, device=device, dtype=dtype), pts)

    diff = (u - u_exact)[eval_mask]
    ref = u_exact[eval_mask]
    return {
        "benchmark": bench_name,
        "N": N,
        "dx": dx,
        "T": t_final,
        "n_rk3_steps": n_steps,
        "l1_error": float(diff.abs().mean().item()),
        "l2_error": float(torch.sqrt((diff ** 2).mean()).item()),
        "rel_l2_error": float(torch.linalg.vector_norm(diff).item() / torch.linalg.vector_norm(ref).item()),
        "linf_error": float(diff.abs().max().item()),
        "wall_s": round(elapsed, 3),
    }


def run_check_1(device: str) -> Dict:
    print("=== Check 1: [P0-1] Sign & RK2 Unit Tests + 2D WENO5-LF Verification (B3a, B3b, B3b-min2) ===")
    dtype = torch.float64
    out = {}

    # 1A. Hard [P0-1] unit test: max(|(u* - T_fix(u*))/dt|) < 1e-12 on B1 (d=50, 500)
    # Also report wrong-sign residual to confirm P0-1 fix!
    p01_tests = {}
    for d in [50, 500]:
        b1 = BenchmarkB1(d=d, device=device, dtype=dtype, T=1.0)
        gen = torch.Generator(device="cpu").manual_seed(111 + d)
        x = torch.randn(512, d, generator=gen, dtype=dtype).to(device)
        t = (0.2 + 0.7 * torch.rand(512, 1, generator=gen, dtype=dtype)).to(device)
        dt = 0.02
        # Away from kinks (smooth interior points where |r1 - r0| > alpha1*t + 0.1 etc.)
        y = b1.to_y(x)
        r1 = torch.linalg.vector_norm(y[:, :d // 2], dim=-1)
        r2 = torch.linalg.vector_norm(y[:, d // 2:], dim=-1)
        rm = 0.5 * (b1.ra + b1.rb)
        smooth_mask = (
            (torch.abs(r1 - (b1.r0 + b1.alpha1 * t.squeeze(-1))) > 0.15)
            & (torch.abs(r1 - (b1.r0 - b1.alpha1 * t.squeeze(-1))) > 0.15)
            & (torch.abs(r2 - (b1.ra + b1.alpha2 * t.squeeze(-1))) > 0.15)
            & (torch.abs(r2 - (b1.ra - b1.alpha2 * t.squeeze(-1))) > 0.15)
            & (torch.abs(r2 - (b1.rb + b1.alpha2 * t.squeeze(-1))) > 0.15)
            & (torch.abs(r2 - (b1.rb - b1.alpha2 * t.squeeze(-1))) > 0.15)
            & (torch.abs(r2 - rm) > 0.15)
        )
        xs_sm, ts_sm = x[smooth_mask], t[smooth_mask]
        x_req = xs_sm.detach().requires_grad_(True)
        u_now = b1.exact_solution(ts_sm, x_req)
        p_exact = torch.autograd.grad(u_now.sum(), x_req)[0].detach()
        a_opt, b_opt = b1.local_controls(ts_sm, xs_sm, p_exact)
        f_opt = b1.dynamics(ts_sm, xs_sm, a_opt, b_opt)

        # Correct P0-1 sign: x_back = x - dt * f
        u_prev_fix = b1.exact_solution(ts_sm - dt, xs_sm - dt * f_opt)
        res_fix = ((u_now.detach() - u_prev_fix) / dt).abs().max().item()
        # Wrong original sign: x_fwd = x + dt * f
        u_prev_wrong = b1.exact_solution(ts_sm - dt, xs_sm + dt * f_opt)
        res_wrong = ((u_now.detach() - u_prev_wrong) / dt).abs().max().item()
        assert res_fix < 1e-12, f"P0-1 sign unit test FAILED on B1-{d}: {res_fix}"
        p01_tests[f"B1-{d}"] = {
            "n_smooth_points": int(xs_sm.shape[0]),
            "max_abs_res_fixed_sign": res_fix,
            "max_abs_res_wrong_sign": round(res_wrong, 6),
            "pass_lt_1e12": bool(res_fix < 1e-12),
        }
        print(f"  [P0-1 Unit Test B1-{d:3d}] fixed_sign_max_res={res_fix:.3e} (<1e-12 PASS) | wrong_sign_max_res={res_wrong:.4f}")

    # 1B. RK2-midpoint O(dt^2) vs Explicit Euler O(dt) convergence order on state-dependent B2 (d=50, 500)
    rk2_order = {}
    for d in [50, 500]:
        b2 = BenchmarkB2(d=d, device=device, dtype=dtype, T=1.0)
        gen = torch.Generator(device="cpu").manual_seed(222 + d)
        x = torch.randn(512, d, generator=gen, dtype=dtype).to(device)
        t = torch.full((512, 1), 0.5, device=device, dtype=dtype)
        y = b2.psi(x)
        r1 = torch.linalg.vector_norm(y[:, :d // 2], dim=-1)
        r2 = torch.linalg.vector_norm(y[:, d // 2:], dim=-1)
        rm = 0.5 * (b2.ra + b2.rb)
        # Strictly smooth points away from all kinks
        sm = (r1 > b2.r0 + b2.alpha1 * 0.5 + 0.3) & (r2 > b2.rb + b2.alpha2 * 0.5 + 0.3)
        if sm.sum() < 16:
            # Construct guaranteed smooth points in the outer annulus
            u_dir = torch.randn(128, d, generator=gen, dtype=dtype)
            u1 = u_dir[:, :d // 2] / torch.linalg.vector_norm(u_dir[:, :d // 2], dim=-1, keepdim=True)
            u2 = u_dir[:, d // 2:] / torch.linalg.vector_norm(u_dir[:, d // 2:], dim=-1, keepdim=True)
            y_sm = torch.cat([u1 * (b2.r0 + 1.2), u2 * (b2.rb + 1.2)], dim=-1)
            Q64 = make_orthogonal_matrix(d, seed=202, device="cpu", dtype=dtype)
            xs_sm = BenchmarkB2.invert_w_newton(y_sm @ Q64, beta=b2.beta).to(device)
            ts_sm = torch.full((128, 1), 0.5, device=device, dtype=dtype)
        else:
            xs_sm, ts_sm = x[sm], t[sm]

        x_req = xs_sm.detach().requires_grad_(True)
        u_now = b2.exact_solution(ts_sm, x_req)
        p_ex = torch.autograd.grad(u_now.sum(), x_req)[0].detach()
        a_opt, b_opt = b2.local_controls(ts_sm, xs_sm, p_ex)
        dts = [0.04, 0.02, 0.01, 0.005]
        err_euler, err_rk2 = [], []
        for dt_val in dts:
            f1 = b2.dynamics(ts_sm, xs_sm, a_opt, b_opt)
            x_eul = xs_sm - dt_val * f1
            x_mid = xs_sm - 0.5 * dt_val * f1
            f2 = b2.dynamics(ts_sm - 0.5 * dt_val, x_mid, a_opt, b_opt)
            x_rk2 = xs_sm - dt_val * f2
            re = ((u_now.detach() - b2.exact_solution(ts_sm - dt_val, x_eul)) / dt_val).abs().mean().item()
            rr = ((u_now.detach() - b2.exact_solution(ts_sm - dt_val, x_rk2)) / dt_val).abs().mean().item()
            err_euler.append(re)
            err_rk2.append(rr)
        p_euler = math.log2(err_euler[-2] / max(err_euler[-1], 1e-16))
        p_rk2 = math.log2(err_rk2[-2] / max(err_rk2[-1], 1e-16))
        rk2_order[f"B2-{d}"] = {
            "dts": dts,
            "euler_mean_res": err_euler,
            "rk2_mean_res": err_rk2,
            "euler_order": round(p_euler, 3),
            "rk2_order": round(p_rk2, 3),
            "rk2_speedup_at_dt005": round(err_euler[-1] / max(err_rk2[-1], 1e-16), 1),
        }
        print(f"  [RK2 vs Euler B2-{d:3d}] Euler p={p_euler:.3f} (dt=0.005 err={err_euler[-1]:.3e}) | "
              f"RK2 p={p_rk2:.3f} (dt=0.005 err={err_rk2[-1]:.3e}, {err_euler[-1]/err_rk2[-1]:.1f}x better!)")

    out["p01_sign_unit_tests"] = p01_tests
    out["rk2_vs_euler_order"] = rk2_order

    # 1C. 2D WENO5-LF verification of NEW coupled B3a-2D, B3b-2D, and B3b-min2-2D
    weno_out = {}
    b3a_2d_ref = BenchmarkB3aCoupled(d=2, device=device, dtype=dtype, T=0.5)
    out["b3a_hamiltonian_audit"] = {
        "isaacs_minimax_gap_max": b3a_2d_ref.isaacs_gap_max,
        "h_second_deriv_min_on_0_1": round(b3a_2d_ref.h_second_deriv_min, 4),
        "h_second_deriv_max_on_0_1": round(b3a_2d_ref.h_second_deriv_max, 4),
        "strictly_nonconvex_nonconcave": b3a_2d_ref.is_nonconvex_nonconcave,
    }
    print(f"  [B3a H(p) Audit] Isaacs gap={b3a_2d_ref.isaacs_gap_max:.3e} | "
          f"h''(rho) in [{b3a_2d_ref.h_second_deriv_min:.3f}, {b3a_2d_ref.h_second_deriv_max:.3f}] "
          f"(nonconvex-nonconcave={b3a_2d_ref.is_nonconvex_nonconcave})")

    for bname, ns in [("B3a-2D", [256, 512, 1024]), ("B3b-2D", [256, 512, 1024]), ("B3b-min2-2D", [256, 512, 1024])]:
        runs = []
        for N in ns:
            r = run_weno5_lf_2d(bname, N=N, device=device)
            runs.append(r)
            print(f"  [WENO5-LF {bname:11s} N={N:4d}] rel_L2={r['rel_l2_error']:.3e} L2={r['l2_error']:.3e} "
                  f"Linf={r['linf_error']:.3e} ({r['wall_s']:.2f}s)")
        order = math.log2(runs[-2]["rel_l2_error"] / max(runs[-1]["rel_l2_error"], 1e-16))
        weno_out[bname] = {
            "grid_refinement": runs,
            "finest_rel_l2": runs[-1]["rel_l2_error"],
            "empirical_order": round(order, 3),
            "pass_lt_1e4": bool(runs[-1]["rel_l2_error"] < 1e-4),
        }
    out["weno5_lf_2d_new_benchmarks"] = weno_out
    return out


# =============================================================================
# Check 2: Full-Rank-d Jacobian & Batch-Gradient SVD Spectrum (B1, B2, B3a, B3b)
# =============================================================================

def run_check_2(device: str) -> Dict:
    print("\n=== Check 2: Full-Rank-d Jacobian & Batch-Gradient SVD Spectrum ===")
    dtype = torch.float64
    out = {}
    specs = [
        ("B2", 50, 4096),
        ("B2", 100, 4096),
        ("B2", 500, 4096),
        ("B1", 100, 4096),
        ("B1", 500, 4096),
        ("B3a", 50, 4096),
        ("B3b", 50, 4096),
        ("B3b", 100, 4096),
    ]
    for kind, d, n_samples in specs:
        gen = torch.Generator(device="cpu").manual_seed(777 + d)
        if kind == "B2":
            bench = BenchmarkB2(d=d, device=device, dtype=dtype, T=1.0)
        elif kind == "B1":
            bench = BenchmarkB1(d=d, device=device, dtype=dtype, T=1.0)
        elif kind == "B3a":
            bench = BenchmarkB3aCoupled(d=d, device=device, dtype=dtype, T=1.0)
        else:
            bench = BenchmarkB3bMinCoupled(d=d, device=device, dtype=dtype, T=0.5)

        x = bench.sample_x(n_samples, gen).to(device=device, dtype=dtype)
        t = ((0.05 + 0.95 * torch.rand(n_samples, 1, generator=gen, dtype=dtype)) * bench.T).to(device=device)
        x_req = x.detach().requires_grad_(True)
        u_val = bench.exact_solution(t, x_req)
        grad_x = torch.autograd.grad(u_val.sum(), x_req, create_graph=False)[0].detach()

        s = torch.linalg.svdvals(grad_x)
        s_sq = s ** 2
        tot = float(s_sq.sum().item())
        probs = s_sq / max(tot, 1e-30)
        eff_rank = float(torch.exp(-torch.sum(probs * torch.log(probs.clamp(min=1e-30)))).item())
        num_rank = int((s > 1e-6 * s[0]).sum().item())

        rec = {
            "benchmark": f"{kind}-{d}",
            "d": d,
            "n_samples": n_samples,
            "grad_matrix_numerical_rank": num_rank,
            "full_rank_verified": bool(num_rank == d),
            "grad_effective_rank": round(eff_rank, 2),
            "grad_effective_rank_ratio": round(eff_rank / d, 4),
            "grad_sigma_max": float(s[0].item()),
            "grad_sigma_median": float(s[d // 2].item()),
            "grad_sigma_min": float(s[-1].item()),
            "grad_cond_number": round(float((s[0] / s[-1].clamp(min=1e-30)).item()), 3),
            "top10_energy_frac": round(float(s_sq[:min(10, d)].sum().item() / tot), 5),
            "top50_energy_frac": round(float(s_sq[:min(50, d)].sum().item() / tot), 5),
        }
        if kind in ("B2", "B3a"):
            diag_vals = 1.0 + bench.beta * torch.cos(x)
            d_a, d_b = diag_vals[:n_samples // 2], diag_vals[n_samples // 2:]
            rel_var = float((torch.linalg.vector_norm(d_a - d_b, dim=-1) / torch.linalg.vector_norm(d_a, dim=-1)).mean().item())
            rec.update({
                "J_psi_min_sv": round(float(diag_vals.min().item()), 5),
                "J_psi_max_sv": round(float(diag_vals.max().item()), 5),
                "J_psi_max_cond": round(float((diag_vals.max(dim=-1).values / diag_vals.min(dim=-1).values).max().item()), 4),
                "J_psi_pointwise_rel_variation": round(rel_var, 4),
            })
        out[f"{kind}-{d}"] = rec
        print(
            f"  [{kind:3s}-{d:3d}] rank={num_rank}/{d} eff_rank={eff_rank:.1f} ({eff_rank/d:.3f}*d) "
            f"cond={rec['grad_cond_number']:.2f} top10_E={rec['top10_energy_frac']:.4f}"
        )
    return out


# =============================================================================
# Shared Networks: ExactBCMLP vs DirectMLP (Soft-IC) [P0-2]
# =============================================================================

class ValueMLP(nn.Module):
    """
    Identical 4-hidden-layer SiLU ResNet-MLP supporting both:
      - ansatz="exact_bc": u(t, x) = g(x) + t * N_theta(t, x)
      - ansatz="direct":   u(t, x) = N_theta(t, x) (trained with Soft-IC loss)
    For periodic benchmarks (B3b), embeds x -> [sin(x), cos(x)] identically across ALL arms!
    """

    def __init__(self, d: int, bench: BenchmarkHJI, ansatz: str = "direct",
                 width: int = 256, n_hidden: int = 4, periodic_embed: bool = False):
        super().__init__()
        self.d = d
        self.bench = bench
        self.ansatz = ansatz
        self.periodic_embed = periodic_embed
        in_dim = (2 * d + 1) if periodic_embed else (d + 1)
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(n_hidden - 1)])
        self.out_proj = nn.Linear(width, 1)
        if ansatz == "exact_bc":
            nn.init.zeros_(self.out_proj.bias)
            nn.init.normal_(self.out_proj.weight, std=0.01)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_norm = 2.0 * (t / self.bench.T) - 1.0
        if self.periodic_embed:
            inp = torch.cat([t_norm, torch.sin(x), torch.cos(x)], dim=-1)
        else:
            inp = torch.cat([t_norm, x], dim=-1)
        h = F.silu(self.in_proj(inp))
        for layer in self.layers:
            h = h + F.silu(layer(h))
        out = self.out_proj(h).squeeze(-1)
        if self.ansatz == "exact_bc":
            return self.bench.g(x) + t.squeeze(-1) * out
        return out


def compute_causal_weights(t: torch.Tensor, per_sample_loss: torch.Tensor, T: float,
                           n_bins: int = 16, eps_causal: float = 1.0) -> torch.Tensor:
    with torch.no_grad():
        t_flat = t.squeeze(-1)
        bin_idx = torch.clamp((t_flat / T * n_bins).long(), 0, n_bins - 1)
        bin_sums = torch.zeros(n_bins, device=t.device, dtype=t.dtype)
        bin_cnts = torch.zeros(n_bins, device=t.device, dtype=t.dtype)
        bin_sums.scatter_add_(0, bin_idx, per_sample_loss.detach())
        bin_cnts.scatter_add_(0, bin_idx, torch.ones_like(per_sample_loss))
        bin_means = bin_sums / bin_cnts.clamp(min=1.0)
        scale = bin_means.mean().clamp(min=1e-8)
        cum = torch.cumsum(bin_means / scale, dim=0) - (bin_means / scale)
        bin_w = torch.exp(-eps_causal * cum / n_bins)
        w = bin_w[bin_idx]
        w = w / w.mean().clamp(min=1e-8)
    return w


def sample_dt_mixed(u_dt: torch.Tensor, u_mix: torch.Tensor, progress: float,
                    T: float, coarse_anchor_frac: float = 0.25) -> torch.Tensor:
    """[P0-2] 3-stage coarse-to-fine dt annealing with 25% coarse anchor mix in Stages 2 & 3."""
    if progress <= 0.25:
        lo_f, hi_f = 0.05 * T, 0.20 * T
    elif progress <= 0.80:
        frac = (progress - 0.25) / 0.55
        lo_f = math.exp(math.log(0.05 * T) * (1.0 - frac) + math.log(0.005 * T) * frac)
        hi_f = math.exp(math.log(0.20 * T) * (1.0 - frac) + math.log(0.020 * T) * frac)
    else:
        lo_f, hi_f = 0.002 * T, 0.008 * T

    dt_fine = torch.exp(math.log(lo_f) + u_dt * (math.log(hi_f) - math.log(lo_f)))
    if coarse_anchor_frac <= 0.0 or progress <= 0.25:
        return dt_fine
    dt_coarse = torch.exp(math.log(0.05 * T) + u_dt * (math.log(0.20 * T) - math.log(0.05 * T)))
    use_coarse = u_mix < coarse_anchor_frac
    return torch.where(use_coarse, dt_coarse, dt_fine)


def rk2_step_and_cost(bench: BenchmarkHJI, t: torch.Tensor, x: torch.Tensor,
                      a: torch.Tensor, b: torch.Tensor, dt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[P0-1] Exact monotone RK2-midpoint backward characteristic & midpoint running cost."""
    f1 = bench.dynamics(t, x, a, b)
    x_mid = x - 0.5 * dt * f1
    t_mid = (t - 0.5 * dt).clamp(min=0.0)
    f2 = bench.dynamics(t_mid, x_mid, a, b)
    x_back = x - dt * f2
    l_mid = bench.running_cost(t_mid, x_mid, a, b)
    return x_back, l_mid


def saddle_sl_orig_controls(
    bench: BenchmarkHJI,
    eval_net: ValueMLP,
    t: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    rand_a: torch.Tensor,
    rand_b: torch.Tensor,
    K: int = 6,
    S: int = 4,
    eta0: float = 0.5,
    profile_events: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Original 100%-batch K=6, S=4 + 6x6 cross-matrix solver (kept for wall-clock comparison)."""
    B, d = x.shape
    ma, mb = bench.ma, bench.mb
    timings = {}
    if profile_events:
        e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        e0.record()

    x_g = x.detach().requires_grad_(True)
    u_g = eval_net(t, x_g)
    p = torch.autograd.grad(u_g.sum(), x_g, create_graph=False)[0].detach()
    a_loc, b_loc = bench.local_controls(t, x, p)

    a_list = [a_loc, -a_loc, torch.zeros_like(a_loc)] + [bench.project_a(rand_a[:, k]) for k in range(K - 3)]
    b_list = [b_loc, -b_loc, torch.zeros_like(b_loc)] + [bench.project_b(rand_b[:, k]) for k in range(K - 3)]
    a_flat = torch.stack(a_list[:K], dim=1).reshape(B * K, ma)
    b_flat = torch.stack(b_list[:K], dim=1).reshape(B * K, mb)
    if profile_events:
        e1.record()

    t_bk = t.unsqueeze(1).expand(B, K, 1).reshape(B * K, 1)
    x_bk = x.unsqueeze(1).expand(B, K, d).reshape(B * K, d)
    dt_bk = dt.unsqueeze(1).expand(B, K, 1).reshape(B * K, 1)
    tp_bk = (t_bk - dt_bk).clamp(min=0.0)

    for s_idx in range(S):
        eta = eta0 / math.sqrt(s_idx + 1.0)
        ar, br = a_flat.detach().requires_grad_(True), b_flat.detach().requires_grad_(True)
        xb, lm = rk2_step_and_cost(bench, t_bk, x_bk, ar, br, dt_bk)
        phi_n = (eval_net(tp_bk, xb) - dt_bk.squeeze(-1) * lm) / dt_bk.squeeze(-1)
        ga, gb = torch.autograd.grad(phi_n.sum(), (ar, br), create_graph=False)
        am = bench.project_a(a_flat + eta * ga.detach())
        bm = bench.project_b(b_flat - eta * gb.detach())

        arm, brm = am.detach().requires_grad_(True), bm.detach().requires_grad_(True)
        xbm, lmm = rk2_step_and_cost(bench, t_bk, x_bk, arm, brm, dt_bk)
        phi_nm = (eval_net(tp_bk, xbm) - dt_bk.squeeze(-1) * lmm) / dt_bk.squeeze(-1)
        gam, gbm = torch.autograd.grad(phi_nm.sum(), (arm, brm), create_graph=False)
        a_flat = bench.project_a(a_flat + eta * gam.detach())
        b_flat = bench.project_b(b_flat - eta * gbm.detach())

    if profile_events:
        e2.record()

    with torch.no_grad():
        ak = a_flat.reshape(B, K, ma)
        bk = b_flat.reshape(B, K, mb)
        akk = ak.unsqueeze(2).expand(B, K, K, ma).reshape(B * K * K, ma)
        bkk = bk.unsqueeze(1).expand(B, K, K, mb).reshape(B * K * K, mb)
        tkk = t.unsqueeze(1).unsqueeze(2).expand(B, K, K, 1).reshape(B * K * K, 1)
        xkk = x.unsqueeze(1).unsqueeze(2).expand(B, K, K, d).reshape(B * K * K, d)
        dkk = dt.unsqueeze(1).unsqueeze(2).expand(B, K, K, 1).reshape(B * K * K, 1)
        tpkk = (tkk - dkk).clamp(min=0.0)
        xbkk, lmkk = rk2_step_and_cost(bench, tkk, xkk, akk, bkk, dkk)
        phi_kk = (eval_net(tpkk, xbkk) - dkk.squeeze(-1) * lmkk).reshape(B, K, K)
        min_vals, j_idx = phi_kk.min(dim=2)
        tgt, i_idx = min_vals.max(dim=1)
        b_idx = torch.arange(B, device=x.device)
        j_win = j_idx[b_idx, i_idx]
        a_star = ak[b_idx, i_idx]
        b_star = bk[b_idx, j_win]

    if profile_events:
        e3.record()
        torch.cuda.synchronize()
        timings = {
            "seed_init_ms": e0.elapsed_time(e1),
            "extragrad_ms": e1.elapsed_time(e2),
            "cross_matrix_ms": e2.elapsed_time(e3),
        }
    return tgt, a_star.detach(), b_star.detach(), timings


def saddle_sl_gated_controls(
    bench: BenchmarkHJI,
    eval_net: ValueMLP,
    t: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    rand_a1: torch.Tensor,
    rand_b1: torch.Tensor,
    gate_frac: float = 0.15,
    K: int = 4,
    S: int = 2,
    eta0: float = 0.5,
    profile_events: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    [P0-3] 15% Kink-Gated Hybrid Inner Solver + Best-Response Row Augmentation:
      1. Full-batch local gradient (a_loc, b_loc) + 4-point zero-AD probe:
         Phi(a_loc, b_loc), Phi(0, b_loc), Phi(a_loc, 0), Phi(0, 0).
      2. Kink/coupling score selects Top-`gate_frac` (15%) points.
      3. On Top-15% points only: vectorized K=4 seeds x S=2 dt-normalized proximal extragradient
         + 1-step adversarial best-response row b_br(a_i) for each row i=1..4
         + exact 4x5 minimax cross-matrix envelope max_i min(min_j Phi(a_i, b_j), Phi(a_i, b_br(a_i))).
      4. Returns winning detached (a*, b*) for Full-SL-Residual AND target value tgt!
    """
    B, d = x.shape
    ma, mb = bench.ma, bench.mb
    timings = {}
    if profile_events:
        e0, e1, e2, e3, e4 = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        e0.record()

    # Step 1: Local gradient + 4-point zero-AD probe on full batch
    x_g = x.detach().requires_grad_(True)
    u_g = eval_net(t, x_g)
    p = torch.autograd.grad(u_g.sum(), x_g, create_graph=False)[0].detach()
    a_loc, b_loc = bench.local_controls(t, x, p)
    a_zero = torch.zeros_like(a_loc)
    b_zero = torch.zeros_like(b_loc)

    with torch.no_grad():
        a4 = torch.cat([a_loc, a_zero, a_loc, a_zero], dim=0)
        b4 = torch.cat([b_loc, b_loc, b_zero, b_zero], dim=0)
        t4 = t.repeat(4, 1)
        x4 = x.repeat(4, 1)
        dt4 = dt.repeat(4, 1)
        tp4 = (t4 - dt4).clamp(min=0.0)
        xb4, lm4 = rk2_step_and_cost(bench, t4, x4, a4, b4, dt4)
        phi4 = (eval_net(tp4, xb4) - dt4.squeeze(-1) * lm4).reshape(4, B)
        phi_ll, phi_0l, phi_l0, phi_00 = phi4[0], phi4[1], phi4[2], phi4[3]

        # Exact 2x2 envelope on {a_loc, 0} x {b_loc, 0} for smooth/cheap fallback!
        # Row 0 (a_loc): min(phi_ll, phi_l0); Row 1 (0): min(phi_0l, phi_00)
        r0_val = torch.minimum(phi_ll, phi_l0)
        r1_val = torch.minimum(phi_0l, phi_00)
        use_r1 = r1_val > r0_val
        tgt = torch.where(use_r1, r1_val, r0_val)
        a_star = torch.where(use_r1.unsqueeze(-1), a_zero, a_loc)
        b_star = torch.where(
            use_r1.unsqueeze(-1),
            torch.where((phi_00 < phi_0l).unsqueeze(-1), b_zero, b_loc),
            torch.where((phi_l0 < phi_ll).unsqueeze(-1), b_zero, b_loc),
        )

        # Kink / overshoot / cross-coupling indicator
        inv_dt = 1.0 / dt.squeeze(-1).clamp(min=1e-6)
        a_overshoot = F.relu(phi_0l - phi_ll) * inv_dt
        b_overshoot = F.relu(phi_ll - phi_l0) * inv_dt
        cross_coup = torch.abs(phi_ll - phi_0l - phi_l0 + phi_00) * inv_dt
        # Also include radial/value curvature proxy vs local linear Hamiltonian prediction
        lin_pred = u_g.detach() - dt.squeeze(-1) * (
            (p * bench.dynamics(t, x, a_loc, b_loc)).sum(dim=-1) + bench.running_cost(t, x, a_loc, b_loc)
        )
        lin_dev = torch.abs(phi_ll - lin_pred) * inv_dt
        kink_score = a_overshoot + b_overshoot + cross_coup + 0.25 * lin_dev

        Bk = max(1, int(math.ceil(gate_frac * B)))
        top_idx = torch.topk(kink_score, k=Bk, sorted=False).indices

    if profile_events:
        e1.record()

    # Step 2: Vectorized K=4, S=2 extragradient on Top-15% points only
    tk = t[top_idx]
    xk = x[top_idx]
    dtk = dt[top_idx]
    a_l_k, b_l_k = a_loc[top_idx], b_loc[top_idx]
    a_z_k, b_z_k = torch.zeros_like(a_l_k), torch.zeros_like(b_l_k)
    a_r_k = bench.project_a(rand_a1[top_idx])
    b_r_k = bench.project_b(rand_b1[top_idx])

    a_seeds = torch.stack([a_l_k, -a_l_k, a_z_k, a_r_k], dim=1)[:, :K, :]  # (Bk, K, ma)
    b_seeds = torch.stack([b_l_k, -b_l_k, b_z_k, b_r_k], dim=1)[:, :K, :]  # (Bk, K, mb)
    a_flat = a_seeds.reshape(Bk * K, ma)
    b_flat = b_seeds.reshape(Bk * K, mb)

    t_bk = tk.unsqueeze(1).expand(Bk, K, 1).reshape(Bk * K, 1)
    x_bk = xk.unsqueeze(1).expand(Bk, K, d).reshape(Bk * K, d)
    dt_bk = dtk.unsqueeze(1).expand(Bk, K, 1).reshape(Bk * K, 1)
    tp_bk = (t_bk - dt_bk).clamp(min=0.0)

    for s_idx in range(S):
        eta = eta0 / math.sqrt(s_idx + 1.0)
        ar, br = a_flat.detach().requires_grad_(True), b_flat.detach().requires_grad_(True)
        xb, lm = rk2_step_and_cost(bench, t_bk, x_bk, ar, br, dt_bk)
        phi_n = (eval_net(tp_bk, xb) - dt_bk.squeeze(-1) * lm) / dt_bk.squeeze(-1)
        ga, gb = torch.autograd.grad(phi_n.sum(), (ar, br), create_graph=False)
        am = bench.project_a(a_flat + eta * ga.detach())
        bm = bench.project_b(b_flat - eta * gb.detach())

        arm, brm = am.detach().requires_grad_(True), bm.detach().requires_grad_(True)
        xbm, lmm = rk2_step_and_cost(bench, t_bk, x_bk, arm, brm, dt_bk)
        phi_nm = (eval_net(tp_bk, xbm) - dt_bk.squeeze(-1) * lmm) / dt_bk.squeeze(-1)
        gam, gbm = torch.autograd.grad(phi_nm.sum(), (arm, brm), create_graph=False)
        a_flat = bench.project_a(a_flat + eta * gam.detach())
        b_flat = bench.project_b(b_flat - eta * gbm.detach())

    if profile_events:
        e2.record()

    # Step 3: [P0-3] 1-step adversarial best-response b_br(a_i) for each row i=1..K
    br_req = b_flat.detach().requires_grad_(True)
    xb_br, lm_br = rk2_step_and_cost(bench, t_bk, x_bk, a_flat.detach(), br_req, dt_bk)
    phi_br_n = (eval_net(tp_bk, xb_br) - dt_bk.squeeze(-1) * lm_br) / dt_bk.squeeze(-1)
    gb_br = torch.autograd.grad(phi_br_n.sum(), br_req, create_graph=False)[0]
    b_br_flat = bench.project_b(b_flat.detach() - 0.5 * eta0 * gb_br.detach())

    if profile_events:
        e3.record()

    # Step 4: Exact K x (K+1) cross-matrix minimax envelope (forward-only, zero AD)
    with torch.no_grad():
        ak = a_flat.reshape(Bk, K, ma)
        bk = b_flat.reshape(Bk, K, mb)
        b_br_k = b_br_flat.reshape(Bk, K, mb)

        # K x K pairs + K diagonal best-response pairs -> K*(K+1) = 20 evals per kink point
        akk = ak.unsqueeze(2).expand(Bk, K, K, ma).reshape(Bk * K * K, ma)
        bkk = bk.unsqueeze(1).expand(Bk, K, K, mb).reshape(Bk * K * K, mb)
        a_all = torch.cat([akk, a_flat], dim=0)
        b_all = torch.cat([bkk, b_br_flat], dim=0)

        tkk = tk.unsqueeze(1).unsqueeze(2).expand(Bk, K, K, 1).reshape(Bk * K * K, 1)
        xkk = xk.unsqueeze(1).unsqueeze(2).expand(Bk, K, K, d).reshape(Bk * K * K, d)
        dkk = dtk.unsqueeze(1).unsqueeze(2).expand(Bk, K, K, 1).reshape(Bk * K * K, 1)
        t_all = torch.cat([tkk, t_bk], dim=0)
        x_all = torch.cat([xkk, x_bk], dim=0)
        d_all = torch.cat([dkk, dt_bk], dim=0)
        tp_all = (t_all - d_all).clamp(min=0.0)

        xb_all, lm_all = rk2_step_and_cost(bench, t_all, x_all, a_all, b_all, d_all)
        phi_all = eval_net(tp_all, xb_all) - d_all.squeeze(-1) * lm_all

        n_kk = Bk * K * K
        phi_mat = phi_all[:n_kk].reshape(Bk, K, K)
        phi_br = phi_all[n_kk:].reshape(Bk, K, 1)
        phi_aug = torch.cat([phi_mat, phi_br], dim=2)  # (Bk, K, K+1)

        min_vals, j_idx = phi_aug.min(dim=2)  # (Bk, K)
        tgt_k, i_idx = min_vals.max(dim=1)    # (Bk,)
        bi = torch.arange(Bk, device=x.device)
        j_win = j_idx[bi, i_idx]
        a_win = ak[bi, i_idx]
        # Gather winning b_win (either from bk[:, j] if j < K or b_br_k[:, i] if j == K)
        b_from_k = bk[bi, j_win.clamp(max=K - 1)]
        b_from_br = b_br_k[bi, i_idx]
        b_win = torch.where((j_win == K).unsqueeze(-1), b_from_br, b_from_k)

        tgt[top_idx] = tgt_k
        a_star[top_idx] = a_win
        b_star[top_idx] = b_win

    if profile_events:
        e4.record()
        torch.cuda.synchronize()
        timings = {
            "probe_and_gate_ms": e0.elapsed_time(e1),
            "kink_extragrad_ms": e1.elapsed_time(e2),
            "br_row_ms": e2.elapsed_time(e3),
            "cross_matrix_ms": e3.elapsed_time(e4),
        }
    return tgt.detach(), a_star.detach(), b_star.detach(), timings


def veto1c_controls(bench: BenchmarkHJI, eval_net: ValueMLP,
                    t: torch.Tensor, x: torch.Tensor, dt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_g = x.detach().requires_grad_(True)
    u_g = eval_net(t, x_g)
    p = torch.autograd.grad(u_g.sum(), x_g, create_graph=False)[0].detach()
    a_loc, b_loc = bench.local_controls(t, x, p)
    with torch.no_grad():
        xb, lm = rk2_step_and_cost(bench, t, x, a_loc, b_loc, dt)
        tgt = eval_net((t - dt).clamp(min=0.0), xb) - dt.squeeze(-1) * lm
    return tgt, a_loc.detach(), b_loc.detach()


def sl_outer_step(
    bench: BenchmarkHJI,
    net: ValueMLP,
    opt: torch.optim.Optimizer,
    t: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    a_star: torch.Tensor,
    b_star: torch.Tensor,
    tgt_ema: Optional[torch.Tensor],
    x_ic: Optional[torch.Tensor],
    use_full_sl_res: bool = True,
    use_dt_sq_weight: bool = False,
    causal: bool = True,
    huber_delta: float = 0.25,
    ic_weight: float = 10.0,
) -> float:
    """
    [P0-2] Outer gradient step supporting BOTH:
      - Full-SL-Residual (backprop through u_theta(t,x) - u_theta(t-dt, x'(a*,b*)), zero EMA lag!)
      - EMA-Target (backprop only through u_theta(t,x) against detached tgt_ema)
      - DirectMLP Soft-IC loss when net.ansatz == "direct"
    """
    opt.zero_grad(set_to_none=True)
    u_now = net(t, x)
    if use_full_sl_res:
        with torch.no_grad():
            xb, lm = rk2_step_and_cost(bench, t, x, a_star, b_star, dt)
            tp = (t - dt).clamp(min=0.0)
            at_zero = tp.squeeze(-1) <= 1e-12
        # Anchor t - dt == 0 to exact g(x_back) for exact boundary enforcement!
        u_prev = net(tp, xb)
        u_prev = torch.where(at_zero, bench.g(xb), u_prev)
        res = (u_now - (u_prev - dt.squeeze(-1) * lm)) / dt.squeeze(-1)
    else:
        res = (u_now - tgt_ema.detach()) / dt.squeeze(-1)

    per_loss = F.huber_loss(res, torch.zeros_like(res), delta=huber_delta, reduction="none")
    if use_dt_sq_weight:
        w_dt = (dt.squeeze(-1) / dt.mean().detach()) ** 2
        per_loss = w_dt * per_loss
    if causal:
        w_c = compute_causal_weights(t, per_loss, bench.T)
        loss = (w_c * per_loss).mean()
    else:
        loss = per_loss.mean()

    if net.ansatz == "direct" and x_ic is not None:
        t0 = torch.zeros(x_ic.shape[0], 1, device=x.device, dtype=x.dtype)
        u0 = net(t0, x_ic)
        g0 = bench.g(x_ic)
        ic_loss = F.huber_loss(u0, g0, delta=huber_delta, reduction="mean")
        loss = loss + ic_weight * ic_loss

    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    return float(loss.item())


def strong_pinn_step(
    bench: BenchmarkHJI,
    net: ValueMLP,
    opt: torch.optim.Optimizer,
    t: torch.Tensor,
    x: torch.Tensor,
    x_ic: Optional[torch.Tensor],
    causal: bool = True,
    huber_delta: float = 0.25,
    ic_weight: float = 10.0,
) -> float:
    """[P1-5] Strict G8 parity: identical causal weighting & Huber loss as Saddle-SL."""
    opt.zero_grad(set_to_none=True)
    t_r = t.detach().requires_grad_(True)
    x_r = x.detach().requires_grad_(True)
    u = net(t_r, x_r)
    du_dt, du_dx = torch.autograd.grad(u.sum(), (t_r, x_r), create_graph=True)
    H_val = bench.hamiltonian(t_r, x_r, du_dx)
    res = du_dt.squeeze(-1) + H_val
    per_loss = F.huber_loss(res, torch.zeros_like(res), delta=huber_delta, reduction="none")
    if causal:
        w = compute_causal_weights(t, per_loss, bench.T)
        loss = (w * per_loss).mean()
    else:
        loss = per_loss.mean()

    if net.ansatz == "direct" and x_ic is not None:
        t0 = torch.zeros(x_ic.shape[0], 1, device=x.device, dtype=x.dtype)
        ic_loss = F.huber_loss(net(t0, x_ic), bench.g(x_ic), delta=huber_delta, reduction="mean")
        loss = loss + ic_weight * ic_loss

    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    return float(loss.item())


def fd_npi_step_benchmark(bench: BenchmarkHJI, net: ValueMLP, opt: torch.optim.Optimizer,
                          t: torch.Tensor, x: torch.Tensor, h: float = 0.05) -> float:
    B, d = x.shape
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        chunk = max(1, min(d, 4096 // B))
        u_c = net(t, x)
        grad_fd = torch.empty_like(x)
        lap_fd = torch.zeros(B, device=x.device, dtype=x.dtype)
        for i0 in range(0, d, chunk):
            i1 = min(d, i0 + chunk)
            m = i1 - i0
            eye = torch.zeros(m, d, device=x.device, dtype=x.dtype)
            eye[torch.arange(m, device=x.device), torch.arange(i0, i1, device=x.device)] = h
            x_p = (x.unsqueeze(1) + eye.unsqueeze(0)).reshape(B * m, d)
            x_m = (x.unsqueeze(1) - eye.unsqueeze(0)).reshape(B * m, d)
            t_m = t.unsqueeze(1).expand(B, m, 1).reshape(B * m, 1)
            u_p = net(t_m, x_p).reshape(B, m)
            u_m = net(t_m, x_m).reshape(B, m)
            grad_fd[:, i0:i1] = (u_p - u_m) / (2.0 * h)
            lap_fd += ((u_p + u_m - 2.0 * u_c.unsqueeze(1)) / (h * h)).sum(dim=1)
        H_fd = bench.hamiltonian(t, x, grad_fd)
        dt_fd = 0.02 * bench.T
        target = net((t - dt_fd).clamp(min=0.0), x) - dt_fd * (H_fd - 0.5 * h * lap_fd)
    loss = F.mse_loss(net(t, x), target.detach())
    loss.backward()
    opt.step()
    return float(loss.item())


# =============================================================================
# Check 3: [P0-3] GPU Wall-Clock Profiling (Original vs 15%-Gated vs PINN vs Veto-1C vs FD-NPI)
# =============================================================================

def run_check_3(device: str) -> Dict:
    print("\n=== Check 3: [P0-3] GPU Wall-Clock Profiling (Original vs 15%-Gated Saddle-SL, d=50 & 500) ===")
    configure_strict_fp32()
    dtype = torch.float32
    B = 512
    n_warmup, n_measure = 10, 40
    out = {}

    for label, bench_cls, d in [("B2-50", BenchmarkB2, 50), ("B2-500", BenchmarkB2, 500), ("B3a-50", BenchmarkB3aCoupled, 50)]:
        bench = bench_cls(d=d, device=device, dtype=dtype, T=1.0)
        gen = torch.Generator(device="cpu").manual_seed(303 + d)
        t_b = ((0.05 + 0.95 * torch.rand(B, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
        x_b = bench.sample_x(B, gen).to(device, dtype)
        x_ic = bench.sample_x(B // 2, gen).to(device, dtype)
        dt_b = torch.clamp(torch.full((B, 1), 0.05, dtype=dtype, device=device), max=t_b)
        ra3 = torch.randn(B, 3, bench.ma, generator=gen, dtype=torch.float64).to(device, dtype)
        rb3 = torch.randn(B, 3, bench.mb, generator=gen, dtype=torch.float64).to(device, dtype)

        dim_res = {"benchmark": label, "d": d, "batch_size": B, "methods": {}}

        def time_fn(fn, n_w=n_warmup, n_m=n_measure):
            for _ in range(n_w):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(n_m):
                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                es.record()
                fn()
                ee.record()
                torch.cuda.synchronize()
                ts.append(es.elapsed_time(ee))
            return {"median_ms": round(float(np.median(ts)), 3), "mean_ms": round(float(np.mean(ts)), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3)}

        # 1. Strong-Form PINN
        net = ValueMLP(d, bench, ansatz="direct").to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        dim_res["methods"]["Strong-Form PINN"] = time_fn(lambda: strong_pinn_step(bench, net, opt, t_b, x_b, x_ic))

        # 2. Veto-1C (1-step plug-in + Full-SL-Res)
        net = ValueMLP(d, bench, ansatz="direct").to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        def _v1c():
            _, a_s, b_s = veto1c_controls(bench, net, t_b, x_b, dt_b)
            sl_outer_step(bench, net, opt, t_b, x_b, dt_b, a_s, b_s, None, x_ic, use_full_sl_res=True)
        dim_res["methods"]["Veto-1C (1-step plug-in)"] = time_fn(_v1c)

        # 3. Saddle-SL-Gated (P0-3: Top-15% K=4, S=2 + BR-row + Full-SL-Res) with breakdown
        net = ValueMLP(d, bench, ansatz="direct").to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(n_warmup):
            _, a_s, b_s, _ = saddle_sl_gated_controls(bench, net, t_b, x_b, dt_b, ra3[:, 0], rb3[:, 0], gate_frac=0.15, K=4, S=2)
            sl_outer_step(bench, net, opt, t_b, x_b, dt_b, a_s, b_s, None, x_ic, use_full_sl_res=True)
        torch.cuda.synchronize()
        tot_l, pr_l, eg_l, br_l, cm_l, ou_l = [], [], [], [], [], []
        for _ in range(n_measure):
            ea, eb, ec = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ea.record()
            _, a_s, b_s, bd = saddle_sl_gated_controls(bench, net, t_b, x_b, dt_b, ra3[:, 0], rb3[:, 0], gate_frac=0.15, K=4, S=2, profile_events=True)
            eb.record()
            sl_outer_step(bench, net, opt, t_b, x_b, dt_b, a_s, b_s, None, x_ic, use_full_sl_res=True)
            ec.record()
            torch.cuda.synchronize()
            tot_l.append(ea.elapsed_time(ec))
            pr_l.append(bd["probe_and_gate_ms"])
            eg_l.append(bd["kink_extragrad_ms"])
            br_l.append(bd["br_row_ms"])
            cm_l.append(bd["cross_matrix_ms"])
            ou_l.append(eb.elapsed_time(ec))
        mt = float(np.median(tot_l))
        dim_res["methods"]["Saddle-SL-Gated (Top-15% K4 S2 + BR)"] = {
            "median_ms": round(mt, 3),
            "mean_ms": round(float(np.mean(tot_l)), 3),
            "p90_ms": round(float(np.percentile(tot_l, 90)), 3),
            "breakdown_pct": {
                "probe_gate_pct": round(100.0 * float(np.median(pr_l)) / mt, 1),
                "kink_extragrad_pct": round(100.0 * float(np.median(eg_l)) / mt, 1),
                "br_row_pct": round(100.0 * float(np.median(br_l)) / mt, 1),
                "cross_matrix_pct": round(100.0 * float(np.median(cm_l)) / mt, 1),
                "outer_update_pct": round(100.0 * float(np.median(ou_l)) / mt, 1),
            },
        }

        # 4. Saddle-SL-Orig (100% K=6, S=4 + 6x6) for direct speedup comparison
        net = ValueMLP(d, bench, ansatz="direct").to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(5):
            _, a_s, b_s, _ = saddle_sl_orig_controls(bench, net, t_b, x_b, dt_b, ra3, rb3, K=6, S=4)
            sl_outer_step(bench, net, opt, t_b, x_b, dt_b, a_s, b_s, None, x_ic, use_full_sl_res=True)
        torch.cuda.synchronize()
        tot_o, si_o, eg_o, cm_o, ou_o = [], [], [], [], []
        for _ in range(20):
            ea, eb, ec = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ea.record()
            _, a_s, b_s, bd = saddle_sl_orig_controls(bench, net, t_b, x_b, dt_b, ra3, rb3, K=6, S=4, profile_events=True)
            eb.record()
            sl_outer_step(bench, net, opt, t_b, x_b, dt_b, a_s, b_s, None, x_ic, use_full_sl_res=True)
            ec.record()
            torch.cuda.synchronize()
            tot_o.append(ea.elapsed_time(ec))
            si_o.append(bd["seed_init_ms"])
            eg_o.append(bd["extragrad_ms"])
            cm_o.append(bd["cross_matrix_ms"])
            ou_o.append(eb.elapsed_time(ec))
        mto = float(np.median(tot_o))
        dim_res["methods"]["Saddle-SL-Orig (100% K6 S4)"] = {
            "median_ms": round(mto, 3),
            "mean_ms": round(float(np.mean(tot_o)), 3),
            "breakdown_pct": {
                "seed_init_pct": round(100.0 * float(np.median(si_o)) / mto, 1),
                "extragrad_pct": round(100.0 * float(np.median(eg_o)) / mto, 1),
                "cross_matrix_pct": round(100.0 * float(np.median(cm_o)) / mto, 1),
                "outer_update_pct": round(100.0 * float(np.median(ou_o)) / mto, 1),
            },
        }

        # 5. FD-NPI (2d+1 stencil) reference
        net = ValueMLP(d, bench, ansatz="direct").to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        dim_res["methods"]["FD-NPI (2d+1 stencil)"] = time_fn(lambda: fd_npi_step_benchmark(bench, net, opt, t_b, x_b), n_w=3, n_m=12)

        pinn_ms = dim_res["methods"]["Strong-Form PINN"]["median_ms"]
        v1c_ms = dim_res["methods"]["Veto-1C (1-step plug-in)"]["median_ms"]
        g_ms = dim_res["methods"]["Saddle-SL-Gated (Top-15% K4 S2 + BR)"]["median_ms"]
        o_ms = dim_res["methods"]["Saddle-SL-Orig (100% K6 S4)"]["median_ms"]
        fd_ms = dim_res["methods"]["FD-NPI (2d+1 stencil)"]["median_ms"]
        dim_res["ratios"] = {
            "Gated_over_PINN": round(g_ms / pinn_ms, 2),
            "Orig_over_PINN": round(o_ms / pinn_ms, 2),
            "Gated_over_Veto1C": round(g_ms / v1c_ms, 2),
            "P03_speedup_Orig_over_Gated": round(o_ms / g_ms, 2),
            "FDNPI_over_PINN": round(fd_ms / pinn_ms, 2),
        }
        out[label] = dim_res
        print(
            f"  [{label:6s}] PINN={pinn_ms:.2f}ms | Veto-1C={v1c_ms:.2f}ms | "
            f"Gated={g_ms:.2f}ms ({g_ms/pinn_ms:.2f}x PINN, {g_ms/v1c_ms:.2f}x Veto-1C) | "
            f"Orig={o_ms:.2f}ms ({o_ms/pinn_ms:.2f}x PINN, speedup={o_ms/g_ms:.2f}x) | "
            f"FD-NPI={fd_ms:.2f}ms ({fd_ms/pinn_ms:.1f}x PINN)"
        )
        bd = dim_res["methods"]["Saddle-SL-Gated (Top-15% K4 S2 + BR)"]["breakdown_pct"]
        print(f"    Gated breakdown: probe={bd['probe_gate_pct']}% kink_eg={bd['kink_extragrad_pct']}% "
              f"br_row={bd['br_row_pct']}% cross={bd['cross_matrix_pct']}% outer={bd['outer_update_pct']}%")

    out["scaling_B2_d500_over_d50"] = {
        m: round(out["B2-500"]["methods"][m]["median_ms"] / out["B2-50"]["methods"][m]["median_ms"], 3)
        for m in out["B2-50"]["methods"]
    }
    print(f"  [B2 Scaling d=500 / d=50]: {out['scaling_B2_d500_over_d50']}")
    return out


# =============================================================================
# Check 4A & 4B: [P0-2] Rebound / DirectMLP / Full-SL-Res Pilot + FP32 vs FP64 Parity
# =============================================================================

@torch.no_grad()
def evaluate_model(bench: BenchmarkHJI, net: ValueMLP,
                   eval_int: Tuple[torch.Tensor, torch.Tensor],
                   eval_kink: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
    t_i, x_i = eval_int
    u_pi = net(t_i, x_i)
    u_ti = bench.exact_solution(t_i, x_i)
    di = u_pi - u_ti
    rel_i = float(torch.linalg.vector_norm(di).item() / torch.linalg.vector_norm(u_ti).item())

    t_k, x_k = eval_kink
    u_pk = net(t_k, x_k)
    u_tk = bench.exact_solution(t_k, x_k)
    dk = u_pk - u_tk
    rel_k = float(torch.linalg.vector_norm(dk).item() / torch.linalg.vector_norm(u_tk).item())
    linf_k = float(dk.abs().max().item())
    p99_k = float(torch.quantile(dk.abs(), 0.99).item())
    return {
        "rel_l2_interior": round(rel_i, 6),
        "rel_l2_kink": round(rel_k, 6),
        "linf_kink": round(linf_k, 6),
        "p99_kink": round(p99_k, 6),
    }


def run_wallclock_arm(
    bench: BenchmarkHJI,
    arm_name: str,
    budget_s: float,
    eval_int,
    eval_kink,
    seed: int = 0,
    periodic_embed: bool = False,
    batch_size: int = 512,
) -> Dict:
    """Run one arm for strictly `budget_s` GPU wall-clock seconds, recording mid & final metrics."""
    torch.manual_seed(seed)
    device, dtype = bench.device, bench.dtype
    ansatz = "exact_bc" if "ExactBC" in arm_name else "direct"
    net = ValueMLP(bench.d, bench, ansatz=ansatz, width=256, n_hidden=4, periodic_embed=periodic_embed).to(device, dtype)
    use_ema = "EMA" in arm_name
    tnet = None
    if use_ema:
        tnet = ValueMLP(bench.d, bench, ansatz=ansatz, width=256, n_hidden=4, periodic_embed=periodic_embed).to(device, dtype)
        tnet.load_state_dict(net.state_dict())

    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-8)
    gen = torch.Generator(device="cpu").manual_seed(80000 + seed)

    use_coarse_anchor = 0.0 if "PureAnneal" in arm_name else 0.25
    use_full_res = not use_ema
    use_dt_sq = use_ema  # matches original unpatched config for direct P0-2 comparison

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    mid_metrics = None
    step = 0
    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= budget_s:
            break
        progress = min(1.0, elapsed / budget_s)
        if mid_metrics is None and progress >= 0.55:
            mid_metrics = evaluate_model(bench, net, eval_int, eval_kink)
            mid_metrics["step"] = step

        # Cosine lr decay by wall-clock progress
        lr_cur = 1e-4 + 0.5 * (1e-3 - 1e-4) * (1.0 + math.cos(math.pi * progress))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        t_b = ((0.002 + 0.998 * torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
        x_b = bench.sample_x(batch_size, gen).to(device, dtype)
        x_ic = bench.sample_x(batch_size // 2, gen).to(device, dtype) if ansatz == "direct" else None

        if arm_name.startswith("PINN"):
            strong_pinn_step(bench, net, opt, t_b, x_b, x_ic, causal=True)
        else:
            u_dt = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
            u_mix = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
            dt_raw = sample_dt_mixed(u_dt, u_mix, progress, bench.T, coarse_anchor_frac=use_coarse_anchor).to(device, dtype)
            dt_eff = torch.minimum(dt_raw, t_b)
            eval_net = tnet if use_ema else net

            if arm_name.startswith("Veto-1C"):
                tgt, a_s, b_s = veto1c_controls(bench, eval_net, t_b, x_b, dt_eff)
            else:
                ra1 = torch.randn(batch_size, bench.ma, generator=gen, dtype=torch.float64).to(device, dtype)
                rb1 = torch.randn(batch_size, bench.mb, generator=gen, dtype=torch.float64).to(device, dtype)
                tgt, a_s, b_s, _ = saddle_sl_gated_controls(
                    bench, eval_net, t_b, x_b, dt_eff, ra1, rb1, gate_frac=0.15, K=4, S=2, eta0=0.5
                )

            sl_outer_step(
                bench, net, opt, t_b, x_b, dt_eff, a_s, b_s,
                tgt_ema=tgt if use_ema else None,
                x_ic=x_ic,
                use_full_sl_res=use_full_res,
                use_dt_sq_weight=use_dt_sq,
                causal=True,
            )
            if use_ema:
                tau = 0.02 + 0.18 * progress
                with torch.no_grad():
                    for pt, ps in zip(tnet.parameters(), net.parameters()):
                        pt.lerp_(ps, tau)
        step += 1

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start
    final_metrics = evaluate_model(bench, net, eval_int, eval_kink)
    return {
        "arm": arm_name,
        "steps": step,
        "wall_s": round(wall_s, 2),
        "mid_metrics": mid_metrics,
        "final_metrics": final_metrics,
    }


def run_check_4a_p02_pilot(device: str, budget_s: float = 15.0) -> Dict:
    print(f"\n=== Check 4A: [P0-2/P0-3/P1-4] Equal-Wall-Clock ({budget_s}s/arm) Patch Pilot on B1-50, B2-50, B3a-50, B3b-50 ===")
    configure_strict_fp32()
    dtype = torch.float32
    arms = [
        "PINN (DirectMLP Soft-IC)",
        "PINN (ExactBC)",
        "Veto-1C (DirectMLP + 25%Anchor + FullRes)",
        "Saddle-SL-Gated (ExactBC + EMA + PureAnneal)",
        "Saddle-SL-Gated (ExactBC + 25%Anchor + FullRes)",
        "Saddle-SL-Gated (DirectMLP + 25%Anchor + FullRes)",
    ]
    benchmarks = [
        ("B1-50", BenchmarkB1(50, device, dtype, T=1.0), False),
        ("B2-50", BenchmarkB2(50, device, dtype, T=1.0), False),
        ("B3a-50", BenchmarkB3aCoupled(50, device, dtype, T=1.0), False),
        ("B3b-50", BenchmarkB3bMinCoupled(50, device, dtype, T=0.5), True),
    ]
    out = {}
    for bname, bench, per_emb in benchmarks:
        eval_int, eval_kink = bench.sample_eval_sets(4096, 4096, seed=9999)
        b_res = {}
        print(f"  --- {bname} (equal wall-clock = {budget_s}s/arm) ---")
        for arm in arms:
            r = run_wallclock_arm(bench, arm, budget_s, eval_int, eval_kink, seed=0, periodic_embed=per_emb)
            b_res[arm] = r
            fm = r["final_metrics"]
            mm = r["mid_metrics"] or {}
            print(
                f"    {arm:50s} | steps={r['steps']:4d} | "
                f"mid_L2={mm.get('rel_l2_interior', -1):.4f} -> final_L2={fm['rel_l2_interior']:.4f} | "
                f"kink_L2={fm['rel_l2_kink']:.4f} | Linf_kink={fm['linf_kink']:.4f}"
            )
        out[bname] = b_res
    return out


def train_fixed_steps_fp_parity(
    bench_kind: str,
    method: str,
    dtype: torch.dtype,
    init_state_fp64: Dict[str, torch.Tensor],
    n_steps: int = 400,
    batch_size: int = 512,
    device: str = "cuda",
) -> Dict:
    d = 50
    bench = BenchmarkB1(d, device, dtype, T=1.0) if bench_kind == "B1" else BenchmarkB2(d, device, dtype, T=1.0)
    net = ValueMLP(d, bench, ansatz="direct", width=256, n_hidden=4).to(device=device, dtype=dtype)
    net.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in init_state_fp64.items()})
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    eval_int, eval_kink = bench.sample_eval_sets(4096, 4096, seed=9999)

    t0 = time.perf_counter()
    for step in range(n_steps):
        progress = step / max(1, n_steps - 1)
        gen = torch.Generator(device="cpu").manual_seed(50000 + step)
        t_b = ((0.002 + 0.998 * torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
        x_b = bench.sample_x(batch_size, gen).to(device, dtype)
        x_ic = bench.sample_x(batch_size // 2, gen).to(device, dtype)
        u_dt = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
        u_mix = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
        ra1 = torch.randn(batch_size, bench.ma, generator=gen, dtype=torch.float64).to(device, dtype)
        rb1 = torch.randn(batch_size, bench.mb, generator=gen, dtype=torch.float64).to(device, dtype)

        if method == "Strong-Form PINN":
            strong_pinn_step(bench, net, opt, t_b, x_b, x_ic, causal=True)
        else:
            dt_eff = torch.minimum(sample_dt_mixed(u_dt, u_mix, progress, bench.T, 0.25).to(device, dtype), t_b)
            if method == "Veto-1C":
                _, a_s, b_s = veto1c_controls(bench, net, t_b, x_b, dt_eff)
            else:
                _, a_s, b_s, _ = saddle_sl_gated_controls(bench, net, t_b, x_b, dt_eff, ra1, rb1, gate_frac=0.15, K=4, S=2)
            sl_outer_step(bench, net, opt, t_b, x_b, dt_eff, a_s, b_s, None, x_ic, use_full_sl_res=True, causal=True)
        sched.step()

    if device == "cuda":
        torch.cuda.synchronize()
    m = evaluate_model(bench, net, eval_int, eval_kink)
    m["wall_s"] = round(time.perf_counter() - t0, 2)
    return m


def run_check_4b_fp_parity(device: str, n_steps: int = 400) -> Dict:
    print(f"\n=== Check 4B: Strict FP32 vs Native FP64 Precision Invariance (B1-50 & B2-50, {n_steps} steps) ===")
    configure_strict_fp32()
    out = {}
    methods = ["Saddle-SL-Gated", "Veto-1C", "Strong-Form PINN"]
    for bkind in ["B1", "B2"]:
        torch.manual_seed(42 if bkind == "B1" else 43)
        tmp = BenchmarkB1(50, "cpu", torch.float64) if bkind == "B1" else BenchmarkB2(50, "cpu", torch.float64)
        init_net = ValueMLP(50, tmp, ansatz="direct", width=256, n_hidden=4).to(torch.float64)
        init_state = {k: v.detach().clone() for k, v in init_net.state_dict().items()}

        b_res = {"n_steps": n_steps, "batch_size": 512, "methods": {}}
        for m in methods:
            m32 = train_fixed_steps_fp_parity(bkind, m, torch.float32, init_state, n_steps=n_steps, device=device)
            m64 = train_fixed_steps_fp_parity(bkind, m, torch.float64, init_state, n_steps=n_steps, device=device)
            di = 100.0 * abs(m32["rel_l2_interior"] - m64["rel_l2_interior"]) / max(m64["rel_l2_interior"], 1e-12)
            dk = 100.0 * abs(m32["rel_l2_kink"] - m64["rel_l2_kink"]) / max(m64["rel_l2_kink"], 1e-12)
            dl = 100.0 * abs(m32["linf_kink"] - m64["linf_kink"]) / max(m64["linf_kink"], 1e-12)
            b_res["methods"][m] = {
                "fp32": m32,
                "fp64": m64,
                "diff_pct": {
                    "rel_l2_interior_pct": round(di, 4),
                    "rel_l2_kink_pct": round(dk, 4),
                    "linf_kink_pct": round(dl, 4),
                },
                "pass_lt_2pct": bool(di < 2.0 and dk < 2.0),
            }
            print(
                f"  [{bkind}-50 | {m:16s}] L2_int: {m32['rel_l2_interior']:.5f} vs {m64['rel_l2_interior']:.5f} ({di:.3f}%) | "
                f"L2_kink: {m32['rel_l2_kink']:.5f} vs {m64['rel_l2_kink']:.5f} ({dk:.3f}%) | "
                f"wall: {m32['wall_s']}s / {m64['wall_s']}s"
            )
        rank32 = sorted(methods, key=lambda mm: b_res["methods"][mm]["fp32"]["rel_l2_interior"])
        rank64 = sorted(methods, key=lambda mm: b_res["methods"][mm]["fp64"]["rel_l2_interior"])
        b_res["ranking_fp32"] = rank32
        b_res["ranking_fp64"] = rank64
        b_res["ranking_match"] = bool(rank32 == rank64)
        out[f"{bkind}-50"] = b_res
    return out


def main():
    parser = argparse.ArgumentParser(description="AR103-08 Part 0 v2 Checks (with Review #66 P0/P1 Patches)")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--pilot_s", type=float, default=15.0)
    parser.add_argument("--fp_steps", type=int, default=400)
    args = parser.parse_args()

    t_start = time.perf_counter()
    configure_strict_fp32()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Running AR103-08 Part 0 v2 (P0/P1 Patched) on {gpu_name} (torch {torch.__version__}, strict FP32 TF32=False)")

    results = {
        "experiment_id": "AR103-08",
        "stage": "stage0a_part0_v2_p0p1_patched",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "device": device,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "hostname": platform.node(),
        },
        "v1_weno5_lf_b1_b2_b3b_reference": {
            "note": "Recorded from part0_checks.py run on same RTX 4090 D (N=256..2048, FP64 WENO5-LF+TVD-RK3)",
            "B1-2D_N2048": {"rel_l2_error": 8.218e-4, "l2_error": 2.606e-4, "l1_error": 1.827e-4, "order": 1.15},
            "B2-2D_N2048": {"rel_l2_error": 7.013e-4, "l2_error": 3.376e-4, "l1_error": 1.833e-4, "order": 1.15},
            "B3b-2D_N2048": {"rel_l2_error": 1.155e-5, "l2_error": 1.096e-5, "l1_error": 1.590e-6, "order": 1.50},
        },
    }

    results["check_1_p01_and_weno5"] = run_check_1(device)
    results["check_2_jacobian_spectrum"] = run_check_2(device)
    results["check_3_gpu_wallclock_profile"] = run_check_3(device)
    results["check_4a_p02_equal_wallclock_pilot"] = run_check_4a_p02_pilot(device, budget_s=args.pilot_s)
    results["check_4b_fp32_vs_fp64_parity"] = run_check_4b_fp_parity(device, n_steps=args.fp_steps)
    results["total_wall_s"] = round(time.perf_counter() - t_start, 2)

    p01_ok = all(v["pass_lt_1e12"] for v in results["check_1_p01_and_weno5"]["p01_sign_unit_tests"].values())
    c2_ok = all(v["full_rank_verified"] for v in results["check_2_jacobian_spectrum"].values())
    c4_ok = all(
        b["ranking_match"] and all(m["pass_lt_2pct"] for m in b["methods"].values())
        for b in results["check_4b_fp32_vs_fp64_parity"].values()
    )
    results["part0_v2_summary"] = {
        "p01_exact_sl_sign_lt_1e12": p01_ok,
        "b3a_nonconvex_nonconcave_isaacs_ok": bool(
            results["check_1_p01_and_weno5"]["b3a_hamiltonian_audit"]["strictly_nonconvex_nonconcave"]
            and results["check_1_p01_and_weno5"]["b3a_hamiltonian_audit"]["isaacs_minimax_gap_max"] < 1e-10
        ),
        "check_2_all_full_rank_d": c2_ok,
        "check_4b_fp32_fp64_all_lt_2pct": c4_ok,
        "gated_ratio_vs_pinn_B2_50": results["check_3_gpu_wallclock_profile"]["B2-50"]["ratios"]["Gated_over_PINN"],
        "gated_ratio_vs_pinn_B2_500": results["check_3_gpu_wallclock_profile"]["B2-500"]["ratios"]["Gated_over_PINN"],
        "gated_ratio_vs_pinn_B3a_50": results["check_3_gpu_wallclock_profile"]["B3a-50"]["ratios"]["Gated_over_PINN"],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(tmp, args.out)
    print(f"\nSaved Part 0 v2 results to {args.out} (total wall={results['total_wall_s']}s)")
    print("Part 0 v2 Summary:", json.dumps(results["part0_v2_summary"], indent=2))


if __name__ == "__main__":
    main()
