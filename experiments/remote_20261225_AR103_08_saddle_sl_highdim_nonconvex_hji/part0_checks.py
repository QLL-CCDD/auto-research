#!/usr/bin/env python3
"""
AR103-08 (Saddle-SL) — Stage-0 Part 0 Independent Microscope & Verification Checks.

Checks performed (strict FP32 with TF32 disabled + native FP64 where specified):
  1. Independent 2D 5th-order WENO + Lax-Friedrichs (TVD-RK3) PDE solver verifying
     exact closed-form viscosity oracles for B1, B2, and B3b (< 1e-4 relative L2 error).
  2. Full-rank-d Jacobian & batch-gradient SVD spectrum verification for B2 (and B1, B3b)
     at d = 50, 100, 500 (excluding any global low-rank subspace shortcut).
  3. Equal-hardware GPU wall-clock profiling (ms/step) on d = 50, 500 for Saddle-SL vs
     Strong-Form PINN vs Veto-1C (1-step plug-in SL) vs FD-NPI (2d+1), with CUDA-event
     breakdown of inner K=6 extragradient and KxK cross-matrix envelope overhead.
  4. Strict FP32 (allow_tf32=False, matmul_precision="highest") vs native FP64 precision
     invariance check on B1-50 and B2-50 (< 2% relative discrepancy, Anti-Theorem #45).

Sign convention (verified analytically and by 2D WENO5-LF):
  Forward-time PDE:  d_t u(t, x) + H(t, x, grad_x u(t, x)) = 0,   u(0, x) = g(x)
  Hamiltonian:       H(t, x, p) = min_{a in A} max_{b in B} [ p^T f(t, x, a, b) + l(t, x, a, b) ]
  Monotone RK2-Midpoint SL operator:
    x_mid  = x - 0.5 * dt * f(t, x, a, b)
    x_back = x - dt * f(t - 0.5 * dt, x_mid, a, b)
    Phi_dt(a, b) = u_bar(t - dt, x_back) - dt * l(t - 0.5 * dt, x_mid, a, b)
    (T_dt u_bar)(t, x) = max_{a in A} min_{b in B} Phi_dt(a, b)
  Consistency: (u - T_dt u) / dt = d_t u + H(t, x, grad_x u) + O(dt^2) on smooth solutions,
  and exact Evans-Souganidis monotonicity globally (single target evaluation with +1 weight).
"""

import argparse
import json
import math
import os
import platform
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def configure_strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# =============================================================================
# Orthogonal Matrix & Benchmark Definitions (B1, B2, B3b)
# =============================================================================

def make_orthogonal_matrix(d: int, seed: int = 12345, device="cuda", dtype=torch.float64) -> torch.Tensor:
    """Deterministic dense orthogonal matrix Q in O(d). For d=2 uses rotation by 0.6 rad."""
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


def b2_sigma_psi(beta: float = 0.45) -> float:
    """Exact RMS scale sqrt(E[(X + beta*sin(X))^2]) for X ~ N(0, 1)."""
    var = 1.0 + 2.0 * beta * math.exp(-0.5) + 0.5 * (beta ** 2) * (1.0 - math.exp(-2.0))
    return math.sqrt(var)


class BenchmarkHJI:
    """Base class for full-dimensional nonconvex HJI benchmarks with exact viscosity oracles."""

    def __init__(self, name: str, d: int, device: str, dtype: torch.dtype):
        assert d % 2 == 0 and d >= 2
        self.name = name
        self.d = d
        self.half = d // 2
        self.device = device
        self.dtype = dtype


class BenchmarkB1(BenchmarkHJI):
    """
    B1: Full-d Rotated Coupled Nonconvex-Nonconcave Radial-Kink HJI.
      y = Q x = (y1, y2) in R^{d/2} x R^{d/2}
      f(x, a, b) = Q^T (alpha1 * a, alpha2 * b),  ||a||_2 <= 1, ||b||_2 <= 1, l = 0
      H(p) = -alpha1 ||(Qp)_1||_2 + alpha2 ||(Qp)_2||_2
      g(x) = -|||y1||_2 - r0| + min(|||y2||_2 - ra|, |||y2||_2 - rb|)
    """

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 0.5, alpha2: float = 0.5):
        super().__init__(f"B1-{d}", d, device, dtype)
        self.T = T
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.Q = make_orthogonal_matrix(d, seed=101, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()
        mu_r = math.sqrt(d / 2.0)
        self.r0 = mu_r
        self.ra = max(0.2, mu_r - 0.6)
        self.rb = mu_r + 0.6

    def to_y(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.QT  # (..., d)

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = self.to_y(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        g1 = -torch.abs(r1 - self.r0)
        g2 = torch.minimum(torch.abs(r2 - self.ra), torch.abs(r2 - self.rb))
        return g1 + g2

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Exact closed-form viscosity solution v*(t, Qx)."""
        t_flat = t.squeeze(-1) if t.ndim > x.ndim - 1 else t
        y = self.to_y(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        L1 = torch.clamp(r1 - self.alpha1 * t_flat, min=0.0)
        R1 = r1 + self.alpha1 * t_flat
        dist_r0 = torch.clamp(torch.maximum(L1 - self.r0, self.r0 - R1), min=0.0)
        v1 = -dist_r0

        L2 = torch.clamp(r2 - self.alpha2 * t_flat, min=0.0)
        R2 = r2 + self.alpha2 * t_flat
        dist_ra = torch.clamp(torch.maximum(L2 - self.ra, self.ra - R2), min=0.0)
        dist_rb = torch.clamp(torch.maximum(L2 - self.rb, self.rb - R2), min=0.0)
        v2 = torch.minimum(dist_ra, dist_rb)
        return v1 + v2

    def hamiltonian(self, t: torch.Tensor, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        q = p @ self.QT
        q1_norm = torch.linalg.vector_norm(q[..., :self.half], dim=-1)
        q2_norm = torch.linalg.vector_norm(q[..., self.half:], dim=-1)
        return -self.alpha1 * q1_norm + self.alpha2 * q2_norm

    def dynamics(self, t: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f_y = torch.cat([self.alpha1 * a, self.alpha2 * b], dim=-1)
        return f_y @ self.Q  # Q^T f_y

    def local_controls(self, t: torch.Tensor, x: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = p @ self.QT
        q1 = q[..., :self.half]
        q2 = q[..., self.half:]
        eps = 1e-12 if self.dtype == torch.float64 else 1e-7
        a_loc = -q1 / (torch.linalg.vector_norm(q1, dim=-1, keepdim=True) + eps)
        b_loc = q2 / (torch.linalg.vector_norm(q2, dim=-1, keepdim=True) + eps)
        return a_loc, b_loc

    def project_a(self, a: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)
        return a / norm

    def project_b(self, b: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=1.0)
        return b / norm

    def sample_eval_sets(self, n_interior: int, n_kink: int, seed: int = 9999) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Interior: x ~ N(0, I_d), t ~ U[0.05 T, T]
        t_int = (0.05 + 0.95 * torch.rand(n_interior, 1, generator=gen, dtype=torch.float64)) * self.T
        x_int = torch.randn(n_interior, self.d, generator=gen, dtype=torch.float64)

        # Kink band: points near moving kinks r1 in {r0 +- alpha1*t} or r2 in {ra +- alpha2*t, rb +- alpha2*t, (ra+rb)/2}
        t_k = (0.05 + 0.95 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T
        y_k = torch.randn(n_kink, self.d, generator=gen, dtype=torch.float64)
        u1 = y_k[:, :self.half]
        u1 = u1 / torch.linalg.vector_norm(u1, dim=-1, keepdim=True).clamp(min=1e-8)
        u2 = y_k[:, self.half:]
        u2 = u2 / torch.linalg.vector_norm(u2, dim=-1, keepdim=True).clamp(min=1e-8)
        rm = 0.5 * (self.ra + self.rb)
        jitter1 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.12
        jitter2 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.12
        # Half near y2 central Lambda-shock rm, half near moving kinks r0 +/- alpha1*t and ra+alpha2*t
        half_n = n_kink // 2
        r1_target = torch.empty(n_kink, 1, dtype=torch.float64)
        r2_target = torch.empty(n_kink, 1, dtype=torch.float64)
        r1_target[:half_n] = (self.r0 + self.alpha1 * t_k[:half_n] + jitter1[:half_n]).clamp(min=0.1)
        r2_target[:half_n] = (rm + jitter2[:half_n]).clamp(min=0.1)
        r1_target[half_n:] = (self.r0 - self.alpha1 * t_k[half_n:] + jitter1[half_n:]).clamp(min=0.1)
        r2_target[half_n:] = (self.ra + self.alpha2 * t_k[half_n:] + jitter2[half_n:]).clamp(min=0.1)
        y_k_proj = torch.cat([u1 * r1_target, u2 * r2_target], dim=-1)
        Q64 = make_orthogonal_matrix(self.d, seed=101, device="cpu", dtype=torch.float64)
        x_k = y_k_proj @ Q64  # Q^T y
        return (
            (t_int.to(self.device, self.dtype), x_int.to(self.device, self.dtype)),
            (t_k.to(self.device, self.dtype), x_k.to(self.device, self.dtype)),
        )


class BenchmarkB2(BenchmarkHJI):
    """
    B2: State-Dependent Pointwise-Rotating C^inf Diffeomorphism-Pullback Nonconvex HJI.
      Psi(x) = Q (x + beta * sin(x)),   beta = 0.45 in (0, 1)
      J_Psi(x) = Q diag(1 + beta * cos(x))
      J_Psi(x)^{-1} = diag(1 / (1 + beta * cos(x))) Q^T
      f(x, a, b) = J_Psi(x)^{-1} (alpha1 * a, alpha2 * b)
      H(x, p) = H_0(Q diag(1 / (1 + beta * cos(x))) p)
      Exact viscosity solution: u*(t, x) = v*_B1(t, Psi(x)) by Crandall-Lions invariance.
    """

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 0.5, alpha2: float = 0.5, beta: float = 0.45,
                 use_sigma_psi_radius: bool = True):
        super().__init__(f"B2-{d}", d, device, dtype)
        self.T = T
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.beta = beta
        self.Q = make_orthogonal_matrix(d, seed=202, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()
        scale = b2_sigma_psi(beta) if use_sigma_psi_radius else 1.0
        mu_r = scale * math.sqrt(d / 2.0)
        self.r0 = mu_r
        self.ra = max(0.2, mu_r - 0.75)
        self.rb = mu_r + 0.75

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        w = x + self.beta * torch.sin(x)
        return w @ self.QT

    def inv_scale(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + self.beta * torch.cos(x))

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = self.psi(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        g1 = -torch.abs(r1 - self.r0)
        g2 = torch.minimum(torch.abs(r2 - self.ra), torch.abs(r2 - self.rb))
        return g1 + g2

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_flat = t.squeeze(-1) if t.ndim > x.ndim - 1 else t
        y = self.psi(x)
        r1 = torch.linalg.vector_norm(y[..., :self.half], dim=-1)
        r2 = torch.linalg.vector_norm(y[..., self.half:], dim=-1)
        L1 = torch.clamp(r1 - self.alpha1 * t_flat, min=0.0)
        R1 = r1 + self.alpha1 * t_flat
        v1 = -torch.clamp(torch.maximum(L1 - self.r0, self.r0 - R1), min=0.0)

        L2 = torch.clamp(r2 - self.alpha2 * t_flat, min=0.0)
        R2 = r2 + self.alpha2 * t_flat
        dist_ra = torch.clamp(torch.maximum(L2 - self.ra, self.ra - R2), min=0.0)
        dist_rb = torch.clamp(torch.maximum(L2 - self.rb, self.rb - R2), min=0.0)
        v2 = torch.minimum(dist_ra, dist_rb)
        return v1 + v2

    def hamiltonian(self, t: torch.Tensor, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        q = (p * self.inv_scale(x)) @ self.QT
        q1_norm = torch.linalg.vector_norm(q[..., :self.half], dim=-1)
        q2_norm = torch.linalg.vector_norm(q[..., self.half:], dim=-1)
        return -self.alpha1 * q1_norm + self.alpha2 * q2_norm

    def dynamics(self, t: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f_y = torch.cat([self.alpha1 * a, self.alpha2 * b], dim=-1)
        return (f_y @ self.Q) * self.inv_scale(x)

    def local_controls(self, t: torch.Tensor, x: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = (p * self.inv_scale(x)) @ self.QT
        q1 = q[..., :self.half]
        q2 = q[..., self.half:]
        eps = 1e-12 if self.dtype == torch.float64 else 1e-7
        a_loc = -q1 / (torch.linalg.vector_norm(q1, dim=-1, keepdim=True) + eps)
        b_loc = q2 / (torch.linalg.vector_norm(q2, dim=-1, keepdim=True) + eps)
        return a_loc, b_loc

    def project_a(self, a: torch.Tensor) -> torch.Tensor:
        return a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)

    def project_b(self, b: torch.Tensor) -> torch.Tensor:
        return b / torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=1.0)

    @staticmethod
    def invert_w_newton(w: torch.Tensor, beta: float = 0.45, iters: int = 12) -> torch.Tensor:
        """Invert x + beta*sin(x) = w to machine precision via Newton iteration."""
        x = w.clone()
        for _ in range(iters):
            fx = x + beta * torch.sin(x) - w
            dfx = 1.0 + beta * torch.cos(x)
            x = x - fx / dfx
        return x

    def sample_eval_sets(self, n_interior: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_int = (0.05 + 0.95 * torch.rand(n_interior, 1, generator=gen, dtype=torch.float64)) * self.T
        x_int = torch.randn(n_interior, self.d, generator=gen, dtype=torch.float64)

        t_k = (0.05 + 0.95 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T
        y_k = torch.randn(n_kink, self.d, generator=gen, dtype=torch.float64)
        u1 = y_k[:, :self.half] / torch.linalg.vector_norm(y_k[:, :self.half], dim=-1, keepdim=True).clamp(min=1e-8)
        u2 = y_k[:, self.half:] / torch.linalg.vector_norm(y_k[:, self.half:], dim=-1, keepdim=True).clamp(min=1e-8)
        rm = 0.5 * (self.ra + self.rb)
        jitter1 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.14
        jitter2 = (torch.rand(n_kink, 1, generator=gen, dtype=torch.float64) - 0.5) * 0.14
        half_n = n_kink // 2
        r1_target = torch.empty(n_kink, 1, dtype=torch.float64)
        r2_target = torch.empty(n_kink, 1, dtype=torch.float64)
        r1_target[:half_n] = (self.r0 + self.alpha1 * t_k[:half_n] + jitter1[:half_n]).clamp(min=0.1)
        r2_target[:half_n] = (rm + jitter2[:half_n]).clamp(min=0.1)
        r1_target[half_n:] = (self.r0 - self.alpha1 * t_k[half_n:] + jitter1[half_n:]).clamp(min=0.1)
        r2_target[half_n:] = (self.ra + self.alpha2 * t_k[half_n:] + jitter2[half_n:]).clamp(min=0.1)
        y_k_proj = torch.cat([u1 * r1_target, u2 * r2_target], dim=-1)
        Q64 = make_orthogonal_matrix(self.d, seed=202, device="cpu", dtype=torch.float64)
        w_k = y_k_proj @ Q64
        x_k = self.invert_w_newton(w_k, beta=self.beta)
        return (
            (t_int.to(self.device, self.dtype), x_int.to(self.device, self.dtype)),
            (t_k.to(self.device, self.dtype), x_k.to(self.device, self.dtype)),
        )


class BenchmarkB3b(BenchmarkHJI):
    """
    B3b: High-d Multi-Agent Periodic Toroidal Pursuit-Evasion Folded-Solution Trap on (T^2)^{d/2}.
      For each pair k = 1..d/2 on T^2 = [-pi, pi)^2:
        f_{2k-1}(a, b) =  alpha1 * a_k + alpha2 * b_k
        f_{2k}(a, b)   = -alpha1 * a_k + alpha2 * b_k,   a_k in [-1, 1], b_k in [-1, 1]
        H(p) = sum_k [ -alpha1 |p_{2k-1} - p_{2k}| + alpha2 |p_{2k-1} + p_{2k}| ]
        g(x) = (1/sqrt(M)) sum_k [ cos(x_{2k-1} - x_{2k}) + cos(x_{2k-1} + x_{2k}) ]
             = (2/sqrt(M)) sum_k cos(x_{2k-1}) cos(x_{2k})  (C^inf smooth at t=0!)
      Exact viscosity solution for all t >= 0:
        u*(t, x) = (1/sqrt(M)) sum_k [
            cos(max(0, d_T(x_{2k-1} - x_{2k}, 0) - 2*alpha1*t))
          + cos(min(pi, d_T(x_{2k-1} + x_{2k}, 0) + 2*alpha2*t))
        ]
      Develops sharp crisscrossing diagonal V and Lambda shock lattices for all t > 0!
    """

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 0.5,
                 alpha1: float = 0.4, alpha2: float = 0.35):
        super().__init__(f"B3b-{d}", d, device, dtype)
        self.T = T
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.scale = 1.0 / math.sqrt(self.half)

    @staticmethod
    def torus_dist_zero(angle: torch.Tensor) -> torch.Tensor:
        wrapped = torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi
        return torch.abs(wrapped)

    def g(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return self.scale * torch.sum(torch.cos(x1 - x2) + torch.cos(x1 + x2), dim=-1)

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_exp = t if t.ndim == x.ndim else t.unsqueeze(-1)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        dw = self.torus_dist_zero(x1 - x2)
        ds = self.torus_dist_zero(x1 + x2)
        u1 = torch.cos(torch.clamp(dw - 2.0 * self.alpha1 * t_exp, min=0.0))
        u2 = torch.cos(torch.clamp(ds + 2.0 * self.alpha2 * t_exp, max=math.pi))
        return self.scale * torch.sum(u1 + u2, dim=-1)


# =============================================================================
# Check 1: Independent 2D 5th-Order WENO-LF (Jiang-Peng 2000) + TVD-RK3 Solver
# =============================================================================

def _weno5_derivatives_1d(u: torch.Tensor, dx: float, dim: int, periodic: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 5th-order WENO left (D^-) and right (D^+) spatial derivatives along `dim`.
    Uses periodic padding if `periodic=True`, else 2nd-order linear extrapolation padding
    (outflow) with 3 ghost cells on each side.
    """
    if dim == 1:
        u = u.transpose(0, 1)

    # Pad 3 ghost cells along dim 0
    if periodic:
        up = torch.cat([u[-3:], u, u[:3]], dim=0)
    else:
        # Linear extrapolation for 3 ghost cells (exact for linear tails, zero reflection inside padded domain)
        s_lo = u[1:2] - u[0:1]
        s_hi = u[-1:] - u[-2:-1]
        g_lo = torch.cat([u[0:1] - 3 * s_lo, u[0:1] - 2 * s_lo, u[0:1] - 1 * s_lo], dim=0)
        g_hi = torch.cat([u[-1:] + 1 * s_hi, u[-1:] + 2 * s_hi, u[-1:] + 3 * s_hi], dim=0)
        up = torch.cat([g_lo, u, g_hi], dim=0)

    # First-order divided differences d[i] = (up[i+1] - up[i]) / dx, length N + 5
    d = (up[1:] - up[:-1]) / dx

    # D^- at index i (original u[i] is up[i+3]) uses v1=d[i], v2=d[i+1], v3=d[i+2], v4=d[i+3], v5=d[i+4]
    N = u.shape[0]
    v1 = d[0:N]
    v2 = d[1:N + 1]
    v3 = d[2:N + 2]
    v4 = d[3:N + 3]
    v5 = d[4:N + 4]

    eps = 1e-12
    # Left-biased derivative D^-
    S1 = (13.0 / 12.0) * (v1 - 2.0 * v2 + v3) ** 2 + 0.25 * (v1 - 4.0 * v2 + 3.0 * v3) ** 2
    S2 = (13.0 / 12.0) * (v2 - 2.0 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2
    S3 = (13.0 / 12.0) * (v3 - 2.0 * v4 + v5) ** 2 + 0.25 * (3.0 * v3 - 4.0 * v4 + v5) ** 2
    a1 = 0.1 / (S1 + eps) ** 2
    a2 = 0.6 / (S2 + eps) ** 2
    a3 = 0.3 / (S3 + eps) ** 2
    asum = a1 + a2 + a3
    w1, w2, w3 = a1 / asum, a2 / asum, a3 / asum
    dm = (
        w1 * ((1.0 / 3.0) * v1 - (7.0 / 6.0) * v2 + (11.0 / 6.0) * v3)
        + w2 * (-(1.0 / 6.0) * v2 + (5.0 / 6.0) * v3 + (1.0 / 3.0) * v4)
        + w3 * ((1.0 / 3.0) * v3 + (5.0 / 6.0) * v4 - (1.0 / 6.0) * v5)
    )

    # Right-biased derivative D^+ at index i uses mirrored stencil:
    # u1 = d[i+5], u2 = d[i+4], u3 = d[i+3], u4 = d[i+2], u5 = d[i+1]
    u1 = d[5:N + 5]
    u2 = d[4:N + 4]
    u3 = d[3:N + 3]
    u4 = d[2:N + 2]
    u5 = d[1:N + 1]
    S1p = (13.0 / 12.0) * (u1 - 2.0 * u2 + u3) ** 2 + 0.25 * (u1 - 4.0 * u2 + 3.0 * u3) ** 2
    S2p = (13.0 / 12.0) * (u2 - 2.0 * u3 + u4) ** 2 + 0.25 * (u2 - u4) ** 2
    S3p = (13.0 / 12.0) * (u3 - 2.0 * u4 + u5) ** 2 + 0.25 * (3.0 * u3 - 4.0 * u4 + u5) ** 2
    a1p = 0.1 / (S1p + eps) ** 2
    a2p = 0.6 / (S2p + eps) ** 2
    a3p = 0.3 / (S3p + eps) ** 2
    asump = a1p + a2p + a3p
    w1p, w2p, w3p = a1p / asump, a2p / asump, a3p / asump
    dp = (
        w1p * ((1.0 / 3.0) * u1 - (7.0 / 6.0) * u2 + (11.0 / 6.0) * u3)
        + w2p * (-(1.0 / 6.0) * u2 + (5.0 / 6.0) * u3 + (1.0 / 3.0) * u4)
        + w3p * ((1.0 / 3.0) * u3 + (5.0 / 6.0) * u4 - (1.0 / 6.0) * u5)
    )

    if dim == 1:
        dm = dm.transpose(0, 1)
        dp = dp.transpose(0, 1)
    return dm, dp


@torch.no_grad()
def run_weno5_lf_2d(bench_name: str, N: int, device: str = "cuda") -> Dict:
    """Solve 2D HJI PDE with WENO5-LF + TVD-RK3 in FP64 and compare against exact viscosity oracle."""
    t0 = time.perf_counter()
    dtype = torch.float64

    if bench_name == "B1-2D":
        bench = BenchmarkB1(d=2, device=device, dtype=dtype, T=0.6, alpha1=0.5, alpha2=0.5)
        L_pad = 2.6
        L_eval = 1.6
        periodic = False
        xs = torch.linspace(-L_pad, L_pad, N, device=device, dtype=dtype)
        dx = float(xs[1] - xs[0])
        X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([X1, X2], dim=-1)  # (N, N, 2)
        u = bench.g(pts)
        # LF dissipation bounds: |dH/dp_i| <= alpha1*|Q[0,i]| + alpha2*|Q[1,i]|
        Q = bench.Q
        alpha_x = float(bench.alpha1 * abs(Q[0, 0].item()) + bench.alpha2 * abs(Q[1, 0].item()))
        alpha_y = float(bench.alpha1 * abs(Q[0, 1].item()) + bench.alpha2 * abs(Q[1, 1].item()))

        def H_fn(px, py):
            p = torch.stack([px, py], dim=-1)
            return bench.hamiltonian(None, pts, p)

        eval_mask = (torch.abs(X1) <= L_eval) & (torch.abs(X2) <= L_eval)
        t_final = bench.T

    elif bench_name == "B2-2D":
        bench = BenchmarkB2(d=2, device=device, dtype=dtype, T=0.5, alpha1=0.5, alpha2=0.5, beta=0.45)
        L_pad = 3.0
        L_eval = 1.6
        periodic = False
        xs = torch.linspace(-L_pad, L_pad, N, device=device, dtype=dtype)
        dx = float(xs[1] - xs[0])
        X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([X1, X2], dim=-1)
        u = bench.g(pts)
        Q = bench.Q
        # Pointwise monotone local Lax-Friedrichs bound: |dH/dp_i(x)| <= (alpha1|Q0i|+alpha2|Q1i|)/(1+beta*cos(x_i))
        alpha_x_field = (bench.alpha1 * abs(Q[0, 0].item()) + bench.alpha2 * abs(Q[1, 0].item())) / (1.0 + bench.beta * torch.cos(X1))
        alpha_y_field = (bench.alpha1 * abs(Q[0, 1].item()) + bench.alpha2 * abs(Q[1, 1].item())) / (1.0 + bench.beta * torch.cos(X2))
        alpha_x = float(alpha_x_field.max().item())
        alpha_y = float(alpha_y_field.max().item())

        def H_fn(px, py):
            p = torch.stack([px, py], dim=-1)
            return bench.hamiltonian(None, pts, p)

        eval_mask = (torch.abs(X1) <= L_eval) & (torch.abs(X2) <= L_eval)
        t_final = bench.T

    elif bench_name == "B3b-2D":
        bench = BenchmarkB3b(d=2, device=device, dtype=dtype, T=0.5, alpha1=0.4, alpha2=0.35)
        periodic = True
        xs = torch.linspace(-math.pi, math.pi, N + 1, device=device, dtype=dtype)[:-1]
        dx = float(2.0 * math.pi / N)
        X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([X1, X2], dim=-1)
        u = bench.g(pts)
        alpha_x = bench.alpha1 + bench.alpha2
        alpha_y = bench.alpha1 + bench.alpha2

        def H_fn(px, py):
            return -bench.alpha1 * torch.abs(px - py) + bench.alpha2 * torch.abs(px + py)

        eval_mask = torch.ones_like(X1, dtype=torch.bool)
        t_final = bench.T
    else:
        raise ValueError(bench_name)

    def rhs(u_cur: torch.Tensor) -> torch.Tensor:
        dxm, dxp = _weno5_derivatives_1d(u_cur, dx, dim=0, periodic=periodic)
        dym, dyp = _weno5_derivatives_1d(u_cur, dx, dim=1, periodic=periodic)
        px = 0.5 * (dxm + dxp)
        py = 0.5 * (dym + dyp)
        if bench_name == "B2-2D":
            H_num = H_fn(px, py) - 0.5 * alpha_x_field * (dxp - dxm) - 0.5 * alpha_y_field * (dyp - dym)
        else:
            H_num = H_fn(px, py) - 0.5 * alpha_x * (dxp - dxm) - 0.5 * alpha_y * (dyp - dym)
        return -H_num

    cfl = 0.45
    dt_max = cfl * dx / (alpha_x + alpha_y)
    n_steps = int(math.ceil(t_final / dt_max))
    dt = t_final / n_steps

    # TVD-RK3 time integration
    for _ in range(n_steps):
        u1 = u + dt * rhs(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1))
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs(u2))

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    t_tensor = torch.full((N, N), t_final, device=device, dtype=dtype)
    u_exact = bench.exact_solution(t_tensor, pts)
    diff = (u - u_exact)[eval_mask]
    ref = u_exact[eval_mask]

    l1 = float(diff.abs().mean().item())
    l2 = float(torch.sqrt((diff ** 2).mean()).item())
    rel_l2 = float(torch.linalg.vector_norm(diff).item() / torch.linalg.vector_norm(ref).item())
    linf = float(diff.abs().max().item())

    return {
        "benchmark": bench_name,
        "N": N,
        "dx": dx,
        "T": t_final,
        "n_rk3_steps": n_steps,
        "l1_error": l1,
        "l2_error": l2,
        "rel_l2_error": rel_l2,
        "linf_error": linf,
        "wall_s": round(elapsed, 3),
    }


def run_check_1(device: str) -> Dict:
    print("=== Check 1: 2D WENO5-LF Verification of B1, B2, B3b Exact Viscosity Oracles ===")
    out = {}
    for bname in ["B1-2D", "B2-2D", "B3b-2D"]:
        runs = []
        for N in [256, 512, 1024, 2048]:
            res = run_weno5_lf_2d(bname, N=N, device=device)
            runs.append(res)
            print(
                f"  [{bname} N={N:4d}] rel_L2={res['rel_l2_error']:.3e} "
                f"L2={res['l2_error']:.3e} L1={res['l1_error']:.3e} "
                f"Linf={res['linf_error']:.3e} ({res['wall_s']:.2f}s)"
            )
        # Estimate empirical convergence order between N=512->1024 and N=1024->2048
        p1 = math.log2(runs[1]["rel_l2_error"] / max(runs[2]["rel_l2_error"], 1e-16))
        p2 = math.log2(runs[2]["rel_l2_error"] / max(runs[3]["rel_l2_error"], 1e-16))
        out[bname] = {
            "grid_refinement": runs,
            "finest_rel_l2": runs[-1]["rel_l2_error"],
            "finest_l2": runs[-1]["l2_error"],
            "finest_l1": runs[-1]["l1_error"],
            "finest_linf": runs[-1]["linf_error"],
            "empirical_order_512_1024": round(p1, 3),
            "empirical_order_1024_2048": round(p2, 3),
            "pass_lt_1e4": bool(runs[-1]["rel_l2_error"] < 1e-4),
        }
    return out


# =============================================================================
# Check 2: Full-Rank-d Jacobian & Batch-Gradient SVD Spectrum (d=50, 100, 500)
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
        ("B3b", 100, 4096),
    ]
    for kind, d, n_samples in specs:
        gen = torch.Generator(device="cpu").manual_seed(777 + d)
        if kind == "B2":
            bench = BenchmarkB2(d=d, device=device, dtype=dtype, T=1.0)
            x = torch.randn(n_samples, d, generator=gen, dtype=dtype, device=device)
        elif kind == "B1":
            bench = BenchmarkB1(d=d, device=device, dtype=dtype, T=1.0)
            x = torch.randn(n_samples, d, generator=gen, dtype=dtype, device=device)
        else:
            bench = BenchmarkB3b(d=d, device=device, dtype=dtype, T=0.5)
            x = (torch.rand(n_samples, d, generator=gen, dtype=dtype, device=device) * 2.0 - 1.0) * math.pi

        t = (0.05 + 0.95 * torch.rand(n_samples, 1, generator=gen, dtype=dtype, device=device)) * bench.T
        x_req = x.detach().requires_grad_(True)
        u_val = bench.exact_solution(t, x_req)
        grad_x = torch.autograd.grad(u_val.sum(), x_req, create_graph=False)[0].detach()  # (N, d)

        # Singular values of batch gradient matrix G in R^{N x d}
        s = torch.linalg.svdvals(grad_x)  # descending length d
        s_sq = s ** 2
        total_energy = float(s_sq.sum().item())
        probs = s_sq / total_energy
        eff_rank = float(torch.exp(-torch.sum(probs * torch.log(probs.clamp(min=1e-30)))).item())
        num_rank = int((s > 1e-6 * s[0]).sum().item())
        top10_energy = float(s_sq[:min(10, d)].sum().item() / total_energy)
        top50_energy = float(s_sq[:min(50, d)].sum().item() / total_energy)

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
            "top10_energy_frac": round(top10_energy, 5),
            "top50_energy_frac": round(top50_energy, 5),
        }

        if kind == "B2":
            # Pointwise diffeomorphism Jacobian J_Psi(x) = Q diag(1 + beta*cos(x))
            # Its singular values at point x are simply {1 + beta*cos(x_i)}_{i=1}^d!
            diag_vals = 1.0 + bench.beta * torch.cos(x)  # (N, d)
            j_smin = float(diag_vals.min().item())
            j_smax = float(diag_vals.max().item())
            j_cond_max = float((diag_vals.max(dim=-1).values / diag_vals.min(dim=-1).values).max().item())
            # Measure pointwise anisotropy variation across random pairs (x_a, x_b)
            # ||J_Psi(x_a) - J_Psi(x_b)||_F / ||J_Psi(x_a)||_F = ||diag(x_a) - diag(x_b)||_2 / ||diag(x_a)||_2
            d_a = diag_vals[:n_samples // 2]
            d_b = diag_vals[n_samples // 2:]
            rel_var = float((torch.linalg.vector_norm(d_a - d_b, dim=-1) / torch.linalg.vector_norm(d_a, dim=-1)).mean().item())
            rec.update({
                "J_psi_min_singular_value": round(j_smin, 5),
                "J_psi_max_singular_value": round(j_smax, 5),
                "J_psi_max_cond_number": round(j_cond_max, 4),
                "J_psi_theoretical_bounds": [round(1.0 - bench.beta, 4), round(1.0 + bench.beta, 4)],
                "J_psi_pointwise_rel_variation": round(rel_var, 4),
            })

        out[f"{kind}-{d}"] = rec
        print(
            f"  [{kind}-{d:3d}] rank={num_rank}/{d} eff_rank={eff_rank:.1f} "
            f"({eff_rank/d:.3f}*d) cond={rec['grad_cond_number']:.2f} "
            f"top10_E={top10_energy:.4f}"
            + (f" J_psi_sv=[{rec['J_psi_min_singular_value']:.3f},{rec['J_psi_max_singular_value']:.3f}]" if kind == "B2" else "")
        )
    return out


# =============================================================================
# Shared MLP + ExactBC Architecture and Core Step Implementations
# =============================================================================

class ExactBCMLP(nn.Module):
    """
    Shared 4-hidden-layer SiLU ResNet-MLP with ExactBC hard-IC ansatz (arXiv:2404.00814):
      u_theta(t, x) = g(x) + t * N_theta(t, x)
    Identical across ALL methods (Saddle-SL, Strong-Form PINN, Veto-1C, FD-NPI).
    """

    def __init__(self, d: int, bench: BenchmarkHJI, width: int = 256, n_hidden: int = 4):
        super().__init__()
        self.d = d
        self.bench = bench
        self.in_proj = nn.Linear(d + 1, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(n_hidden - 1)])
        self.out_proj = nn.Linear(width, 1)
        # Small output init so u_theta starts near ExactBC g(x)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.out_proj.weight, std=0.01)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # t: (..., 1), x: (..., d) -> returns (...,)
        t_norm = 2.0 * (t / self.bench.T) - 1.0
        h = F.silu(self.in_proj(torch.cat([t_norm, x], dim=-1)))
        for layer in self.layers:
            h = h + F.silu(layer(h))
        delta = self.out_proj(h).squeeze(-1)
        return self.bench.g(x) + t.squeeze(-1) * delta


def compute_causal_weights(t: torch.Tensor, per_sample_loss: torch.Tensor, T: float,
                           n_bins: int = 16, eps_causal: float = 1.0) -> torch.Tensor:
    """Wang et al. causal time weighting (shared identically across PINN and SL arms)."""
    with torch.no_grad():
        t_flat = t.squeeze(-1)
        bin_idx = torch.clamp((t_flat / T * n_bins).long(), 0, n_bins - 1)
        bin_sums = torch.zeros(n_bins, device=t.device, dtype=t.dtype)
        bin_cnts = torch.zeros(n_bins, device=t.device, dtype=t.dtype)
        bin_sums.scatter_add_(0, bin_idx, per_sample_loss.detach())
        bin_cnts.scatter_add_(0, bin_idx, torch.ones_like(per_sample_loss))
        bin_means = bin_sums / bin_cnts.clamp(min=1.0)
        # Normalize bin scale so eps_causal behaves consistently across tasks
        scale = bin_means.mean().clamp(min=1e-8)
        cum = torch.cumsum(bin_means / scale, dim=0) - (bin_means / scale)
        bin_w = torch.exp(-eps_causal * cum / n_bins)
        w = bin_w[bin_idx]
        w = w / w.mean().clamp(min=1e-8)
    return w


def dt_anneal_bounds(progress: float, T: float) -> Tuple[float, float]:
    """3-stage coarse-to-fine dt annealing schedule from proposal."""
    if progress <= 0.25:
        return 0.05 * T, 0.20 * T
    elif progress <= 0.80:
        frac = (progress - 0.25) / 0.55
        log_min = math.log(0.05 * T) * (1.0 - frac) + math.log(0.005 * T) * frac
        log_max = math.log(0.20 * T) * (1.0 - frac) + math.log(0.020 * T) * frac
        return math.exp(log_min), math.exp(log_max)
    else:
        return 0.002 * T, 0.008 * T


def rk2_step_back(bench: BenchmarkHJI, t: torch.Tensor, x: torch.Tensor,
                  a: torch.Tensor, b: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Single-query RK2-midpoint backward characteristic x_back(a, b)."""
    f1 = bench.dynamics(t, x, a, b)
    x_mid = x - 0.5 * dt * f1
    f2 = bench.dynamics(t - 0.5 * dt, x_mid, a, b)
    return x - dt * f2


def saddle_sl_target(
    bench: BenchmarkHJI,
    target_net: ExactBCMLP,
    t: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    rand_a: torch.Tensor,
    rand_b: torch.Tensor,
    K: int = 6,
    S: int = 4,
    eta0: float = 0.5,
    profile_events: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute Saddle-SL target T_hat_dt(u_bar)(t, x) with:
      - K parallel seeds (local, antipodal, zero, K-3 isotropic probes)
      - S dt-normalized proximal extragradient steps on Phi_dt / dt
      - Exact K x K cross-matrix minimax envelope max_i min_j Phi_dt(a_i, b_j)
    """
    B, d = x.shape
    half = d // 2
    timings = {}

    if profile_events:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        ev3 = torch.cuda.Event(enable_timing=True)
        ev0.record()

    # Step A: Local gradient seed initialization
    x_g = x.detach().requires_grad_(True)
    u_g = target_net(t, x_g)
    p = torch.autograd.grad(u_g.sum(), x_g, create_graph=False)[0].detach()
    a_loc, b_loc = bench.local_controls(t, x, p)  # (B, half)

    a_zero = torch.zeros_like(a_loc)
    b_zero = torch.zeros_like(b_loc)
    if K == 1:
        a = a_loc.unsqueeze(1)
        b = b_loc.unsqueeze(1)
    else:
        a_list = [a_loc, -a_loc, a_zero]
        b_list = [b_loc, -b_loc, b_zero]
        for k in range(K - 3):
            a_list.append(bench.project_a(rand_a[:, k, :]))
            b_list.append(bench.project_b(rand_b[:, k, :]))
        a = torch.stack(a_list[:K], dim=1)  # (B, K, half)
        b = torch.stack(b_list[:K], dim=1)  # (B, K, half)

    if profile_events:
        ev1.record()

    # Expand (t, x, dt) to (B*K, ...)
    t_bk = t.unsqueeze(1).expand(B, K, 1).reshape(B * K, 1)
    x_bk = x.unsqueeze(1).expand(B, K, d).reshape(B * K, d)
    dt_bk = dt.unsqueeze(1).expand(B, K, 1).reshape(B * K, 1)
    t_prev_bk = (t_bk - dt_bk).clamp(min=0.0)

    a_flat = a.reshape(B * K, half)
    b_flat = b.reshape(B * K, half)

    # Step B: S dt-normalized proximal extragradient steps (max_a min_b Phi_dt / dt)
    for s_idx in range(S):
        eta = eta0 / math.sqrt(s_idx + 1.0)
        # Extrapolation step
        a_req = a_flat.detach().requires_grad_(True)
        b_req = b_flat.detach().requires_grad_(True)
        x_back = rk2_step_back(bench, t_bk, x_bk, a_req, b_req, dt_bk)
        phi_norm = target_net(t_prev_bk, x_back) / dt_bk.squeeze(-1)
        ga, gb = torch.autograd.grad(phi_norm.sum(), (a_req, b_req), create_graph=False)
        a_mid = bench.project_a(a_flat + eta * ga.detach())
        b_mid = bench.project_b(b_flat - eta * gb.detach())

        # Correction step
        a_mreq = a_mid.detach().requires_grad_(True)
        b_mreq = b_mid.detach().requires_grad_(True)
        x_back_m = rk2_step_back(bench, t_bk, x_bk, a_mreq, b_mreq, dt_bk)
        phi_norm_m = target_net(t_prev_bk, x_back_m) / dt_bk.squeeze(-1)
        ga_m, gb_m = torch.autograd.grad(phi_norm_m.sum(), (a_mreq, b_mreq), create_graph=False)
        a_flat = bench.project_a(a_flat + eta * ga_m.detach())
        b_flat = bench.project_b(b_flat - eta * gb_m.detach())

    if profile_events:
        ev2.record()

    # Step C: Exact K x K cross-matrix minimax envelope max_i min_j Phi_dt(a_i, b_j) (forward-only, zero AD)
    with torch.no_grad():
        a_k = a_flat.reshape(B, K, half)
        b_k = b_flat.reshape(B, K, half)
        a_kk = a_k.unsqueeze(2).expand(B, K, K, half).reshape(B * K * K, half)
        b_kk = b_k.unsqueeze(1).expand(B, K, K, half).reshape(B * K * K, half)
        t_kk = t.unsqueeze(1).unsqueeze(2).expand(B, K, K, 1).reshape(B * K * K, 1)
        x_kk = x.unsqueeze(1).unsqueeze(2).expand(B, K, K, d).reshape(B * K * K, d)
        dt_kk = dt.unsqueeze(1).unsqueeze(2).expand(B, K, K, 1).reshape(B * K * K, 1)
        t_prev_kk = (t_kk - dt_kk).clamp(min=0.0)

        x_back_kk = rk2_step_back(bench, t_kk, x_kk, a_kk, b_kk, dt_kk)
        phi_kk = target_net(t_prev_kk, x_back_kk).reshape(B, K, K)
        # Forward-time PDE d_t u + min_a max_b [p^T f] = 0 -> T_dt u = max_a min_b Phi_dt(a, b)
        target_val = phi_kk.min(dim=2).values.max(dim=1).values

    if profile_events:
        ev3.record()
        torch.cuda.synchronize()
        timings["seed_init_ms"] = ev0.elapsed_time(ev1)
        timings["extragrad_ms"] = ev1.elapsed_time(ev2)
        timings["cross_matrix_ms"] = ev2.elapsed_time(ev3)

    return target_val, timings


def veto1c_target(bench: BenchmarkHJI, target_net: ExactBCMLP,
                  t: torch.Tensor, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Veto-1C: 1-step gradient plug-in Semi-Lagrangian (0 extragradient steps)."""
    x_g = x.detach().requires_grad_(True)
    u_g = target_net(t, x_g)
    p = torch.autograd.grad(u_g.sum(), x_g, create_graph=False)[0].detach()
    a_loc, b_loc = bench.local_controls(t, x, p)
    with torch.no_grad():
        x_back = rk2_step_back(bench, t, x, a_loc, b_loc, dt)
        return target_net((t - dt).clamp(min=0.0), x_back)


def strong_pinn_step(bench: BenchmarkHJI, net: ExactBCMLP, opt: torch.optim.Optimizer,
                     t: torch.Tensor, x: torch.Tensor, causal: bool = True) -> float:
    opt.zero_grad(set_to_none=True)
    t_r = t.detach().requires_grad_(True)
    x_r = x.detach().requires_grad_(True)
    u = net(t_r, x_r)
    du_dt, du_dx = torch.autograd.grad(u.sum(), (t_r, x_r), create_graph=True)
    H_val = bench.hamiltonian(t_r, x_r, du_dx)
    res = du_dt.squeeze(-1) + H_val
    per_loss = res ** 2
    if causal:
        w = compute_causal_weights(t, per_loss, bench.T)
        loss = (w * per_loss).mean()
    else:
        loss = per_loss.mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    return float(loss.item())


def fd_npi_step_benchmark(bench: BenchmarkHJI, net: ExactBCMLP, opt: torch.optim.Optimizer,
                          t: torch.Tensor, x: torch.Tensor, h: float = 0.05) -> float:
    """
    Reference 1-step wall-clock cost of FD-NPI (2d+1 centered finite-difference stencil)
    on identical batch size B (chunked along stencil dimension if needed to fit VRAM).
    """
    B, d = x.shape
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        # Evaluate 2d shifted points (x +/- h e_i) for centered FD + artificial viscosity
        # Chunk over dimensions to avoid OOM at d=500 while doing full 2d+1 queries
        chunk = max(1, min(d, 4096 // B))
        u_c = net(t, x)
        grad_fd = torch.empty_like(x)
        lap_fd = torch.zeros(B, device=x.device, dtype=x.dtype)
        for i0 in range(0, d, chunk):
            i1 = min(d, i0 + chunk)
            m = i1 - i0
            eye = torch.zeros(m, d, device=x.device, dtype=x.dtype)
            eye[torch.arange(m, device=x.device), torch.arange(i0, i1, device=x.device)] = h
            x_plus = (x.unsqueeze(1) + eye.unsqueeze(0)).reshape(B * m, d)
            x_minus = (x.unsqueeze(1) - eye.unsqueeze(0)).reshape(B * m, d)
            t_m = t.unsqueeze(1).expand(B, m, 1).reshape(B * m, 1)
            u_plus = net(t_m, x_plus).reshape(B, m)
            u_minus = net(t_m, x_minus).reshape(B, m)
            grad_fd[:, i0:i1] = (u_plus - u_minus) / (2.0 * h)
            lap_fd += ((u_plus + u_minus - 2.0 * u_c.unsqueeze(1)) / (h * h)).sum(dim=1)
        H_fd = bench.hamiltonian(t, x, grad_fd)
        dt_fd = 0.02 * bench.T
        target = net((t - dt_fd).clamp(min=0.0), x) - dt_fd * (H_fd - 0.5 * h * lap_fd)
    u_pred = net(t, x)
    loss = F.mse_loss(u_pred, target.detach())
    loss.backward()
    opt.step()
    return float(loss.item())


# =============================================================================
# Check 3: GPU Wall-Clock Profiling (d=50, 500) + Inner-Loop Breakdown
# =============================================================================

def run_check_3(device: str) -> Dict:
    print("\n=== Check 3: GPU Wall-Clock Profiling (ms/step) & Inner-Loop Breakdown (Strict FP32) ===")
    configure_strict_fp32()
    dtype = torch.float32
    B = 512
    n_warmup = 10
    n_measure = 40
    out = {}

    for d in [50, 500]:
        bench = BenchmarkB2(d=d, device=device, dtype=dtype, T=1.0)
        gen = torch.Generator(device="cpu").manual_seed(303 + d)
        t_batch = (0.05 + 0.95 * torch.rand(B, 1, generator=gen, dtype=dtype)).to(device)
        x_batch = torch.randn(B, d, generator=gen, dtype=dtype).to(device)
        dt_batch = torch.clamp(torch.full((B, 1), 0.05, dtype=dtype, device=device), max=t_batch)
        rand_a = torch.randn(B, 3, d // 2, generator=gen, dtype=dtype).to(device)
        rand_b = torch.randn(B, 3, d // 2, generator=gen, dtype=dtype).to(device)

        dim_res = {"d": d, "batch_size": B, "width": 256, "n_hidden": 4, "methods": {}}

        # 1. Strong-Form PINN
        net = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(n_warmup):
            strong_pinn_step(bench, net, opt, t_batch, x_batch, causal=True)
        torch.cuda.synchronize()
        times = []
        for _ in range(n_measure):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            strong_pinn_step(bench, net, opt, t_batch, x_batch, causal=True)
            ev_e.record()
            torch.cuda.synchronize()
            times.append(ev_s.elapsed_time(ev_e))
        dim_res["methods"]["Strong-Form PINN"] = {
            "median_ms": round(float(np.median(times)), 3),
            "mean_ms": round(float(np.mean(times)), 3),
            "p90_ms": round(float(np.percentile(times, 90)), 3),
        }

        # 2. Veto-1C (1-step plug-in SL)
        net = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
        tnet = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
        tnet.load_state_dict(net.state_dict())
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(n_warmup):
            opt.zero_grad(set_to_none=True)
            tgt = veto1c_target(bench, tnet, t_batch, x_batch, dt_batch)
            u_p = net(t_batch, x_batch)
            res = (u_p - tgt) / dt_batch.squeeze(-1)
            loss = F.huber_loss(res, torch.zeros_like(res), delta=0.1, reduction="mean")
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        times = []
        for _ in range(n_measure):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            opt.zero_grad(set_to_none=True)
            tgt = veto1c_target(bench, tnet, t_batch, x_batch, dt_batch)
            u_p = net(t_batch, x_batch)
            res = (u_p - tgt) / dt_batch.squeeze(-1)
            w_dt = (dt_batch.squeeze(-1) / dt_batch.mean().detach()) ** 2
            per = w_dt * F.huber_loss(res, torch.zeros_like(res), delta=0.1, reduction="none")
            w_c = compute_causal_weights(t_batch, per, bench.T)
            loss = (w_c * per).mean()
            loss.backward()
            opt.step()
            ev_e.record()
            torch.cuda.synchronize()
            times.append(ev_s.elapsed_time(ev_e))
        dim_res["methods"]["Veto-1C (1-step plug-in)"] = {
            "median_ms": round(float(np.median(times)), 3),
            "mean_ms": round(float(np.mean(times)), 3),
            "p90_ms": round(float(np.percentile(times, 90)), 3),
        }

        # 3. Saddle-SL (K=6, S=4) and (K=6, S=3) with fine-grained CUDA event breakdown
        for cfg_name, K_val, S_val in [("Saddle-SL (K=6, S=4)", 6, 4), ("Saddle-SL (K=6, S=3)", 6, 3)]:
            net = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
            tnet = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
            tnet.load_state_dict(net.state_dict())
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            for _ in range(n_warmup):
                opt.zero_grad(set_to_none=True)
                tgt, _ = saddle_sl_target(bench, tnet, t_batch, x_batch, dt_batch, rand_a, rand_b, K=K_val, S=S_val)
                u_p = net(t_batch, x_batch)
                res = (u_p - tgt) / dt_batch.squeeze(-1)
                loss = F.huber_loss(res, torch.zeros_like(res), delta=0.1, reduction="mean")
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            tot_list, seed_list, eg_list, cm_list, out_list = [], [], [], [], []
            for _ in range(n_measure):
                ev_a = torch.cuda.Event(enable_timing=True)
                ev_b = torch.cuda.Event(enable_timing=True)
                ev_c = torch.cuda.Event(enable_timing=True)
                ev_a.record()
                tgt, bd = saddle_sl_target(
                    bench, tnet, t_batch, x_batch, dt_batch, rand_a, rand_b,
                    K=K_val, S=S_val, profile_events=True
                )
                ev_b.record()
                opt.zero_grad(set_to_none=True)
                u_p = net(t_batch, x_batch)
                res = (u_p - tgt) / dt_batch.squeeze(-1)
                w_dt = (dt_batch.squeeze(-1) / dt_batch.mean().detach()) ** 2
                per = w_dt * F.huber_loss(res, torch.zeros_like(res), delta=0.1, reduction="none")
                w_c = compute_causal_weights(t_batch, per, bench.T)
                loss = (w_c * per).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                with torch.no_grad():
                    for p_t, p_s in zip(tnet.parameters(), net.parameters()):
                        p_t.lerp_(p_s, 0.1)
                ev_c.record()
                torch.cuda.synchronize()
                tot_ms = ev_a.elapsed_time(ev_c)
                outer_ms = ev_b.elapsed_time(ev_c)
                tot_list.append(tot_ms)
                seed_list.append(bd["seed_init_ms"])
                eg_list.append(bd["extragrad_ms"])
                cm_list.append(bd["cross_matrix_ms"])
                out_list.append(outer_ms)

            med_tot = float(np.median(tot_list))
            med_seed = float(np.median(seed_list))
            med_eg = float(np.median(eg_list))
            med_cm = float(np.median(cm_list))
            med_out = float(np.median(out_list))
            dim_res["methods"][cfg_name] = {
                "median_ms": round(med_tot, 3),
                "mean_ms": round(float(np.mean(tot_list)), 3),
                "p90_ms": round(float(np.percentile(tot_list, 90)), 3),
                "breakdown_median_ms": {
                    "seed_init_ms": round(med_seed, 3),
                    "extragrad_ms": round(med_eg, 3),
                    "cross_matrix_ms": round(med_cm, 3),
                    "outer_update_ms": round(med_out, 3),
                },
                "breakdown_pct": {
                    "seed_init_pct": round(100.0 * med_seed / med_tot, 1),
                    "extragrad_pct": round(100.0 * med_eg / med_tot, 1),
                    "cross_matrix_pct": round(100.0 * med_cm / med_tot, 1),
                    "inner_total_pct": round(100.0 * (med_seed + med_eg + med_cm) / med_tot, 1),
                    "outer_update_pct": round(100.0 * med_out / med_tot, 1),
                },
            }

        # 4. FD-NPI (2d+1 stencil) reference
        net = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(3):
            fd_npi_step_benchmark(bench, net, opt, t_batch, x_batch)
        torch.cuda.synchronize()
        times = []
        for _ in range(15):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            fd_npi_step_benchmark(bench, net, opt, t_batch, x_batch)
            ev_e.record()
            torch.cuda.synchronize()
            times.append(ev_s.elapsed_time(ev_e))
        dim_res["methods"]["FD-NPI (2d+1 stencil)"] = {
            "median_ms": round(float(np.median(times)), 3),
            "mean_ms": round(float(np.mean(times)), 3),
            "p90_ms": round(float(np.percentile(times, 90)), 3),
        }

        # Ratios relative to Strong-Form PINN & Veto-1C
        pinn_ms = dim_res["methods"]["Strong-Form PINN"]["median_ms"]
        v1c_ms = dim_res["methods"]["Veto-1C (1-step plug-in)"]["median_ms"]
        sl4_ms = dim_res["methods"]["Saddle-SL (K=6, S=4)"]["median_ms"]
        sl3_ms = dim_res["methods"]["Saddle-SL (K=6, S=3)"]["median_ms"]
        fd_ms = dim_res["methods"]["FD-NPI (2d+1 stencil)"]["median_ms"]
        dim_res["ratios_vs_pinn"] = {
            "Veto-1C / PINN": round(v1c_ms / pinn_ms, 2),
            "Saddle-SL(K=6,S=4) / PINN": round(sl4_ms / pinn_ms, 2),
            "Saddle-SL(K=6,S=3) / PINN": round(sl3_ms / pinn_ms, 2),
            "FD-NPI / PINN": round(fd_ms / pinn_ms, 2),
        }
        dim_res["ratios_vs_veto1c"] = {
            "Saddle-SL(K=6,S=4) / Veto-1C": round(sl4_ms / v1c_ms, 2),
            "Saddle-SL(K=6,S=3) / Veto-1C": round(sl3_ms / v1c_ms, 2),
        }

        out[f"d={d}"] = dim_res
        print(f"  [B2 d={d:3d}, B={B}] PINN={pinn_ms:.2f}ms | Veto-1C={v1c_ms:.2f}ms | "
              f"Saddle-SL(K6,S4)={sl4_ms:.2f}ms ({sl4_ms/pinn_ms:.2f}x PINN) | "
              f"Saddle-SL(K6,S3)={sl3_ms:.2f}ms ({sl3_ms/pinn_ms:.2f}x PINN) | "
              f"FD-NPI={fd_ms:.2f}ms ({fd_ms/pinn_ms:.2f}x PINN)")
        bd = dim_res["methods"]["Saddle-SL (K=6, S=4)"]["breakdown_pct"]
        print(f"    Saddle-SL(K6,S4) breakdown: seed={bd['seed_init_pct']}% extragrad={bd['extragrad_pct']}% "
              f"cross_mat={bd['cross_matrix_pct']}% (inner={bd['inner_total_pct']}%) outer={bd['outer_update_pct']}%")

    # Dimension scaling ratio d=500 / d=50
    out["scaling_d500_over_d50"] = {
        m: round(out["d=500"]["methods"][m]["median_ms"] / out["d=50"]["methods"][m]["median_ms"], 3)
        for m in out["d=50"]["methods"]
    }
    print(f"  [Scaling d=500 / d=50]: {out['scaling_d500_over_d50']}")
    return out


# =============================================================================
# Check 4: Strict FP32 vs Native FP64 Precision Invariance on B1-50 & B2-50
# =============================================================================

@torch.no_grad()
def evaluate_model(bench: BenchmarkHJI, net: ExactBCMLP,
                   eval_int: Tuple[torch.Tensor, torch.Tensor],
                   eval_kink: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
    t_i, x_i = eval_int
    u_pred_i = net(t_i, x_i)
    u_true_i = bench.exact_solution(t_i, x_i)
    diff_i = u_pred_i - u_true_i
    rel_l2_int = float(torch.linalg.vector_norm(diff_i).item() / torch.linalg.vector_norm(u_true_i).item())
    l2_int = float(torch.sqrt((diff_i ** 2).mean()).item())

    t_k, x_k = eval_kink
    u_pred_k = net(t_k, x_k)
    u_true_k = bench.exact_solution(t_k, x_k)
    diff_k = u_pred_k - u_true_k
    rel_l2_kink = float(torch.linalg.vector_norm(diff_k).item() / torch.linalg.vector_norm(u_true_k).item())
    linf_kink = float(diff_k.abs().max().item())
    p99_kink = float(torch.quantile(diff_k.abs(), 0.99).item())
    return {
        "rel_l2_interior": rel_l2_int,
        "l2_interior": l2_int,
        "rel_l2_kink": rel_l2_kink,
        "linf_kink": linf_kink,
        "p99_kink": p99_kink,
    }


def train_fixed_steps_precision_check(
    bench_kind: str,
    method: str,
    dtype: torch.dtype,
    init_state_fp64: Dict[str, torch.Tensor],
    n_steps: int = 600,
    batch_size: int = 512,
    device: str = "cuda",
) -> Dict:
    """
    Train with IDENTICAL FP64-initialized weights and IDENTICAL deterministic per-step
    collocation stream (generated in FP64 on CPU and cast to `dtype`), so any discrepancy
    between strict FP32 and native FP64 isolates pure floating-point arithmetic sensitivity.
    """
    d = 50
    if bench_kind == "B1":
        bench = BenchmarkB1(d=d, device=device, dtype=dtype, T=1.0)
    else:
        bench = BenchmarkB2(d=d, device=device, dtype=dtype, T=1.0)

    net = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
    net.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in init_state_fp64.items()})

    tnet = ExactBCMLP(d, bench, width=256, n_hidden=4).to(device=device, dtype=dtype)
    tnet.load_state_dict(net.state_dict())

    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    eval_int, eval_kink = bench.sample_eval_sets(n_interior=4096, n_kink=4096, seed=9999)

    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(n_steps):
        progress = step / max(1, n_steps - 1)
        gen = torch.Generator(device="cpu").manual_seed(50000 + step)
        t_b = (0.002 + 0.998 * torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)) * bench.T
        x_b = torch.randn(batch_size, d, generator=gen, dtype=torch.float64)
        u_dt = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
        rand_a = torch.randn(batch_size, 3, d // 2, generator=gen, dtype=torch.float64)
        rand_b = torch.randn(batch_size, 3, d // 2, generator=gen, dtype=torch.float64)

        t_b = t_b.to(device=device, dtype=dtype)
        x_b = x_b.to(device=device, dtype=dtype)

        if method == "Strong-Form PINN":
            final_loss = strong_pinn_step(bench, net, opt, t_b, x_b, causal=True)
        else:
            dt_lo, dt_hi = dt_anneal_bounds(progress, bench.T)
            dt_raw = torch.exp(math.log(dt_lo) + u_dt * (math.log(dt_hi) - math.log(dt_lo))).to(device=device, dtype=dtype)
            dt_eff = torch.minimum(dt_raw, t_b)

            if method == "Saddle-SL":
                tgt, _ = saddle_sl_target(
                    bench, tnet, t_b, x_b, dt_eff,
                    rand_a.to(device=device, dtype=dtype),
                    rand_b.to(device=device, dtype=dtype),
                    K=6, S=4, eta0=0.5, profile_events=False,
                )
            elif method == "Veto-1C":
                tgt = veto1c_target(bench, tnet, t_b, x_b, dt_eff)
            else:
                raise ValueError(method)

            opt.zero_grad(set_to_none=True)
            u_p = net(t_b, x_b)
            res = (u_p - tgt.detach()) / dt_eff.squeeze(-1)
            w_dt = (dt_eff.squeeze(-1) / dt_eff.mean().detach()) ** 2
            per_loss = w_dt * F.huber_loss(res, torch.zeros_like(res), delta=0.1, reduction="none")
            w_c = compute_causal_weights(t_b, per_loss, bench.T)
            loss = (w_c * per_loss).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            final_loss = float(loss.item())

            # Fast adaptive target EMA sync (0.02 -> 0.20)
            tau = 0.02 + 0.18 * progress
            with torch.no_grad():
                for p_t, p_s in zip(tnet.parameters(), net.parameters()):
                    p_t.lerp_(p_s, tau)

        sched.step()

    if device == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    metrics = evaluate_model(bench, net, eval_int, eval_kink)
    metrics["final_loss"] = final_loss
    metrics["wall_s"] = round(wall_s, 2)
    return metrics


def run_check_4(device: str, n_steps: int = 600) -> Dict:
    print(f"\n=== Check 4: Strict FP32 vs Native FP64 Precision Invariance (B1-50 & B2-50, {n_steps} steps) ===")
    configure_strict_fp32()
    out = {}
    methods = ["Saddle-SL", "Veto-1C", "Strong-Form PINN"]

    for bkind in ["B1", "B2"]:
        # Shared FP64 initial weights per benchmark
        torch.manual_seed(42 if bkind == "B1" else 43)
        tmp_bench = BenchmarkB1(50, "cpu", torch.float64) if bkind == "B1" else BenchmarkB2(50, "cpu", torch.float64)
        init_net = ExactBCMLP(50, tmp_bench, width=256, n_hidden=4).to(dtype=torch.float64)
        init_state = {k: v.detach().clone() for k, v in init_net.state_dict().items()}

        b_res = {"n_steps": n_steps, "batch_size": 512, "methods": {}}
        for m in methods:
            m32 = train_fixed_steps_precision_check(bkind, m, torch.float32, init_state, n_steps=n_steps, device=device)
            m64 = train_fixed_steps_precision_check(bkind, m, torch.float64, init_state, n_steps=n_steps, device=device)

            rel_int_diff_pct = 100.0 * abs(m32["rel_l2_interior"] - m64["rel_l2_interior"]) / max(m64["rel_l2_interior"], 1e-12)
            rel_kink_diff_pct = 100.0 * abs(m32["rel_l2_kink"] - m64["rel_l2_kink"]) / max(m64["rel_l2_kink"], 1e-12)
            linf_diff_pct = 100.0 * abs(m32["linf_kink"] - m64["linf_kink"]) / max(m64["linf_kink"], 1e-12)

            b_res["methods"][m] = {
                "fp32": m32,
                "fp64": m64,
                "diff_pct": {
                    "rel_l2_interior_pct": round(rel_int_diff_pct, 4),
                    "rel_l2_kink_pct": round(rel_kink_diff_pct, 4),
                    "linf_kink_pct": round(linf_diff_pct, 4),
                },
                "pass_lt_2pct": bool(rel_int_diff_pct < 2.0 and rel_kink_diff_pct < 2.0),
            }
            print(
                f"  [{bkind}-50 | {m:16s}] "
                f"rel_L2_int: FP32={m32['rel_l2_interior']:.5f} vs FP64={m64['rel_l2_interior']:.5f} (diff={rel_int_diff_pct:.3f}%) | "
                f"rel_L2_kink: FP32={m32['rel_l2_kink']:.5f} vs FP64={m64['rel_l2_kink']:.5f} (diff={rel_kink_diff_pct:.3f}%) | "
                f"Linf_kink: FP32={m32['linf_kink']:.5f} vs FP64={m64['linf_kink']:.5f} (diff={linf_diff_pct:.3f}%) | "
                f"wall: {m32['wall_s']}s / {m64['wall_s']}s"
            )

        # Ranking & ratio comparison
        rank32 = sorted(methods, key=lambda mm: b_res["methods"][mm]["fp32"]["rel_l2_interior"])
        rank64 = sorted(methods, key=lambda mm: b_res["methods"][mm]["fp64"]["rel_l2_interior"])
        ratio_pinn_32 = b_res["methods"]["Strong-Form PINN"]["fp32"]["rel_l2_interior"] / max(b_res["methods"]["Saddle-SL"]["fp32"]["rel_l2_interior"], 1e-12)
        ratio_pinn_64 = b_res["methods"]["Strong-Form PINN"]["fp64"]["rel_l2_interior"] / max(b_res["methods"]["Saddle-SL"]["fp64"]["rel_l2_interior"], 1e-12)
        ratio_v1c_32 = b_res["methods"]["Veto-1C"]["fp32"]["rel_l2_interior"] / max(b_res["methods"]["Saddle-SL"]["fp32"]["rel_l2_interior"], 1e-12)
        ratio_v1c_64 = b_res["methods"]["Veto-1C"]["fp64"]["rel_l2_interior"] / max(b_res["methods"]["Saddle-SL"]["fp64"]["rel_l2_interior"], 1e-12)
        b_res["ranking_fp32"] = rank32
        b_res["ranking_fp64"] = rank64
        b_res["ranking_match"] = bool(rank32 == rank64)
        b_res["error_ratios"] = {
            "PINN_over_SaddleSL_fp32": round(ratio_pinn_32, 4),
            "PINN_over_SaddleSL_fp64": round(ratio_pinn_64, 4),
            "PINN_ratio_diff_pct": round(100.0 * abs(ratio_pinn_32 - ratio_pinn_64) / max(ratio_pinn_64, 1e-12), 4),
            "Veto1C_over_SaddleSL_fp32": round(ratio_v1c_32, 4),
            "Veto1C_over_SaddleSL_fp64": round(ratio_v1c_64, 4),
            "Veto1C_ratio_diff_pct": round(100.0 * abs(ratio_v1c_32 - ratio_v1c_64) / max(ratio_v1c_64, 1e-12), 4),
        }
        out[f"{bkind}-50"] = b_res
    return out


def main():
    parser = argparse.ArgumentParser(description="AR103-08 Part 0 Independent Verification Checks")
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    parser.add_argument("--fp_steps", type=int, default=600, help="Steps for FP32 vs FP64 check")
    args = parser.parse_args()

    t_start = time.perf_counter()
    configure_strict_fp32()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Running AR103-08 Part 0 on {gpu_name} (torch {torch.__version__}, strict FP32 TF32=False)")

    results = {
        "experiment_id": "AR103-08",
        "stage": "stage0a_part0",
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
        "sign_convention_note": (
            "Verified analytically and via 2D WENO5-LF: for forward-time PDE d_t u + H(t,x,grad u) = 0 "
            "with H = min_a max_b [p^T f + l], the exact Evans-Souganidis monotone RK2-midpoint SL operator is "
            "T_dt(u_bar) = max_a min_b [u_bar(t - dt, x_back(a,b)) - dt * l(t - dt/2, x_mid, a, b)] "
            "with x_mid = x - (dt/2) f(t,x,a,b), x_back = x - dt f(t - dt/2, x_mid, a, b)."
        ),
    }

    results["check_1_weno5_lf_2d"] = run_check_1(device)
    results["check_2_jacobian_spectrum"] = run_check_2(device)
    results["check_3_gpu_wallclock_profile"] = run_check_3(device)
    results["check_4_fp32_vs_fp64_invariance"] = run_check_4(device, n_steps=args.fp_steps)
    results["total_wall_s"] = round(time.perf_counter() - t_start, 2)

    # Overall Part 0 Gate Summary
    c1_pass = all(v["pass_lt_1e4"] for v in results["check_1_weno5_lf_2d"].values())
    c2_pass = all(v["full_rank_verified"] for v in results["check_2_jacobian_spectrum"].values())
    c4_pass = all(
        b["ranking_match"] and all(m["pass_lt_2pct"] for m in b["methods"].values())
        for b in results["check_4_fp32_vs_fp64_invariance"].values()
    )
    results["part0_summary"] = {
        "check_1_weno5_all_lt_1e4": c1_pass,
        "check_2_all_full_rank_d": c2_pass,
        "check_4_fp32_fp64_all_lt_2pct": c4_pass,
        "all_part0_gates_pass": bool(c1_pass and c2_pass and c4_pass),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_path = args.out + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, args.out)
    print(f"\nSaved Part 0 results to {args.out} (total wall={results['total_wall_s']}s)")
    print("Part 0 Gate Summary:", json.dumps(results["part0_summary"], indent=2))


if __name__ == "__main__":
    main()
