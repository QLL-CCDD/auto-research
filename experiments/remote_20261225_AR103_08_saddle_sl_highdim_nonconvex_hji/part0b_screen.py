#!/usr/bin/env python3
"""
AR103-08 Part 0b Fast Candidate Screen (~2 min GPU):
Tests 5 strictly NON-SEPARABLE, FULL-RANK-d candidate benchmarks at d=50 against ALL 4 hard gates:
  (i)   ZERO(u=g) >= 0.25
  (ii)  SUP_MLP <= 0.03 (standard 4-layer SiLU MLP, 1500 steps Adam)
  (iii) Full-rank d (eff_rank/d >= 0.85) & globally non-separable
  (iv)  15s equal-wall-clock mini-duel: Strong-Form PINN vs Veto-1C vs Saddle-SL-Gated!

Candidates:
  1. B1-L1Ball-50:    H0 = -a1||q1||_2 + a2||q2||_2, g1 = -||y1||_1/sqrt(m), g2 = min(||y2-ca||_1,||y2-cb||_1)/sqrt(m), x~N(0, I/d)
  2. B1-HingeBall-50: H0 = -a1||q1||_2 + a2||q2||_2, g1 = -sum(y1_+)/sqrt(m), g2 = min(sum(y2_+), sum((-y2)_+))/sqrt(m), x~N(0, I/d)
  3. B1-MaxBall-50:   H0 = -a1||q1||_2 + a2||q2||_2, g1 = -max_j y1_j, g2 = +max_j y2_j, x~N(0, I)
  4. B2-MaxBall-50:   Diffeomorphism pullback Psi(x) = Q(x + 0.45*sin(x)) of B1-MaxBall-50!
  5. B3b-3GroupMin-50: Global min(U_1, U_2, U_3) of 3 groups of toroidal pursuit-evasion pairs on (T^2)^25!
"""

import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from part0_v2_checks import (
    BenchmarkHJI,
    ValueMLP,
    configure_strict_fp32,
    make_orthogonal_matrix,
    strong_pinn_step,
    veto1c_controls,
    saddle_sl_gated_controls,
    sl_outer_step,
    sample_dt_mixed,
    evaluate_model,
)


def soft_thresh_l1_inf(a: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """
    Exact O(d log d) ONE-SHOT SORT solver for inf_{||z - y||_2 <= R} sum_j a_j(z) (a_j >= 0).
    Finds unique tau >= 0 solving sum_j min(a_j, tau)^2 = R^2; returns sum_j max(a_j - tau, 0).
    """
    # a: (..., m), R: (..., 1)
    m = a.shape[-1]
    a_s, _ = torch.sort(a, dim=-1)  # ascending
    a_sq = a_s * a_s
    cs = torch.cumsum(a_sq, dim=-1)  # cs[..., k] = sum_{i<=k} a_(i)^2
    R_sq = R * R
    zero_mask = cs[..., -1:] <= R_sq

    # F(a_(k)) = sum_{i<k} a_(i)^2 + (m - k) * a_(k)^2
    prev_cs = torch.cat([torch.zeros_like(cs[..., :1]), cs[..., :-1]], dim=-1)
    rem = torch.arange(m, 0, -1, device=a.device, dtype=a.dtype).view(*([1] * (a.ndim - 1)), m)
    F_at = prev_cs + rem * a_sq  # strictly non-decreasing in k

    # Largest k such that F(a_(k)) <= R_sq (so tau lies in [a_(k), a_(k+1)] with k elements < tau, Wait:
    # if k_small elements are strictly < tau, then prev_cs[k_small] + (m - k_small)*tau^2 = R_sq,
    # where k_small = count of indices with F_at <= R_sq!)
    k_small = (F_at <= R_sq).sum(dim=-1, keepdim=True).clamp(max=m - 1)  # in [0, m-1]
    # Note: if k_small == 0, sum_{i<0} = 0; else sum_{i < k_small} = prev_cs[..., k_small]
    s_prev = torch.gather(prev_cs, -1, k_small)
    rem_k = (m - k_small.to(a.dtype)).clamp(min=1.0)
    tau = torch.sqrt(torch.clamp(R_sq - s_prev, min=0.0) / rem_k)
    res = torch.clamp(a - tau, min=0.0).sum(dim=-1)
    return torch.where(zero_mask.squeeze(-1), torch.zeros_like(res), res)


def ball_inf_max_coord(y: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """
    Exact O(d log d) ONE-SHOT SORT solver for inf_{||z - y||_2 <= R} max_j z_j.
    Finds unique s solving sum_j max(y_j - s, 0)^2 = R^2.
    """
    m = y.shape[-1]
    y_s, _ = torch.sort(y, dim=-1, descending=True)  # y_(0) >= y_(1) >= ... >= y_(m-1)
    cs1 = torch.cumsum(y_s, dim=-1)
    cs2 = torch.cumsum(y_s * y_s, dim=-1)
    ks = torch.arange(1, m + 1, device=y.device, dtype=y.dtype).view(*([1] * (y.ndim - 1)), m)
    # At s = y_(k-1): sum_{i<k} (y_(i) - y_(k-1))^2 = cs2 - 2*y_s*cs1 + ks*y_s^2
    val_at = cs2 - 2.0 * y_s * cs1 + ks * (y_s * y_s)  # non-decreasing in k, val_at[..., 0] = 0
    R_sq = R * R
    # Number of active coords k_act in [1, m]: largest k with val_at[..., k-1] <= R_sq
    k_idx = ((val_at <= R_sq).sum(dim=-1, keepdim=True) - 1).clamp(min=0, max=m - 1)
    k_val = (k_idx + 1).to(y.dtype)
    S_k = torch.gather(cs1, -1, k_idx)
    Q_k = torch.gather(cs2, -1, k_idx)
    disc = torch.clamp(k_val * R_sq - (k_val * Q_k - S_k * S_k), min=0.0)
    s_star = (S_k - torch.sqrt(disc)) / k_val
    return s_star.squeeze(-1)


class CandL1Ball(BenchmarkHJI):
    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 0.9, alpha2: float = 0.4):
        super().__init__(f"B1-L1Ball-{d}", d, d // 2, d // 2, device, dtype, T)
        self.half = d // 2
        self.inv_sq = 1.0 / math.sqrt(self.half)
        self.alpha1, self.alpha2 = alpha1, alpha2
        self.Q = make_orthogonal_matrix(d, seed=401, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()
        self.x_std = 1.0 / math.sqrt(d)
        self.ca = torch.full((self.half,), 0.6 / math.sqrt(d), device=device, dtype=dtype)
        self.cb = -self.ca

    def sample_x(self, n: int, gen: torch.Generator) -> torch.Tensor:
        return torch.randn(n, self.d, generator=gen, dtype=torch.float64) * self.x_std

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.QT
        y1, y2 = y[..., :self.half], y[..., self.half:]
        g1 = -self.inv_sq * y1.abs().sum(dim=-1)
        g2 = self.inv_sq * torch.minimum((y2 - self.ca).abs().sum(dim=-1), (y2 - self.cb).abs().sum(dim=-1))
        return g1 + g2

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_c = t if t.ndim == x.ndim else t.unsqueeze(-1)
        y = x @ self.QT
        y1, y2 = y[..., :self.half], y[..., self.half:]
        v1 = -self.inv_sq * soft_thresh_l1_inf(y1.abs(), self.alpha1 * t_c)
        v2a = soft_thresh_l1_inf((y2 - self.ca).abs(), self.alpha2 * t_c)
        v2b = soft_thresh_l1_inf((y2 - self.cb).abs(), self.alpha2 * t_c)
        return v1 + self.inv_sq * torch.minimum(v2a, v2b)

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        q = p @ self.QT
        return -self.alpha1 * torch.linalg.vector_norm(q[..., :self.half], dim=-1) + \
               self.alpha2 * torch.linalg.vector_norm(q[..., self.half:], dim=-1)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.alpha1 * a, self.alpha2 * b], dim=-1) @ self.Q

    def local_controls(self, t, x, p: torch.Tensor):
        q = p @ self.QT
        q1, q2 = q[..., :self.half], q[..., self.half:]
        eps = 1e-12 if self.dtype == torch.float64 else 1e-7
        return -q1 / (torch.linalg.vector_norm(q1, dim=-1, keepdim=True) + eps), \
               q2 / (torch.linalg.vector_norm(q2, dim=-1, keepdim=True) + eps)

    def project_a(self, a): return a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)
    def project_b(self, b): return b / torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=1.0)

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = ((0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T).to(self.device, self.dtype)
        x_i = self.sample_x(n_int, gen).to(self.device, self.dtype)
        # Kink band: smaller norm points where soft-thresholding strongly activates
        t_k = ((0.2 + 0.8 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T).to(self.device, self.dtype)
        x_k = (torch.randn(n_kink, self.d, generator=gen, dtype=torch.float64) * (0.5 * self.x_std)).to(self.device, self.dtype)
        return (t_i, x_i), (t_k, x_k)


class CandHingeBall(CandL1Ball):
    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 0.9, alpha2: float = 0.4):
        super().__init__(d, device, dtype, T, alpha1, alpha2)
        self.name = f"B1-HingeBall-{d}"

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.QT
        y1, y2 = y[..., :self.half], y[..., self.half:]
        g1 = -self.inv_sq * F.relu(y1).sum(dim=-1)
        g2 = self.inv_sq * torch.minimum(F.relu(y2).sum(dim=-1), F.relu(-y2).sum(dim=-1))
        return g1 + g2

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_c = t if t.ndim == x.ndim else t.unsqueeze(-1)
        y = x @ self.QT
        y1, y2 = y[..., :self.half], y[..., self.half:]
        v1 = -self.inv_sq * soft_thresh_l1_inf(F.relu(y1), self.alpha1 * t_c)
        v2a = soft_thresh_l1_inf(F.relu(y2), self.alpha2 * t_c)
        v2b = soft_thresh_l1_inf(F.relu(-y2), self.alpha2 * t_c)
        return v1 + self.inv_sq * torch.minimum(v2a, v2b)


class CandMaxBall(BenchmarkHJI):
    """
    B1-MaxBall: H0 = -a1||q1||_2 + a2||q2||_2 (globally non-separable l2 ball!),
    g1(y1) = -max_j y1_j, g2(y2) = +max_j y2_j.
    u_fold(t, y) = g0(y) + (a1 - a2)*t has EXACT ZERO Strong-Form PINN residual a.e.,
    while exact viscosity solution is -s1*(t, y1) + s2*(t, y2) via global Euclidean projection!
    """

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 1.0,
                 alpha1: float = 1.6, alpha2: float = 0.7, use_diffeo: bool = False, beta: float = 0.45):
        tag = "B2-MaxBall" if use_diffeo else "B1-MaxBall"
        super().__init__(f"{tag}-{d}", d, d // 2, d // 2, device, dtype, T)
        self.half = d // 2
        self.alpha1, self.alpha2 = alpha1, alpha2
        self.use_diffeo = use_diffeo
        self.beta = beta
        self.Q = make_orthogonal_matrix(d, seed=502 if use_diffeo else 501, device=device, dtype=dtype)
        self.QT = self.Q.T.contiguous()

    def to_y(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_diffeo:
            return (x + self.beta * torch.sin(x)) @ self.QT
        return x @ self.QT

    def inv_scale(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + self.beta * torch.cos(x))

    def g(self, x: torch.Tensor) -> torch.Tensor:
        y = self.to_y(x)
        return -y[..., :self.half].max(dim=-1).values + y[..., self.half:].max(dim=-1).values

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_c = t if t.ndim == x.ndim else t.unsqueeze(-1)
        y = self.to_y(x)
        s1 = ball_inf_max_coord(y[..., :self.half], self.alpha1 * t_c)
        s2 = ball_inf_max_coord(y[..., self.half:], self.alpha2 * t_c)
        return -s1 + s2

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        q = ((p * self.inv_scale(x)) @ self.QT) if self.use_diffeo else (p @ self.QT)
        return -self.alpha1 * torch.linalg.vector_norm(q[..., :self.half], dim=-1) + \
               self.alpha2 * torch.linalg.vector_norm(q[..., self.half:], dim=-1)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f_x = torch.cat([self.alpha1 * a, self.alpha2 * b], dim=-1) @ self.Q
        return (f_x * self.inv_scale(x)) if self.use_diffeo else f_x

    def local_controls(self, t, x, p: torch.Tensor):
        q = ((p * self.inv_scale(x)) @ self.QT) if self.use_diffeo else (p @ self.QT)
        q1, q2 = q[..., :self.half], q[..., self.half:]
        eps = 1e-12 if self.dtype == torch.float64 else 1e-7
        return -q1 / (torch.linalg.vector_norm(q1, dim=-1, keepdim=True) + eps), \
               q2 / (torch.linalg.vector_norm(q2, dim=-1, keepdim=True) + eps)

    def project_a(self, a): return a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)
    def project_b(self, b): return b / torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp(min=1.0)

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = ((0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T).to(self.device, self.dtype)
        x_i = self.sample_x(n_int, gen).to(self.device, self.dtype)
        t_k = ((0.5 + 0.5 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T).to(self.device, self.dtype)
        x_k = self.sample_x(n_kink, gen).to(self.device, self.dtype)
        return (t_i, x_i), (t_k, x_k)


class CandB3b3GroupMin(BenchmarkHJI):
    """Global min(U_1, U_2, U_3) of 3 disjoint groups of toroidal pursuit-evasion pairs on (T^2)^{d/2}."""

    def __init__(self, d: int, device: str, dtype: torch.dtype, T: float = 0.6,
                 alpha1: float = 0.6, alpha2: float = 0.35):
        super().__init__(f"B3b-3GrpMin-{d}", d, d // 2, d // 2, device, dtype, T)
        self.half = d // 2
        self.alpha1, self.alpha2 = alpha1, alpha2
        # Split M pairs into 3 groups
        g1 = self.half // 3
        g2 = (self.half - g1) // 2
        self.slices = [(0, g1), (g1, g1 + g2), (g1 + g2, self.half)]

    @staticmethod
    def torus_dist_zero(angle: torch.Tensor) -> torch.Tensor:
        return torch.abs(torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi)

    def sample_x(self, n: int, gen: torch.Generator) -> torch.Tensor:
        return (torch.rand(n, self.d, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * math.pi

    def g(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        pair_g = torch.cos(x1 - x2) + torch.cos(x1 + x2)
        groups = [pair_g[..., a:b].sum(dim=-1) / math.sqrt(b - a) for a, b in self.slices]
        return torch.stack(groups, dim=-1).min(dim=-1).values

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_exp = t if t.ndim == x.ndim else t.unsqueeze(-1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        dw = self.torus_dist_zero(x1 - x2)
        ds = self.torus_dist_zero(x1 + x2)
        u_pair = torch.cos(torch.clamp(dw - 2.0 * self.alpha1 * t_exp, min=0.0)) + \
                 torch.cos(torch.clamp(ds + 2.0 * self.alpha2 * t_exp, max=math.pi))
        groups = [u_pair[..., a:b].sum(dim=-1) / math.sqrt(b - a) for a, b in self.slices]
        return torch.stack(groups, dim=-1).min(dim=-1).values

    def hamiltonian(self, t, x, p: torch.Tensor) -> torch.Tensor:
        p1, p2 = p[..., 0::2], p[..., 1::2]
        return (-self.alpha1 * torch.abs(p1 - p2) + self.alpha2 * torch.abs(p1 + p2)).sum(dim=-1)

    def dynamics(self, t, x, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty(a.shape[:-1] + (self.d,), device=a.device, dtype=a.dtype)
        out[..., 0::2] = self.alpha1 * a + self.alpha2 * b
        out[..., 1::2] = -self.alpha1 * a + self.alpha2 * b
        return out

    def local_controls(self, t, x, p: torch.Tensor):
        p1, p2 = p[..., 0::2], p[..., 1::2]
        return -torch.sign(p1 - p2), torch.sign(p1 + p2)

    def project_a(self, a): return a.clamp(-1.0, 1.0)
    def project_b(self, b): return b.clamp(-1.0, 1.0)

    def sample_eval_sets(self, n_int: int, n_kink: int, seed: int = 9999):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_i = ((0.05 + 0.95 * torch.rand(n_int, 1, generator=gen, dtype=torch.float64)) * self.T).to(self.device, self.dtype)
        x_i = self.sample_x(n_int, gen).to(self.device, self.dtype)
        t_k = ((0.5 + 0.5 * torch.rand(n_kink, 1, generator=gen, dtype=torch.float64)) * self.T).to(self.device, self.dtype)
        x_k = self.sample_x(n_kink, gen).to(self.device, self.dtype)
        return (t_i, x_i), (t_k, x_k)


def screen_one(bench: BenchmarkHJI, periodic: bool = False, budget_s: float = 15.0):
    device, dtype = bench.device, bench.dtype
    ev_i, ev_k = bench.sample_eval_sets(4096, 4096, seed=9999)
    ti, xi = ev_i
    gi, ui = bench.g(xi), bench.exact_solution(ti, xi)
    zero_l2 = float(torch.linalg.vector_norm(gi - ui).item() / torch.linalg.vector_norm(ui).item())

    # Effective rank check (CPU double SVD avoids cuSOLVER/MPS overhead)
    xr = xi[:2048].detach().requires_grad_(True)
    gx = torch.autograd.grad(bench.exact_solution(ti[:2048], xr).sum(), xr)[0].detach().cpu().double()
    s = torch.linalg.svdvals(gx)
    p = (s ** 2) / (s ** 2).sum().clamp(min=1e-30)
    eff_r = float(torch.exp(-(p * p.clamp(min=1e-30).log()).sum()).item())
    num_r = int((s > 1e-6 * s[0]).sum().item())

    # Supervised MLP ceiling (1500 steps Adam)
    sup_res = {}
    for ans in ["exact_bc", "direct"]:
        torch.manual_seed(0)
        net = ValueMLP(bench.d, bench, ansatz=ans, width=256, n_hidden=4, periodic_embed=periodic).to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(77)
        for _ in range(1500):
            tb = ((0.002 + 0.998 * torch.rand(512, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
            xb = bench.sample_x(512, gen).to(device, dtype)
            opt.zero_grad(set_to_none=True)
            F.mse_loss(net(tb, xb), bench.exact_solution(tb, xb)).backward()
            opt.step()
            sched.step()
        sup_res[ans] = evaluate_model(bench, net, ev_i, ev_k)["rel_l2_interior"]

    # Pick better ansatz for 15s equal wall-clock mini-duel (symmetric across all 3 arms!)
    best_ans = "exact_bc" if sup_res["exact_bc"] <= sup_res["direct"] else "direct"
    duel = {}
    for arm in ["PINN", "Veto-1C", "Saddle-SL-Gated"]:
        torch.manual_seed(0)
        net = ValueMLP(bench.d, bench, ansatz=best_ans, width=256, n_hidden=4, periodic_embed=periodic).to(device, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        gen = torch.Generator(device="cpu").manual_seed(80000)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step = 0
        while True:
            el = time.perf_counter() - t0
            if el >= budget_s:
                break
            prog = min(1.0, el / budget_s)
            lr_c = 1e-4 + 0.5 * (1e-3 - 1e-4) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            tb = ((0.002 + 0.998 * torch.rand(512, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
            xb = bench.sample_x(512, gen).to(device, dtype)
            xic = bench.sample_x(256, gen).to(device, dtype) if best_ans == "direct" else None
            if arm == "PINN":
                strong_pinn_step(bench, net, opt, tb, xb, xic, causal=True)
            else:
                udt = torch.rand(512, 1, generator=gen, dtype=torch.float64)
                umx = torch.rand(512, 1, generator=gen, dtype=torch.float64)
                dt_eff = torch.minimum(sample_dt_mixed(udt, umx, prog, bench.T, 0.25).to(device, dtype), tb)
                if arm == "Veto-1C":
                    _, a_s, b_s = veto1c_controls(bench, net, tb, xb, dt_eff)
                else:
                    ra1 = torch.randn(512, bench.ma, generator=gen, dtype=torch.float64).to(device, dtype)
                    rb1 = torch.randn(512, bench.mb, generator=gen, dtype=torch.float64).to(device, dtype)
                    _, a_s, b_s, _ = saddle_sl_gated_controls(bench, net, tb, xb, dt_eff, ra1, rb1, gate_frac=0.15, K=4, S=2)
                sl_outer_step(bench, net, opt, tb, xb, dt_eff, a_s, b_s, None, xic, use_full_sl_res=True, causal=True)
            step += 1
        torch.cuda.synchronize()
        ev = evaluate_model(bench, net, ev_i, ev_k)
        ev["steps"] = step
        duel[arm] = ev

    pinn_e = duel["PINN"]["rel_l2_interior"]
    v1c_e = duel["Veto-1C"]["rel_l2_interior"]
    sl_e = duel["Saddle-SL-Gated"]["rel_l2_interior"]
    print(
        f"[{bench.name:16s}] ZERO={zero_l2:.3f} | rank={num_r}/{bench.d} eff={eff_r/bench.d:.3f}d | "
        f"SUP(ex/dir)={sup_res['exact_bc']:.4f}/{sup_res['direct']:.4f} (use {best_ans}) | "
        f"15s PINN={pinn_e:.4f}({duel['PINN']['steps']}) Veto1C={v1c_e:.4f}({duel['Veto-1C']['steps']}) "
        f"SaddleSL={sl_e:.4f}({duel['Saddle-SL-Gated']['steps']}) | "
        f"PINN/SL={pinn_e/max(sl_e,1e-9):.2f}x V1C/SL={v1c_e/max(sl_e,1e-9):.2f}x"
    )
    return {
        "name": bench.name,
        "zero_l2": round(zero_l2, 4),
        "rank": num_r,
        "eff_rank_ratio": round(eff_r / bench.d, 4),
        "sup_exact_bc": round(sup_res["exact_bc"], 5),
        "sup_direct": round(sup_res["direct"], 5),
        "best_ansatz": best_ans,
        "duel_15s": duel,
        "pinn_over_sl": round(pinn_e / max(sl_e, 1e-9), 2),
        "veto1c_over_sl": round(v1c_e / max(sl_e, 1e-9), 2),
    }


def main():
    configure_strict_fp32()
    device, dtype = "cuda", torch.float32
    print(f"AR103-08 Part 0b Fast Non-Separable Candidate Screen on {torch.cuda.get_device_name(0)}")
    cands = [
        (CandL1Ball(50, device, dtype), False),
        (CandHingeBall(50, device, dtype), False),
        (CandMaxBall(50, device, dtype, use_diffeo=False), False),
        (CandMaxBall(50, device, dtype, use_diffeo=True), False),
        (CandB3b3GroupMin(50, device, dtype), True),
    ]
    res = {}
    for b, per in cands:
        res[b.name] = screen_one(b, periodic=per, budget_s=15.0)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "part0b_screen.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
