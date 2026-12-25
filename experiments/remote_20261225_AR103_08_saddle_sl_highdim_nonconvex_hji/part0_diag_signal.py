#!/usr/bin/env python3
"""
Quick 30s diagnostic on AR103-08 Part 0 Check 4A:
  1. Exact zero-correction baseline error rel_L2(g(x), u*(t,x)) on B1-50, B2-50, B3a-50, B3b-50.
  2. Supervised oracle fit ceiling (can plain 4-layer SiLU MLP fit u*(t,x) - g(x) at all in 1000 steps in d=50?).
  3. On B1-20 / B1-50 and 1D/2D/10D/50D: check where MLP expressivity breaks vs where PINN folds!
  4. On B3a-50: inner extragradient convergence error for S=2, 4, 8, 16 vs exact h(rho).
"""
import math, time, json, sys
sys.path.insert(0, "/home/dengke/qll/ar-exp/AR103-08")
import torch
import torch.nn.functional as F
from part0_v2_checks import (
    configure_strict_fp32, BenchmarkB1, BenchmarkB2, BenchmarkB3aCoupled,
    BenchmarkB3bMinCoupled, ValueMLP, evaluate_model, rk2_step_and_cost
)

configure_strict_fp32()
device = "cuda"
dtype = torch.float32

print("=== 1. Zero-Correction Baseline (u(t,x) = g(x)) & Supervised Oracle MLP Ceiling (1000 steps) ===")
for name, bench, per in [
    ("B1-50", BenchmarkB1(50, device, dtype, T=1.0), False),
    ("B2-50", BenchmarkB2(50, device, dtype, T=1.0), False),
    ("B3a-50", BenchmarkB3aCoupled(50, device, dtype, T=1.0), False),
    ("B3b-50", BenchmarkB3bMinCoupled(50, device, dtype, T=0.5), True),
    ("B1-10", BenchmarkB1(10, device, dtype, T=1.0), False),
    ("B3b-10", BenchmarkB3bMinCoupled(10, device, dtype, T=0.5), True),
]:
    ev_i, ev_k = bench.sample_eval_sets(4096, 4096, seed=9999)
    # Zero-correction baseline u(t,x) = g(x)
    ti, xi = ev_i
    tk, xk = ev_k
    gi, ui = bench.g(xi), bench.exact_solution(ti, xi)
    gk, uk = bench.g(xk), bench.exact_solution(tk, xk)
    z_int = float(torch.linalg.vector_norm(gi - ui).item() / torch.linalg.vector_norm(ui).item())
    z_kink = float(torch.linalg.vector_norm(gk - uk).item() / torch.linalg.vector_norm(uk).item())
    z_linf = float((gk - uk).abs().max().item())

    # Supervised oracle ceiling: train ExactBC MLP directly on MSE(u_theta, u*) for 1000 steps!
    torch.manual_seed(0)
    net_ex = ValueMLP(bench.d, bench, ansatz="exact_bc", periodic_embed=per).to(device, dtype)
    opt = torch.optim.Adam(net_ex.parameters(), lr=1e-3)
    gen = torch.Generator(device="cpu").manual_seed(123)
    for step in range(1000):
        t_b = ((0.002 + 0.998 * torch.rand(512, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
        x_b = bench.sample_x(512, gen).to(device, dtype)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(net_ex(t_b, x_b), bench.exact_solution(t_b, x_b))
        loss.backward()
        opt.step()
    sup_ex = evaluate_model(bench, net_ex, ev_i, ev_k)

    # Supervised oracle ceiling: DirectMLP
    torch.manual_seed(0)
    net_dir = ValueMLP(bench.d, bench, ansatz="direct", periodic_embed=per).to(device, dtype)
    opt = torch.optim.Adam(net_dir.parameters(), lr=1e-3)
    gen = torch.Generator(device="cpu").manual_seed(123)
    for step in range(1000):
        t_b = ((0.002 + 0.998 * torch.rand(512, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
        x_b = bench.sample_x(512, gen).to(device, dtype)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(net_dir(t_b, x_b), bench.exact_solution(t_b, x_b))
        loss.backward()
        opt.step()
    sup_dir = evaluate_model(bench, net_dir, ev_i, ev_k)

    print(
        f"  [{name:6s}] ZERO(u=g): L2_int={z_int:.4f} kink={z_kink:.4f} Linf={z_linf:.4f} | "
        f"SUP_ExactBC: L2_int={sup_ex['rel_l2_interior']:.4f} kink={sup_ex['rel_l2_kink']:.4f} | "
        f"SUP_Direct: L2_int={sup_dir['rel_l2_interior']:.4f} kink={sup_dir['rel_l2_kink']:.4f}"
    )

print("\n=== 2. B3a-50 Inner Extragradient Accuracy (S=2,4,8,16) vs Exact h(rho) ===")
b3a = BenchmarkB3aCoupled(50, device, torch.float64, T=1.0)
gen = torch.Generator(device="cpu").manual_seed(999)
x = torch.randn(256, 50, generator=gen, dtype=torch.float64).to(device)
p = torch.randn(256, 50, generator=gen, dtype=torch.float64).to(device)
p = p / torch.linalg.vector_norm(p, dim=-1, keepdim=True) * torch.rand(256, 1, generator=gen, dtype=torch.float64).to(device)
H_exact = b3a.hamiltonian(None, x, p)
# Compare decoupled local plug-in (Veto-1C) and S=2,4,8,16 extragradient on p^T f(x,a,b) + l(a,b)
a0, b0 = b3a.local_controls(None, x, p)
H_v1c = (p * b3a.dynamics(None, x, a0, b0)).sum(-1) + b3a.running_cost(None, x, a0, b0)
print(f"  Veto-1C (S=0 decoupled) mean |H - H*| = {(H_v1c - H_exact).abs().mean().item():.5f} (rel={(H_v1c - H_exact).abs().mean().item()/H_exact.abs().mean().item():.4f})")
for S in [2, 4, 8, 16]:
    a, b = a0.clone(), b0.clone()
    for s in range(S):
        eta = 0.5 / math.sqrt(s + 1.0)
        ar, br = a.detach().requires_grad_(True), b.detach().requires_grad_(True)
        val = (p * b3a.dynamics(None, x, ar, br)).sum(-1) + b3a.running_cost(None, x, ar, br)
        ga, gb = torch.autograd.grad(val.sum(), (ar, br))
        am = b3a.project_a(a - eta * ga.detach())
        bm = b3a.project_b(b + eta * gb.detach())
        arm, brm = am.detach().requires_grad_(True), bm.detach().requires_grad_(True)
        valm = (p * b3a.dynamics(None, x, arm, brm)).sum(-1) + b3a.running_cost(None, x, arm, brm)
        gam, gbm = torch.autograd.grad(valm.sum(), (arm, brm))
        a = b3a.project_a(a - eta * gam.detach())
        b = b3a.project_b(b + eta * gbm.detach())
    H_s = (p * b3a.dynamics(None, x, a, b)).sum(-1) + b3a.running_cost(None, x, a, b)
    print(f"  Extragrad (S={S:2d})       mean |H - H*| = {(H_s - H_exact).abs().mean().item():.5f} (rel={(H_s - H_exact).abs().mean().item()/H_exact.abs().mean().item():.4f})")
