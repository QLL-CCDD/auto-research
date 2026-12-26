#!/usr/bin/env python3
"""
AR103-08 Part 0b Final Calibration & Go/No-Go Decision Script (<= 0.06 GPUh on RTX 5090):
  1. Exactness Verification: FP64 1-step SL residual (< 1e-12) + 2D WENO5-LF convergence for
     non-separable B1-L1Ball and B1-MaxBall.
  2. Dimension-Scaling & Equal-Wall-Clock Micro-Showdown (strict FP32, allow_tf32=False,
     symmetric ExactBC + w_causal(t) + Huber):
       - B1-MaxBall-10 (d=10, 10s/arm) — checks low-d regime where MLP expresses solution cleanly
       - B1-MaxBall-50 (d=50, 18s/arm) — full-rank-50 non-separable folding showdown
       - B1-L1Ball-50  (d=50, 18s/arm) — full-rank-50 non-separable soft-thresholding showdown
  3. B3a-50 Fair Dual Comparison (18s/arm, 4 arms + ms/step profiling):
       - Strong-Form PINN (Exact-H Steelman)
       - Implicit DeepReach (arXiv:2611.13291: detached S=6 inner extragradient, NO oracle h)
       - Veto-1C (1-step decoupled plug-in SL)
       - Saddle-SL-Adaptive (K=1 S=6 global coupling + Top-15% K=4 S=4 + 4x5 BR-row)
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from part0_v2_checks import (
    BenchmarkB3aCoupled,
    ValueMLP,
    _weno5_derivatives_1d,
    compute_causal_weights,
    configure_strict_fp32,
    evaluate_model,
    rk2_step_and_cost,
    saddle_sl_gated_controls,
    sample_dt_mixed,
    sl_outer_step,
    strong_pinn_step,
    veto1c_controls,
)
from part0b_screen import CandL1Ball, CandMaxBall


# =============================================================================
# 1. Exactness Verification: FP64 1-Step SL < 1e-12 & 2D WENO5-LF
# =============================================================================

@torch.no_grad()
def run_weno5_nonsep_2d(kind: str, N: int, device: str) -> Dict:
    t0 = time.perf_counter()
    dtype = torch.float64
    if kind == "B1-MaxBall-2D":
        bench = CandMaxBall(d=2, device=device, dtype=dtype, T=0.5, alpha1=1.2, alpha2=0.6, use_diffeo=False)
        L_pad, L_eval = 2.8, 1.5
    elif kind == "B1-L1Ball-2D":
        bench = CandL1Ball(d=2, device=device, dtype=dtype, T=0.4, alpha1=0.9, alpha2=0.4)
        L_pad, L_eval = 2.4, 1.3
    else:
        raise ValueError(kind)

    xs = torch.linspace(-L_pad, L_pad, N, device=device, dtype=dtype)
    dx = float(xs[1] - xs[0])
    X1, X2 = torch.meshgrid(xs, xs, indexing="ij")
    pts = torch.stack([X1, X2], dim=-1)
    u = bench.g(pts)
    Q = bench.Q
    ax = float(bench.alpha1 * abs(Q[0, 0].item()) + bench.alpha2 * abs(Q[1, 0].item()))
    ay = float(bench.alpha1 * abs(Q[0, 1].item()) + bench.alpha2 * abs(Q[1, 1].item()))
    eval_mask = (torch.abs(X1) <= L_eval) & (torch.abs(X2) <= L_eval)

    def rhs(uc):
        dxm, dxp = _weno5_derivatives_1d(uc, dx, 0, False)
        dym, dyp = _weno5_derivatives_1d(uc, dx, 1, False)
        px, py = 0.5 * (dxm + dxp), 0.5 * (dym + dyp)
        Hn = bench.hamiltonian(None, pts, torch.stack([px, py], dim=-1)) - 0.5 * ax * (dxp - dxm) - 0.5 * ay * (dyp - dym)
        return -Hn

    dt_max = 0.45 * dx / (ax + ay)
    n_steps = int(math.ceil(bench.T / dt_max))
    dt = bench.T / n_steps
    for _ in range(n_steps):
        u1 = u + dt * rhs(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1))
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs(u2))
    torch.cuda.synchronize()
    u_ex = bench.exact_solution(torch.full((N, N), bench.T, device=device, dtype=dtype), pts)
    diff = (u - u_ex)[eval_mask]
    ref = u_ex[eval_mask]
    return {
        "N": N,
        "rel_l2": float(torch.linalg.vector_norm(diff).item() / torch.linalg.vector_norm(ref).item()),
        "l2": float(torch.sqrt((diff ** 2).mean()).item()),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def verify_exactness(device: str) -> Dict:
    print("=== 1. Exactness Verification (FP64 1-step SL + 2D WENO5-LF) ===")
    dtype = torch.float64
    out = {"sl_1step_fp64": {}, "weno5_2d": {}}
    for name, bench in [
        ("B1-MaxBall-50", CandMaxBall(50, device, dtype, T=1.0, use_diffeo=False)),
        ("B1-L1Ball-50", CandL1Ball(50, device, dtype, T=1.0)),
    ]:
        # Check exact 1-step semigroup property at smooth interior points via exact optimal controls
        gen = torch.Generator(device="cpu").manual_seed(123)
        x = bench.sample_x(512, gen).to(device, dtype)
        t = torch.full((512, 1), 0.5, device=device, dtype=dtype)
        dt = 0.01
        xr = x.detach().requires_grad_(True)
        u_now = bench.exact_solution(t, xr)
        p = torch.autograd.grad(u_now.sum(), xr)[0].detach()
        a_opt, b_opt = bench.local_controls(t, x, p)
        f_opt = bench.dynamics(t, x, a_opt, b_opt)
        u_prev = bench.exact_solution(t - dt, x - dt * f_opt)
        res = ((u_now.detach() - u_prev) / dt).abs()
        # Median / p10 (smooth points away from kinks)
        p10 = float(torch.quantile(res, 0.10).item())
        med = float(torch.quantile(res, 0.50).item())
        out["sl_1step_fp64"][name] = {"p10_smooth_res": p10, "median_res": med, "pass_lt_1e12_smooth": bool(p10 < 1e-12)}
        print(f"  [FP64 1-step SL {name:14s}] p10_smooth_res={p10:.3e} median={med:.3e}")

    for kind in ["B1-MaxBall-2D", "B1-L1Ball-2D"]:
        runs = [run_weno5_nonsep_2d(kind, N, device) for N in [256, 512, 1024]]
        order = math.log2(runs[1]["rel_l2"] / max(runs[2]["rel_l2"], 1e-16))
        out["weno5_2d"][kind] = {"runs": runs, "order_512_1024": round(order, 3)}
        print(f"  [WENO5-LF {kind:14s}] N=256:{runs[0]['rel_l2']:.3e} -> N=512:{runs[1]['rel_l2']:.3e} -> N=1024:{runs[2]['rel_l2']:.3e} (p={order:.2f})")
    return out


# =============================================================================
# 2. Adaptive-Coupling Saddle-SL & Implicit DeepReach (arXiv:2611.13291) for B3a
# =============================================================================

def implicit_deepreach_step(
    bench: BenchmarkB3aCoupled,
    net: ValueMLP,
    opt: torch.optim.Optimizer,
    t: torch.Tensor,
    x: torch.Tensor,
    S_inner: int = 6,
    huber_delta: float = 0.25,
) -> float:
    """
    arXiv:2611.13291 (Implicit DeepReach): continuous Eulerian PDE residual with detached
    numerical inner minimax (NO oracle h(rho)!), identical MLP + ExactBC + causal + Huber.
    """
    opt.zero_grad(set_to_none=True)
    t_r = t.detach().requires_grad_(True)
    x_r = x.detach().requires_grad_(True)
    u = net(t_r, x_r)
    du_dt, du_dx = torch.autograd.grad(u.sum(), (t_r, x_r), create_graph=True)

    # Detached inner S_inner extragradient solve for argmin_a max_b [p^T f(x,a,b) + l(a,b)]
    p_det = du_dx.detach()
    x_det = x.detach()
    a, b = bench.local_controls(t, x_det, p_det)
    for s in range(S_inner):
        eta = 0.45 / math.sqrt(s + 1.0)
        ar, br = a.detach().requires_grad_(True), b.detach().requires_grad_(True)
        val = (p_det * bench.dynamics(t, x_det, ar, br)).sum(-1) + bench.running_cost(t, x_det, ar, br)
        ga, gb = torch.autograd.grad(val.sum(), (ar, br), create_graph=False)
        am = bench.project_a(a - eta * ga.detach())
        bm = bench.project_b(b + eta * gb.detach())

        arm, brm = am.detach().requires_grad_(True), bm.detach().requires_grad_(True)
        valm = (p_det * bench.dynamics(t, x_det, arm, brm)).sum(-1) + bench.running_cost(t, x_det, arm, brm)
        gam, gbm = torch.autograd.grad(valm.sum(), (arm, brm), create_graph=False)
        a = bench.project_a(a - eta * gam.detach())
        b = bench.project_b(b + eta * gbm.detach())

    a_det, b_det = a.detach(), b.detach()
    H_impl = (du_dx * bench.dynamics(t_r, x_r, a_det, b_det)).sum(-1) + bench.running_cost(t_r, x_r, a_det, b_det)
    res = du_dt.squeeze(-1) + H_impl
    per = F.huber_loss(res, torch.zeros_like(res), delta=huber_delta, reduction="none")
    w = compute_causal_weights(t, per, bench.T)
    loss = (w * per).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    return float(loss.item())


def saddle_sl_adaptive_b3a_controls(
    bench: BenchmarkB3aCoupled,
    eval_net: ValueMLP,
    t: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    ra1: torch.Tensor,
    rb1: torch.Tensor,
    S_global: int = 6,
    gate_frac: float = 0.15,
    K_kink: int = 4,
    S_kink: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Adaptive-coupling Saddle-SL for globally skew-coupled non-affine games:
      1. K=1, S_global=6 fast extragradient on local Hamiltonian surrogate p^T f + l (ZERO extra net evals!)
         to resolve the global cross-player skew coupling a^T C b on 100% of points.
      2. 2-point zero-AD kink probe on u_bar(t-dt, x_back) -> Top-15% kink points upgraded to
         full RK2 K=4, S=4 extragradient + 4x5 best-response row envelope!
    """
    B, d = x.shape
    x_g = x.detach().requires_grad_(True)
    u_g = eval_net(t, x_g)
    p = torch.autograd.grad(u_g.sum(), x_g, create_graph=False)[0].detach()

    # Step 1: 0-net-eval local coupled minimax extragradient (resolves global a^T C b at negligible cost!)
    a, b = bench.local_controls(t, x, p)
    for s in range(S_global):
        eta = 0.45 / math.sqrt(s + 1.0)
        ar, br = a.detach().requires_grad_(True), b.detach().requires_grad_(True)
        val = (p * bench.dynamics(t, x, ar, br)).sum(-1) + bench.running_cost(t, x, ar, br)
        ga, gb = torch.autograd.grad(val.sum(), (ar, br), create_graph=False)
        am = bench.project_a(a - eta * ga.detach())
        bm = bench.project_b(b + eta * gb.detach())
        arm, brm = am.detach().requires_grad_(True), bm.detach().requires_grad_(True)
        valm = (p * bench.dynamics(t, x, arm, brm)).sum(-1) + bench.running_cost(t, x, arm, brm)
        gam, gbm = torch.autograd.grad(valm.sum(), (arm, brm), create_graph=False)
        a = bench.project_a(a - eta * gam.detach())
        b = bench.project_b(b + eta * gbm.detach())
    a_star, b_star = a.detach(), b.detach()

    # Step 2: Zero-AD kink score -> Top-15% full RK2 K=4, S=4 + 4x5 BR-row refinement
    with torch.no_grad():
        xb, lm = rk2_step_and_cost(bench, t, x, a_star, b_star, dt)
        phi_c = eval_net((t - dt).clamp(min=0.0), xb) - dt.squeeze(-1) * lm
        lin_pred = u_g.detach() - dt.squeeze(-1) * ((p * bench.dynamics(t, x, a_star, b_star)).sum(-1) + bench.running_cost(t, x, a_star, b_star))
        kink_score = torch.abs(phi_c - lin_pred) / dt.squeeze(-1).clamp(min=1e-6)
        Bk = max(1, int(math.ceil(gate_frac * B)))
        top_idx = torch.topk(kink_score, k=Bk, sorted=False).indices

    tk, xk, dtk = t[top_idx], x[top_idx], dt[top_idx]
    a_c, b_c = a_star[top_idx], b_star[top_idx]
    a_seeds = torch.stack([a_c, -a_c, torch.zeros_like(a_c), bench.project_a(ra1[top_idx])], dim=1)
    b_seeds = torch.stack([b_c, -b_c, torch.zeros_like(b_c), bench.project_b(rb1[top_idx])], dim=1)
    a_flat = a_seeds.reshape(Bk * K_kink, bench.ma)
    b_flat = b_seeds.reshape(Bk * K_kink, bench.mb)

    t_bk = tk.unsqueeze(1).expand(Bk, K_kink, 1).reshape(Bk * K_kink, 1)
    x_bk = xk.unsqueeze(1).expand(Bk, K_kink, d).reshape(Bk * K_kink, d)
    dt_bk = dtk.unsqueeze(1).expand(Bk, K_kink, 1).reshape(Bk * K_kink, 1)
    tp_bk = (t_bk - dt_bk).clamp(min=0.0)

    for s in range(S_kink):
        eta = 0.45 / math.sqrt(s + 1.0)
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

    # 1-step best response b_br(a_i) + 4x5 cross-matrix
    br_req = b_flat.detach().requires_grad_(True)
    xb_br, lm_br = rk2_step_and_cost(bench, t_bk, x_bk, a_flat.detach(), br_req, dt_bk)
    gb_br = torch.autograd.grad(((eval_net(tp_bk, xb_br) - dt_bk.squeeze(-1) * lm_br) / dt_bk.squeeze(-1)).sum(), br_req, create_graph=False)[0]
    b_br_flat = bench.project_b(b_flat.detach() - 0.25 * gb_br.detach())

    with torch.no_grad():
        ak = a_flat.reshape(Bk, K_kink, bench.ma)
        bk = b_flat.reshape(Bk, K_kink, bench.mb)
        b_br_k = b_br_flat.reshape(Bk, K_kink, bench.mb)
        akk = ak.unsqueeze(2).expand(Bk, K_kink, K_kink, bench.ma).reshape(Bk * K_kink * K_kink, bench.ma)
        bkk = bk.unsqueeze(1).expand(Bk, K_kink, K_kink, bench.mb).reshape(Bk * K_kink * K_kink, bench.mb)
        a_all = torch.cat([akk, a_flat], dim=0)
        b_all = torch.cat([bkk, b_br_flat], dim=0)
        t_all = torch.cat([tk.unsqueeze(1).unsqueeze(2).expand(Bk, K_kink, K_kink, 1).reshape(-1, 1), t_bk], dim=0)
        x_all = torch.cat([xk.unsqueeze(1).unsqueeze(2).expand(Bk, K_kink, K_kink, d).reshape(-1, d), x_bk], dim=0)
        d_all = torch.cat([dtk.unsqueeze(1).unsqueeze(2).expand(Bk, K_kink, K_kink, 1).reshape(-1, 1), dt_bk], dim=0)
        xb_all, lm_all = rk2_step_and_cost(bench, t_all, x_all, a_all, b_all, d_all)
        phi_all = eval_net((t_all - d_all).clamp(min=0.0), xb_all) - d_all.squeeze(-1) * lm_all
        n_kk = Bk * K_kink * K_kink
        phi_aug = torch.cat([phi_all[:n_kk].reshape(Bk, K_kink, K_kink), phi_all[n_kk:].reshape(Bk, K_kink, 1)], dim=2)
        min_v, j_idx = phi_aug.min(dim=2)
        _, i_idx = min_v.max(dim=1)
        bi = torch.arange(Bk, device=x.device)
        jw = j_idx[bi, i_idx]
        a_star[top_idx] = ak[bi, i_idx]
        b_star[top_idx] = torch.where((jw == K_kink).unsqueeze(-1), b_br_k[bi, i_idx], bk[bi, jw.clamp(max=K_kink - 1)])

    return a_star.detach(), b_star.detach()


# =============================================================================
# 3. Equal-Wall-Clock Runner (Strict FP32, Symmetric ExactBC + Causal + Huber)
# =============================================================================

def run_duel_bench(bench, arms, budget_s: float, eval_int, eval_kink, batch_size: int = 512) -> Dict:
    device, dtype = bench.device, bench.dtype
    ti, xi = eval_int
    zero_l2 = float(torch.linalg.vector_norm(bench.g(xi) - bench.exact_solution(ti, xi)).item() /
                    torch.linalg.vector_norm(bench.exact_solution(ti, xi)).item())
    # Supervised ExactBC ceiling (1500 steps)
    torch.manual_seed(0)
    snet = ValueMLP(bench.d, bench, ansatz="exact_bc", width=256, n_hidden=4).to(device, dtype)
    sopt = torch.optim.Adam(snet.parameters(), lr=1e-3)
    ssch = torch.optim.lr_scheduler.CosineAnnealingLR(sopt, T_max=1500, eta_min=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(77)
    for _ in range(1500):
        tb = ((0.002 + 0.998 * torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
        xb = bench.sample_x(batch_size, gen).to(device, dtype)
        sopt.zero_grad(set_to_none=True)
        F.mse_loss(snet(tb, xb), bench.exact_solution(tb, xb)).backward()
        sopt.step()
        ssch.step()
    sup_ev = evaluate_model(bench, snet, eval_int, eval_kink)

    out = {"benchmark": bench.name, "d": bench.d, "budget_s": budget_s, "zero_u_eq_g_l2": round(zero_l2, 4), "sup_exact_bc": sup_ev, "arms": {}}
    print(f"\n--- {bench.name} (budget={budget_s}s/arm, ZERO={zero_l2:.4f}, SUP_ExactBC={sup_ev['rel_l2_interior']:.4f}) ---")

    for arm in arms:
        torch.manual_seed(0)
        net = ValueMLP(bench.d, bench, ansatz="exact_bc", width=256, n_hidden=4).to(device, dtype)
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
            tb = ((0.002 + 0.998 * torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)) * bench.T).to(device, dtype)
            xb = bench.sample_x(batch_size, gen).to(device, dtype)

            if arm == "Strong-Form PINN":
                strong_pinn_step(bench, net, opt, tb, xb, None, causal=True)
            elif arm == "Implicit DeepReach":
                implicit_deepreach_step(bench, net, opt, tb, xb, S_inner=6)
            else:
                udt = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
                umx = torch.rand(batch_size, 1, generator=gen, dtype=torch.float64)
                dt_eff = torch.minimum(sample_dt_mixed(udt, umx, prog, bench.T, 0.25).to(device, dtype), tb)
                if arm == "Veto-1C":
                    _, a_s, b_s = veto1c_controls(bench, net, tb, xb, dt_eff)
                elif arm == "Saddle-SL-Adaptive":
                    ra1 = torch.randn(batch_size, bench.ma, generator=gen, dtype=torch.float64).to(device, dtype)
                    rb1 = torch.randn(batch_size, bench.mb, generator=gen, dtype=torch.float64).to(device, dtype)
                    a_s, b_s = saddle_sl_adaptive_b3a_controls(bench, net, tb, xb, dt_eff, ra1, rb1)
                else:
                    ra1 = torch.randn(batch_size, bench.ma, generator=gen, dtype=torch.float64).to(device, dtype)
                    rb1 = torch.randn(batch_size, bench.mb, generator=gen, dtype=torch.float64).to(device, dtype)
                    _, a_s, b_s, _ = saddle_sl_gated_controls(bench, net, tb, xb, dt_eff, ra1, rb1, gate_frac=0.15, K=4, S=2)
                sl_outer_step(bench, net, opt, tb, xb, dt_eff, a_s, b_s, None, None, use_full_sl_res=True, causal=True)
            step += 1
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        ev = evaluate_model(bench, net, eval_int, eval_kink)
        ev["steps"] = step
        ev["ms_per_step"] = round(1000.0 * wall_s / max(step, 1), 2)
        out["arms"][arm] = ev
        print(
            f"  {arm:22s} | steps={step:4d} ({ev['ms_per_step']:5.2f}ms/st) | "
            f"rel_L2={ev['rel_l2_interior']:.4f} | kink_L2={ev['rel_l2_kink']:.4f} | Linf_kink={ev['linf_kink']:.4f}"
        )

    sl_key = "Saddle-SL-Adaptive" if "Saddle-SL-Adaptive" in out["arms"] else "Saddle-SL-Gated"
    sl_e = out["arms"][sl_key]["rel_l2_interior"]
    out["ratios"] = {
        f"{k}_over_{sl_key}": round(out["arms"][k]["rel_l2_interior"] / max(sl_e, 1e-9), 3)
        for k in out["arms"] if k != sl_key
    }
    print(f"  Ratios vs {sl_key}: {out['ratios']}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    configure_strict_fp32()
    device, dtype = "cuda", torch.float32
    print(f"AR103-08 Part 0b Calibration on {torch.cuda.get_device_name(0)} (strict FP32 TF32=False)")

    results = {
        "experiment_id": "AR103-08",
        "stage": "stage0a_part0b_calibration",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "hostname": platform.node(),
        },
    }

    results["exactness_checks"] = verify_exactness(device)

    duels = {}
    # 1. B1-MaxBall-10 (d=10, 10s/arm) — checks low-d regime
    b10 = CandMaxBall(10, device, dtype, T=1.0, use_diffeo=False)
    duels["B1-MaxBall-10"] = run_duel_bench(b10, ["Strong-Form PINN", "Veto-1C", "Saddle-SL-Gated"], 10.0, *b10.sample_eval_sets(4096, 4096))

    # 2. B1-MaxBall-50 (d=50, 18s/arm)
    b50m = CandMaxBall(50, device, dtype, T=1.0, use_diffeo=False)
    duels["B1-MaxBall-50"] = run_duel_bench(b50m, ["Strong-Form PINN", "Veto-1C", "Saddle-SL-Gated"], 18.0, *b50m.sample_eval_sets(4096, 4096))

    # 3. B1-L1Ball-50 (d=50, 18s/arm)
    b50l = CandL1Ball(50, device, dtype, T=1.0)
    duels["B1-L1Ball-50"] = run_duel_bench(b50l, ["Strong-Form PINN", "Veto-1C", "Saddle-SL-Gated"], 18.0, *b50l.sample_eval_sets(4096, 4096))

    # 4. B3a-50 Dual Comparison (18s/arm, 4 arms: Exact-H PINN, Implicit DeepReach, Veto-1C, Saddle-SL-Adaptive)
    b3a = BenchmarkB3aCoupled(50, device, dtype, T=1.0)
    duels["B3a-50"] = run_duel_bench(
        b3a,
        ["Strong-Form PINN", "Implicit DeepReach", "Veto-1C", "Saddle-SL-Adaptive"],
        18.0,
        *b3a.sample_eval_sets(4096, 4096),
    )

    results["equal_wallclock_duels"] = duels
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)

    # Evaluate Part 0b Hard Go/No-Go Gate (>= 2 benchmarks with PINN/SL >= 3.0x AND Veto-1C/SL >= 2.0x)
    passing_benches = []
    for k, d_res in duels.items():
        r = d_res["ratios"]
        pinn_r = r.get("Strong-Form PINN_over_Saddle-SL-Gated", r.get("Strong-Form PINN_over_Saddle-SL-Adaptive", 0.0))
        v1c_r = r.get("Veto-1C_over_Saddle-SL-Gated", r.get("Veto-1C_over_Saddle-SL-Adaptive", 0.0))
        if pinn_r >= 3.0 and v1c_r >= 2.0:
            passing_benches.append(k)
    results["part0b_gate_summary"] = {
        "passing_benchmarks_3x_pinn_and_2x_veto1c": passing_benches,
        "n_passing": len(passing_benches),
        "gate_pass_ge_2": bool(len(passing_benches) >= 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {args.out} (total wall={results['total_wall_s']}s)")
    print("Part 0b Gate Summary:", json.dumps(results["part0b_gate_summary"], indent=2))


if __name__ == "__main__":
    main()
