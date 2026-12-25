#!/usr/bin/env python3
"""20-second same-GPU microbenchmark testing fused/compiled Suite 1 per-state GE-MAC wall-clock ratio (target <= 2.0x)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from gemac_core import enforce_fp32_no_tf32, qp_kkt_residual
from stage0a_part_b_mujoco import (
    Actor,
    MultiHeadAdversary,
    TwinCritic,
    compute_batched_action_grads,
    q_space_lookahead_regime1_ood,
    soft_update,
)
from tier1_harness import atomic_write_json_no_bom, enforce_strict_fp32


def solve_qp_fista_clean(M_tilde: torch.Tensor, b_tilde: torch.Tensor, n_iters: int = 15) -> torch.Tensor:
    B, N, _ = M_tilde.shape
    L = torch.linalg.matrix_norm(M_tilde, ord="fro", dim=(-2, -1)).clamp(min=1e-8)
    step = (1.0 / L).view(B, 1)
    ind = torch.arange(1, N + 1, device=M_tilde.device, dtype=M_tilde.dtype)
    # Scale-invariant softmax warm start
    w = torch.softmax(-b_tilde, dim=-1)
    y = w
    t = torch.ones((B, 1), device=M_tilde.device, dtype=M_tilde.dtype)
    for _ in range(n_iters):
        grad = torch.bmm(M_tilde, y.unsqueeze(-1)).squeeze(-1) + b_tilde
        v = y - step * grad
        u, _ = torch.sort(v, dim=-1, descending=True)
        cssv = torch.cumsum(u, dim=-1) - 1.0
        cond = (u - cssv / ind) > 0
        rho = cond.to(torch.int64).sum(dim=-1, keepdim=True).clamp(min=1)
        theta = cssv.gather(-1, rho - 1) / rho.to(v.dtype)
        w_next = torch.clamp(v - theta, min=0.0)
        w_next = w_next / w_next.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        diff_ww = w_next - w
        restart = ((y - w_next) * diff_ww).sum(dim=-1, keepdim=True) > 0.0
        t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
        beta = torch.where(restart, torch.zeros_like(t), (t - 1.0) / t_next)
        t = torch.where(restart, torch.ones_like(t), t_next)
        y = w_next + beta * diff_ww
        w = w_next
    return w


def gemac_per_state_core(grads: torch.Tensor, q_vals: torch.Tensor, rho_tr: float = 0.5, n_iters: int = 15) -> torch.Tensor:
    M = torch.bmm(grads, grads.transpose(1, 2))
    diag_M = torch.diagonal(M, dim1=-2, dim2=-1).clamp(min=0.0)
    g_bar = torch.sqrt(diag_M.mean(dim=-1).clamp(min=0.0)) + 1e-10
    M_tilde = M / (g_bar.view(-1, 1, 1) ** 2)
    delta = (q_vals - q_vals.min(dim=-1, keepdim=True).values).clamp(min=0.0)
    b_tilde = delta / (rho_tr * g_bar.view(-1, 1))
    w = solve_qp_fista_clean(M_tilde, b_tilde, n_iters=n_iters)
    return torch.bmm(w.unsqueeze(1), grads).squeeze(1)


def main() -> None:
    enforce_strict_fp32(seed=101, deterministic=True)
    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    B, N, d_s, d_a, d_w = 256, 5, 17, 6, 4
    s = torch.randn((B, d_s), device=device)
    a = torch.tanh(torch.randn((B, d_a), device=device))
    w_tr = torch.tanh(torch.randn((B, d_w), device=device))
    sigma_w = w_tr.std(dim=0).clamp(min=0.05)
    r = torch.randn((B,), device=device)
    s2 = torch.randn((B, d_s), device=device)
    done = torch.zeros((B,), device=device)

    compiled_qp_fn = torch.compile(gemac_per_state_core)

    # Verify accuracy & scale invariance of compiled_qp_fn (n_iters=15)
    g_test = torch.randn((B, N, d_a), device=device) * torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5], device=device).view(1, N, 1)
    q_test = torch.randn((B, N), device=device) * 2.0
    d1 = compiled_qp_fn(g_test, q_test)
    d001 = compiled_qp_fn(g_test * 0.01, q_test * 0.01) / 0.01
    d100 = compiled_qp_fn(g_test * 100.0, q_test * 100.0) / 100.0
    scale_rel_err = max(
        float(((d001 - d1).abs() / (d1.abs().max() + 1e-8)).max().item()),
        float(((d100 - d1).abs() / (d1.abs().max() + 1e-8)).max().item()),
    )

    # Also test KKT residual at n_iters=15
    M_t = torch.bmm(g_test, g_test.transpose(1, 2))
    g_b = torch.sqrt(torch.diagonal(M_t, dim1=-2, dim2=-1).mean(dim=-1)) + 1e-10
    M_n = M_t / (g_b.view(-1, 1, 1) ** 2)
    b_n = (q_test - q_test.min(dim=-1, keepdim=True).values) / (0.5 * g_b.view(-1, 1))
    w15 = solve_qp_fista_clean(M_n, b_n, n_iters=15)
    kkt15 = float(qp_kkt_residual(M_n, b_n, w15).max().item())

    # Benchmark Suite 1 full update step (500 timed steps after 50 warmup)
    results = {}
    for arm_name, mode in [
        ("m2td3_relu_q1", "relu_q1"),
        ("m2td3_silu_qbar", "silu_qbar"),
        ("veto1h_eg_ood_silu", "veto1h_eg"),
        ("gemac_eg_ood_compiled_15", "gemac_compiled"),
        ("gemac_eg_ood_cpu_qp_15", "gemac_cpu_qp"),
    ]:
        act_name = "relu" if mode == "relu_q1" else "silu"
        actor = Actor(d_s, d_a, 256, act_name).to(device)
        actor_t = Actor(d_s, d_a, 256, act_name).to(device)
        critic = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
        critic_t = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
        adv = MultiHeadAdversary(d_s, d_w, N, 256, act_name).to(device)
        adv_t = MultiHeadAdversary(d_s, d_w, N, 256, act_name).to(device)
        opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
        opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
        opt_adv = torch.optim.Adam(adv.parameters(), lr=1e-4)

        def step_fn(i: int) -> None:
            with torch.no_grad():
                a2 = (actor_t(s2) + (torch.randn_like(a) * 0.2).clamp(-0.5, 0.5)).clamp(-1.0, 1.0)
                w2_all = adv_t.forward_all(s2)
                s2_r = s2.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                a2_r = a2.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                q2_b = critic_t.q_mean(s2_r, a2_r, w2_all.reshape(B * N, d_w)).view(B, N)
                k_st = torch.argmin(q2_b, dim=-1)
                tq1, tq2 = critic_t(s2, a2, w2_all[torch.arange(B, device=device), k_st])
                target_q = r + 0.99 * (1.0 - done) * torch.minimum(tq1, tq2)
            q1, q2 = critic(s, a, w_tr)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            opt_c.zero_grad(set_to_none=True)
            c_loss.backward()
            opt_c.step()

            if i % 2 == 0:
                a_pi = actor(s)
                w_cur = adv.forward_all(s).detach()
                if mode in ("relu_q1", "silu_qbar"):
                    with torch.no_grad():
                        s_r = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        q1v, q2v = critic(s_r, a_r, w_cur.reshape(B * N, d_w))
                        qb = (q1v if mode == "relu_q1" else 0.5 * (q1v + q2v)).view(B, N)
                        k_st = torch.argmin(qb, dim=-1)
                    w_sel = w_cur[torch.arange(B, device=device), k_st]
                    q1s, q2s = critic(s, a_pi, w_sel)
                    a_loss = -(q1s if mode == "relu_q1" else 0.5 * (q1s + q2s)).mean()
                elif mode == "veto1h_eg":
                    w_ev = q_space_lookahead_regime1_ood(critic, s, a_pi.detach(), w_cur, sigma_w)
                    q_bn, g_bn = compute_batched_action_grads(critic, s, a_pi.detach(), w_ev)
                    norms = torch.linalg.norm(g_bn, dim=-1).clamp(min=1e-8)
                    g_bar = torch.sqrt((norms ** 2).mean(dim=-1, keepdim=True)) + 1e-10
                    delta = (q_bn - q_bn.min(dim=-1, keepdim=True).values).clamp(min=0.0)
                    p = torch.softmax(-delta / (0.5 * g_bar), dim=-1)
                    d_dir = torch.einsum("bn,bnd->bd", p / norms, g_bn)
                    a_loss = -(d_dir.detach() * a_pi).sum(dim=-1).mean()
                elif mode == "gemac_compiled":
                    w_ev = q_space_lookahead_regime1_ood(critic, s, a_pi.detach(), w_cur, sigma_w)
                    q_bn, g_bn = compute_batched_action_grads(critic, s, a_pi.detach(), w_ev)
                    d_dir = compiled_qp_fn(g_bn, q_bn)
                    a_loss = -(d_dir.detach() * a_pi).sum(dim=-1).mean()
                else:
                    w_ev = q_space_lookahead_regime1_ood(critic, s, a_pi.detach(), w_cur, sigma_w)
                    q_bn, g_bn = compute_batched_action_grads(critic, s, a_pi.detach(), w_ev)
                    d_dir = gemac_per_state_core(g_bn.cpu(), q_bn.cpu(), rho_tr=0.5, n_iters=15).to(device)
                    a_loss = -(d_dir.detach() * a_pi).sum(dim=-1).mean()

                opt_a.zero_grad(set_to_none=True)
                a_loss.backward()
                opt_a.step()

                w_all = adv.forward_all(s)
                s_r = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                q_adv = critic.q_adv_ood(s_r, a_r, w_all.reshape(B * N, d_w)).view(B, N).mean()
                dists = torch.cdist(w_all, w_all).pow(2)
                adv_loss = q_adv + 0.05 * torch.exp(-dists / 0.5).mean()
                opt_adv.zero_grad(set_to_none=True)
                adv_loss.backward()
                opt_adv.step()
                soft_update(actor_t, actor)
                soft_update(critic_t, critic)
                soft_update(adv_t, adv)

        for i in range(50):
            step_fn(i)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(500):
            step_fn(i)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        results[arm_name] = {"ms_per_update": round(1000.0 * dt / 500, 4), "updates_per_sec": round(500 / dt, 1)}

    base_silu = results["m2td3_silu_qbar"]["ms_per_update"]
    base_relu = results["m2td3_relu_q1"]["ms_per_update"]
    for k in results:
        results[k]["ratio_vs_silu"] = round(results[k]["ms_per_update"] / base_silu, 4)
        results[k]["ratio_vs_relu"] = round(results[k]["ms_per_update"] / base_relu, 4)

    payload = {
        "scale_rel_err_compiled_15": scale_rel_err,
        "kkt_max_15": kkt15,
        "suite1_wallclock_fused": results,
    }
    out_p = Path(__file__).resolve().parent / "stage0a_suite1_wallclock_fused.json"
    atomic_write_json_no_bom(out_p, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
