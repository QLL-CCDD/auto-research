#!/usr/bin/env python3
"""
AR102-03 GE-MAC Stage-0a Part B (v2 — Incorporating All 4 External-Review Surgical Fixes):
Runs on a single physical GPU in strict torch.float32 (allow_tf32=False):
  1. Hard Guards: assert_zero_t0_leakage(atol=1e-6) & 5-key assert_arm_parity
  2. Exact Same-GPU Wall-Clock Microbenchmark (500 timed steps after 50 warmup, policy_freq=2):
     - Suite 2 (HalfCheetah-3): M2TD3(ReLU+Q1), M2TD3(SiLU+Qbar), Veto-1h, Veto-1h+EG,
       GE-MAC(Action-Space), GE-MAC(Param-Adam Fix#2 + OOD-Guarded EG Fix#3)
     - Suite 1 (Walker2d-Adv): M2TD3(ReLU+Q1), M2TD3(SiLU+Qbar), Veto-1h, Veto-1h+EG,
       GE-MAC(OOD-Guarded EG Fix#3)
     Hard abort if GE-MAC > 2.0x M2TD3.
  3. 200k-step Real MuJoCo Diagnostics (seed=101):
     - HalfCheetah-3 (Suite 2):
       (a) M2TD3 (SiLU + Qbar) with upgraded 500-batch microscope:
           * Action-space >=2 and >=3 clustered conflict + Veto-1h failure rate
           * EXACT Adam-Preconditioned Parameter-Space conflict (M^{param}_{kj} = gamma_k^T P_Adam gamma_j)
             measuring actual Adam-step descent failure of Hard-Min, Boltzmann, Veto-1h (action & param),
             Unpreconditioned Action-Space GE-MAC, vs Fix#2 Param-Adam GE-MAC!
       (b) Original M2TD3 (ReLU + Q1) calibration anchor (Fix #1)
       (c) Veto-1i (2-line DR + CVaR-0.2 over replay omega, zero adversary, Fix #1)
     - Walker2d-Adv (Suite 1):
       (a) M2TD3 (SiLU + Qbar) with upgraded 500-batch microscope (per-state >=2 / >=3 conflict,
           Veto-1h failure rate, Adam param-space conflict, AND Q_min vs MC return pessimism ratio Fix #3!)
       (b) Original M2TD3 (ReLU + Q1) calibration anchor (Fix #1)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gemac_core import (
    aggregate_direction,
    compute_gemac_weights_from_adam_gram,
    compute_gemac_weights_from_gram,
    enforce_fp32_no_tf32,
    extract_adam_preconditioner_flat,
)
from mujoco_robust_envs import HalfCheetah3Env, Walker2dAdvEnv
from tier1_harness import (
    assert_arm_parity,
    assert_zero_t0_leakage,
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)


def make_activation(act_name: str) -> nn.Module:
    if act_name == "silu":
        return nn.SiLU()
    elif act_name == "relu":
        return nn.ReLU()
    raise ValueError(f"Unknown activation: {act_name}")


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, act_name: str = "silu") -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            make_activation(act_name),
            nn.Linear(hidden, hidden),
            make_activation(act_name),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, omega_dim: int, hidden: int = 256, act_name: str = "silu") -> None:
        super().__init__()
        in_dim = obs_dim + act_dim + omega_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden),
            make_activation(act_name),
            nn.Linear(hidden, hidden),
            make_activation(act_name),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden),
            make_activation(act_name),
            nn.Linear(hidden, hidden),
            make_activation(act_name),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a, w], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_mean(self, s: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(s, a, w)
        return 0.5 * (q1 + q2)

    def q_adv_ood(self, s: torch.Tensor, a: torch.Tensor, w: torch.Tensor, beta_ood: float = 0.75) -> torch.Tensor:
        """Fix #3: OOD-penalized adversary objective Q_adv = Q_bar + beta_ood * |Q1 - Q2|."""
        q1, q2 = self.forward(s, a, w)
        return 0.5 * (q1 + q2) + float(beta_ood) * torch.abs(q1 - q2)


class MultiHeadAdversary(nn.Module):
    def __init__(self, obs_dim: int, omega_dim: int, n_modes: int = 5, hidden: int = 256, act_name: str = "silu") -> None:
        super().__init__()
        self.n_modes = n_modes
        self.omega_dim = omega_dim
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim, hidden),
                make_activation(act_name),
                nn.Linear(hidden, hidden),
                make_activation(act_name),
                nn.Linear(hidden, omega_dim),
                nn.Tanh(),
            )
            for _ in range(n_modes)
        ])

    def forward_all(self, s: torch.Tensor) -> torch.Tensor:
        return torch.stack([h(s) for h in self.heads], dim=1)

    def forward_one(self, s: torch.Tensor, k: int) -> torch.Tensor:
        return self.heads[k](s)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, omega_dim: int) -> None:
        self.capacity = int(capacity)
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros((capacity, act_dim), dtype=np.float32)
        self.w = np.zeros((capacity, omega_dim), dtype=np.float32)
        self.r = np.zeros((capacity,), dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, w: np.ndarray, r: float, s2: np.ndarray, d: bool) -> None:
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.w[self.ptr] = w
        self.r[self.ptr] = r
        self.s2[self.ptr] = s2
        self.d[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.s[idx]).to(device),
            torch.from_numpy(self.a[idx]).to(device),
            torch.from_numpy(self.w[idx]).to(device),
            torch.from_numpy(self.r[idx]).to(device),
            torch.from_numpy(self.s2[idx]).to(device),
            torch.from_numpy(self.d[idx]).to(device),
        )


def soft_update(target: nn.Module, source: nn.Module, tau: float = 0.005) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def q_space_lookahead_regime1_ood(
    critic: TwinCritic,
    s: torch.Tensor,
    a_det: torch.Tensor,
    omega_init: torch.Tensor,
    sigma_w: torch.Tensor,
    eta_w: float = 0.15,
    beta_ood: float = 0.75,
) -> torch.Tensor:
    """Fix #3: OOD-penalized Q_adv + local trust-radius clipping ||w+ - w||_inf <= min(eta_w, 0.5*sigma_w)."""
    B, N, d_w = omega_init.shape
    s_rep = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
    a_rep = a_det.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
    w_var = omega_init.detach().reshape(B * N, d_w).requires_grad_(True)

    q0_adv = critic.q_adv_ood(s_rep, a_rep, w_var, beta_ood=beta_ood)
    gw = torch.autograd.grad(q0_adv.sum(), w_var, create_graph=False)[0]

    with torch.no_grad():
        q0_bn = q0_adv.view(B, N)
        gw_bn = gw.view(B, N, d_w)
        gw_rms = torch.sqrt((gw_bn * gw_bn).sum(dim=-1).mean(dim=-1, keepdim=True).clamp(min=0.0)) + 1e-10
        delta_lim = torch.minimum(torch.full_like(sigma_w, float(eta_w)), 0.5 * sigma_w).view(1, 1, d_w)
        w_plus = omega_init.detach().clone()
        accepted = torch.zeros((B, N), dtype=torch.bool, device=s.device)
        cur_eta = eta_w
        for _ in range(3):
            raw_step = (cur_eta / gw_rms.unsqueeze(-1)) * gw_bn
            clipped_step = torch.clamp(raw_step, -delta_lim, delta_lim)
            cand = torch.clamp(omega_init.detach() - clipped_step, -1.0, 1.0)
            q_cand = critic.q_adv_ood(s_rep, a_rep, cand.reshape(B * N, d_w), beta_ood=beta_ood).view(B, N)
            improved = (q_cand <= q0_bn + 1e-7) & (~accepted)
            w_plus = torch.where(improved.unsqueeze(-1), cand, w_plus)
            accepted = accepted | improved
            if accepted.all():
                break
            cur_eta *= 0.5
    return w_plus.detach()


def q_space_lookahead_regime2_ood(
    critic: TwinCritic,
    s: torch.Tensor,
    a_det: torch.Tensor,
    particles: torch.Tensor,
    sigma_w: torch.Tensor,
    eta_w: float = 0.15,
    beta_ood: float = 0.75,
) -> torch.Tensor:
    """Fix #3: OOD-penalized Q_adv + local trust-radius clipping for Suite 2 static particles."""
    B = s.shape[0]
    N, d_w = particles.shape
    s_rep = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
    a_rep = a_det.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
    p_var = particles.detach().clone().requires_grad_(True)
    w_rep = p_var.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)

    q0_adv_mean = critic.q_adv_ood(s_rep, a_rep, w_rep, beta_ood=beta_ood).view(B, N).mean(dim=0)
    gp = torch.autograd.grad(q0_adv_mean.sum(), p_var, create_graph=False)[0]

    with torch.no_grad():
        gp_rms = torch.sqrt((gp * gp).sum(dim=-1).mean().clamp(min=0.0)) + 1e-10
        delta_lim = torch.minimum(torch.full_like(sigma_w, float(eta_w)), 0.5 * sigma_w).view(1, d_w)
        p_plus = particles.detach().clone()
        accepted = torch.zeros(N, dtype=torch.bool, device=s.device)
        cur_eta = eta_w
        for _ in range(3):
            raw_step = (cur_eta / gp_rms) * gp
            clipped_step = torch.clamp(raw_step, -delta_lim, delta_lim)
            cand = torch.clamp(particles.detach() - clipped_step, -1.0, 1.0)
            cand_rep = cand.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)
            q_cand_mean = critic.q_adv_ood(s_rep, a_rep, cand_rep, beta_ood=beta_ood).view(B, N).mean(dim=0)
            improved = (q_cand_mean <= q0_adv_mean + 1e-7) & (~accepted)
            p_plus = torch.where(improved.unsqueeze(-1), cand, p_plus)
            accepted = accepted | improved
            if accepted.all():
                break
            cur_eta *= 0.5
    return p_plus.detach()


def compute_batched_action_grads(
    critic: TwinCritic, s: torch.Tensor, a_det: torch.Tensor, omegas_bn: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, d_w = omegas_bn.shape
    d_a = a_det.shape[-1]
    s_rep = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
    a_var = a_det.detach().unsqueeze(1).expand(B, N, d_a).reshape(B * N, d_a).clone().requires_grad_(True)
    w_rep = omegas_bn.detach().reshape(B * N, d_w)
    q_flat = critic.q_mean(s_rep, a_var, w_rep)
    g_flat = torch.autograd.grad(q_flat.sum(), a_var, create_graph=False)[0]
    return q_flat.detach().view(B, N), g_flat.detach().view(B, N, d_a)


def compute_actor_param_grads_from_action_grads(
    actor: Actor, s: torch.Tensor, g_bn: torch.Tensor
) -> tuple[torch.Tensor, list[torch.nn.Parameter]]:
    """Fix #2: Exact parameter-space gradients gamma_k = nabla_theta (1/B sum_i Q_bar(s_i, mu(s_i), w_k))
    via ONE actor forward + N fast actor-only backward passes (<0.3 ms for 71k-param MLP).
    Returns Gamma of shape (N, P_total) and parameter list.
    """
    params = [p for p in actor.parameters() if p.requires_grad]
    a_pi = actor(s)  # (B, d_a)
    N = g_bn.shape[1]
    rows = []
    for k in range(N):
        surr_k = (g_bn[:, k, :].detach() * a_pi).sum(dim=-1).mean()
        grads_k = torch.autograd.grad(surr_k, params, retain_graph=(k < N - 1))
        rows.append(torch.cat([gk.reshape(-1) for gk in grads_k], dim=0))
    return torch.stack(rows, dim=0), params  # (N, P)


def run_wallclock_microbenchmark(device: torch.device) -> dict[str, Any]:
    """Same-GPU wall-clock microbenchmark (500 timed steps after 50 warmup, policy_freq=2).
    Includes M2TD3(ReLU+Q1), M2TD3(SiLU+Qbar), Veto-1h, Veto-1h+EG, GE-MAC(Param-Adam Fix#2 + OOD-EG Fix#3).
    """
    B, N, n_warmup, n_timed = 256, 5, 50, 500
    out: dict[str, Any] = {}

    arms_suite2 = [
        ("m2td3_relu_q1", "relu", "hard_min_q1", False),
        ("m2td3_silu_qbar", "silu", "hard_min", False),
        ("veto1h_silu", "silu", "veto1h", False),
        ("veto1h_eg_ood_silu", "silu", "veto1h", True),
        ("gemac_action_eg_ood", "silu", "gemac_action", True),
        ("gemac_param_adam_eg_ood", "silu", "gemac_param_adam", True),
    ]
    arms_suite1 = [
        ("m2td3_relu_q1", "relu", "hard_min_q1", False),
        ("m2td3_silu_qbar", "silu", "hard_min", False),
        ("veto1h_silu", "silu", "veto1h", False),
        ("veto1h_eg_ood_silu", "silu", "veto1h", True),
        ("gemac_eg_ood_silu", "silu", "gemac", True),
    ]

    for regime_name, d_s, d_a, d_w, arm_list in [
        ("suite2_halfcheetah3", 17, 6, 3, arms_suite2),
        ("suite1_walker2d_adv", 17, 6, 4, arms_suite1),
    ]:
        s = torch.randn((B, d_s), device=device)
        a = torch.tanh(torch.randn((B, d_a), device=device))
        w_tr = torch.tanh(torch.randn((B, d_w), device=device))
        sigma_w = w_tr.std(dim=0).clamp(min=0.05)
        r = torch.randn((B,), device=device)
        s2 = torch.randn((B, d_s), device=device)
        done = torch.zeros((B,), device=device)

        regime_res = {}
        for arm_name, act_name, agg_m, use_eg in arm_list:
            actor = Actor(d_s, d_a, 256, act_name).to(device)
            actor_t = Actor(d_s, d_a, 256, act_name).to(device)
            critic = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
            critic_t = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
            opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
            opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)

            if regime_name.startswith("suite1"):
                adv = MultiHeadAdversary(d_s, d_w, N, 256, act_name).to(device)
                adv_t = MultiHeadAdversary(d_s, d_w, N, 256, act_name).to(device)
                opt_adv = torch.optim.Adam(adv.parameters(), lr=1e-4)
                particles = None
            else:
                adv = adv_t = opt_adv = None
                particles = torch.linspace(-0.8, 0.8, N, device=device).unsqueeze(-1).repeat(1, d_w)

            def one_update(step_i: int) -> None:
                with torch.no_grad():
                    a2 = (actor_t(s2) + (torch.randn_like(a) * 0.2).clamp(-0.5, 0.5)).clamp(-1.0, 1.0)
                    if regime_name.startswith("suite1"):
                        w2_all = adv_t.forward_all(s2)
                        s2_r = s2.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        a2_r = a2.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        q2_b = critic_t.q_mean(s2_r, a2_r, w2_all.reshape(B * N, d_w)).view(B, N)
                        k_st = torch.argmin(q2_b, dim=-1)
                        tq1, tq2 = critic_t(s2, a2, w2_all[torch.arange(B, device=device), k_st])
                    else:
                        tq1, tq2 = critic_t(s2, a2, w_tr)
                    target_q = r + 0.99 * (1.0 - done) * torch.minimum(tq1, tq2)

                q1, q2 = critic(s, a, w_tr)
                c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                opt_c.zero_grad(set_to_none=True)
                c_loss.backward()
                opt_c.step()

                if step_i % 2 == 0:
                    if regime_name.startswith("suite1"):
                        a_pi = actor(s)
                        w_cur = adv.forward_all(s).detach()
                        w_ev = q_space_lookahead_regime1_ood(critic, s, a_pi.detach(), w_cur, sigma_w) if use_eg else w_cur
                        if agg_m in ("hard_min", "hard_min_q1"):
                            with torch.no_grad():
                                s_r = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                                a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                                q1v, q2v = critic(s_r, a_r, w_ev.reshape(B * N, d_w))
                                qb = (q1v if agg_m == "hard_min_q1" else 0.5 * (q1v + q2v)).view(B, N)
                                k_st = torch.argmin(qb, dim=-1)
                            w_sel = w_ev[torch.arange(B, device=device), k_st]
                            q1s, q2s = critic(s, a_pi, w_sel)
                            a_loss = -(q1s if agg_m == "hard_min_q1" else 0.5 * (q1s + q2s)).mean()
                        else:
                            q_bn, g_bn = compute_batched_action_grads(critic, s, a_pi.detach(), w_ev)
                            d_dir, _ = aggregate_direction(g_bn, q_bn, method=agg_m, rho_tr=0.5, qp_iters=20)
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
                        soft_update(adv_t, adv)
                    else:
                        a_det = actor(s).detach()
                        p_ev = q_space_lookahead_regime2_ood(critic, s, a_det, particles, sigma_w) if use_eg else particles
                        w_bn = p_ev.unsqueeze(0).expand(B, N, d_w)
                        if agg_m in ("hard_min", "hard_min_q1"):
                            a_pi = actor(s)
                            with torch.no_grad():
                                s_r = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                                a_r = a_det.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                                q1v, q2v = critic(s_r, a_r, w_bn.reshape(B * N, d_w))
                                qb = (q1v if agg_m == "hard_min_q1" else 0.5 * (q1v + q2v)).view(B, N).mean(dim=0)
                                k_st = int(torch.argmin(qb).item())
                            w_sel = p_ev[k_st].unsqueeze(0).expand(B, d_w)
                            q1s, q2s = critic(s, a_pi, w_sel)
                            a_loss = -(q1s if agg_m == "hard_min_q1" else 0.5 * (q1s + q2s)).mean()
                            opt_a.zero_grad(set_to_none=True)
                            a_loss.backward()
                            opt_a.step()
                        elif agg_m == "gemac_param_adam":
                            q_bn, g_bn = compute_batched_action_grads(critic, s, a_det, w_bn)
                            Gamma, params = compute_actor_param_grads_from_action_grads(actor, s, g_bn)
                            P_adam = extract_adam_preconditioner_flat(opt_a, params)
                            M_param = ((Gamma * P_adam.unsqueeze(0)) @ Gamma.T).unsqueeze(0)
                            w_qp, _, _, _ = compute_gemac_weights_from_adam_gram(M_param, q_bn.mean(dim=0, keepdim=True), alpha_tr=0.5, n_iters=20)
                            comb_grad = -(w_qp.squeeze(0) @ Gamma)
                            opt_a.zero_grad(set_to_none=True)
                            off = 0
                            for p in params:
                                sz = p.numel()
                                p.grad = comb_grad[off:off + sz].view_as(p).clone()
                                off += sz
                            opt_a.step()
                        elif agg_m == "gemac_action":
                            a_pi = actor(s)
                            q_bn, g_bn = compute_batched_action_grads(critic, s, a_det, w_bn)
                            M = (torch.einsum("bnd,bmd->nm", g_bn, g_bn) / float(B)).unsqueeze(0)
                            w_qp, _, _, _ = compute_gemac_weights_from_gram(M, q_bn.mean(dim=0, keepdim=True), rho_tr=0.5, n_iters=20)
                            d_dir = torch.einsum("n,bnd->bd", w_qp.squeeze(0), g_bn)
                            a_loss = -(d_dir.detach() * a_pi).sum(dim=-1).mean()
                            opt_a.zero_grad(set_to_none=True)
                            a_loss.backward()
                            opt_a.step()
                        else:
                            a_pi = actor(s)
                            q_bn, g_bn = compute_batched_action_grads(critic, s, a_det, w_bn)
                            q_m = q_bn.mean(dim=0, keepdim=True)
                            g_flat = g_bn.permute(1, 0, 2).reshape(1, N, B * d_a)
                            d_flat, _ = aggregate_direction(g_flat, q_m, method=agg_m, rho_tr=0.5)
                            a_loss = -(d_flat.view(B, d_a).detach() * a_pi).sum(dim=-1).mean()
                            opt_a.zero_grad(set_to_none=True)
                            a_loss.backward()
                            opt_a.step()

                        # Particle update
                        p_var = particles.detach().clone().requires_grad_(True)
                        s_r = s.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        a_r = a_det.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        w_r = p_var.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)
                        qm = critic.q_adv_ood(s_r, a_r, w_r).view(B, N).mean(dim=0)
                        gp = torch.autograd.grad(qm.sum(), p_var)[0]
                        particles.copy_(torch.clamp(particles - 0.005 * gp.sign(), -1.0, 1.0))

                    soft_update(actor_t, actor)
                    soft_update(critic_t, critic)

            for i in range(n_warmup):
                one_update(i)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(n_timed):
                one_update(i)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            regime_res[arm_name] = {
                "ms_per_update": round(1000.0 * dt / n_timed, 4),
                "updates_per_sec": round(n_timed / dt, 1),
            }

        base_silu = regime_res["m2td3_silu_qbar"]["ms_per_update"]
        base_relu = regime_res["m2td3_relu_q1"]["ms_per_update"]
        for k in regime_res:
            regime_res[k]["ratio_vs_m2td3_silu"] = round(regime_res[k]["ms_per_update"] / base_silu, 4)
            regime_res[k]["ratio_vs_m2td3_relu"] = round(regime_res[k]["ms_per_update"] / base_relu, 4)
        out[regime_name] = regime_res
    return out


def diagnose_batches_upgraded(
    critic: TwinCritic,
    actor: Actor,
    opt_a: torch.optim.Adam,
    buf: ReplayBuffer,
    device: torch.device,
    rng: np.random.Generator,
    regime: str,
    n_batches: int,
    particles: torch.Tensor | None = None,
    adv: MultiHeadAdversary | None = None,
) -> dict[str, Any]:
    """Upgraded External-Review Stage-0a Microscope (Fix #1 & Fix #2):
    Measures across `n_batches` replay batches (B=256):
      A) Action-space conflict (>=2 modes, >=3 modes clustered, Veto-1h failure rate on ALL & on >=3 conflict!)
      B) EXACT Adam-Preconditioned Parameter-Space conflict (M^{param}_{kj} = gamma_k^T P_Adam gamma_j):
         - >=2 and >=3 active-mode Adam-metric conflict rate
         - Actual Adam-step worst-case descent failure rate (min_{k in active} gamma_k^T P_Adam d_theta < 0) for:
           hard_min, boltzmann_action, veto1h_action, veto1h_param, gemac_action (unprecond), gemac_param_adam (Fix #2)!
    """
    B = 256
    rhos = [0.1, 0.25, 0.5, 1.0, 2.0]
    act_methods = [
        ("hard_min", "hard_min", 1.0),
        ("boltzmann_norm_t0.25", "boltzmann_norm", 0.25),
        ("veto1h", "veto1h", 0.5),
        ("pure_mgda", "pure_mgda", 1.0),
        ("gemac", "gemac", 0.5),
    ]
    params = [p for p in actor.parameters() if p.requires_grad]
    P_adam = extract_adam_preconditioner_flat(opt_a, params)  # (P,)

    stats: dict[str, Any] = {}
    for mode_tag in ("raw_omega", "ood_lookahead_omega_plus"):
        conf_ge2 = {str(r): 0 for r in rhos}
        conf_ge3 = {str(r): 0 for r in rhos}
        veto1h_fail_on_ge3 = 0
        total_u = 0
        n_conf2_ref = 0
        n_conf3_ref = 0
        norm_ratios: list[float] = []
        act_fail_all = {m[0]: 0 for m in act_methods}
        act_fail_conf2 = {m[0]: 0 for m in act_methods}
        act_fail_conf3 = {m[0]: 0 for m in act_methods}

        # Parameter-space Adam-metric diagnostics (1 unit per batch -> n_batches total)
        p_conf_ge2 = {str(r): 0 for r in rhos}
        p_conf_ge3 = {str(r): 0 for r in rhos}
        p_total = 0
        p_n_conf2 = 0
        p_n_conf3 = 0
        p_methods = ["hard_min", "boltzmann_action", "veto1h_action", "veto1h_param", "gemac_action", "gemac_param_adam"]
        p_fail_all = {m: 0 for m in p_methods}
        p_fail_conf2 = {m: 0 for m in p_methods}
        p_fail_conf3 = {m: 0 for m in p_methods}
        p_min_dot_conf2 = {m: [] for m in p_methods}

        for _ in range(n_batches):
            s, _, w_b, _, _, _ = buf.sample(B, device, rng)
            sigma_w = w_b.std(dim=0).clamp(min=0.05)
            with torch.no_grad():
                a_pi_det = actor(s)

            if regime == "suite2":
                assert particles is not None
                p_use = q_space_lookahead_regime2_ood(critic, s, a_pi_det, particles, sigma_w) if mode_tag == "ood_lookahead_omega_plus" else particles
                N, d_w = p_use.shape
                w_bn = p_use.unsqueeze(0).expand(B, N, d_w)
                q_bn, g_bn = compute_batched_action_grads(critic, s, a_pi_det, w_bn)
                q_eval = q_bn.mean(dim=0, keepdim=True)  # (1, N)
                g_eval = g_bn.permute(1, 0, 2).reshape(1, N, -1) / math.sqrt(float(B))
            else:
                assert adv is not None
                with torch.no_grad():
                    w_raw = adv.forward_all(s)
                w_use = q_space_lookahead_regime1_ood(critic, s, a_pi_det, w_raw, sigma_w) if mode_tag == "ood_lookahead_omega_plus" else w_raw
                q_bn, g_bn = compute_batched_action_grads(critic, s, a_pi_det, w_use)
                q_eval, g_eval = q_bn, g_bn

            # --- Part A: Action-space conflict ---
            U, N, _ = g_eval.shape
            total_u += U
            norms = torch.linalg.norm(g_eval, dim=-1).clamp(min=1e-10)
            g_bar = torch.sqrt((norms ** 2).mean(dim=-1, keepdim=True)) + 1e-10
            delta = (q_eval - q_eval.min(dim=-1, keepdim=True).values).clamp(min=0.0)
            rel_gap = delta / g_bar
            g_unit = g_eval / norms.unsqueeze(-1)
            cos_mat = torch.bmm(g_unit, g_unit.transpose(1, 2))
            eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)

            for rv in rhos:
                active = rel_gap <= rv
                n_act = active.sum(dim=-1)
                pair_act = active.unsqueeze(2) & active.unsqueeze(1) & (~eye)
                min_cos = torch.where(pair_act, cos_mat, torch.ones_like(cos_mat)).amin(dim=(-2, -1))
                c2 = (n_act >= 2) & (min_cos < 0.0)
                c3 = (n_act >= 3) & (min_cos < 0.0)
                conf_ge2[str(rv)] += int(c2.sum().item())
                conf_ge3[str(rv)] += int(c3.sum().item())

                if rv == 0.5:
                    i2 = torch.nonzero(c2, as_tuple=False).squeeze(-1)
                    i3 = torch.nonzero(c3, as_tuple=False).squeeze(-1)
                    n_conf2_ref += int(i2.numel())
                    n_conf3_ref += int(i3.numel())
                    for ui in i2[:32].tolist():
                        an = norms[ui][active[ui]]
                        norm_ratios.append(float((an.max() / an.min().clamp(min=1e-8)).item()))

                    for m_lbl, m_name, m_p in act_methods:
                        d_dir, _ = aggregate_direction(g_eval, q_eval, method=m_name, rho_tr=0.5, tau=m_p, qp_iters=20)
                        d_u = d_dir / (torch.linalg.norm(d_dir, dim=-1, keepdim=True) + 1e-12)
                        dots = torch.einsum("und,ud->un", g_eval, d_u) / g_bar
                        min_d = torch.where(active, dots, torch.full_like(dots, 1e9)).min(dim=-1).values
                        fail = min_d < -1e-5
                        act_fail_all[m_lbl] += int(fail.sum().item())
                        if i2.numel() > 0:
                            act_fail_conf2[m_lbl] += int(fail[i2].sum().item())
                        if i3.numel() > 0:
                            act_fail_conf3[m_lbl] += int(fail[i3].sum().item())
                            if m_lbl == "veto1h":
                                veto1h_fail_on_ge3 += int(fail[i3].sum().item())

            # --- Part B: Exact Adam-Preconditioned Parameter-Space Conflict (Fix #2) ---
            # Compute Gamma (N, P) = [nabla_theta E_s[Q_bar(s, mu(s), w_k)]]
            Gamma, _ = compute_actor_param_grads_from_action_grads(actor, s, g_bn)  # (N, P)
            q_batch = q_bn.mean(dim=0)  # (N,)
            M_p = (Gamma * P_adam.unsqueeze(0)) @ Gamma.T  # (N, N), scales as c^1
            p_norms = torch.sqrt(torch.diagonal(M_p).clamp(min=1e-16))  # ||gamma_k||_P
            m_bar_p = torch.diagonal(M_p).clamp(min=0.0).mean() + 1e-10  # scales as c^1 (exact c^0 with delta_p)
            g_bar_p = torch.sqrt(m_bar_p)
            delta_p = (q_batch - q_batch.min()).clamp(min=0.0)
            rel_gap_p = delta_p / m_bar_p  # exact c^0 dimensionless Adam-step gap
            cos_p = M_p / (p_norms.unsqueeze(1) * p_norms.unsqueeze(0) + 1e-12)
            eye_p = torch.eye(N, dtype=torch.bool, device=device)

            p_total += 1
            for rv in rhos:
                act_p = rel_gap_p <= rv
                n_ap = int(act_p.sum().item())
                pair_ap = act_p.unsqueeze(1) & act_p.unsqueeze(0) & (~eye_p)
                min_cp = float(torch.where(pair_ap, cos_p, torch.ones_like(cos_p)).min().item())
                c2p = (n_ap >= 2) and (min_cp < 0.0)
                c3p = (n_ap >= 3) and (min_cp < 0.0)
                if c2p:
                    p_conf_ge2[str(rv)] += 1
                if c3p:
                    p_conf_ge3[str(rv)] += 1

                if rv == 0.5:
                    if c2p:
                        p_n_conf2 += 1
                    if c3p:
                        p_n_conf3 += 1

                    # Construct parameter-space update directions d_theta (before Adam P multiplication,
                    # actual first-order Q_k change under Adam is gamma_k^T P_adam d_theta):
                    k_star = int(torch.argmin(q_batch).item())
                    d_hard = Gamma[k_star]

                    # Action-space Boltzmann pulled back through actor
                    if regime == "suite2":
                        w_b_act = torch.softmax(-delta_p / (0.25 * g_bar.squeeze()), dim=0)
                        d_boltz_act = w_b_act @ Gamma
                        # Action-space Veto-1h pulled back
                        g_act_n = norms.squeeze(0)  # (N,)
                        p_v_act = torch.softmax(-delta_p / (0.5 * g_bar.squeeze()), dim=0)
                        w_v_act = p_v_act / (g_act_n + 1e-8)
                        d_veto_act = w_v_act @ Gamma
                        # Action-space unpreconditioned GE-MAC pulled back
                        w_g_act, _, _, _ = compute_gemac_weights_from_gram(
                            (torch.bmm(g_eval, g_eval.transpose(1, 2))), q_eval, rho_tr=0.5, n_iters=20
                        )
                        d_gemac_act = w_g_act.squeeze(0) @ Gamma
                    else:
                        # Per-state action directions pulled back via Jacobian^T
                        a_pi_live = actor(s)
                        def pullback(m_name: str, tau_v: float) -> torch.Tensor:
                            dd, _ = aggregate_direction(g_bn, q_bn, method=m_name, rho_tr=0.5, tau=tau_v, qp_iters=20)
                            surr = (dd.detach() * a_pi_live).sum(dim=-1).mean()
                            gs = torch.autograd.grad(surr, params, retain_graph=True)
                            return torch.cat([x.reshape(-1) for x in gs], dim=0).detach()
                        d_boltz_act = pullback("boltzmann_norm", 0.25)
                        d_veto_act = pullback("veto1h", 0.5)
                        d_gemac_act = pullback("gemac", 0.5)

                    # Parameter-space Veto-1h (normalizing gamma_k in P_adam norm, exact c^0 gap)
                    p_vp = torch.softmax(-delta_p / (0.5 * m_bar_p), dim=0)
                    d_veto_param = (p_vp / (p_norms + 1e-8)) @ Gamma

                    # Fix #2: Exact c^0 Adam-Preconditioned Parameter-Space GE-MAC
                    w_g_p, _, _, _ = compute_gemac_weights_from_adam_gram(
                        M_p.unsqueeze(0), q_batch.unsqueeze(0), alpha_tr=0.5, n_iters=25
                    )
                    d_gemac_param = w_g_p.squeeze(0) @ Gamma

                    cand_dirs = {
                        "hard_min": d_hard,
                        "boltzmann_action": d_boltz_act,
                        "veto1h_action": d_veto_act,
                        "veto1h_param": d_veto_param,
                        "gemac_action": d_gemac_act,
                        "gemac_param_adam": d_gemac_param,
                    }
                    for m_lbl, d_th in cand_dirs.items():
                        d_p_norm = torch.sqrt(((d_th * d_th) * P_adam).sum().clamp(min=1e-16))
                        # Exact first-order change in Q_k under Adam step: (gamma_k^T P_adam d_th) / (||d_th||_P * g_bar_p)
                        dots_p = ((Gamma * P_adam.unsqueeze(0)) @ d_th) / (d_p_norm * g_bar_p)
                        min_dp = float(dots_p[act_p].min().item())
                        is_f = min_dp < -1e-5
                        if is_f:
                            p_fail_all[m_lbl] += 1
                            if c2p:
                                p_fail_conf2[m_lbl] += 1
                            if c3p:
                                p_fail_conf3[m_lbl] += 1
                        if c2p:
                            p_min_dot_conf2[m_lbl].append(min_dp)

        stats[mode_tag] = {
            "action_space": {
                "total_units": total_u,
                "conflict_ge2_rate_by_rho": {k: round(v / max(1, total_u), 4) for k, v in conf_ge2.items()},
                "conflict_ge3_rate_by_rho": {k: round(v / max(1, total_u), 4) for k, v in conf_ge3.items()},
                "n_conflict_ge2_rho0.5": n_conf2_ref,
                "n_conflict_ge3_rho0.5": n_conf3_ref,
                "veto1h_fail_rate_overall_rho0.5": round(act_fail_all["veto1h"] / max(1, total_u), 4),
                "veto1h_fail_rate_on_ge3_rho0.5": round(veto1h_fail_on_ge3 / max(1, n_conf3_ref), 4),
                "norm_asymmetry_median": round(float(np.median(norm_ratios)), 4) if norm_ratios else None,
                "norm_asymmetry_p90": round(float(np.percentile(norm_ratios, 90)), 4) if norm_ratios else None,
                "fail_rate_all": {k: round(v / max(1, total_u), 4) for k, v in act_fail_all.items()},
                "fail_rate_on_ge2_conflict": {k: round(v / max(1, n_conf2_ref), 4) for k, v in act_fail_conf2.items()},
                "fail_rate_on_ge3_conflict": {k: round(v / max(1, n_conf3_ref), 4) for k, v in act_fail_conf3.items()},
            },
            "param_adam_space": {
                "total_batches": p_total,
                "conflict_ge2_rate_by_rho": {k: round(v / max(1, p_total), 4) for k, v in p_conf_ge2.items()},
                "conflict_ge3_rate_by_rho": {k: round(v / max(1, p_total), 4) for k, v in p_conf_ge3.items()},
                "n_conflict_ge2_rho0.5": p_n_conf2,
                "n_conflict_ge3_rho0.5": p_n_conf3,
                "adam_step_fail_rate_all": {k: round(v / max(1, p_total), 4) for k, v in p_fail_all.items()},
                "adam_step_fail_rate_on_ge2_conflict": {k: round(v / max(1, p_n_conf2), 4) for k, v in p_fail_conf2.items()},
                "adam_step_fail_rate_on_ge3_conflict": {k: round(v / max(1, p_n_conf3), 4) for k, v in p_fail_conf3.items()},
                "adam_step_mean_min_dot_on_ge2_conflict": {
                    k: round(float(np.mean(v)), 5) if v else None for k, v in p_min_dot_conf2.items()
                },
            },
        }
    return stats


def eval_halfcheetah3_grid(actor: Actor, device: torch.device, base_seed: int = 9000) -> dict[str, Any]:
    env = HalfCheetah3Env()
    vals = np.linspace(-1.0, 1.0, 5, dtype=np.float32)
    returns = []
    idx = 0
    actor.eval()
    with torch.no_grad():
        for w0 in vals:
            for w1 in vals:
                for w2 in vals:
                    obs = env.reset(seed=base_seed + idx, omega=np.array([w0, w1, w2], dtype=np.float32))
                    ep_ret, done = 0.0, False
                    while not done:
                        act = actor(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                        obs, rew, done, _ = env.step(act)
                        ep_ret += rew
                    returns.append(ep_ret)
                    idx += 1
        nom_rets = []
        nom_w = env.nominal_omega()
        for e in range(5):
            obs = env.reset(seed=base_seed + 500 + e, omega=nom_w)
            ep_ret, done = 0.0, False
            while not done:
                act = actor(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                obs, rew, done, _ = env.step(act)
                ep_ret += rew
            nom_rets.append(ep_ret)
    env.close()
    actor.train()
    arr = np.asarray(returns, dtype=np.float64)
    k10 = max(1, int(0.1 * len(arr)))
    return {
        "n_grid_points": len(returns),
        "worst_case_return": round(float(arr.min()), 2),
        "cvar10_return": round(float(np.sort(arr)[:k10].mean()), 2),
        "mean_grid_return": round(float(arr.mean()), 2),
        "nominal_return_mean5": round(float(np.mean(nom_rets)), 2),
    }


def eval_walker2d_adv_independent(
    actor: Actor,
    critic: TwinCritic | None,
    adv: MultiHeadAdversary | None,
    device: torch.device,
    base_seed: int = 9500,
) -> dict[str, Any]:
    """Two-tier independent evaluation on Walker2d-Adv + Fix #3 Q_min vs MC return pessimism check."""
    env = Walker2dAdvEnv(force_scale=5.0)
    profiles = [
        ("nominal", lambda t, rng: np.zeros(4, dtype=np.float32)),
        ("rand_gauss", lambda t, rng: np.clip(rng.normal(0.0, 0.7, size=4), -1.0, 1.0).astype(np.float32)),
        ("push_back_torso", lambda t, rng: np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        ("push_fwd_torso", lambda t, rng: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        ("push_down_torso", lambda t, rng: np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32)),
        ("push_back_down", lambda t, rng: np.array([-1.0, -0.7, -0.7, 0.0], dtype=np.float32)),
        ("push_fwd_foot_back", lambda t, rng: np.array([0.8, 0.0, -1.0, 0.5], dtype=np.float32)),
        ("push_back_foot_fwd", lambda t, rng: np.array([-0.8, 0.0, 1.0, -0.5], dtype=np.float32)),
        ("osc_torso_x", lambda t, rng: np.array([math.sin(0.15 * t), 0.0, math.cos(0.15 * t), 0.0], dtype=np.float32)),
        ("osc_anti_phase", lambda t, rng: np.array([math.sin(0.25 * t), -0.5, -math.sin(0.25 * t), 0.5], dtype=np.float32)),
    ]
    actor.eval()
    per_prof = {}
    q_min_preds, mc_disc_rets = [], []
    with torch.no_grad():
        for p_idx, (pname, fn) in enumerate(profiles):
            rets = []
            for ep in range(3):
                ep_rng = np.random.default_rng(base_seed + p_idx * 100 + ep)
                obs = env.reset(seed=base_seed + p_idx * 100 + ep)
                if critic is not None and adv is not None and pname != "nominal":
                    s0 = torch.from_numpy(obs).unsqueeze(0).to(device)
                    a0 = actor(s0)
                    w0_all = adv.forward_all(s0)  # (1, N, d_w)
                    N = w0_all.shape[1]
                    q0_all = critic.q_mean(s0.expand(N, -1), a0.expand(N, -1), w0_all.squeeze(0))
                    q_min_preds.append(float(q0_all.min().item()))
                ep_ret, disc_ret, gamma_p, done, t = 0.0, 0.0, 1.0, False, 0
                while not done:
                    act = actor(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                    obs, rew, done, _ = env.step(act, fn(t, ep_rng))
                    ep_ret += rew
                    disc_ret += gamma_p * rew
                    gamma_p *= 0.99
                    t += 1
                rets.append(ep_ret)
                if critic is not None and adv is not None and pname != "nominal":
                    mc_disc_rets.append(disc_ret)
            per_prof[pname] = round(float(np.mean(rets)), 2)
    env.close()
    actor.train()
    adv_vals = [v for k, v in per_prof.items() if k != "nominal"]
    pess_ratio = None
    if q_min_preds and mc_disc_rets:
        mean_mc = float(np.mean(mc_disc_rets))
        pess_ratio = round(float(np.mean(q_min_preds)) / (abs(mean_mc) + 1e-6), 4)
    return {
        "nominal_return": per_prof["nominal"],
        "worst_profile_return": round(float(min(adv_vals)), 2),
        "mean_adv_profile_return": round(float(np.mean(adv_vals)), 2),
        "q_min_vs_mc_disc_ratio": pess_ratio,
        "q_min_pred_mean": round(float(np.mean(q_min_preds)), 2) if q_min_preds else None,
        "mc_disc_return_mean": round(float(np.mean(mc_disc_rets)), 2) if mc_disc_rets else None,
        "per_profile": per_prof,
    }


def train_suite2_arm(
    arm_mode: str,
    seed: int,
    total_steps: int,
    device: torch.device,
    run_microscope: bool = False,
) -> dict[str, Any]:
    """Train Suite 2 HalfCheetah-3 arm:
      - 'm2td3_silu_qbar': SiLU + Q_bar M2TD3 (with optional 500-batch upgraded microscope)
      - 'm2td3_relu_q1': Original ReLU + Q1 M2TD3 calibration anchor (Fix #1)
      - 'veto1i_dr_cvar02': 2-line DR + CVaR-0.2 over replay-sampled omega, zero adversary (Fix #1)
    """
    t0 = time.time()
    enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed)
    act_name = "relu" if arm_mode == "m2td3_relu_q1" else "silu"

    env = HalfCheetah3Env()
    d_s, d_a, d_w = env.obs_dim, env.action_dim, env.omega_dim
    N, B, start_steps = 5, 256, 10_000

    actor = Actor(d_s, d_a, 256, act_name).to(device)
    actor_t = Actor(d_s, d_a, 256, act_name).to(device)
    actor_t.load_state_dict(actor.state_dict())

    critic = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
    critic_t = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
    critic_t.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)

    particles = torch.tensor([
        [-0.7, -0.7, -0.7],
        [0.7, -0.7, 0.7],
        [-0.7, 0.7, 0.7],
        [0.7, 0.7, -0.7],
        [0.0, 0.0, 0.0],
    ], dtype=torch.float32, device=device)

    buf = ReplayBuffer(total_steps + 2000, d_s, d_a, d_w)
    p_idx = 0
    if arm_mode == "veto1i_dr_cvar02":
        cur_w = rng.uniform(-1.0, 1.0, size=d_w).astype(np.float32)
    else:
        cur_w = np.clip(particles[p_idx].cpu().numpy() + rng.normal(0.0, 0.1, size=d_w), -1.0, 1.0).astype(np.float32)
    obs = env.reset(seed=seed, omega=cur_w)
    ep_ret, ep_returns = 0.0, []
    microscope_ckpts = {50_000, 100_000, 150_000, total_steps}
    microscope_records = {}

    for step in range(1, total_steps + 1):
        if step <= start_steps:
            act = rng.uniform(-1.0, 1.0, size=d_a).astype(np.float32)
        else:
            with torch.no_grad():
                act = actor(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
            act = np.clip(act + rng.normal(0.0, 0.1, size=d_a), -1.0, 1.0).astype(np.float32)

        obs2, rew, done, info = env.step(act)
        buf.add(obs, act, cur_w, rew, obs2, bool(info["terminated"]))
        obs = obs2
        ep_ret += rew

        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            if arm_mode == "veto1i_dr_cvar02":
                cur_w = rng.uniform(-1.0, 1.0, size=d_w).astype(np.float32)
            else:
                p_idx = (p_idx + 1) % N
                cur_w = np.clip(particles[p_idx].cpu().numpy() + rng.normal(0.0, 0.1, size=d_w), -1.0, 1.0).astype(np.float32)
            obs = env.reset(seed=seed + step, omega=cur_w)

        if step > start_steps:
            s_b, a_b, w_b, r_b, s2_b, d_b = buf.sample(B, device, rng)
            with torch.no_grad():
                a2 = (actor_t(s2_b) + (torch.randn_like(a_b) * 0.2).clamp(-0.5, 0.5)).clamp(-1.0, 1.0)
                tq1, tq2 = critic_t(s2_b, a2, w_b)
                target_q = r_b + 0.99 * (1.0 - d_b) * torch.minimum(tq1, tq2)

            q1, q2 = critic(s_b, a_b, w_b)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            opt_c.zero_grad(set_to_none=True)
            c_loss.backward()
            opt_c.step()

            if step % 2 == 0:
                a_pi = actor(s_b)
                if arm_mode == "veto1i_dr_cvar02":
                    # 2-line Veto-1i: CVaR-0.2 over replay-batch observed omega_b (zero adversary!)
                    q_all = critic.q_mean(s_b, a_pi, w_b)
                    k_cvar = max(1, int(0.2 * B))
                    worst_q, _ = torch.topk(q_all, k=k_cvar, largest=False)
                    a_loss = -worst_q.mean()
                    opt_a.zero_grad(set_to_none=True)
                    a_loss.backward()
                    opt_a.step()
                else:
                    with torch.no_grad():
                        s_r = s_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                        w_r = particles.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)
                        q1v, q2v = critic(s_r, a_r, w_r)
                        q_part = (q1v if arm_mode == "m2td3_relu_q1" else 0.5 * (q1v + q2v)).view(B, N).mean(dim=0)
                        k_star = int(torch.argmin(q_part).item())
                    w_sel = particles[k_star].unsqueeze(0).expand(B, d_w)
                    q1s, q2s = critic(s_b, a_pi, w_sel)
                    a_loss = -(q1s if arm_mode == "m2td3_relu_q1" else 0.5 * (q1s + q2s)).mean()
                    opt_a.zero_grad(set_to_none=True)
                    a_loss.backward()
                    opt_a.step()

                    p_var = particles.detach().clone().requires_grad_(True)
                    s_r = s_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                    a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                    w_r = p_var.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)
                    if arm_mode == "m2td3_relu_q1":
                        q1p, _ = critic(s_r, a_r, w_r)
                        qm = q1p.view(B, N).mean(dim=0)
                    else:
                        qm = critic.q_adv_ood(s_r, a_r, w_r).view(B, N).mean(dim=0)
                    gp = torch.autograd.grad(qm.sum(), p_var)[0]
                    with torch.no_grad():
                        gp_norm = torch.linalg.norm(gp, dim=-1, keepdim=True).clamp(min=1e-8)
                        particles.copy_(torch.clamp(particles - 0.005 * (gp / gp_norm), -1.0, 1.0))
                        for i in range(N):
                            for j in range(i + 1, N):
                                if torch.max(torch.abs(particles[i] - particles[j])).item() < 0.15:
                                    drop_k = i if qm[i].item() > qm[j].item() else j
                                    particles[drop_k].copy_(
                                        torch.from_numpy(rng.uniform(-1.0, 1.0, size=d_w).astype(np.float32)).to(device)
                                    )

                soft_update(actor_t, actor)
                soft_update(critic_t, critic)

        if run_microscope and step in microscope_ckpts:
            microscope_records[str(step)] = diagnose_batches_upgraded(
                critic, actor, opt_a, buf, device, rng, regime="suite2", n_batches=125, particles=particles
            )
            a_st = microscope_records[str(step)]["raw_omega"]["action_space"]
            p_st = microscope_records[str(step)]["raw_omega"]["param_adam_space"]
            print(
                f"  [HC3 {arm_mode} @{step}] act_c2={a_st['conflict_ge2_rate_by_rho']['0.5']:.3f} "
                f"act_c3={a_st['conflict_ge3_rate_by_rho']['0.5']:.3f} veto1h_fail_all={a_st['veto1h_fail_rate_overall_rho0.5']:.3f} | "
                f"param_adam_c2={p_st['conflict_ge2_rate_by_rho']['0.5']:.3f} "
                f"adam_fail(veto1h_act={p_st['adam_step_fail_rate_all']['veto1h_action']:.3f}, "
                f"gemac_act={p_st['adam_step_fail_rate_all']['gemac_action']:.3f}, "
                f"gemac_param={p_st['adam_step_fail_rate_all']['gemac_param_adam']:.3f})",
                flush=True,
            )

    env.close()
    eval_res = eval_halfcheetah3_grid(actor, device, base_seed=9000)
    elapsed = round(time.time() - t0, 2)
    print(f"[HC3 {arm_mode} DONE] {elapsed}s grid={eval_res}", flush=True)
    return {
        "arm_mode": arm_mode,
        "seed": seed,
        "total_steps": total_steps,
        "elapsed_sec": elapsed,
        "train_last20_ep_mean": round(float(np.mean(ep_returns[-20:])), 2) if ep_returns else None,
        "independent_grid_eval": eval_res,
        "microscope_by_ckpt": microscope_records if run_microscope else None,
    }


def train_suite1_arm(
    arm_mode: str,
    seed: int,
    total_steps: int,
    device: torch.device,
    run_microscope: bool = False,
) -> dict[str, Any]:
    """Train Suite 1 Walker2d-Adv arm: 'm2td3_silu_qbar' or 'm2td3_relu_q1'."""
    t0 = time.time()
    enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed)
    act_name = "relu" if arm_mode == "m2td3_relu_q1" else "silu"

    env = Walker2dAdvEnv(force_scale=5.0)
    d_s, d_a, d_w = env.obs_dim, env.action_dim, env.omega_dim
    N, B, start_steps = 5, 256, 10_000

    actor = Actor(d_s, d_a, 256, act_name).to(device)
    actor_t = Actor(d_s, d_a, 256, act_name).to(device)
    actor_t.load_state_dict(actor.state_dict())

    critic = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
    critic_t = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
    critic_t.load_state_dict(critic.state_dict())

    adv = MultiHeadAdversary(d_s, d_w, N, 256, act_name).to(device)
    adv_t = MultiHeadAdversary(d_s, d_w, N, 256, act_name).to(device)
    adv_t.load_state_dict(adv.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
    opt_adv = torch.optim.Adam(adv.parameters(), lr=1e-4)  # Fix #3: conservative adversary lr <= actor/lookahead

    buf = ReplayBuffer(total_steps + 2000, d_s, d_a, d_w)
    obs = env.reset(seed=seed)
    ep_ret, ep_returns, head_idx = 0.0, [], 0
    microscope_ckpts = {50_000, 100_000, 150_000, total_steps}
    microscope_records = {}

    for step in range(1, total_steps + 1):
        if step <= start_steps:
            act = rng.uniform(-1.0, 1.0, size=d_a).astype(np.float32)
            w_t = rng.uniform(-1.0, 1.0, size=d_w).astype(np.float32)
        else:
            with torch.no_grad():
                s_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                act = actor(s_t).squeeze(0).cpu().numpy()
                w_t = adv.forward_one(s_t, head_idx).squeeze(0).cpu().numpy()
            act = np.clip(act + rng.normal(0.0, 0.1, size=d_a), -1.0, 1.0).astype(np.float32)
            w_t = np.clip(w_t + rng.normal(0.0, 0.1, size=d_w), -1.0, 1.0).astype(np.float32)

        obs2, rew, done, info = env.step(act, w_t)
        buf.add(obs, act, w_t, rew, obs2, bool(info["terminated"]))
        obs = obs2
        ep_ret += rew

        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            head_idx = (head_idx + 1) % N
            obs = env.reset(seed=seed + step)

        if step > start_steps:
            s_b, a_b, w_b, r_b, s2_b, d_b = buf.sample(B, device, rng)
            with torch.no_grad():
                a2 = (actor_t(s2_b) + (torch.randn_like(a_b) * 0.2).clamp(-0.5, 0.5)).clamp(-1.0, 1.0)
                w2_all = adv_t.forward_all(s2_b)
                s2_r = s2_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                a2_r = a2.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                q2_b = critic_t.q_mean(s2_r, a2_r, w2_all.reshape(B * N, d_w)).view(B, N)
                k_star = torch.argmin(q2_b, dim=-1)
                tq1, tq2 = critic_t(s2_b, a2, w2_all[torch.arange(B, device=device), k_star])
                target_q = r_b + 0.99 * (1.0 - d_b) * torch.minimum(tq1, tq2)

            q1, q2 = critic(s_b, a_b, w_b)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            opt_c.zero_grad(set_to_none=True)
            c_loss.backward()
            opt_c.step()

            if step % 2 == 0:
                a_pi = actor(s_b)
                with torch.no_grad():
                    w_all_det = adv.forward_all(s_b)
                    s_r = s_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                    a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                    q1v, q2v = critic(s_r, a_r, w_all_det.reshape(B * N, d_w))
                    q_bar = (q1v if arm_mode == "m2td3_relu_q1" else 0.5 * (q1v + q2v)).view(B, N)
                    k_st = torch.argmin(q_bar, dim=-1)
                w_sel = w_all_det[torch.arange(B, device=device), k_st]
                q1s, q2s = critic(s_b, a_pi, w_sel)
                a_loss = -(q1s if arm_mode == "m2td3_relu_q1" else 0.5 * (q1s + q2s)).mean()
                opt_a.zero_grad(set_to_none=True)
                a_loss.backward()
                opt_a.step()

                w_all = adv.forward_all(s_b)
                s_r = s_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                a_r = a_pi.detach().unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                if arm_mode == "m2td3_relu_q1":
                    q1a, _ = critic(s_r, a_r, w_all.reshape(B * N, d_w))
                    q_adv = q1a.view(B, N).mean()
                else:
                    q_adv = critic.q_adv_ood(s_r, a_r, w_all.reshape(B * N, d_w)).view(B, N).mean()
                dists = torch.cdist(w_all, w_all).pow(2)
                eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
                rep = torch.where(eye, torch.zeros_like(dists), torch.exp(-dists / 0.5)).sum(dim=(-2, -1)).mean() / (N * (N - 1))
                q_scale = q_bar.std().detach().clamp(min=1.0)
                adv_loss = q_adv + 0.15 * q_scale * rep
                opt_adv.zero_grad(set_to_none=True)
                adv_loss.backward()
                opt_adv.step()

                soft_update(actor_t, actor)
                soft_update(critic_t, critic)
                soft_update(adv_t, adv)

        if run_microscope and step in microscope_ckpts:
            microscope_records[str(step)] = diagnose_batches_upgraded(
                critic, actor, opt_a, buf, device, rng, regime="suite1", n_batches=125, adv=adv
            )
            a_st = microscope_records[str(step)]["raw_omega"]["action_space"]
            p_st = microscope_records[str(step)]["raw_omega"]["param_adam_space"]
            print(
                f"  [W2d {arm_mode} @{step}] act_c2={a_st['conflict_ge2_rate_by_rho']['0.5']:.3f} "
                f"act_c3={a_st['conflict_ge3_rate_by_rho']['0.5']:.3f} veto1h_fail_all={a_st['veto1h_fail_rate_overall_rho0.5']:.3f} | "
                f"param_adam_c2={p_st['conflict_ge2_rate_by_rho']['0.5']:.3f} "
                f"adam_fail(veto1h_act={p_st['adam_step_fail_rate_all']['veto1h_action']:.3f}, "
                f"gemac_act={p_st['adam_step_fail_rate_all']['gemac_action']:.3f}, "
                f"gemac_param={p_st['adam_step_fail_rate_all']['gemac_param_adam']:.3f})",
                flush=True,
            )

    env.close()
    eval_res = eval_walker2d_adv_independent(actor, critic, adv, device, base_seed=9500)
    elapsed = round(time.time() - t0, 2)
    print(f"[W2d {arm_mode} DONE] {elapsed}s wc={eval_res['worst_profile_return']} nom={eval_res['nominal_return']} q/mc={eval_res['q_min_vs_mc_disc_ratio']}", flush=True)
    return {
        "arm_mode": arm_mode,
        "seed": seed,
        "total_steps": total_steps,
        "elapsed_sec": elapsed,
        "train_last20_ep_mean": round(float(np.mean(ep_returns[-20:])), 2) if ep_returns else None,
        "independent_profile_eval": eval_res,
        "microscope_by_ckpt": microscope_records if run_microscope else None,
    }


def aggregate_upgraded_500(microscope_by_ckpt: dict[str, Any]) -> dict[str, Any]:
    agg = {}
    for mode_tag in ("raw_omega", "ood_lookahead_omega_plus"):
        act_list = [v[mode_tag]["action_space"] for v in microscope_by_ckpt.values()]
        par_list = [v[mode_tag]["param_adam_space"] for v in microscope_by_ckpt.values()]
        tot_u = sum(c["total_units"] for c in act_list)
        tot_c2 = sum(c["n_conflict_ge2_rho0.5"] for c in act_list)
        tot_c3 = sum(c["n_conflict_ge3_rho0.5"] for c in act_list)

        p_tot = sum(c["total_batches"] for c in par_list)
        p_c2 = sum(c["n_conflict_ge2_rho0.5"] for c in par_list)
        p_c3 = sum(c["n_conflict_ge3_rho0.5"] for c in par_list)

        def wavg(lst: list[dict], field: str, w_key: str, denom: int) -> dict[str, float]:
            keys = list(lst[0][field].keys())
            return {k: round(sum(c[field][k] * c[w_key] for c in lst) / max(1, denom), 4) for k in keys}

        agg[mode_tag] = {
            "action_space": {
                "total_batches": 500,
                "total_units": tot_u,
                "conflict_ge2_rate_by_rho": wavg(act_list, "conflict_ge2_rate_by_rho", "total_units", tot_u),
                "conflict_ge3_rate_by_rho": wavg(act_list, "conflict_ge3_rate_by_rho", "total_units", tot_u),
                "n_conflict_ge2_rho0.5": tot_c2,
                "n_conflict_ge3_rho0.5": tot_c3,
                "fail_rate_all": wavg(act_list, "fail_rate_all", "total_units", tot_u),
                "fail_rate_on_ge2_conflict": wavg(act_list, "fail_rate_on_ge2_conflict", "n_conflict_ge2_rho0.5", tot_c2),
                "fail_rate_on_ge3_conflict": wavg(act_list, "fail_rate_on_ge3_conflict", "n_conflict_ge3_rho0.5", tot_c3),
                "norm_asymmetry_median_mean": round(float(np.mean([c["norm_asymmetry_median"] for c in act_list if c["norm_asymmetry_median"] is not None])), 4) if any(c["norm_asymmetry_median"] is not None for c in act_list) else None,
            },
            "param_adam_space": {
                "total_batches": p_tot,
                "conflict_ge2_rate_by_rho": wavg(par_list, "conflict_ge2_rate_by_rho", "total_batches", p_tot),
                "conflict_ge3_rate_by_rho": wavg(par_list, "conflict_ge3_rate_by_rho", "total_batches", p_tot),
                "n_conflict_ge2_rho0.5": p_c2,
                "n_conflict_ge3_rho0.5": p_c3,
                "adam_step_fail_rate_all": wavg(par_list, "adam_step_fail_rate_all", "total_batches", p_tot),
                "adam_step_fail_rate_on_ge2_conflict": wavg(par_list, "adam_step_fail_rate_on_ge2_conflict", "n_conflict_ge2_rho0.5", p_c2),
                "adam_step_fail_rate_on_ge3_conflict": wavg(par_list, "adam_step_fail_rate_on_ge3_conflict", "n_conflict_ge3_rho0.5", p_c3),
            },
        }
    return agg


def verify_guards() -> dict[str, Any]:
    hc = HalfCheetah3Env()
    hc_obs = {
        name: hc.reset(seed=101, omega=w)
        for name, w in [
            ("nominal", hc.nominal_omega()),
            ("min_corner", np.array([-1.0, -1.0, -1.0], dtype=np.float32)),
            ("max_corner", np.array([1.0, 1.0, 1.0], dtype=np.float32)),
            ("low_fric_heavy", np.array([-1.0, 1.0, -1.0], dtype=np.float32)),
        ]
    }
    hc_t0 = assert_zero_t0_leakage(hc_obs, atol=1e-6, window_name="HalfCheetah3_t=0")
    hc_par = assert_arm_parity({
        "m2td3_relu_q1": hc.get_parity_config(),
        "m2td3_silu_qbar": hc.get_parity_config(),
        "veto1i_dr_cvar02": hc.get_parity_config(),
        "gemac_param_adam": hc.get_parity_config(),
    })
    hc.close()

    w2 = Walker2dAdvEnv(force_scale=5.0)
    w2_obs = {}
    for name, pf in [("clean", np.zeros(4)), ("after_pos", np.ones(4)), ("after_neg", -np.ones(4))]:
        w2.reset(seed=777)
        w2.step(np.zeros(6), pf.astype(np.float32))
        w2_obs[name] = w2.reset(seed=101)
    w2_t0 = assert_zero_t0_leakage(w2_obs, atol=1e-6, window_name="Walker2dAdv_t=0")
    w2_par = assert_arm_parity({
        "m2td3_relu_q1": w2.get_parity_config(),
        "m2td3_silu_qbar": w2.get_parity_config(),
        "gemac_silu": w2.get_parity_config(),
    })
    w2.close()
    return {"hc3_t0": hc_t0, "hc3_parity": hc_par, "w2d_t0": w2_t0, "w2d_parity": w2_par}


def main() -> None:
    t0 = time.time()
    fp32_info = enforce_strict_fp32(seed=101, deterministic=True)
    enforce_fp32_no_tf32()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    print(f"[Stage-0a Part B v2 START] GPU={torch.cuda.get_device_name(0)}", flush=True)

    guards = verify_guards()
    wallclock = run_wallclock_microbenchmark(device)
    print("[Wall-Clock v2 DONE]", json.dumps(wallclock, indent=2), flush=True)

    hc_silu = train_suite2_arm("m2td3_silu_qbar", seed=101, total_steps=200_000, device=device, run_microscope=True)
    hc_relu = train_suite2_arm("m2td3_relu_q1", seed=101, total_steps=200_000, device=device, run_microscope=False)
    hc_v1i = train_suite2_arm("veto1i_dr_cvar02", seed=101, total_steps=200_000, device=device, run_microscope=False)

    w2_silu = train_suite1_arm("m2td3_silu_qbar", seed=101, total_steps=200_000, device=device, run_microscope=True)
    w2_relu = train_suite1_arm("m2td3_relu_q1", seed=101, total_steps=200_000, device=device, run_microscope=False)

    hc_agg = aggregate_upgraded_500(hc_silu["microscope_by_ckpt"])
    w2_agg = aggregate_upgraded_500(w2_silu["microscope_by_ckpt"])

    hc_wc_ratio = wallclock["suite2_halfcheetah3"]["gemac_param_adam_eg_ood"]["ratio_vs_m2td3_silu"]
    w2_wc_ratio = wallclock["suite1_walker2d_adv"]["gemac_eg_ood_silu"]["ratio_vs_m2td3_silu"]

    gate_summary = {
        "hc3_action_conflict_ge2_raw_rho0.5": hc_agg["raw_omega"]["action_space"]["conflict_ge2_rate_by_rho"]["0.5"],
        "hc3_action_conflict_ge3_raw_rho0.5": hc_agg["raw_omega"]["action_space"]["conflict_ge3_rate_by_rho"]["0.5"],
        "hc3_action_veto1h_fail_all_raw": hc_agg["raw_omega"]["action_space"]["fail_rate_all"]["veto1h"],
        "hc3_param_adam_conflict_ge2_raw_rho0.5": hc_agg["raw_omega"]["param_adam_space"]["conflict_ge2_rate_by_rho"]["0.5"],
        "hc3_param_adam_conflict_ge3_raw_rho0.5": hc_agg["raw_omega"]["param_adam_space"]["conflict_ge3_rate_by_rho"]["0.5"],
        "hc3_param_adam_fail_all_raw": hc_agg["raw_omega"]["param_adam_space"]["adam_step_fail_rate_all"],
        "hc3_param_adam_fail_all_ood_eg": hc_agg["ood_lookahead_omega_plus"]["param_adam_space"]["adam_step_fail_rate_all"],
        "w2d_action_conflict_ge2_raw_rho0.5": w2_agg["raw_omega"]["action_space"]["conflict_ge2_rate_by_rho"]["0.5"],
        "w2d_action_conflict_ge3_raw_rho0.5": w2_agg["raw_omega"]["action_space"]["conflict_ge3_rate_by_rho"]["0.5"],
        "w2d_action_veto1h_fail_all_raw": w2_agg["raw_omega"]["action_space"]["fail_rate_all"]["veto1h"],
        "w2d_param_adam_conflict_ge2_raw_rho0.5": w2_agg["raw_omega"]["param_adam_space"]["conflict_ge2_rate_by_rho"]["0.5"],
        "w2d_param_adam_conflict_ge3_raw_rho0.5": w2_agg["raw_omega"]["param_adam_space"]["conflict_ge3_rate_by_rho"]["0.5"],
        "w2d_param_adam_fail_all_raw": w2_agg["raw_omega"]["param_adam_space"]["adam_step_fail_rate_all"],
        "w2d_param_adam_fail_all_ood_eg": w2_agg["ood_lookahead_omega_plus"]["param_adam_space"]["adam_step_fail_rate_all"],
        "hc3_gemac_param_adam_wallclock_ratio": hc_wc_ratio,
        "w2d_gemac_wallclock_ratio": w2_wc_ratio,
        "wallclock_le_2x_pass": bool(hc_wc_ratio <= 2.0 and w2_wc_ratio <= 2.0),
        "baseline_calibration": {
            "hc3_m2td3_silu_qbar": hc_silu["independent_grid_eval"],
            "hc3_m2td3_relu_q1": hc_relu["independent_grid_eval"],
            "hc3_veto1i_dr_cvar02": hc_v1i["independent_grid_eval"],
            "w2d_m2td3_silu_qbar": w2_silu["independent_profile_eval"],
            "w2d_m2td3_relu_q1": w2_relu["independent_profile_eval"],
        },
    }

    payload = {
        "experiment_id": "AR102-03",
        "stage": "stage0a_part_b_mujoco_v2",
        "fp32_guard": fp32_info,
        "guards": guards,
        "elapsed_sec": round(time.time() - t0, 2),
        "wallclock_microbenchmark": wallclock,
        "halfcheetah3_m2td3_silu_qbar": hc_silu,
        "halfcheetah3_m2td3_relu_q1": hc_relu,
        "halfcheetah3_veto1i_dr_cvar02": hc_v1i,
        "halfcheetah3_microscope_500_agg": hc_agg,
        "walker2d_adv_m2td3_silu_qbar": w2_silu,
        "walker2d_adv_m2td3_relu_q1": w2_relu,
        "walker2d_adv_microscope_500_agg": w2_agg,
        "gate_summary": gate_summary,
    }

    out_path = Path(__file__).resolve().parent / "stage0a_part_b_results.json"
    sha = atomic_write_json_no_bom(out_path, payload)
    print(f"[Stage-0a Part B v2 DONE] elapsed={payload['elapsed_sec']}s sha256={sha[:16]}", flush=True)
    print(json.dumps(gate_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
