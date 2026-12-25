#!/usr/bin/env python3
"""
AR102-03 GE-MAC Stage-0b Suite 2 Probe (Deconfounded High-Headroom Head-to-Head)
Implements all 4 External-Review Surgical Fixes:
  - Fix #1: Steelman killer baselines (veto1h_param_eg, softm2td3_boltzmann_eg, veto1i_dr_cvar02, m2td3_relu_q1 anchor)
  - Fix #2: Exact c^0 Adam-Preconditioned Parameter-Space Sion-Dual Minimax Simplex QP (M^{param}_{kj} = gamma_k^T P_Adam gamma_j)
  - Fix #3: OOD-Penalized Q_adv = Q_bar + beta_ood * |Q1 - Q2| + trust-radius-clipped lookahead (<= 0.5*sigma_w) + eta_w_upd <= eta_w
  - Fix #4: Low-variance focus benchmarks (HalfCheetah-3, Walker2d-3, HalfCheetah-6D); 125-pt process grid + 1000-pt final dense grid
All arms of a task run on ONE single physical GPU in strict torch.float32 (allow_tf32=False).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import qmc

from gemac_core import (
    compute_gemac_weights_from_adam_gram,
    enforce_fp32_no_tf32,
    extract_adam_preconditioner_flat,
)
from mujoco_robust_envs import HalfCheetah3Env, HalfCheetah6DEnv, Walker2d3Env
from stage0a_part_b_mujoco import (
    Actor,
    ReplayBuffer,
    TwinCritic,
    compute_actor_param_grads_from_action_grads,
    compute_batched_action_grads,
    soft_update,
)

# Compiled zero-sync GPU simplex QP solver for Suite 2 (eliminates 300 eager CUDA kernel launches/step!)
_COMPILED_ADAM_QP_GAP = torch.compile(
    lambda M, q, a: compute_gemac_weights_from_adam_gram(M, q, alpha_tr=a, n_iters=25, use_gap=True)[0]
)
_COMPILED_ADAM_QP_NOGAP = torch.compile(
    lambda M, q, a: compute_gemac_weights_from_adam_gram(M, q, alpha_tr=a, n_iters=25, use_gap=False)[0]
)


def q_space_lookahead_regime2_ood_fast(
    critic: TwinCritic,
    s: torch.Tensor,
    a_det: torch.Tensor,
    particles: torch.Tensor,
    sigma_w: torch.Tensor,
    eta_w: float = 0.15,
    beta_ood: float = 0.75,
) -> torch.Tensor:
    """Zero-sync OOD-penalized trust-radius Q-space lookahead (mathematically identical to Stage-0a Fix #3)."""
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
        # Fixed 3 monotone-guard checks without `.all()` GPU-CPU sync stall
        for _ in range(3):
            raw_step = (cur_eta / gp_rms) * gp
            clipped_step = torch.clamp(raw_step, -delta_lim, delta_lim)
            cand = torch.clamp(particles.detach() - clipped_step, -1.0, 1.0)
            cand_rep = cand.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)
            q_cand_mean = critic.q_adv_ood(s_rep, a_rep, cand_rep, beta_ood=beta_ood).view(B, N).mean(dim=0)
            improved = (q_cand_mean <= q0_adv_mean + 1e-7) & (~accepted)
            p_plus = torch.where(improved.unsqueeze(-1), cand, p_plus)
            accepted = accepted | improved
            cur_eta *= 0.5
    return p_plus.detach()
from tier1_harness import (
    assert_arm_parity,
    assert_zero_t0_leakage,
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)


def make_env(task: str):
    if task == "halfcheetah3":
        return HalfCheetah3Env()
    elif task == "walker2d3":
        return Walker2d3Env()
    elif task == "halfcheetah6d":
        return HalfCheetah6DEnv()
    raise ValueError(f"Unknown Suite 2 task: {task}")


def init_stratified_particles(d_w: int, n_modes: int, device: torch.device) -> torch.Tensor:
    if d_w == 3 and n_modes == 5:
        pts = np.array([
            [-0.7, -0.7, -0.7],
            [0.7, -0.7, 0.7],
            [-0.7, 0.7, 0.7],
            [0.7, 0.7, -0.7],
            [0.0, 0.0, 0.0],
        ], dtype=np.float32)
    else:
        sampler = qmc.Sobol(d=d_w, scramble=True, seed=101)
        u = sampler.random(n_modes)
        pts = (2.0 * u - 1.0).astype(np.float32) * 0.8
    return torch.from_numpy(pts).to(device)


def build_eval_points(task: str, dense: bool) -> np.ndarray:
    if task in ("halfcheetah3", "walker2d3"):
        k = 10 if dense else 5
        grid = np.linspace(-1.0, 1.0, k, dtype=np.float32)
        pts = np.array([[w0, w1, w2] for w0 in grid for w1 in grid for w2 in grid], dtype=np.float32)
        return pts  # 125 or 1000 points
    elif task == "halfcheetah6d":
        n_pts = 256 if dense else 128
        sampler = qmc.Sobol(d=6, scramble=True, seed=2026)
        u = sampler.random(n_pts)
        pts = (2.0 * u - 1.0).astype(np.float32)
        # Always include 12 extreme axis corners for worst-case fidelity
        corners = []
        for dim_i in range(6):
            for sign in (-1.0, 1.0):
                c = np.zeros(6, dtype=np.float32)
                c[dim_i] = sign
                corners.append(c)
        return np.vstack([pts, np.array(corners, dtype=np.float32)])
    raise ValueError(task)


def eval_suite2_policy(
    task: str,
    actor: Actor,
    device: torch.device,
    dense: bool = False,
    base_seed: int = 9000,
) -> dict[str, Any]:
    env = make_env(task)
    pts = build_eval_points(task, dense=dense)
    actor.eval()
    returns = []
    with torch.no_grad():
        for idx, omega in enumerate(pts):
            obs = env.reset(seed=base_seed + idx, omega=omega)
            ep_ret, done = 0.0, False
            while not done:
                act = actor(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                obs, rew, done, _ = env.step(act)
                ep_ret += rew
            returns.append(ep_ret)
        n_nom = 10 if dense else 5
        nom_rets = []
        nom_w = env.nominal_omega()
        for e in range(n_nom):
            obs = env.reset(seed=base_seed + 5000 + e, omega=nom_w)
            ep_ret, done = 0.0, False
            while not done:
                act = actor(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                obs, rew, done, _ = env.step(act)
                ep_ret += rew
            nom_rets.append(ep_ret)
    env.close()
    actor.train()
    arr = np.asarray(returns, dtype=np.float64)
    s_arr = np.sort(arr)
    k05 = max(1, int(0.05 * len(arr)))
    k10 = max(1, int(0.10 * len(arr)))
    return {
        "n_eval_points": int(len(returns)),
        "dense": bool(dense),
        "worst_case_return": round(float(s_arr[0]), 2),
        "cvar05_return": round(float(s_arr[:k05].mean()), 2),
        "cvar10_return": round(float(s_arr[:k10].mean()), 2),
        "mean_return": round(float(arr.mean()), 2),
        "nominal_return": round(float(np.mean(nom_rets)), 2),
    }


def verify_task_guards(task: str, arms: list[str]) -> dict[str, Any]:
    env = make_env(task)
    d_w = env.omega_dim
    obs_by_reg = {
        "nominal": env.reset(seed=101, omega=env.nominal_omega()),
        "min_corner": env.reset(seed=101, omega=-np.ones(d_w, dtype=np.float32)),
        "max_corner": env.reset(seed=101, omega=np.ones(d_w, dtype=np.float32)),
        "alt_corner": env.reset(seed=101, omega=np.array([(-1.0) ** i for i in range(d_w)], dtype=np.float32)),
    }
    t0_chk = assert_zero_t0_leakage(obs_by_reg, atol=1e-6, window_name=f"{task}_t=0")
    parity_map = {a: env.get_parity_config() for a in arms}
    if len(parity_map) < 2:
        parity_map["reference_anchor"] = env.get_parity_config()
    par_chk = assert_arm_parity(parity_map)
    env.close()
    return {"zero_t0_leakage": t0_chk, "arm_parity": par_chk}


def train_arm_seed(
    task: str,
    arm: str,
    seed: int,
    total_steps: int,
    eval_every: int,
    device: torch.device,
    out_dir: Path,
    alpha_tr: float = 0.5,
    eta_w: float = 0.15,
    beta_ood: float = 0.75,
    arm_tag: str | None = None,
) -> dict[str, Any]:
    tag = arm_tag or arm
    t0 = time.time()
    enforce_strict_fp32(seed=seed, deterministic=True)
    enforce_fp32_no_tf32()
    rng = np.random.default_rng(seed)

    env = make_env(task)
    d_s, d_a, d_w = env.obs_dim, env.action_dim, env.omega_dim
    N = 5 if d_w <= 3 else 8
    B = 256
    start_steps = 10_000
    act_name = "relu" if arm == "m2td3_relu_q1" else "silu"

    actor = Actor(d_s, d_a, 256, act_name).to(device)
    actor_t = Actor(d_s, d_a, 256, act_name).to(device)
    actor_t.load_state_dict(actor.state_dict())

    critic = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
    critic_t = TwinCritic(d_s, d_a, d_w, 256, act_name).to(device)
    critic_t.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)

    use_dr = arm in ("dr_td3", "veto1i_dr_cvar02")
    use_eg = arm in ("gemac", "gemac_no_gap", "veto1h_param_eg", "softm2td3_boltzmann_eg", "m2td3_eg")
    particles = init_stratified_particles(d_w, N, device)
    triu_mask = torch.triu(torch.ones((N, N), dtype=torch.bool, device=device), diagonal=1)
    actor_step_int = 0

    buf = ReplayBuffer(total_steps + 2000, d_s, d_a, d_w)
    p_idx = 0
    last_w_stats = None
    if use_dr:
        cur_w = rng.uniform(-1.0, 1.0, size=d_w).astype(np.float32)
    else:
        cur_w = np.clip(particles[p_idx].cpu().numpy() + rng.normal(0.0, 0.1, size=d_w), -1.0, 1.0).astype(np.float32)
    obs = env.reset(seed=seed, omega=cur_w)
    ep_ret, ep_returns = 0.0, []
    curve = []
    eval_time_total = 0.0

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
            if use_dr:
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
                if arm == "dr_td3":
                    a_pi = actor(s_b)
                    a_loss = -critic.q_mean(s_b, a_pi, w_b).mean()
                    opt_a.zero_grad(set_to_none=True)
                    a_loss.backward()
                    opt_a.step()

                elif arm == "veto1i_dr_cvar02":
                    a_pi = actor(s_b)
                    q_all = critic.q_mean(s_b, a_pi, w_b)
                    k_cvar = max(1, int(0.2 * B))
                    worst_q, _ = torch.topk(q_all, k=k_cvar, largest=False)
                    a_loss = -worst_q.mean()
                    opt_a.zero_grad(set_to_none=True)
                    a_loss.backward()
                    opt_a.step()

                else:
                    sigma_w = w_b.std(dim=0).clamp(min=0.05)
                    a_det = actor(s_b).detach()
                    p_ev = q_space_lookahead_regime2_ood_fast(
                        critic, s_b, a_det, particles, sigma_w, eta_w=eta_w, beta_ood=beta_ood
                    ) if use_eg else particles
                    w_bn = p_ev.unsqueeze(0).expand(B, N, d_w)

                    if arm in ("m2td3", "m2td3_relu_q1", "m2td3_eg"):
                        a_pi = actor(s_b)
                        with torch.no_grad():
                            s_r = s_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                            a_r = a_det.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                            q1v, q2v = critic(s_r, a_r, w_bn.reshape(B * N, d_w))
                            q_part = (q1v if arm == "m2td3_relu_q1" else 0.5 * (q1v + q2v)).view(B, N).mean(dim=0)
                            k_star = torch.argmin(q_part)
                        w_sel = p_ev[k_star].unsqueeze(0).expand(B, d_w)
                        q1s, q2s = critic(s_b, a_pi, w_sel)
                        a_loss = -(q1s if arm == "m2td3_relu_q1" else 0.5 * (q1s + q2s)).mean()
                        opt_a.zero_grad(set_to_none=True)
                        a_loss.backward()
                        opt_a.step()
                        actor_step_int += 1
                    else:
                        # Exact Fix #2 Adam-Preconditioned Parameter-Space Gradient Aggregation (zero GPU-CPU sync!)
                        q_bn, g_bn = compute_batched_action_grads(critic, s_b, a_det, w_bn)
                        Gamma, params = compute_actor_param_grads_from_action_grads(actor, s_b, g_bn)
                        P_adam = extract_adam_preconditioner_flat(opt_a, params, step_int=actor_step_int)
                        M_p = (Gamma * P_adam.unsqueeze(0)) @ Gamma.T  # (N, N)
                        q_batch = q_bn.mean(dim=0)  # (N,)

                        if arm in ("gemac", "gemac_no_eg", "gemac_no_gap"):
                            qp_fn = _COMPILED_ADAM_QP_GAP if arm != "gemac_no_gap" else _COMPILED_ADAM_QP_NOGAP
                            w_vec = qp_fn(M_p.unsqueeze(0), q_batch.unsqueeze(0), alpha_tr).squeeze(0)
                            if step % eval_every == 0 or step == total_steps:
                                m_b_dbg = float(torch.diagonal(M_p).clamp(min=0.0).mean().item()) + 1e-10
                                d_dbg = (q_batch - q_batch.min()).clamp(min=0.0)
                                last_w_stats = {
                                    "m_bar_p": round(m_b_dbg, 3),
                                    "delta_max": round(float(d_dbg.max().item()), 3),
                                    "rel_gap_med": round(float((d_dbg / m_b_dbg).median().item()), 5),
                                    "w_max": round(float(w_vec.max().item()), 4),
                                    "w_eff_n": round(float(1.0 / (w_vec * w_vec).sum().clamp(min=1e-8).item()), 3),
                                }
                        elif arm == "veto1h_param_eg":
                            m_bar_p = torch.diagonal(M_p).clamp(min=0.0).mean() + 1e-10
                            p_norms = torch.sqrt(torch.diagonal(M_p).clamp(min=1e-16))
                            delta_p = (q_batch - q_batch.min()).clamp(min=0.0)
                            p_prob = torch.softmax(-delta_p / (alpha_tr * m_bar_p), dim=0)
                            w_raw = p_prob / (p_norms + 1e-8)
                            w_vec = w_raw / w_raw.sum().clamp(min=1e-12)
                        elif arm == "softm2td3_boltzmann_eg":
                            m_bar_p = torch.diagonal(M_p).clamp(min=0.0).mean() + 1e-10
                            delta_p = (q_batch - q_batch.min()).clamp(min=0.0)
                            w_vec = torch.softmax(-delta_p / (0.25 * m_bar_p), dim=0)
                        else:
                            raise ValueError(f"Unknown arm: {arm}")

                        comb_grad = -(w_vec @ Gamma)
                        opt_a.zero_grad(set_to_none=True)
                        off = 0
                        for p in params:
                            sz = p.numel()
                            p.grad = comb_grad[off:off + sz].view_as(p).clone()
                            off += sz
                        opt_a.step()
                        actor_step_int += 1

                    # Particle adversary update (Fix #3: eta_w_upd = 0.005 <= eta_w = 0.15; 100% GPU-vectorized collision reset!)
                    p_var = particles.detach().clone().requires_grad_(True)
                    s_r = s_b.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                    a_r = a_det.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
                    w_r = p_var.unsqueeze(0).expand(B, N, d_w).reshape(B * N, d_w)
                    if arm == "m2td3_relu_q1":
                        q1p, _ = critic(s_r, a_r, w_r)
                        qm = q1p.view(B, N).mean(dim=0)
                    else:
                        qm = critic.q_adv_ood(s_r, a_r, w_r, beta_ood=beta_ood).view(B, N).mean(dim=0)
                    gp = torch.autograd.grad(qm.sum(), p_var)[0]
                    with torch.no_grad():
                        gp_norm = torch.linalg.norm(gp, dim=-1, keepdim=True).clamp(min=1e-8)
                        p_new = torch.clamp(particles - 0.005 * (gp / gp_norm), -1.0, 1.0)
                        diff_inf = (p_new.unsqueeze(0) - p_new.unsqueeze(1)).abs().amax(dim=-1)
                        coll = (diff_inf < 0.15) & triu_mask
                        drop_row = (coll & (qm.unsqueeze(1) > qm.unsqueeze(0))).any(dim=1)
                        drop_col = (coll & (qm.unsqueeze(1) <= qm.unsqueeze(0))).any(dim=0)
                        drop_mask = drop_row | drop_col
                        rand_p = torch.empty_like(p_new).uniform_(-1.0, 1.0)
                        particles.copy_(torch.where(drop_mask.unsqueeze(-1), rand_p, p_new))

                soft_update(actor_t, actor)
                soft_update(critic_t, critic)

        if step == 25_000:
            print(f"[{task} | {arm} | s{seed} | @25000 | {time.time() - t0 - eval_time_total:.1f}s] speed_heartbeat", flush=True)
        if step % eval_every == 0 or step == total_steps:
            te0 = time.time()
            train_wall_sec = round(te0 - t0 - eval_time_total, 2)
            ev_fast = eval_suite2_policy(task, actor, device, dense=False, base_seed=9000 + seed * 10)
            ev_fast["step"] = int(step)
            ev_fast["train_wall_sec"] = train_wall_sec
            if last_w_stats is not None:
                ev_fast["qp_stats"] = last_w_stats
            curve.append(ev_fast)
            eval_time_total += time.time() - te0
            extra = f" qp={last_w_stats}" if last_w_stats is not None else ""
            print(
                f"[{task} | {tag} | s{seed} | @{step} | {train_wall_sec:.0f}s] "
                f"wc={ev_fast['worst_case_return']:.1f} cvar10={ev_fast['cvar10_return']:.1f} "
                f"mean={ev_fast['mean_return']:.1f} nom={ev_fast['nominal_return']:.1f}{extra}",
                flush=True,
            )

    # Final dense evaluation (10x10x10 = 1000 points for 3D; 268 pts for 6D)
    final_dense = eval_suite2_policy(task, actor, device, dense=True, base_seed=20000 + seed * 1000)
    env.close()
    total_train_sec = round(time.time() - t0 - eval_time_total, 2)

    rec = {
        "task": task,
        "arm": tag,
        "base_arm": arm,
        "alpha_tr": float(alpha_tr),
        "eta_w": float(eta_w),
        "beta_ood": float(beta_ood),
        "seed": int(seed),
        "total_steps": int(total_steps),
        "train_wall_sec": total_train_sec,
        "train_last20_ep_mean": round(float(np.mean(ep_returns[-20:])), 2) if ep_returns else None,
        "process_curve_fast": curve,
        "final_dense_eval": final_dense,
    }
    atomic_write_json_no_bom(out_dir / f"{task}_{tag}_s{seed}.json", rec)
    print(
        f"=== DONE [{task} | {tag} | s{seed}] train={total_train_sec:.0f}s "
        f"DENSE({final_dense['n_eval_points']}) wc={final_dense['worst_case_return']:.1f} "
        f"cvar05={final_dense['cvar05_return']:.1f} cvar10={final_dense['cvar10_return']:.1f} "
        f"mean={final_dense['mean_return']:.1f} nom={final_dense['nominal_return']:.1f} ===",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["halfcheetah3", "walker2d3", "halfcheetah6d"])
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102])
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--alpha-tr", type=float, default=0.5)
    ap.add_argument("--arm-suffix", type=str, default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_info = enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    enforce_fp32_no_tf32()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")

    guards = verify_task_guards(args.task, args.arms)
    print(f"[Stage-0b START] task={args.task} gpu={torch.cuda.get_device_name(0)} arms={args.arms} seeds={args.seeds} steps={args.steps}", flush=True)

    all_records = []
    # Seed-major order so seed 101 finishes ALL arms first for fast early visibility!
    for seed in args.seeds:
        for arm in args.arms:
            tag = f"{arm}{args.arm_suffix}" if args.arm_suffix else arm
            ckpt_file = out_dir / f"{args.task}_{tag}_s{seed}.json"
            if ckpt_file.exists():
                print(f"[SKIP EXISTING] {ckpt_file.name}", flush=True)
                rec = json.loads(ckpt_file.read_text(encoding="utf-8"))
            else:
                rec = train_arm_seed(
                    args.task, arm, seed, args.steps, args.eval_every, device, out_dir,
                    alpha_tr=args.alpha_tr, arm_tag=tag,
                )
            all_records.append(rec)

        # Write live summary after each completed seed
        by_arm: dict[str, list[dict[str, Any]]] = {}
        for r in all_records:
            by_arm.setdefault(r["arm"], []).append(r)
        agg = {}
        for a, recs in by_arm.items():
            agg[a] = {
                "n_seeds": len(recs),
                "seeds": [r["seed"] for r in recs],
                "mean_train_wall_sec": round(float(np.mean([r["train_wall_sec"] for r in recs])), 1),
                "dense_worst_case_mean": round(float(np.mean([r["final_dense_eval"]["worst_case_return"] for r in recs])), 2),
                "dense_cvar05_mean": round(float(np.mean([r["final_dense_eval"]["cvar05_return"] for r in recs])), 2),
                "dense_cvar10_mean": round(float(np.mean([r["final_dense_eval"]["cvar10_return"] for r in recs])), 2),
                "dense_mean_return_mean": round(float(np.mean([r["final_dense_eval"]["mean_return"] for r in recs])), 2),
                "dense_nominal_mean": round(float(np.mean([r["final_dense_eval"]["nominal_return"] for r in recs])), 2),
            }
        summary = {
            "experiment_id": "AR102-03",
            "stage": "stage0b_suite2_probe",
            "task": args.task,
            "fp32_guard": fp32_info,
            "guards": guards,
            "steps": args.steps,
            "seeds_completed": sorted(list({r["seed"] for r in all_records})),
            "aggregate_by_arm": agg,
            "records": all_records,
        }
        atomic_write_json_no_bom(out_dir / f"stage0b_{args.task}_summary.json", summary)
        print(f"\n=== SUMMARY AFTER SEED {seed} ({args.task}) ===", flush=True)
        print(json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
