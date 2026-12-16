#!/usr/bin/env python3
"""
NV3-04 (STEIN-PG) Tier-1 Experiment Script — Strict FP32 Vectorized-Twin-Q LN-WD SAC.
Zero VLA, Zero BC, Zero Diffusion/Flow, Zero RoboDojo.

Motivation from Live Walker2d-v5 X-Ray:
  - At 60k steps of modern LN-WD SAC, scalar twin discrepancy |Q1 - Q2| / Q is only 0.86%,
    yet the twin action gradients g1 = grad_a Q1(s,a), g2 = grad_a Q2(s,a) at policy actions
    have cosine similarity cos(g1, g2) = 0.150 (81.4 deg nearly orthogonal!).
Core Operator (STEIN-PG — Zero Critic Edit, Zero 2nd-Order Backprop, Zero Hyperparam Tuning):
  - For each state s in the actor minibatch with a = pi_theta(s):
      g1 = grad_a Q1(s, a), g2 = grad_a Q2(s, a)   (pure 1st-order autograd, create_graph=False)
      gbar = 0.5 * (g1 + g2)
      gamma_stein(s) = clip( max(0, <g1, g2>) / (||gbar||^2 + eps), 0, 1 )
      w_stein(s)     = (gamma_stein(s) + tau) / mean_b(gamma_stein(s_b) + tau)   [exact mean == 1.0!]
  - Full-loss state reweighting on SAC actor objective:
      L_actor = mean_b[ sg(w_stein(s_b)) * (alpha * log pi(a_b|s_b) - min(Q1(s_b,a_b), Q2(s_b,a_b))) ]
  - Theoretical guarantees:
      1) Empirical-Bayes / James-Stein MMSE optimality: E[<g1,g2>] = E[||g*||^2] is unbiased signal energy;
         suppresses single-critic overestimation spikes by O(1/||g_spike||) (unlike CosineGate);
      2) Exact MaxEnt Boltzmann fixed-point invariance & conservative per-state KL potential
         (reweighting BOTH alpha*log_pi and Q preserves exact pi* propto exp(Q/alpha));
      3) Constant effective step size (mean w_stein == 1.0 identically, refuting "smaller actor LR");
      4) Exact G27 zero-noise identity (g1 == g2 => gamma == 1 => w_stein == 1.0000 identically).

Fair 6-Arm Steelman Matrix (identical Vectorized Twin-Q LN-SiLU-256-256 + AdamW, separate opts):
  1. Vanilla_MinQ_SAC     : standard LN-WD SAC with min(Q1, Q2)
  2. MeanQ_SAC            : actor uses 0.5*(Q1 + Q2)
  3. Softmin_SAC          : C^inf smooth LogSumExp softmin actor (-1/beta * log(0.5*(e^{-b Q1}+e^{-b Q2})))
  4. Scalar_StdGate_Veto1 : batch-normalized inverse scalar |Q1-Q2| weighting (proves scalar blind spot!)
  5. CosineGate_Veto1     : CG-PCR-QL-style batch-normalized cosine weighting (max(0, cos(g1,g2)) + tau)
  6. Ours_Stein_PG        : batch-normalized James-Stein cross-inner-product weighting
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


@dataclass
class Config:
    tasks: tuple[str, ...] = ("Walker2d-v5", "Hopper-v5")
    num_envs: int = 8
    total_steps: int = 100_000      # 100k clean env steps with batch=512 (24k critic updates, 12k actor updates)
    warmup_steps: int = 4_000
    batch_size: int = 512
    update_every: int = 8           # step 8 explicit envs once => 8 clean transitions, then 2 critic + 1 actor updates
    critic_updates_per_chunk: int = 2
    policy_delay: int = 2
    lr_sweep_steps: int = 50_000
    lr_candidates: tuple[float, ...] = (1e-4, 3e-4, 6e-4)
    gamma: float = 0.99
    tau_target: float = 0.005
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    hidden_dim: int = 256
    # Locked hyperparameters (G30: identical across all tasks & seeds, zero per-task tuning)
    stein_tau: float = 0.05
    softmin_beta: float = 0.50
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    eval_episodes: int = 20
    out_json: str = "results/nv3_04_stein_pg_tier1.json"


# ---------------------------------------------------------------------------
# Vectorized Twin-Q Network (Exact Mathematical Parity with 2 Independent MLPs,
# Single Batched Matmul [2, B, H] for 2x Faster Strict FP32 Forward & Autograd)
# ---------------------------------------------------------------------------
class VectorizedLinear(nn.Module):
    def __init__(self, n_ens: int, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_ens, in_f, out_f))
        self.bias = nn.Parameter(torch.zeros(n_ens, 1, out_f))
        for k in range(n_ens):
            nn.init.kaiming_uniform_(self.weight[k].T, a=math.sqrt(5))
            bound = 1.0 / math.sqrt(in_f)
            nn.init.uniform_(self.bias[k], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [n_ens, B, in_f] -> [n_ens, B, out_f]
        return torch.bmm(x, self.weight) + self.bias


class VectorizedLayerNorm(nn.Module):
    def __init__(self, n_ens: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_ens, 1, dim))
        self.bias = nn.Parameter(torch.zeros(n_ens, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class VectorizedTwinQ(nn.Module):
    """2 completely independent LN-SiLU-256-256 Critics computed in parallel."""
    def __init__(self, s_dim: int, a_dim: int, h: int = 256):
        super().__init__()
        self.l1 = VectorizedLinear(2, s_dim + a_dim, h)
        self.n1 = VectorizedLayerNorm(2, h)
        self.l2 = VectorizedLinear(2, h, h)
        self.n2 = VectorizedLayerNorm(2, h)
        self.l3 = VectorizedLinear(2, h, 1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # s: [B, ds], a: [B, da] -> returns [2, B]
        x = torch.cat([s, a], dim=-1).unsqueeze(0).expand(2, -1, -1)
        h = F.silu(self.n1(self.l1(x)))
        h = F.silu(self.n2(self.l2(h)))
        return self.l3(h).squeeze(-1)

    def forward_split_action(self, s: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
        # s: [B, ds], a2: [2, B, da] -> returns [2, B] (enables 1-pass autograd for both g1 & g2!)
        s2 = s.unsqueeze(0).expand(2, -1, -1)
        x = torch.cat([s2, a2], dim=-1)
        h = F.silu(self.n1(self.l1(x)))
        h = F.silu(self.n2(self.l2(h)))
        return self.l3(h).squeeze(-1)


class SquashedGaussianActor(nn.Module):
    def __init__(self, s_dim: int, a_dim: int, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
        )
        self.mu = nn.Linear(h, a_dim)
        self.log_std = nn.Linear(h, a_dim)

    def sample(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(s)
        mu = self.mu(h)
        ls = self.log_std(h).clamp(-5.0, 2.0)
        std = ls.exp()
        z = mu + std * torch.randn_like(mu)
        a = torch.tanh(z)
        # Strict .sum(dim=-1) joint action log_prob (G20)
        log_prob = (
            -0.5 * ((z - mu) / std).pow(2)
            - ls
            - 0.5 * math.log(2.0 * math.pi)
            - torch.log((1.0 - a.pow(2)).clamp_min(1e-6))
        ).sum(dim=-1)
        return a, log_prob, torch.tanh(mu)


def evaluate_policy(
    task_name: str,
    actor: SquashedGaussianActor,
    critic: VectorizedTwinQ,
    eval_seeds: list[int],
    act_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    env = gym.make(task_name)
    actor.eval()
    critic.eval()
    rets = []
    mc_discs = []
    q_preds = []
    with torch.no_grad():
        for es in eval_seeds:
            o, _ = env.reset(seed=es)
            o = np.asarray(o, dtype=np.float32)
            ep_r = 0.0
            ep_rs = []
            q0 = None
            for st in range(1000):
                ot = torch.from_numpy(o).unsqueeze(0).to(device)
                _, _, det_a = actor.sample(ot)
                if st == 0:
                    qv = critic(ot, det_a)
                    q0 = float(torch.minimum(qv[0], qv[1]).item())
                o, r, term, trunc, _ = env.step(det_a.squeeze(0).cpu().numpy() * act_scale)
                o = np.asarray(o, dtype=np.float32)
                ep_r += float(r)
                ep_rs.append(float(r))
                if term or trunc:
                    break
            g_mc = 0.0
            for ri in reversed(ep_rs):
                g_mc = ri + 0.99 * g_mc
            rets.append(ep_r)
            mc_discs.append(g_mc)
            q_preds.append(q0 if q0 is not None else 0.0)
    env.close()
    actor.train()
    critic.train()
    return {
        "eval_mean_ret": round(float(np.mean(rets)), 2),
        "eval_std_ret": round(float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0, 2),
        "q_overest_bias": round(float(np.mean(q_preds) - np.mean(mc_discs)), 2),
        "per_ep_returns": [round(float(x), 2) for x in rets],
    }


def train_single_run(
    task_name: str,
    arm: str,
    lr: float,
    seed: int,
    total_steps: int,
    cfg: Config,
    eval_seeds: list[int],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Explicit independent env list (100% immune to Gymnasium 1.4 SyncVectorEnv NEXT_STEP autoreset corruption!)
    envs = [gym.make(task_name) for _ in range(cfg.num_envs)]
    s_dim = int(envs[0].observation_space.shape[0])
    a_dim = int(envs[0].action_space.shape[0])
    act_scale = float(envs[0].action_space.high[0])

    actor = SquashedGaussianActor(s_dim, a_dim, cfg.hidden_dim).to(device)
    critic = VectorizedTwinQ(s_dim, a_dim, cfg.hidden_dim).to(device)
    critic_t = VectorizedTwinQ(s_dim, a_dim, cfg.hidden_dim).to(device)
    critic_t.load_state_dict(critic.state_dict())

    c_params = list(critic.parameters())
    ct_params = list(critic_t.parameters())
    use_fused = device.type == "cuda"
    # Strictly separate optimizers & gradient clipping (strict FP32 fused kernel)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    opt_c = torch.optim.AdamW(c_params, lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)
    target_ent = -float(a_dim)

    # GPU-resident replay buffer (zero H2D transfer during updates)
    cap = total_steps + cfg.num_envs * 4
    s_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    a_buf = torch.zeros((cap, a_dim), dtype=torch.float32, device=device)
    r_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ns_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    d_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ptr = 0
    size = 0

    obs = np.stack([np.asarray(e.reset(seed=seed + i * 31)[0], dtype=np.float32) for i, e in enumerate(envs)], axis=0)
    rng_act = np.random.default_rng(seed + 777)

    n_iters = total_steps // cfg.num_envs
    cos_hist = []
    gamma_hist = []
    w_ess_hist = []
    curve = []
    mid_step = total_steps // 2

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        if env_step <= cfg.warmup_steps:
            acts = rng_act.uniform(-1.0, 1.0, size=(cfg.num_envs, a_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                ot = torch.from_numpy(obs).to(device)
                a_t, _, _ = actor.sample(ot)
            acts = a_t.cpu().numpy()

        rews = np.empty(cfg.num_envs, dtype=np.float32)
        terms = np.empty(cfg.num_envs, dtype=np.float32)
        real_nobs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        next_obs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        for e_i, env_i in enumerate(envs):
            no, r_i, term_i, trunc_i, _ = env_i.step(acts[e_i] * act_scale)
            no = np.asarray(no, dtype=np.float32)
            rews[e_i] = float(r_i)
            terms[e_i] = 1.0 if term_i else 0.0
            real_nobs[e_i] = no
            if term_i or trunc_i:
                reset_o, _ = env_i.reset()
                next_obs[e_i] = np.asarray(reset_o, dtype=np.float32)
            else:
                next_obs[e_i] = no

        end = ptr + cfg.num_envs
        s_buf[ptr:end].copy_(torch.from_numpy(obs))
        a_buf[ptr:end].copy_(torch.from_numpy(acts))
        r_buf[ptr:end].copy_(torch.from_numpy(rews))
        ns_buf[ptr:end].copy_(torch.from_numpy(real_nobs))
        d_buf[ptr:end].copy_(torch.from_numpy(terms))
        ptr = end % cap
        size = min(size + cfg.num_envs, cap)
        obs = next_obs

        if env_step >= cfg.warmup_steps:
            alpha = log_alpha.exp().detach()
            for u in range(cfg.critic_updates_per_chunk):
                idx = torch.randint(0, size, (cfg.batch_size,), device=device)
                sb, ab, rb, nsb, db = s_buf[idx], a_buf[idx], r_buf[idx], ns_buf[idx], d_buf[idx]

                with torch.no_grad():
                    na, nlp, _ = actor.sample(nsb)
                    tq_pair = critic_t(nsb, na)
                    tq = torch.minimum(tq_pair[0], tq_pair[1]) - alpha * nlp
                    y = rb + cfg.gamma * (1.0 - db) * tq

                q_pair = critic(sb, ab)
                loss_c = F.mse_loss(q_pair[0], y) + F.mse_loss(q_pair[1], y)
                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm)
                opt_c.step()

                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                if (u + 1) % cfg.policy_delay == 0:
                    a_pi, lp_pi, _ = actor.sample(sb)
                    q_pi_pair = critic(sb, a_pi)
                    q1_pi, q2_pi = q_pi_pair[0], q_pi_pair[1]

                    if arm == "Vanilla_MinQ_SAC":
                        q_obj = torch.minimum(q1_pi, q2_pi)
                        loss_a = (alpha * lp_pi - q_obj).mean()
                    elif arm == "MeanQ_SAC":
                        q_obj = 0.5 * (q1_pi + q2_pi)
                        loss_a = (alpha * lp_pi - q_obj).mean()
                    elif arm == "Softmin_SAC":
                        # Smooth C^inf LogSumExp softmin: -1/beta * log(0.5*(exp(-b*q1) + exp(-b*q2)))
                        b = cfg.softmin_beta
                        q_obj = -(torch.logsumexp(-b * q_pi_pair, dim=0) - math.log(2.0)) / b
                        loss_a = (alpha * lp_pi - q_obj).mean()
                    elif arm == "Scalar_StdGate_Veto1":
                        # Inverse scalar discrepancy weighting (batch-normalized mean == 1.0)
                        with torch.no_grad():
                            q_gap = (q1_pi - q2_pi).abs()
                            scale_q = q_gap.mean().clamp_min(1e-4)
                            raw_w = 1.0 / (1.0 + q_gap / scale_q)
                            w_state = raw_w / raw_w.mean().clamp_min(1e-8)
                        q_obj = torch.minimum(q1_pi, q2_pi)
                        loss_a = (w_state * (alpha * lp_pi - q_obj)).mean()
                    elif arm in ("CosineGate_Veto1", "Ours_Stein_PG"):
                        # 1-pass vectorized 1st-order autograd for BOTH g1 and g2 (ZERO create_graph!)
                        a2 = a_pi.detach().unsqueeze(0).expand(2, -1, -1).clone().requires_grad_(True)
                        qv2 = critic.forward_split_action(sb, a2)
                        g2_both = torch.autograd.grad(qv2.sum(), a2, create_graph=False)[0]
                        g1, g2 = g2_both[0].detach(), g2_both[1].detach()

                        dot12 = (g1 * g2).sum(dim=-1)
                        n1 = g1.norm(dim=-1)
                        n2 = g2.norm(dim=-1)
                        cos12 = dot12 / (n1 * n2 + 1e-8)

                        if arm == "CosineGate_Veto1":
                            raw_score = cos12.clamp_min(0.0)
                        else:
                            # Exact Empirical-Bayes / James-Stein MMSE signal energy ratio!
                            gbar = 0.5 * (g1 + g2)
                            gbar_sq = gbar.pow(2).sum(dim=-1)
                            raw_score = (dot12.clamp_min(0.0) / (gbar_sq + 1e-8)).clamp(0.0, 1.0)

                        # Batch-mean-normalized full-loss state reweighting (exact mean == 1.0!)
                        w_state = (raw_score + cfg.stein_tau) / (raw_score.mean() + cfg.stein_tau)

                        if (it % 250) == 0 and u == cfg.critic_updates_per_chunk - 1:
                            cos_hist.append(float(cos12.mean().item()))
                            gamma_hist.append(float(raw_score.mean().item()))
                            w_ess_hist.append(float(1.0 / (w_state.pow(2).mean().item() + 1e-8)))

                        q_obj = torch.minimum(q1_pi, q2_pi)
                        loss_a = (w_state * (alpha * lp_pi - q_obj)).mean()
                    else:
                        raise ValueError(f"Unknown arm: {arm}")

                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    opt_a.step()

                    loss_alpha = -(log_alpha * (lp_pi.detach() + target_ent)).mean()
                    opt_alpha.zero_grad(set_to_none=True)
                    loss_alpha.backward()
                    opt_alpha.step()

        if env_step == mid_step:
            ev_mid = evaluate_policy(task_name, actor, critic, eval_seeds[:10], act_scale, device)
            curve.append({"step": env_step, "eval_mean_ret": ev_mid["eval_mean_ret"]})

    for e_i in envs:
        e_i.close()
    ev_final = evaluate_policy(task_name, actor, critic, eval_seeds, act_scale, device)
    curve.append({"step": total_steps, "eval_mean_ret": ev_final["eval_mean_ret"]})

    # Measure final pi_act_cos on 512 buffer states for all arms (for clean mechanism comparison!)
    bidx = torch.randint(0, size, (512,), device=device)
    sb_ev = s_buf[bidx]
    with torch.no_grad():
        ap_ev, _, _ = actor.sample(sb_ev)
    a2_ev = ap_ev.detach().unsqueeze(0).expand(2, -1, -1).clone().requires_grad_(True)
    qv2_ev = critic.forward_split_action(sb_ev, a2_ev)
    g2_ev = torch.autograd.grad(qv2_ev.sum(), a2_ev, create_graph=False)[0]
    final_pi_cos = float(
        ((g2_ev[0] * g2_ev[1]).sum(-1) / (g2_ev[0].norm(dim=-1) * g2_ev[1].norm(dim=-1) + 1e-8)).mean().item()
    )

    repeat_match = None
    if seed == cfg.seeds[0] and arm == "Vanilla_MinQ_SAC":
        ev_rep = evaluate_policy(task_name, actor, critic, eval_seeds[:5], act_scale, device)
        repeat_match = bool(ev_rep["per_ep_returns"] == ev_final["per_ep_returns"][:5])

    return {
        "task": task_name,
        "arm": arm,
        "lr": lr,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "final_pi_act_cos": round(final_pi_cos, 4),
        "train_cos_mean": round(float(np.mean(cos_hist)), 4) if cos_hist else None,
        "train_gamma_mean": round(float(np.mean(gamma_hist)), 4) if gamma_hist else None,
        "train_w_ess_ratio": round(float(np.mean(w_ess_hist)), 4) if w_ess_hist else 1.0,
        "repeat_match": repeat_match,
        "curve": curve,
        **ev_final,
    }


def paired_stats(ours_runs: list[dict], base_runs: list[dict]) -> dict[str, Any]:
    from scipy import stats

    o_vals = np.array([r["eval_mean_ret"] for r in ours_runs], dtype=np.float64)
    b_vals = np.array([r["eval_mean_ret"] for r in base_runs], dtype=np.float64)
    diffs = o_vals - b_vals
    n_s = len(diffs)
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n_s > 1 else 0.0
    if n_s > 1 and std_diff > 1e-12:
        t_stat, p_val = stats.ttest_rel(o_vals, b_vals)
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = 0.0, 1.0

    # Two-way (seed x eval_ep) block bootstrap 95% CI (5000 resamples)
    rng = np.random.default_rng(202704)
    o_mat = np.array([r["per_ep_returns"] for r in ours_runs], dtype=np.float64)
    b_mat = np.array([r["per_ep_returns"] for r in base_runs], dtype=np.float64)
    d_mat = o_mat - b_mat
    S, E = d_mat.shape
    boots = np.empty(5000, dtype=np.float64)
    for b in range(5000):
        si = rng.integers(0, S, size=S)
        ei = rng.integers(0, E, size=E)
        boots[b] = np.mean(d_mat[np.ix_(si, ei)])
    ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    return {
        "ours_mean": round(float(np.mean(o_vals)), 2),
        "ours_std": round(float(np.std(o_vals, ddof=1)) if n_s > 1 else 0.0, 2),
        "base_mean": round(float(np.mean(b_vals)), 2),
        "base_std": round(float(np.std(b_vals, ddof=1)) if n_s > 1 else 0.0, 2),
        "diff_mean": round(mean_diff, 2),
        "rel_pct": round(100.0 * mean_diff / max(abs(float(np.mean(b_vals))), 1e-6), 2),
        "seed_wins": int(np.sum(diffs > 0)),
        "n_seeds": n_s,
        "seed_paired_t": round(t_stat, 3),
        "seed_paired_p": round(p_val, 5),
        "twoway_boot_ci95": [round(ci_lo, 2), round(ci_hi, 2)],
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [60_000 + k for k in range(cfg.eval_episodes)]
    assert len(set(eval_seeds)) == cfg.eval_episodes
    print(f"[NV3-04 STEIN-PG] Device={device} | FP32 strict | unique_eval_seeds={len(set(eval_seeds))}", flush=True)

    arms = [
        "Vanilla_MinQ_SAC",
        "MeanQ_SAC",
        "Softmin_SAC",
        "Scalar_StdGate_Veto1",
        "CosineGate_Veto1",
        "Ours_Stein_PG",
    ]
    out_path = Path(cfg.out_json)
    report: dict[str, Any] = {
        "idea_id": "NV3-04",
        "short_name": "STEIN-PG",
        "config": asdict(cfg),
        "unique_eval_seeds": len(set(eval_seeds)),
        "tasks": {},
        "fuse1_triggered": False,
    }
    t_global = time.perf_counter()

    for t_idx, task_name in enumerate(cfg.tasks):
        print(f"\n=== TASK {t_idx + 1}/{len(cfg.tasks)}: {task_name} ===", flush=True)
        # Step 0: Independent 3-LR sweep on Vanilla_MinQ_SAC
        lr_sweep = []
        for lr in cfg.lr_candidates:
            r = train_single_run(task_name, "Vanilla_MinQ_SAC", lr, cfg.seeds[0], cfg.lr_sweep_steps, cfg, eval_seeds, device)
            lr_sweep.append({"lr": lr, "eval_mean_ret": r["eval_mean_ret"], "elapsed_s": r["elapsed_s"]})
            print(f"  [LR-Sweep] {task_name} lr={lr:.0e} ret={r['eval_mean_ret']} ({r['elapsed_s']}s)", flush=True)
        best_lr = max(lr_sweep, key=lambda x: x["eval_mean_ret"])["lr"]
        print(f"  [LR-Locked] {task_name} best_lr={best_lr:.0e}", flush=True)

        runs_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for seed in cfg.seeds:
            for arm in arms:
                r = train_single_run(task_name, arm, best_lr, seed, cfg.total_steps, cfg, eval_seeds, device)
                runs_by_arm[arm].append(r)
                print(
                    f"  [{task_name}] seed={seed} {arm:21s} | Ret={r['eval_mean_ret']:7.1f} | "
                    f"Mid={r['curve'][0]['eval_mean_ret']:7.1f} | OverEst={r['q_overest_bias']:+6.1f} | "
                    f"piCos={r['final_pi_act_cos']:.3f} | ESS={r['train_w_ess_ratio']:.3f} ({r['elapsed_s']}s)",
                    flush=True,
                )

        summary = {}
        for arm in arms:
            rs = runs_by_arm[arm]
            summary[arm] = {
                "mean_ret": round(float(np.mean([r["eval_mean_ret"] for r in rs])), 2),
                "std_ret": round(float(np.std([r["eval_mean_ret"] for r in rs], ddof=1)), 2),
                "mid_ret": round(float(np.mean([r["curve"][0]["eval_mean_ret"] for r in rs])), 2),
                "q_overest_mean": round(float(np.mean([r["q_overest_bias"] for r in rs])), 2),
                "pi_cos_mean": round(float(np.mean([r["final_pi_act_cos"] for r in rs])), 4),
                "mean_elapsed_s": round(float(np.mean([r["elapsed_s"] for r in rs])), 1),
            }

        comparisons = {
            f"Ours_vs_{b_arm}": paired_stats(runs_by_arm["Ours_Stein_PG"], runs_by_arm[b_arm])
            for b_arm in arms[:-1]
        }
        best_base_arm = max(arms[:-1], key=lambda a: summary[a]["mean_ret"])
        best_base_ret = summary[best_base_arm]["mean_ret"]
        ours_ret = summary["Ours_Stein_PG"]["mean_ret"]
        rel_net_gain = 100.0 * (ours_ret - best_base_ret) / max(abs(best_base_ret), 1e-6)

        report["tasks"][task_name] = {
            "lr_sweep": lr_sweep,
            "best_lr": best_lr,
            "summary": summary,
            "best_baseline_arm": best_base_arm,
            "net_rel_gain_pct": round(rel_net_gain, 2),
            "comparisons": comparisons,
            "runs": runs_by_arm,
        }
        atomic_write_json(out_path, report)
        print(
            f"  >>> [{task_name} SUMMARY] Ours={ours_ret:.1f} vs BestBase({best_base_arm})={best_base_ret:.1f} "
            f"(net_rel_gain={rel_net_gain:+.2f}%)",
            flush=True,
        )

        # Fuse-1 Early Stopping Gate: save GPU if Task 1 fails to beat best baseline by >= +3.0%
        if t_idx == 0 and rel_net_gain < 3.0:
            print(f"  [FUSE-1 TRIGGERED] Task 1 net_rel_gain={rel_net_gain:+.2f}% < +3.0%; stopping early.", flush=True)
            report["fuse1_triggered"] = True
            break

    report["total_elapsed_s"] = round(time.perf_counter() - t_global, 1)
    atomic_write_json(out_path, report)
    print(f"\n[NV3-04 DONE] total_elapsed_s={report['total_elapsed_s']}s saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
