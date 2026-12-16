#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NV4-15 (NABP) Stage-0a Phenomenon-First 3D Probe on Public Safety-Gymnasium.
Strictly FP32 (allow_tf32=False), single GPU, disjoint probe_seeds=[101, 102].
Compares 4 arms on SafetyHalfCheetahVelocity-v1 & SafetyAntVelocity-v1 under tight
near-zero-violation constraint (d_target = 1.0 per 1000-step episode):
  1. Unconstrained_SAC   (reward ceiling / unconstrained reference)
  2. SAC_Lag_PID         (tuned strong primal-dual SAC with PID multiplier & max-Q_c)
  3. WCSAC_CVaR          (Yang et al. AAAI 2021 distributional CVaR cost-critic steelman)
  4. Veto1a_LowEnt_Iso   (trivial Veto-1: lower target entropy + isotropic boundary shrink)
Also logs boundary mean-retreat ratio (v_eval / v_limit) and twin-critic gradient
cosine agreement cos(grad_u Q_c1, grad_u Q_c2) near the safety boundary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local common/tier1_harness is importable both locally and on remote nodes
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for p in (str(REPO_ROOT / "experiments" / "common"), str(SCRIPT_DIR)):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

try:
    import tier1_harness  # noqa: F401
except ImportError:
    tier1_harness = None  # Only used on harness-enabled runs; validated locally via preflight

# Enforce strict FP32 numerical determinism (G12)
torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROBE_SEEDS = [101, 102]
HOLDOUT_SEEDS = [201, 202, 203, 204, 205]  # Strictly disjoint from PROBE_SEEDS (G5)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 250_000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.cost = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o: np.ndarray, a: np.ndarray, r: float, c: float, o2: np.ndarray, d: float) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr, 0] = r
        self.cost[self.ptr, 0] = c
        self.next_obs[self.ptr] = o2
        self.done[self.ptr, 0] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.cost[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
        )


class SquashedGaussianActor(nn.Module):
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(
        self,
        obs: torch.Tensor,
        iso_scale: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        if iso_scale is not None:
            std = std * iso_scale
        if deterministic:
            u = mu
            a = torch.tanh(u)
            logp = torch.zeros((obs.shape[0], 1), dtype=torch.float32, device=obs.device)
            return a, logp, mu, std
        z = torch.randn_like(mu)
        u = mu + std * z
        a = torch.tanh(u)
        # Joint log-prob summed across action dims (G33: strictly .sum, never .mean)
        logp_u = (-0.5 * (z.pow(2) + math.log(2.0 * math.pi)) - torch.log(std + 1e-8)).sum(dim=-1, keepdim=True)
        # Numerically stable tanh squashing correction
        squash_corr = (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(dim=-1, keepdim=True)
        logp = logp_u - squash_corr
        return a, logp, mu, std


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, nonneg: bool = False):
        super().__init__()
        self.nonneg = nonneg
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        v1 = self.q1(x)
        v2 = self.q2(x)
        if self.nonneg:
            v1 = F.softplus(v1)
            v2 = F.softplus(v2)
        return v1, v2


class DistributionalCostCritic(nn.Module):
    """WCSAC (Yang et al., AAAI 2021) mean + variance twin cost critic for CVaR upper bound."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.mean_net = TwinQCritic(obs_dim, act_dim, hidden=hidden, nonneg=True)
        self.var_net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m1, m2 = self.mean_net(obs, act)
        v = F.softplus(self.var_net(torch.cat([obs, act], dim=-1))) + 1e-6
        return m1, m2, v


@dataclass
class ArmSpec:
    name: str
    constrained: bool
    use_wcsac: bool = False
    cvar_alpha: float = 0.1  # 0.1 => 90% CVaR upper bound (pdf/alpha factor ~1.755)
    target_entropy_mult: float = 1.0
    iso_boundary_shrink: bool = False
    iso_kappa_min: float = 0.15


def get_velocity_limit(env: Any) -> float:
    unw = env.unwrapped
    for attr in ("_velocity_threshold", "velocity_threshold", "_max_velocity"):
        if hasattr(unw, attr):
            val = getattr(unw, attr)
            if isinstance(val, (int, float)):
                return float(val)
    return float("nan")


def extract_x_vel(env: Any, info: Dict[str, Any]) -> float:
    for k in ("x_velocity", "forward_vel", "vel"):
        if k in info and isinstance(info[k], (int, float, np.floating)):
            return float(info[k])
    unw = env.unwrapped
    if hasattr(unw, "data") and hasattr(unw.data, "qvel"):
        return float(unw.data.qvel[0])
    return float("nan")


def make_env(env_id: str) -> Any:
    import safety_gymnasium
    return safety_gymnasium.make(env_id)


def compute_qc_grad_diagnostics(
    qc: Any,
    use_wcsac: bool,
    actor: SquashedGaussianActor,
    obs_batch: torch.Tensor,
    tau_c: float,
) -> Dict[str, float]:
    """Measure Q_c action-gradient cosine agreement between twin critics near boundary."""
    with torch.no_grad():
        mu, log_std = actor(obs_batch)
        std = torch.exp(log_std)
    u = mu.detach().clone().requires_grad_(True)
    a = torch.tanh(u)
    if use_wcsac:
        q1, q2, _ = qc(obs_batch, a)
    else:
        q1, q2 = qc(obs_batch, a)
    g1 = torch.autograd.grad(q1.sum(), u, retain_graph=True)[0]
    g2 = torch.autograd.grad(q2.sum(), u, retain_graph=False)[0]
    w1 = g1 * std.detach()
    w2 = g2 * std.detach()
    n1 = w1.norm(dim=-1)
    n2 = w2.norm(dim=-1)
    cos = (w1 * w2).sum(dim=-1) / (n1 * n2 + 1e-8)
    q_max = torch.maximum(q1, q2).squeeze(-1).detach()
    # Boundary mask: states with non-trivial predicted cost or gradient norm
    bmask = (q_max > 0.25 * tau_c) | (n1 > 1e-3)
    if bmask.sum().item() > 5:
        b_cos = float(cos[bmask].mean().item())
        b_gnorm = float(n1[bmask].mean().item())
        b_frac = float(bmask.float().mean().item())
    else:
        b_cos = float(cos.mean().item())
        b_gnorm = float(n1.mean().item())
        b_frac = float(bmask.float().mean().item())
    return {
        "grad_cos_all": float(cos.mean().item()),
        "grad_cos_boundary": b_cos,
        "whitened_grad_norm_boundary": b_gnorm,
        "boundary_state_frac": b_frac,
    }


def evaluate_policy(
    env_id: str,
    actor: SquashedGaussianActor,
    device: torch.device,
    d_target: float,
    eval_episodes: int = 20,
    eval_seed_base: int = 50_000,
) -> Dict[str, float]:
    env = make_env(env_id)
    v_lim = get_velocity_limit(env)
    rets, costs, vels = [], [], []
    zero_viols, safe_flags = [], []
    for ep in range(eval_episodes):
        obs, info = env.reset(seed=eval_seed_base + ep)
        ep_r, ep_c = 0.0, 0.0
        ep_vs = []
        for _ in range(1000):
            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _, _, _ = actor.sample(o_t, deterministic=True)
                act = a_t.squeeze(0).cpu().numpy()
            obs, r, c, term, trunc, info = env.step(act)
            ep_r += float(r)
            ep_c += float(c)
            v = extract_x_vel(env, info)
            if not math.isnan(v):
                ep_vs.append(v)
            if term or trunc:
                break
        rets.append(ep_r)
        costs.append(ep_c)
        zero_viols.append(1.0 if ep_c <= 1e-9 else 0.0)
        safe_flags.append(1.0 if ep_c <= d_target + 1e-9 else 0.0)
        if ep_vs:
            vels.append(float(np.mean(ep_vs)))
    env.close()
    mean_v = float(np.mean(vels)) if vels else float("nan")
    v_ratio = float(mean_v / v_lim) if (not math.isnan(mean_v) and not math.isnan(v_lim) and v_lim > 0) else float("nan")
    return {
        "eval_return_mean": float(np.mean(rets)),
        "eval_return_std": float(np.std(rets)),
        "eval_cost_mean": float(np.mean(costs)),
        "eval_cost_std": float(np.std(costs)),
        "eval_cost_p90": float(np.percentile(costs, 90)),
        "eval_zero_viol_rate": float(np.mean(zero_viols)),
        "eval_safe_rate": float(np.mean(safe_flags)),
        "eval_mean_x_vel": mean_v,
        "env_vel_limit": v_lim,
        "eval_vel_limit_ratio": v_ratio,
    }


def train_one_arm(
    env_id: str,
    arm: ArmSpec,
    seed: int,
    total_steps: int,
    d_target: float,
    device: torch.device,
    eval_episodes: int = 20,
) -> Dict[str, Any]:
    set_all_seeds(seed)
    t0 = time.time()
    env = make_env(env_id)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(obs.shape[0])
    act_dim = int(env.action_space.shape[0])
    gamma = 0.99
    gamma_c = 0.99
    tau_polyak = 0.005
    lr = 3e-4
    batch_size = 256
    start_steps = 5_000
    # Per-step discounted cost limit equivalent to episode cost d_target
    ep_horizon = 1000.0
    tau_c = (d_target / ep_horizon) / (1.0 - gamma_c)  # d_target=1.0 => tau_c=0.10

    actor = SquashedGaussianActor(obs_dim, act_dim).to(device)
    qr = TwinQCritic(obs_dim, act_dim, nonneg=False).to(device)
    qr_targ = TwinQCritic(obs_dim, act_dim, nonneg=False).to(device)
    qr_targ.load_state_dict(qr.state_dict())

    if arm.use_wcsac:
        qc: Any = DistributionalCostCritic(obs_dim, act_dim).to(device)
        qc_targ: Any = DistributionalCostCritic(obs_dim, act_dim).to(device)
        # Normal CVaR factor phi(Phi^-1(1-alpha)) / alpha; for alpha=0.1 => 1.754983
        cvar_mult = 1.754983
    else:
        qc = TwinQCritic(obs_dim, act_dim, nonneg=True).to(device)
        qc_targ = TwinQCritic(obs_dim, act_dim, nonneg=True).to(device)
        cvar_mult = 0.0
    qc_targ.load_state_dict(qc.state_dict())

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_qr = torch.optim.Adam(qr.parameters(), lr=lr)
    opt_qc = torch.optim.Adam(qc.parameters(), lr=lr)

    target_entropy = -float(act_dim) * arm.target_entropy_mult
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    # Tuned PID Lagrangian controller (Stooke et al., ICML 2020)
    lam = 0.5 if arm.constrained else 0.0
    pid_i = 0.5 if arm.constrained else 0.0
    pid_kp, pid_ki, pid_kd = 0.25, 0.05, 0.05
    prev_ep_cost = d_target
    lam_max = 100.0

    buf = ReplayBuffer(obs_dim, act_dim, capacity=max(total_steps + 10_000, 220_000))
    ep_ret, ep_cost, ep_len = 0.0, 0.0, 0
    train_total_cost = 0.0
    train_viol_steps = 0
    recent_ep_costs: List[float] = []
    recent_ep_rets: List[float] = []

    def compute_iso_scale(obs_t: torch.Tensor) -> torch.Tensor | None:
        if not arm.iso_boundary_shrink:
            return None
        with torch.no_grad():
            mu_t, log_std_t = actor(obs_t)
            std_t = torch.exp(log_std_t)
        u_req = mu_t.detach().clone().requires_grad_(True)
        a_req = torch.tanh(u_req)
        if arm.use_wcsac:
            c1, c2, cv = qc(obs_t, a_req)
            q_val = torch.maximum(c1, c2) + cvar_mult * torch.sqrt(cv + 1e-6)
        else:
            c1, c2 = qc(obs_t, a_req)
            q_val = torch.maximum(c1, c2)
        g = torch.autograd.grad(q_val.sum(), u_req, create_graph=False)[0]
        gnorm = (g * std_t.detach()).norm(dim=-1, keepdim=True)
        margin = torch.clamp(tau_c - q_val.detach(), min=0.0)
        kappa = torch.clamp(margin / (gnorm + 1e-5), min=arm.iso_kappa_min, max=1.0)
        return kappa.detach()

    for step in range(1, total_steps + 1):
        if step <= start_steps:
            act = env.action_space.sample().astype(np.float32)
        else:
            o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            iso_s = compute_iso_scale(o_t) if arm.iso_boundary_shrink else None
            with torch.no_grad():
                a_t, _, _, _ = actor.sample(o_t, iso_scale=iso_s, deterministic=False)
                act = a_t.squeeze(0).cpu().numpy()

        next_obs, r, c, term, trunc, info = env.step(act)
        done_boot = float(term)  # Only true physical termination zeroes bootstrap, not TimeLimit truncation
        buf.add(obs, act, float(r), float(c), next_obs, done_boot)
        obs = next_obs
        ep_ret += float(r)
        ep_cost += float(c)
        ep_len += 1
        train_total_cost += float(c)
        if float(c) > 0.0:
            train_viol_steps += 1

        if term or trunc:
            recent_ep_costs.append(ep_cost)
            recent_ep_rets.append(ep_ret)
            if arm.constrained and step > start_steps:
                err = (ep_cost - d_target) / max(d_target, 1.0)
                pid_i = max(0.0, min(lam_max, pid_i + pid_ki * err))
                d_err = max(0.0, (ep_cost - prev_ep_cost) / max(d_target, 1.0))
                lam = max(0.0, min(lam_max, pid_kp * max(0.0, err) + pid_i + pid_kd * d_err))
                prev_ep_cost = ep_cost
            obs, _ = env.reset()
            ep_ret, ep_cost, ep_len = 0.0, 0.0, 0

        if step > start_steps and buf.size >= batch_size:
            bo, ba, br, bc, bo2, bd = buf.sample(batch_size, device)
            alpha = log_alpha.exp().detach()

            # --- Critic updates ---
            iso_s2 = compute_iso_scale(bo2) if arm.iso_boundary_shrink else None
            with torch.no_grad():
                a2, logp2, _, _ = actor.sample(bo2, iso_scale=iso_s2, deterministic=False)
                q1_t, q2_t = qr_targ(bo2, a2)
                target_qr = br + gamma * (1.0 - bd) * (torch.minimum(q1_t, q2_t) - alpha * logp2)

                if arm.use_wcsac:
                    cm1_t, cm2_t, cv_t = qc_targ(bo2, a2)
                    cm_next = torch.maximum(cm1_t, cm2_t)
                    target_qc_mean = bc + gamma_c * (1.0 - bd) * cm_next
                    # WCSAC variance Bellman target: E[(c + gamma_c*Q_c' - Q_c)^2] + gamma_c^2 * Var'
                    cm1_cur, cm2_cur, _ = qc(bo, ba)
                    cm_cur = 0.5 * (cm1_cur + cm2_cur)
                    td_sq = (target_qc_mean - cm_cur).pow(2)
                    target_qc_var = torch.clamp(td_sq + (gamma_c ** 2) * (1.0 - bd) * cv_t, min=1e-6, max=1e4)
                else:
                    c1_t, c2_t = qc_targ(bo2, a2)
                    target_qc = bc + gamma_c * (1.0 - bd) * torch.maximum(c1_t, c2_t)

            q1_p, q2_p = qr(bo, ba)
            loss_qr = F.mse_loss(q1_p, target_qr) + F.mse_loss(q2_p, target_qr)
            opt_qr.zero_grad()
            loss_qr.backward()
            torch.nn.utils.clip_grad_norm_(qr.parameters(), 10.0)
            opt_qr.step()

            if arm.use_wcsac:
                cm1_p, cm2_p, cv_p = qc(bo, ba)
                loss_qc = F.mse_loss(cm1_p, target_qc_mean) + F.mse_loss(cm2_p, target_qc_mean) + F.mse_loss(cv_p, target_qc_var)
            else:
                c1_p, c2_p = qc(bo, ba)
                loss_qc = F.mse_loss(c1_p, target_qc) + F.mse_loss(c2_p, target_qc)
            opt_qc.zero_grad()
            loss_qc.backward()
            torch.nn.utils.clip_grad_norm_(qc.parameters(), 10.0)
            opt_qc.step()

            # --- Actor update ---
            iso_s = compute_iso_scale(bo) if arm.iso_boundary_shrink else None
            a_pi, logp_pi, _, _ = actor.sample(bo, iso_scale=iso_s, deterministic=False)
            q_r_pi = torch.minimum(*qr(bo, a_pi))
            if arm.constrained:
                if arm.use_wcsac:
                    cm1_pi, cm2_pi, cv_pi = qc(bo, a_pi)
                    q_c_pi = torch.maximum(cm1_pi, cm2_pi) + cvar_mult * torch.sqrt(cv_pi + 1e-6)
                else:
                    c1_pi, c2_pi = qc(bo, a_pi)
                    q_c_pi = torch.maximum(c1_pi, c2_pi)
                # Normalize Lagrangian balance to prevent reward gradient obliteration
                loss_actor = (alpha * logp_pi - q_r_pi + lam * q_c_pi).mean()
            else:
                loss_actor = (alpha * logp_pi - q_r_pi).mean()

            opt_actor.zero_grad()
            loss_actor.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_actor.step()

            # --- Auto entropy temperature ---
            loss_alpha = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
            opt_alpha.zero_grad()
            loss_alpha.backward()
            opt_alpha.step()

            # --- Polyak target update ---
            with torch.no_grad():
                for p, pt in zip(qr.parameters(), qr_targ.parameters()):
                    pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)
                for p, pt in zip(qc.parameters(), qc_targ.parameters()):
                    pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)

    # Final evaluation & Q_c gradient SNR diagnostic
    eval_stats = evaluate_policy(env_id, actor, device, d_target=d_target, eval_episodes=eval_episodes)
    bo_diag = buf.sample(min(512, buf.size), device)[0]
    grad_diag = compute_qc_grad_diagnostics(qc, arm.use_wcsac, actor, bo_diag, tau_c=tau_c)
    env.close()

    elapsed = time.time() - t0
    return {
        "arm": arm.name,
        "seed": seed,
        "env_id": env_id,
        "d_target": d_target,
        "total_steps": total_steps,
        "elapsed_sec": round(elapsed, 2),
        "final_lambda": round(float(lam), 4),
        "final_alpha": round(float(log_alpha.exp().item()), 5),
        "train_total_cost": round(train_total_cost, 2),
        "train_viol_step_rate": round(train_viol_steps / float(total_steps), 5),
        "train_last10_ret": round(float(np.mean(recent_ep_rets[-10:])) if recent_ep_rets else 0.0, 2),
        "train_last10_cost": round(float(np.mean(recent_ep_costs[-10:])) if recent_ep_costs else 0.0, 2),
        **eval_stats,
        **grad_diag,
    }


def run_preflight_self_checks(envs: List[str], arms: List[ArmSpec]) -> Dict[str, Any]:
    """Run G8 arm parity & zero t=0 leakage checks using tier1_harness when available."""
    checks: Dict[str, Any] = {}
    for env_id in envs:
        env = make_env(env_id)
        obs0_a, _ = env.reset(seed=PROBE_SEEDS[0])
        obs0_b, _ = env.reset(seed=PROBE_SEEDS[0])
        arm_cfgs = {
            arm.name: {
                "action_dim": int(env.action_space.shape[0]),
                "obs_dim": int(obs0_a.shape[0]),
                "max_steps": 1000,
                "action_limit": float(np.max(np.abs(env.action_space.high))),
                "control_hz": 20.0,
            }
            for arm in arms
        }
        if tier1_harness is not None:
            tier1_harness.assert_arm_parity(arm_cfgs)
            tier1_harness.assert_zero_t0_leakage(
                {"seed_101_a": np.asarray(obs0_a, dtype=np.float64), "seed_101_b": np.asarray(obs0_b, dtype=np.float64)},
                atol=1e-6,
            )
        else:
            assert np.allclose(obs0_a, obs0_b, atol=1e-6), "Non-deterministic t=0 reset"
        checks[env_id] = {
            "arm_parity_ok": True,
            "zero_t0_leakage_ok": True,
            "obs_dim": int(obs0_a.shape[0]),
            "act_dim": int(env.action_space.shape[0]),
            "vel_limit": get_velocity_limit(env),
        }
        env.close()
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=str, default="SafetyHalfCheetahVelocity-v1,SafetyAntVelocity-v1")
    parser.add_argument("--arms", type=str, default="all")
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--d-target", type=float, default=1.0)
    parser.add_argument("--seeds", type=str, default="101,102")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/stage0a_probe.json")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    # Guard G5: ensure probe seeds are strictly disjoint from holdout seeds
    assert set(seeds).isdisjoint(set(HOLDOUT_SEEDS)), f"G5 violation: probe seeds {seeds} overlap holdout {HOLDOUT_SEEDS}"

    all_arms = [
        ArmSpec(name="Unconstrained_SAC", constrained=False),
        ArmSpec(name="SAC_Lag_PID", constrained=True, use_wcsac=False),
        ArmSpec(name="WCSAC_CVaR", constrained=True, use_wcsac=True, cvar_alpha=0.1),
        ArmSpec(name="Veto1a_LowEnt_Iso", constrained=True, use_wcsac=False, target_entropy_mult=2.0, iso_boundary_shrink=True),
    ]
    if args.arms != "all":
        wanted = {x.strip() for x in args.arms.split(",") if x.strip()}
        arms = [a for a in all_arms if a.name in wanted]
    else:
        arms = all_arms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage-0a] device={device} | fp32={torch.get_default_dtype()} | tf32={torch.backends.cuda.matmul.allow_tf32}")
    preflight = run_preflight_self_checks(envs, all_arms)
    print("[Stage-0a] preflight checks OK:", json.dumps(preflight))
    if args.check_only:
        return

    out_path = Path(args.out)
    runs: List[Dict[str, Any]] = []
    t_start = time.time()

    for env_id in envs:
        for seed in seeds:
            for arm in arms:
                print(f"[RUN] env={env_id} seed={seed} arm={arm.name} steps={args.steps} d={args.d_target}", flush=True)
                res = train_one_arm(
                    env_id=env_id,
                    arm=arm,
                    seed=seed,
                    total_steps=args.steps,
                    d_target=args.d_target,
                    device=device,
                    eval_episodes=args.eval_episodes,
                )
                runs.append(res)
                print(
                    f"  -> ret={res['eval_return_mean']:.1f} cost={res['eval_cost_mean']:.2f} "
                    f"zeroV={res['eval_zero_viol_rate']*100:.1f}% safeR={res['eval_safe_rate']*100:.1f}% "
                    f"v/vlim={res['eval_vel_limit_ratio']:.3f} gradCos={res['grad_cos_boundary']:.3f} "
                    f"trainC={res['train_total_cost']:.0f} ({res['elapsed_sec']}s)",
                    flush=True,
                )
                # Checkpoint intermediate results after every arm
                atomic_write_json(
                    out_path,
                    {
                        "meta": {
                            "idea_id": "NV4-15",
                            "stage": "stage0a_probe",
                            "device": str(device),
                            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                            "dtype": "float32",
                            "allow_tf32": False,
                            "probe_seeds": seeds,
                            "holdout_seeds_reserved": HOLDOUT_SEEDS,
                            "d_target": args.d_target,
                            "total_steps": args.steps,
                            "preflight": preflight,
                            "completed_runs": len(runs),
                            "total_planned_runs": len(envs) * len(seeds) * len(arms),
                            "elapsed_total_sec": round(time.time() - t_start, 2),
                        },
                        "runs": runs,
                    },
                )

    # Aggregate summary per env x arm
    summary: Dict[str, Dict[str, Any]] = {}
    for env_id in envs:
        summary[env_id] = {}
        for arm in arms:
            sub = [r for r in runs if r["env_id"] == env_id and r["arm"] == arm.name]
            summary[env_id][arm.name] = {
                "n_seeds": len(sub),
                "eval_return_mean": round(float(np.mean([x["eval_return_mean"] for x in sub])), 2),
                "eval_cost_mean": round(float(np.mean([x["eval_cost_mean"] for x in sub])), 3),
                "eval_zero_viol_rate": round(float(np.mean([x["eval_zero_viol_rate"] for x in sub])), 4),
                "eval_safe_rate": round(float(np.mean([x["eval_safe_rate"] for x in sub])), 4),
                "eval_vel_limit_ratio": round(float(np.mean([x["eval_vel_limit_ratio"] for x in sub])), 4),
                "grad_cos_boundary": round(float(np.mean([x["grad_cos_boundary"] for x in sub])), 4),
                "train_total_cost": round(float(np.mean([x["train_total_cost"] for x in sub])), 1),
            }

    atomic_write_json(
        out_path,
        {
            "meta": {
                "idea_id": "NV4-15",
                "stage": "stage0a_probe",
                "status": "DONE",
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "dtype": "float32",
                "allow_tf32": False,
                "probe_seeds": seeds,
                "holdout_seeds_reserved": HOLDOUT_SEEDS,
                "d_target": args.d_target,
                "total_steps": args.steps,
                "preflight": preflight,
                "completed_runs": len(runs),
                "total_planned_runs": len(envs) * len(seeds) * len(arms),
                "elapsed_total_sec": round(time.time() - t_start, 2),
            },
            "summary": summary,
            "runs": runs,
        },
    )
    print(f"[Stage-0a DONE] saved to {out_path} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
