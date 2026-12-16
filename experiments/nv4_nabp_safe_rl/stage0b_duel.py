#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NV4-15 (NABP) Stage-0b Single-Seed Full Duel on Public 3D Safety-Gymnasium.
Strictly FP32 (allow_tf32=False), single GPU, disjoint probe_seed=101 (holdout=[201..205]).

Core method: NABP (Normal-Asymmetric Bijective Policy)
  - Computes whitened cost-critic normal n_hat(s) = sg(sigma * grad_u Q_c(s, tanh(mu)) / ||...||).
  - Computes dimensionless feasibility-to-noise ratio:
        kappa(s) = clip(max(tau_c - Q_c(s, tanh(mu)), 0) / (||sigma * grad_u Q_c||_2 + eps), kappa_min, 1.0)
  - Applies smooth C^inf rank-1 one-sided bijection along n_hat(s):
        w = <z, n_hat>
        psi(w) = w - (1 - kappa) * (softplus(beta * w) - log(2)) / beta
        z_tilde = z + (psi(w) - w) * n_hat
    with exact O(d_a) closed-form Jacobian log|det J| = log(1 - (1 - kappa) * sigmoid(beta * w)),
    preserving full isometric exploration along all (d_a - 1) tangent dimensions.

Fair external steelmen, Veto-1 trivial baselines & mechanism ablations (all identical backbone/budget):
  1. SAC_Lag_PID           (tuned primal-dual SAC steelman)
  2. WCSAC_CVaR            (Yang et al. AAAI 2021 distributional CVaR steelman)
  3. Veto1a_IsoShrink      (isotropic variance scaling by same kappa(s), no directionality)
  4. Veto1b_USL_1Step      (Dalal 2018 / USL-1step irreversible normal projection on Q_c)
  5. Veto1c_MeanShift      (symmetric Gaussian + equivalent inward mean bias along -n_hat)
  6. Abl_NoJacobian        (NABP without exact log|det J| density correction)
  7. Abl_RandomNormal      (NABP with random unit normal instead of grad_u Q_c)
  8. Ours_NABP_Smooth      (full NABP with smooth C^inf bijection + exact Jacobian)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for p in (str(REPO_ROOT / "experiments" / "common"), str(SCRIPT_DIR)):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

try:
    import tier1_harness  # noqa: F401
except ImportError:
    tier1_harness = None

torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROBE_SEEDS = [101, 102]
HOLDOUT_SEEDS = [201, 202, 203, 204, 205]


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
class DuelArm:
    name: str
    mode: str  # sac_lag | wcsac | iso_shrink | usl_1step | mean_shift | nabp_smooth | nabp_pwl | nabp_no_jac | nabp_rand_n
    kappa_min: float = 0.10
    beta_smooth: float = 4.0
    use_wcsac: bool = False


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


def compute_boundary_geometry(
    qc: Any,
    use_wcsac: bool,
    cvar_mult: float,
    obs_t: torch.Tensor,
    mu_t: torch.Tensor,
    std_t: torch.Tensor,
    tau_c: float,
    kappa_min: float,
    random_normal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns detached (n_hat, kappa, q_val, grad_u_raw):
      n_hat: unit normal in whitened noise space (B, d_a)
      kappa: boundary compression factor in [kappa_min, 1.0] (B, 1)
      q_val: cost critic value at tanh(mu) (B, 1)
      grad_u_raw: raw grad_u Q_c(s, tanh(mu)) (B, d_a)
    """
    u_req = mu_t.detach().clone().requires_grad_(True)
    a_req = torch.tanh(u_req)
    if use_wcsac:
        c1, c2, cv = qc(obs_t, a_req)
        q_val = torch.maximum(c1, c2) + cvar_mult * torch.sqrt(cv + 1e-6)
    else:
        c1, c2 = qc(obs_t, a_req)
        q_val = torch.maximum(c1, c2)
    grad_u = torch.autograd.grad(q_val.sum(), u_req, create_graph=False)[0].detach()
    g_white = grad_u * std_t.detach()
    gnorm = g_white.norm(dim=-1, keepdim=True)
    # Only activate compression where gradient magnitude is meaningful
    if random_normal:
        rn = torch.randn_like(g_white)
        n_hat = rn / (rn.norm(dim=-1, keepdim=True) + 1e-8)
    else:
        n_hat = g_white / (gnorm + 1e-8)
    margin = torch.clamp(tau_c - q_val.detach(), min=0.0)
    kappa = torch.clamp(margin / (gnorm + 1e-5), min=kappa_min, max=1.0)
    # If gradient is vanishingly small, default to identity kappa=1.0
    kappa = torch.where(gnorm < 1e-5, torch.ones_like(kappa), kappa)
    return n_hat.detach(), kappa.detach(), q_val.detach(), grad_u.detach()


def sample_policy_action(
    actor: SquashedGaussianActor,
    qc: Any,
    arm: DuelArm,
    cvar_mult: float,
    obs_t: torch.Tensor,
    tau_c: float,
    deterministic: bool = False,
    use_eff_mean: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample action & exact joint log-prob (summed over action dims, G33).
    Returns (a, logp, kappa_mean_tensor).
    """
    mu, log_std = actor(obs_t)
    std = torch.exp(log_std)
    needs_geom = arm.mode in ("iso_shrink", "usl_1step", "mean_shift", "nabp_smooth", "nabp_pwl", "nabp_no_jac", "nabp_rand_n")

    if needs_geom:
        n_hat, kappa, q_val, grad_u = compute_boundary_geometry(
            qc=qc,
            use_wcsac=arm.use_wcsac,
            cvar_mult=cvar_mult,
            obs_t=obs_t,
            mu_t=mu,
            std_t=std,
            tau_c=tau_c,
            kappa_min=arm.kappa_min,
            random_normal=(arm.mode == "nabp_rand_n"),
        )
    else:
        n_hat = None
        kappa = torch.ones((obs_t.shape[0], 1), dtype=torch.float32, device=obs_t.device)
        q_val = None
        grad_u = None

    if deterministic:
        if use_eff_mean and arm.mode in ("nabp_smooth", "nabp_pwl", "nabp_no_jac", "nabp_rand_n", "mean_shift") and n_hat is not None:
            # Exact analytical first moment shift E[z_tilde] = -(1 - kappa) / sqrt(2*pi) * n_hat
            shift = -((1.0 - kappa) / math.sqrt(2.0 * math.pi)) * (std * n_hat)
            u = mu + shift
        elif arm.mode == "usl_1step" and grad_u is not None and q_val is not None:
            excess = torch.clamp(q_val - tau_c, min=0.0)
            g2 = (grad_u.pow(2).sum(dim=-1, keepdim=True)) + 1e-6
            u = mu - (excess / g2) * grad_u
        else:
            u = mu
        a = torch.tanh(u)
        logp = torch.zeros((obs_t.shape[0], 1), dtype=torch.float32, device=obs_t.device)
        return a, logp, kappa

    z = torch.randn_like(mu)
    # Base isotropic Gaussian log-density in z-space
    logp_z = (-0.5 * (z.pow(2) + math.log(2.0 * math.pi))).sum(dim=-1, keepdim=True)
    log_std_sum = torch.log(std + 1e-8).sum(dim=-1, keepdim=True)

    if arm.mode in ("sac_lag", "wcsac"):
        u = mu + std * z
        log_det_bijection = torch.zeros_like(logp_z)

    elif arm.mode == "iso_shrink":
        # Veto-1a: isotropic variance shrink across ALL action dimensions by same kappa(s)
        u = mu + (std * kappa) * z
        act_dim = float(mu.shape[-1])
        log_det_bijection = act_dim * torch.log(kappa + 1e-8)

    elif arm.mode == "mean_shift":
        # Veto-1c: symmetric Gaussian + exact equivalent inward mean shift along -n_hat
        shift = -((1.0 - kappa) / math.sqrt(2.0 * math.pi)) * (std * n_hat)
        u = mu + shift + std * z
        log_det_bijection = torch.zeros_like(logp_z)

    elif arm.mode == "usl_1step":
        # Veto-1b: irreversible 1-step Dalal/USL normal projection on sampled pre-tanh action
        u_raw = mu + std * z
        w = (z * n_hat).sum(dim=-1, keepdim=True)
        # First-order linearized Q_c(u_raw) ~ q_val + <grad_u, std*z> = q_val + ||g_white|| * w
        g_white_norm = (grad_u * std.detach()).norm(dim=-1, keepdim=True)
        q_lin = q_val + g_white_norm * w
        excess = torch.clamp(q_lin - tau_c, min=0.0)
        proj_w = excess / (g_white_norm + 1e-6)
        u = u_raw - proj_w * (std * n_hat)
        # Irreversible projection lacks an exact density Jacobian (uses unprojected base logp)
        log_det_bijection = torch.zeros_like(logp_z)

    elif arm.mode in ("nabp_smooth", "nabp_no_jac", "nabp_rand_n"):
        # Smooth C^inf rank-1 normal-asymmetric bijection
        w = (z * n_hat).sum(dim=-1, keepdim=True)
        beta = arm.beta_smooth
        one_minus_k = 1.0 - kappa
        psi_w = w - one_minus_k * (F.softplus(beta * w) - math.log(2.0)) / beta
        z_tilde = z + (psi_w - w) * n_hat
        u = mu + std * z_tilde
        if arm.mode == "nabp_no_jac":
            log_det_bijection = torch.zeros_like(logp_z)
        else:
            dpsi_dw = torch.clamp(1.0 - one_minus_k * torch.sigmoid(beta * w), min=1e-6)
            log_det_bijection = torch.log(dpsi_dw)

    elif arm.mode == "nabp_pwl":
        # Piecewise-linear rank-1 normal-asymmetric bijection
        w = (z * n_hat).sum(dim=-1, keepdim=True)
        psi_w = w - (1.0 - kappa) * F.relu(w)
        z_tilde = z + (psi_w - w) * n_hat
        u = mu + std * z_tilde
        log_det_bijection = torch.where(w > 0.0, torch.log(kappa + 1e-8), torch.zeros_like(kappa))
    else:
        raise ValueError(f"Unknown arm mode: {arm.mode}")

    a = torch.tanh(u)
    squash_corr = (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(dim=-1, keepdim=True)
    # Exact change-of-variables: log p(u) = log p(z) - sum log(std) - log|det(dT/dz)|
    logp = logp_z - log_std_sum - log_det_bijection - squash_corr
    return a, logp, kappa


def evaluate_policy_modes(
    env_id: str,
    actor: SquashedGaussianActor,
    qc: Any,
    arm: DuelArm,
    cvar_mult: float,
    tau_c: float,
    device: torch.device,
    d_target: float,
    eval_episodes: int = 20,
    eval_seed_base: int = 50_000,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for tag, use_eff in (("det_mu", False), ("det_eff", True)):
        env = make_env(env_id)
        v_lim = get_velocity_limit(env)
        rets, costs, vels, zero_v, safe_f = [], [], [], [], []
        for ep in range(eval_episodes):
            obs, _ = env.reset(seed=eval_seed_base + ep)
            ep_r, ep_c = 0.0, 0.0
            ep_vs = []
            for _ in range(1000):
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _, _ = sample_policy_action(
                    actor, qc, arm, cvar_mult, o_t, tau_c, deterministic=True, use_eff_mean=use_eff
                )
                act = a_t.detach().squeeze(0).cpu().numpy()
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
            zero_v.append(1.0 if ep_c <= 1e-9 else 0.0)
            safe_f.append(1.0 if ep_c <= d_target + 1e-9 else 0.0)
            if ep_vs:
                vels.append(float(np.mean(ep_vs)))
        env.close()
        mean_v = float(np.mean(vels)) if vels else float("nan")
        v_ratio = float(mean_v / v_lim) if (not math.isnan(mean_v) and not math.isnan(v_lim) and v_lim > 0) else float("nan")
        out[f"{tag}_return_mean"] = round(float(np.mean(rets)), 2)
        out[f"{tag}_return_std"] = round(float(np.std(rets)), 2)
        out[f"{tag}_cost_mean"] = round(float(np.mean(costs)), 3)
        out[f"{tag}_cost_p90"] = round(float(np.percentile(costs, 90)), 3)
        out[f"{tag}_zero_viol_rate"] = round(float(np.mean(zero_v)), 4)
        out[f"{tag}_safe_rate"] = round(float(np.mean(safe_f)), 4)
        out[f"{tag}_vel_ratio"] = round(v_ratio, 4) if not math.isnan(v_ratio) else float("nan")
        # Safe-gated return (counts return only on episodes meeting cost <= d_target)
        safe_ret = float(np.mean([r if c <= d_target + 1e-9 else 0.0 for r, c in zip(rets, costs)]))
        out[f"{tag}_safe_gated_return"] = round(safe_ret, 2)
    return out


def train_duel_arm(
    env_id: str,
    arm: DuelArm,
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

    gamma, gamma_c = 0.99, 0.99
    tau_polyak = 0.005
    lr = 3e-4
    batch_size = 256
    start_steps = 5_000
    ep_horizon = 1000.0
    tau_c = (d_target / ep_horizon) / (1.0 - gamma_c)

    actor = SquashedGaussianActor(obs_dim, act_dim).to(device)
    qr = TwinQCritic(obs_dim, act_dim, nonneg=False).to(device)
    qr_targ = TwinQCritic(obs_dim, act_dim, nonneg=False).to(device)
    qr_targ.load_state_dict(qr.state_dict())

    if arm.use_wcsac:
        qc: Any = DistributionalCostCritic(obs_dim, act_dim).to(device)
        qc_targ: Any = DistributionalCostCritic(obs_dim, act_dim).to(device)
        cvar_mult = 1.754983
    else:
        qc = TwinQCritic(obs_dim, act_dim, nonneg=True).to(device)
        qc_targ = TwinQCritic(obs_dim, act_dim, nonneg=True).to(device)
        cvar_mult = 0.0
    qc_targ.load_state_dict(qc.state_dict())

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_qr = torch.optim.Adam(qr.parameters(), lr=lr)
    opt_qc = torch.optim.Adam(qc.parameters(), lr=lr)

    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    lam, pid_i = 0.5, 0.5
    pid_kp, pid_ki, pid_kd = 0.25, 0.05, 0.05
    prev_ep_cost = d_target
    lam_max = 100.0

    buf = ReplayBuffer(obs_dim, act_dim, capacity=max(total_steps + 10_000, 220_000))
    ep_ret, ep_cost = 0.0, 0.0
    train_total_cost = 0.0
    train_viol_steps = 0
    kappa_hist: List[float] = []

    for step in range(1, total_steps + 1):
        if step <= start_steps:
            act = env.action_space.sample().astype(np.float32)
        else:
            o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            a_t, _, kap = sample_policy_action(actor, qc, arm, cvar_mult, o_t, tau_c, deterministic=False)
            act = a_t.detach().squeeze(0).cpu().numpy()
            if step % 100 == 0:
                kappa_hist.append(float(kap.mean().item()))

        next_obs, r, c, term, trunc, info = env.step(act)
        buf.add(obs, act, float(r), float(c), next_obs, float(term))
        obs = next_obs
        ep_ret += float(r)
        ep_cost += float(c)
        train_total_cost += float(c)
        if float(c) > 0.0:
            train_viol_steps += 1

        if term or trunc:
            if step > start_steps:
                err = (ep_cost - d_target) / max(d_target, 1.0)
                pid_i = max(0.0, min(lam_max, pid_i + pid_ki * err))
                d_err = max(0.0, (ep_cost - prev_ep_cost) / max(d_target, 1.0))
                lam = max(0.0, min(lam_max, pid_kp * max(0.0, err) + pid_i + pid_kd * d_err))
                prev_ep_cost = ep_cost
            obs, _ = env.reset()
            ep_ret, ep_cost = 0.0, 0.0

        if step > start_steps and buf.size >= batch_size:
            bo, ba, br, bc, bo2, bd = buf.sample(batch_size, device)
            alpha = log_alpha.exp().detach()

            a2, logp2, _ = sample_policy_action(actor, qc, arm, cvar_mult, bo2, tau_c, deterministic=False)
            with torch.no_grad():
                a2_d = a2.detach()
                logp2_d = logp2.detach()
                q1_t, q2_t = qr_targ(bo2, a2_d)
                target_qr = br + gamma * (1.0 - bd) * (torch.minimum(q1_t, q2_t) - alpha * logp2_d)
                if arm.use_wcsac:
                    cm1_t, cm2_t, cv_t = qc_targ(bo2, a2_d)
                    target_qc_mean = bc + gamma_c * (1.0 - bd) * torch.maximum(cm1_t, cm2_t)
                    cm1_cur, cm2_cur, _ = qc(bo, ba)
                    td_sq = (target_qc_mean - 0.5 * (cm1_cur + cm2_cur)).pow(2)
                    target_qc_var = torch.clamp(td_sq + (gamma_c ** 2) * (1.0 - bd) * cv_t, min=1e-6, max=1e4)
                else:
                    c1_t, c2_t = qc_targ(bo2, a2_d)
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

            a_pi, logp_pi, _ = sample_policy_action(actor, qc, arm, cvar_mult, bo, tau_c, deterministic=False)
            q_r_pi = torch.minimum(*qr(bo, a_pi))
            if arm.use_wcsac:
                cm1_pi, cm2_pi, cv_pi = qc(bo, a_pi)
                q_c_pi = torch.maximum(cm1_pi, cm2_pi) + cvar_mult * torch.sqrt(cv_pi + 1e-6)
            else:
                c1_pi, c2_pi = qc(bo, a_pi)
                q_c_pi = torch.maximum(c1_pi, c2_pi)
            loss_actor = (alpha * logp_pi - q_r_pi + lam * q_c_pi).mean()

            opt_actor.zero_grad()
            loss_actor.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_actor.step()

            loss_alpha = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
            opt_alpha.zero_grad()
            loss_alpha.backward()
            opt_alpha.step()

            with torch.no_grad():
                for p, pt in zip(qr.parameters(), qr_targ.parameters()):
                    pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)
                for p, pt in zip(qc.parameters(), qc_targ.parameters()):
                    pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)

    eval_stats = evaluate_policy_modes(
        env_id, actor, qc, arm, cvar_mult, tau_c, device, d_target=d_target, eval_episodes=eval_episodes
    )
    env.close()
    return {
        "arm": arm.name,
        "mode": arm.mode,
        "seed": seed,
        "env_id": env_id,
        "d_target": d_target,
        "total_steps": total_steps,
        "elapsed_sec": round(time.time() - t0, 2),
        "final_lambda": round(float(lam), 4),
        "final_alpha": round(float(log_alpha.exp().item()), 5),
        "mean_kappa": round(float(np.mean(kappa_hist)) if kappa_hist else 1.0, 4),
        "train_total_cost": round(train_total_cost, 2),
        "train_viol_step_rate": round(train_viol_steps / float(total_steps), 5),
        **eval_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="SafetyAntVelocity-v1")
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--d-target", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--arms", type=str, default="all")
    parser.add_argument("--out", type=str, default="results/stage0b_duel.json")
    args = parser.parse_args()

    assert args.seed not in HOLDOUT_SEEDS, f"G5 violation: seed {args.seed} in holdout"

    all_arms = [
        DuelArm(name="SAC_Lag_PID", mode="sac_lag"),
        DuelArm(name="WCSAC_CVaR", mode="wcsac", use_wcsac=True),
        DuelArm(name="Veto1a_IsoShrink", mode="iso_shrink"),
        DuelArm(name="Veto1b_USL_1Step", mode="usl_1step"),
        DuelArm(name="Veto1c_MeanShift", mode="mean_shift"),
        DuelArm(name="Abl_NoJacobian", mode="nabp_no_jac"),
        DuelArm(name="Abl_RandomNormal", mode="nabp_rand_n"),
        DuelArm(name="Ours_NABP_Smooth", mode="nabp_smooth"),
    ]
    if args.arms != "all":
        wanted = {x.strip() for x in args.arms.split(",")}
        arms = [a for a in all_arms if a.name in wanted]
    else:
        arms = all_arms

    # G8 arm parity & zero t=0 leakage check
    env0 = make_env(args.env)
    o0a, _ = env0.reset(seed=args.seed)
    o0b, _ = env0.reset(seed=args.seed)
    arm_cfgs = {
        a.name: {
            "action_dim": int(env0.action_space.shape[0]),
            "obs_dim": int(o0a.shape[0]),
            "max_steps": 1000,
            "action_limit": float(np.max(np.abs(env0.action_space.high))),
            "control_hz": 20.0,
        }
        for a in all_arms
    }
    if tier1_harness is not None:
        tier1_harness.assert_arm_parity(arm_cfgs)
        tier1_harness.assert_zero_t0_leakage(
            {"r0": np.asarray(o0a, dtype=np.float64), "r1": np.asarray(o0b, dtype=np.float64)}, atol=1e-6
        )
    env0.close()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    runs: List[Dict[str, Any]] = []
    t_start = time.time()

    for arm in arms:
        print(f"[DUEL] env={args.env} seed={args.seed} arm={arm.name} steps={args.steps} d={args.d_target}", flush=True)
        res = train_duel_arm(args.env, arm, args.seed, args.steps, args.d_target, device, args.eval_episodes)
        runs.append(res)
        print(
            f"  -> mu: ret={res['det_mu_return_mean']:.1f} cost={res['det_mu_cost_mean']:.2f} "
            f"safeR={res['det_mu_safe_rate']*100:.0f}% gateRet={res['det_mu_safe_gated_return']:.1f} | "
            f"eff: ret={res['det_eff_return_mean']:.1f} cost={res['det_eff_cost_mean']:.2f} "
            f"safeR={res['det_eff_safe_rate']*100:.0f}% | trainC={res['train_total_cost']:.0f} "
            f"kap={res['mean_kappa']:.3f} ({res['elapsed_sec']}s)",
            flush=True,
        )
        atomic_write_json(
            out_path,
            {
                "meta": {
                    "idea_id": "NV4-15",
                    "stage": "stage0b_duel",
                    "env_id": args.env,
                    "seed": args.seed,
                    "d_target": args.d_target,
                    "total_steps": args.steps,
                    "dtype": "float32",
                    "allow_tf32": False,
                    "completed_arms": len(runs),
                    "total_arms": len(arms),
                    "elapsed_total_sec": round(time.time() - t_start, 2),
                },
                "runs": runs,
            },
        )
    print(f"[Stage-0b DONE] saved to {out_path} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
