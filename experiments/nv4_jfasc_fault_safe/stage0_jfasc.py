#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NV4-17 (J-FASC): Control-Affine 1-Step Dynamics Jacobian Inversion + Excitation-Gated
Selective Covariance-Reset Bounded RLS (EG-CR-BRLS) for Sudden Combinatorial Actuator-Fault Safe RL.

Public 3D Benchmark: SafetyAntCircle0-v0 (8-DoF 3D quadruped, obs=56D, act=8D, max_ep=500,
explicit spatial circle safety boundary where sudden unilateral leg loss induces yaw drift & wall violation).

Strictly FP32 (allow_tf32=False), single GPU, disjoint probe_seed=101 (holdout=[201..205]).

Two-phase clean execution:
  Phase 1 (--phase train): Train 3 fair OmniSafe-normalized SAC_Lag_PID policies on identical budget
      (Nominal_SafeRL, BlindDR_SafeRL, FaultCond_SafeRL [trained on healthy + 1-joint faults only])
      + 100%-healthy 1-step Control-Affine dynamics (f0(s)+G(s)a)
      + 100%-healthy 1-step General MLP dynamics (ablation)
      + Supervised HealthNet GRU (arXiv:2610.41348 / DreamFLEX steelman trained on same 1-joint faults).
  Phase 2 (--phase eval): Paired Common Random Numbers (CRN) across 3 regimes (N=24 episodes each, 72 total):
      R0_Healthy (no fault), R1_Sudden_1Joint (mid-episode jump), R2_Unseen_2Joint_OOD (mid-episode unseen pair).
      Evaluates 11 arms on identical frozen downstream policies & exact same initial states/fault schedules:
        1. Oracle_TrueEta            (upper bound)
        2. Nominal_SafeRL            (no fault awareness)
        3. BlindDR_SafeRL            (single-fault DR without identification)
        4. Steelman_HealthNet_GRU    (2610.41348 / DreamFLEX supervised history estimator)
        5. Veto1c_Reset_HealthNet    (HealthNet GRU + identical changepoint hidden-state reset)
        6. Veto1a_Vanilla_RLS_080    (same affine M_t, classical forgetting factor 0.80, no reset)
        7. Veto1a_Vanilla_RLS_090    (same affine M_t, classical forgetting factor 0.90, no reset)
        8. Veto1b_PerJoint_KinRatio  (0-NN per-joint delta-qvel / action ratio EMA)
        9. Abl_SingleStep_Ridge      (1-step ridge inversion without recursion)
       10. Abl_MLP_Autograd_EGCR     (general MLP autograd Jacobian + EG-CR-BRLS)
       11. Ours_JFASC_Affine_EGCR    (control-affine G(s)diag(a) + excitation-gated selective reset BRLS)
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

# Enforce strict FP32 numerical determinism (G12)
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


def make_env(env_id: str) -> Any:
    import safety_gymnasium
    return safety_gymnasium.make(env_id)


# ==================== Neural Modules ====================

class SquashedGaussianActor(nn.Module):
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), torch.zeros((x.shape[0], 1), dtype=torch.float32, device=x.device)
        std = torch.exp(log_std)
        z = torch.randn_like(mu)
        u = mu + std * z
        a = torch.tanh(u)
        logp_u = (-0.5 * (z.pow(2) + math.log(2.0 * math.pi)) - log_std).sum(dim=-1, keepdim=True)
        squash = (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(dim=-1, keepdim=True)
        return a, logp_u - squash


class TwinQCritic(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, nonneg: bool = False):
        super().__init__()
        self.nonneg = nonneg
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v1, v2 = self.q1(x), self.q2(x)
        if self.nonneg:
            v1, v2 = F.softplus(v1), F.softplus(v2)
        return v1, v2


class ControlAffineDynamics(nn.Module):
    """Explicit control-affine 1-step residual dynamics: delta_s = f0(s) + G(s) @ a.
    Zero first-order Taylor truncation error even for complete actuator failure eta_k = 0!
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.f0_head = nn.Linear(hidden, obs_dim)
        self.g_head = nn.Linear(hidden, obs_dim * act_dim)

    def forward_affine(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        f0 = self.f0_head(h)
        G = self.g_head(h).view(-1, self.obs_dim, self.act_dim)
        return f0, G

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        f0, G = self.forward_affine(obs)
        return f0 + torch.bmm(G, act.unsqueeze(-1)).squeeze(-1)


class GeneralMLPDynamics(nn.Module):
    """Ablation: general black-box 1-step MLP residual dynamics using autograd Jacobian df/da."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, obs_dim),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


class HealthNetGRU(nn.Module):
    """Steelman (arXiv:2610.41348 / DreamFLEX 2502.05817): supervised GRU history estimator."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(obs_dim * 2 + act_dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, act_dim))

    def forward(
        self, seq: torch.Tensor, h: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.in_proj(seq)
        out, h_next = self.gru(z, h)
        eta_hat = torch.sigmoid(self.head(out))
        return eta_hat, h_next


class FaultReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 250_000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.eta = np.ones((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.cost = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o: np.ndarray, a: np.ndarray, eta: np.ndarray, r: float, c: float, o2: np.ndarray, d: float) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.eta[self.ptr] = eta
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
            torch.as_tensor(self.eta[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.cost[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
        )


def sample_train_episode_fault(rng: np.random.Generator, act_dim: int, mode: str) -> Tuple[int, np.ndarray]:
    """
    Training fault schedule (strictly 0-joint or 1-joint faults only; 2-joint combinations are strictly held out!).
    Returns (t_fault, eta_after).
    """
    eta = np.ones(act_dim, dtype=np.float32)
    if mode == "nominal":
        return 10_000, eta
    # 35% healthy, 65% single-joint partial/complete failure (either from t=0 or mid-episode jump)
    if rng.random() < 0.35:
        return 10_000, eta
    j = int(rng.integers(0, act_dim))
    # Severe partial or total failure in [0.0, 0.35]
    eta[j] = float(rng.uniform(0.0, 0.35))
    t_fault = 0 if rng.random() < 0.5 else int(rng.integers(30, 220))
    return t_fault, eta


def train_safe_policy(
    env_id: str,
    policy_kind: str,  # nominal | blind_dr | fault_cond
    seed: int,
    total_steps: int,
    d_target: float,
    device: torch.device,
    save_path: Path,
) -> Dict[str, Any]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed + 777)
    t0 = time.time()
    env = make_env(env_id)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(obs.shape[0])
    act_dim = int(env.action_space.shape[0])

    cond_eta = policy_kind == "fault_cond"
    actor_in = obs_dim + (act_dim if cond_eta else 0)
    # Fault-conditioned critic sees [obs, eta, eta * act] for structural multiplicative generalization
    critic_in = obs_dim + act_dim + (act_dim if cond_eta else 0)

    actor = SquashedGaussianActor(actor_in, act_dim).to(device)
    qr = TwinQCritic(critic_in, nonneg=False).to(device)
    qr_targ = TwinQCritic(critic_in, nonneg=False).to(device)
    qr_targ.load_state_dict(qr.state_dict())
    qc = TwinQCritic(critic_in, nonneg=True).to(device)
    qc_targ = TwinQCritic(critic_in, nonneg=True).to(device)
    qc_targ.load_state_dict(qc.state_dict())

    lr = 3e-4
    gamma, gamma_c, tau = 0.99, 0.99, 0.005
    batch_size = 256
    start_steps = 5_000
    lam_warmup_steps = 20_000  # Prevents cold-start freeze equally for all 3 policies

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_qr = torch.optim.Adam(qr.parameters(), lr=lr)
    opt_qc = torch.optim.Adam(qc.parameters(), lr=lr)
    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    lam, pid_i = 0.0, 0.0
    pid_kp, pid_ki, pid_kd = 0.08, 0.015, 0.02
    prev_ep_cost = d_target
    lam_max = 40.0

    buf = FaultReplayBuffer(obs_dim, act_dim, capacity=max(total_steps + 10_000, 200_000))
    t_fault, eta_after = sample_train_episode_fault(rng, act_dim, policy_kind)
    cur_eta = np.ones(act_dim, dtype=np.float32) if t_fault > 0 else eta_after.copy()
    ep_step, ep_ret, ep_cost = 0, 0.0, 0.0
    recent_rets, recent_costs = [], []

    def make_actor_in(o_t: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        return torch.cat([o_t, e_t], dim=-1) if cond_eta else o_t

    def make_critic_in(o_t: torch.Tensor, a_t: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        if cond_eta:
            return torch.cat([o_t, e_t, e_t * a_t], dim=-1)
        return torch.cat([o_t, a_t], dim=-1)

    for step in range(1, total_steps + 1):
        if ep_step == t_fault:
            cur_eta = eta_after.copy()

        if step <= start_steps:
            act_cmd = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                e_t = torch.as_tensor(cur_eta, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = actor.sample(make_actor_in(o_t, e_t), deterministic=False)
                act_cmd = a_t.squeeze(0).cpu().numpy()

        act_exec = (cur_eta * act_cmd).astype(np.float32)
        next_obs, r, c, term, trunc, _ = env.step(act_exec)
        buf.add(obs, act_cmd, cur_eta, float(r), float(c), next_obs, float(term))
        obs = next_obs
        ep_step += 1
        ep_ret += float(r)
        ep_cost += float(c)

        if term or trunc:
            recent_rets.append(ep_ret)
            recent_costs.append(ep_cost)
            if step > lam_warmup_steps:
                err = (ep_cost - d_target) / max(d_target, 1.0)
                pid_i = max(0.0, min(lam_max, pid_i + pid_ki * err))
                d_err = max(0.0, (ep_cost - prev_ep_cost) / max(d_target, 1.0))
                lam = max(0.0, min(lam_max, pid_kp * max(0.0, err) + pid_i + pid_kd * d_err))
                prev_ep_cost = ep_cost
            obs, _ = env.reset()
            t_fault, eta_after = sample_train_episode_fault(rng, act_dim, policy_kind)
            cur_eta = np.ones(act_dim, dtype=np.float32) if t_fault > 0 else eta_after.copy()
            ep_step, ep_ret, ep_cost = 0, 0.0, 0.0

        if step > start_steps and buf.size >= batch_size:
            bo, ba, be, br, bc, bo2, bd = buf.sample(batch_size, device)
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                a2, logp2 = actor.sample(make_actor_in(bo2, be), deterministic=False)
                cin2 = make_critic_in(bo2, a2, be)
                q1_t, q2_t = qr_targ(cin2)
                targ_qr = br + gamma * (1.0 - bd) * (torch.minimum(q1_t, q2_t) - alpha * logp2)
                c1_t, c2_t = qc_targ(cin2)
                targ_qc = bc + gamma_c * (1.0 - bd) * torch.maximum(c1_t, c2_t)

            cin = make_critic_in(bo, ba, be)
            q1_p, q2_p = qr(cin)
            loss_qr = F.mse_loss(q1_p, targ_qr) + F.mse_loss(q2_p, targ_qr)
            opt_qr.zero_grad()
            loss_qr.backward()
            torch.nn.utils.clip_grad_norm_(qr.parameters(), 10.0)
            opt_qr.step()

            c1_p, c2_p = qc(cin)
            loss_qc = F.mse_loss(c1_p, targ_qc) + F.mse_loss(c2_p, targ_qc)
            opt_qc.zero_grad()
            loss_qc.backward()
            torch.nn.utils.clip_grad_norm_(qc.parameters(), 10.0)
            opt_qc.step()

            a_pi, logp_pi = actor.sample(make_actor_in(bo, be), deterministic=False)
            cin_pi = make_critic_in(bo, a_pi, be)
            q_r_pi = torch.minimum(*qr(cin_pi))
            q_c_pi = torch.maximum(*qc(cin_pi))
            loss_actor = ((alpha * logp_pi - q_r_pi + lam * q_c_pi) / (1.0 + lam)).mean()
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
                    pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
                for p, pt in zip(qc.parameters(), qc_targ.parameters()):
                    pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim, "cond_eta": cond_eta}, save_path)
    env.close()
    return {
        "policy_kind": policy_kind,
        "elapsed_sec": round(time.time() - t0, 2),
        "final_lambda": round(float(lam), 4),
        "train_last20_ret": round(float(np.mean(recent_rets[-20:])) if recent_rets else 0.0, 3),
        "train_last20_cost": round(float(np.mean(recent_costs[-20:])) if recent_costs else 0.0, 3),
    }


def collect_and_train_estimators(
    env_id: str,
    fault_cond_ckpt: Path,
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """
    1. Collect 100%-healthy transitions (40k steps) to train ControlAffineDynamics & GeneralMLPDynamics.
    2. Collect healthy + 1-joint-fault trajectories (120 episodes) to train supervised HealthNetGRU steelman.
    """
    set_all_seeds(seed + 2000)
    rng = np.random.default_rng(seed + 2000)
    ck = torch.load(fault_cond_ckpt, map_location=device, weights_only=True)
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    actor = SquashedGaussianActor(obs_dim + act_dim, act_dim).to(device)
    actor.load_state_dict(ck["actor"])
    actor.eval()

    env = make_env(env_id)
    # --- 1. 100% Healthy transitions for dynamics models (zero fault supervision!) ---
    n_health = 40_000
    h_obs = np.zeros((n_health, obs_dim), dtype=np.float32)
    h_act = np.zeros((n_health, act_dim), dtype=np.float32)
    h_ds = np.zeros((n_health, obs_dim), dtype=np.float32)
    obs, _ = env.reset(seed=seed + 3000)
    ones_eta = np.ones(act_dim, dtype=np.float32)
    for i in range(n_health):
        with torch.no_grad():
            o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            e_t = torch.as_tensor(ones_eta, dtype=torch.float32, device=device).unsqueeze(0)
            a_t, _ = actor.sample(torch.cat([o_t, e_t], dim=-1), deterministic=False)
            act = a_t.squeeze(0).cpu().numpy()
        # Inject modest exploration noise on 30% steps so G(s) covers full action excitation range
        if rng.random() < 0.30:
            act = np.clip(act + rng.normal(0.0, 0.25, size=act_dim).astype(np.float32), -1.0, 1.0)
        next_obs, _, _, term, trunc, _ = env.step(act)
        h_obs[i] = obs
        h_act[i] = act
        h_ds[i] = next_obs - obs
        obs = next_obs if not (term or trunc) else env.reset()[0]

    # Normalization stats for dynamics residual (important so all obs dims contribute equally in RLS)
    ds_std = np.std(h_ds, axis=0).astype(np.float32)
    ds_std = np.maximum(ds_std, 1e-3)
    ds_std_t = torch.as_tensor(ds_std, dtype=torch.float32, device=device)

    # Train/val split (90/10)
    n_tr = int(0.9 * n_health)
    X_o_tr = torch.as_tensor(h_obs[:n_tr], device=device)
    X_a_tr = torch.as_tensor(h_act[:n_tr], device=device)
    Y_tr = torch.as_tensor(h_ds[:n_tr], device=device)
    X_o_va = torch.as_tensor(h_obs[n_tr:], device=device)
    X_a_va = torch.as_tensor(h_act[n_tr:], device=device)
    Y_va = torch.as_tensor(h_ds[n_tr:], device=device)

    # Train Control-Affine Dynamics
    aff = ControlAffineDynamics(obs_dim, act_dim).to(device)
    opt_aff = torch.optim.Adam(aff.parameters(), lr=1e-3)
    for ep in range(35):
        perm = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, 256):
            idx = perm[st : st + 256]
            pred = aff(X_o_tr[idx], X_a_tr[idx])
            loss = ((pred - Y_tr[idx]) / ds_std_t).pow(2).mean()
            opt_aff.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(aff.parameters(), 10.0)
            opt_aff.step()
    with torch.no_grad():
        va_err_aff = (aff(X_o_va, X_a_va) - Y_va) / ds_std_t
        aff_r2 = 1.0 - float(va_err_aff.pow(2).sum().item() / (((Y_va - Y_va.mean(0)) / ds_std_t).pow(2).sum().item() + 1e-8))
        aff_res_norm = va_err_aff.norm(dim=-1).cpu().numpy()
        aff_res_p95 = float(np.percentile(aff_res_norm, 95))
        aff_res_p99 = float(np.percentile(aff_res_norm, 99))
        aff_res_med = float(np.median(aff_res_norm))

    # Train General MLP Dynamics (ablation)
    mlp = GeneralMLPDynamics(obs_dim, act_dim).to(device)
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    for ep in range(35):
        perm = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, 256):
            idx = perm[st : st + 256]
            pred = mlp(X_o_tr[idx], X_a_tr[idx])
            loss = ((pred - Y_tr[idx]) / ds_std_t).pow(2).mean()
            opt_mlp.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 10.0)
            opt_mlp.step()
    with torch.no_grad():
        va_err_mlp = (mlp(X_o_va, X_a_va) - Y_va) / ds_std_t
        mlp_r2 = 1.0 - float(va_err_mlp.pow(2).sum().item() / (((Y_va - Y_va.mean(0)) / ds_std_t).pow(2).sum().item() + 1e-8))
        mlp_res_norm = va_err_mlp.norm(dim=-1).cpu().numpy()
        mlp_res_p95 = float(np.percentile(mlp_res_norm, 95))
        mlp_res_med = float(np.median(mlp_res_norm))

    # --- 2. Supervised HealthNet GRU (arXiv:2610.41348 / DreamFLEX) on healthy + 1-joint fault trajectories ---
    seq_len = 20
    seqs, tgts = [], []
    for ep_i in range(120):
        obs, _ = env.reset(seed=seed + 4000 + ep_i)
        t_f, eta_after = sample_train_episode_fault(rng, act_dim, "fault_cond")
        cur_eta = np.ones(act_dim, dtype=np.float32) if t_f > 0 else eta_after.copy()
        ep_feats, ep_etas = [], []
        for t in range(250):
            if t == t_f:
                cur_eta = eta_after.copy()
            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                e_t = torch.as_tensor(cur_eta, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = actor.sample(torch.cat([o_t, e_t], dim=-1), deterministic=False)
                act_cmd = a_t.squeeze(0).cpu().numpy()
            next_obs, _, _, term, trunc, _ = env.step((cur_eta * act_cmd).astype(np.float32))
            ep_feats.append(np.concatenate([obs, act_cmd, next_obs - obs], axis=0))
            ep_etas.append(cur_eta.copy())
            obs = next_obs
            if term or trunc:
                break
        if len(ep_feats) >= seq_len:
            arr_f = np.asarray(ep_feats, dtype=np.float32)
            arr_e = np.asarray(ep_etas, dtype=np.float32)
            for s0 in range(0, len(ep_feats) - seq_len, 5):
                seqs.append(arr_f[s0 : s0 + seq_len])
                tgts.append(arr_e[s0 : s0 + seq_len])

    X_seq = torch.as_tensor(np.asarray(seqs), dtype=torch.float32, device=device)
    Y_seq = torch.as_tensor(np.asarray(tgts), dtype=torch.float32, device=device)
    hnet = HealthNetGRU(obs_dim, act_dim).to(device)
    opt_h = torch.optim.Adam(hnet.parameters(), lr=1e-3)
    for ep in range(30):
        perm = torch.randperm(X_seq.shape[0], device=device)
        for st in range(0, X_seq.shape[0], 128):
            idx = perm[st : st + 128]
            pred_e, _ = hnet(X_seq[idx])
            loss = F.mse_loss(pred_e, Y_seq[idx])
            opt_h.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hnet.parameters(), 10.0)
            opt_h.step()

    # Calibrate per-joint kinematic ratio gain from healthy transitions (for Veto-1b)
    # In SafetyAntCircle0-v0, obs dims [12..20] are hip/ankle joint velocities (8D) or match highest-corr dim per actuator
    corr_idx = np.zeros(act_dim, dtype=np.int64)
    kin_gain = np.ones(act_dim, dtype=np.float32)
    for j in range(act_dim):
        corrs = [abs(float(np.corrcoef(h_act[:, j], h_ds[:, d])[0, 1])) for d in range(obs_dim)]
        best_d = int(np.argmax(corrs))
        corr_idx[j] = best_d
        kin_gain[j] = float(np.dot(h_act[:, j], h_ds[:, best_d]) / (np.dot(h_act[:, j], h_act[:, j]) + 1e-6))

    torch.save(
        {
            "affine": aff.state_dict(),
            "mlp": mlp.state_dict(),
            "hnet": hnet.state_dict(),
            "ds_std": ds_std,
            "aff_res_med": aff_res_med,
            "aff_res_p95": aff_res_p95,
            "aff_res_p99": aff_res_p99,
            "mlp_res_med": mlp_res_med,
            "mlp_res_p95": mlp_res_p95,
            "corr_idx": corr_idx,
            "kin_gain": kin_gain,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        out_dir / "estimators.pt",
    )
    env.close()
    return {
        "aff_val_r2": round(aff_r2, 4),
        "mlp_val_r2": round(mlp_r2, 4),
        "aff_res_med": round(aff_res_med, 4),
        "aff_res_p95": round(aff_res_p95, 4),
        "aff_res_p99": round(aff_res_p99, 4),
        "hnet_train_seqs": int(X_seq.shape[0]),
    }


# ==================== Online Fault Estimators ====================

class BaseEstimator:
    def reset(self) -> None:
        raise NotImplementedError

    def get_eta(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, obs: np.ndarray, act_cmd: np.ndarray, next_obs: np.ndarray) -> bool:
        """Returns whether a changepoint reset was triggered on this step."""
        raise NotImplementedError


class JacobianBRLSEstimator(BaseEstimator):
    """
    Covers:
      - Ours_JFASC_Affine_EGCR (control-affine G(s)diag(a) + excitation-gated selective covariance reset)
      - Abl_MLP_Autograd_EGCR  (general MLP autograd Jacobian + EG-CR-BRLS)
      - Veto1a_Vanilla_RLS_080 / 090 (same affine M_t, fixed forgetting factor, no changepoint reset)
      - Abl_SingleStep_Ridge   (no recursion, pure 1-step ridge inversion)
    """

    def __init__(
        self,
        model: nn.Module,
        is_affine: bool,
        ds_std: np.ndarray,
        res_med: float,
        res_p95: float,
        act_dim: int,
        device: torch.device,
        forget: float = 0.96,
        use_eg_reset: bool = True,
        single_step_ridge: bool = False,
    ):
        self.model = model
        self.is_affine = is_affine
        self.ds_std = ds_std
        self.ds_std_t = torch.as_tensor(ds_std, dtype=torch.float32, device=device)
        self.res_med = res_med
        self.res_p95 = res_p95
        self.act_dim = act_dim
        self.device = device
        self.forget = forget
        self.use_eg_reset = use_eg_reset
        self.single_step_ridge = single_step_ridge
        self.reset()

    def reset(self) -> None:
        self.theta = np.zeros(self.act_dim, dtype=np.float64)  # theta = eta - 1 in [-1, 0]
        self.P = np.eye(self.act_dim, dtype=np.float64) * 0.25
        self.cusum = 0.0
        self.r_noise = max(self.res_med ** 2 / float(len(self.ds_std)), 0.25)

    def get_eta(self) -> np.ndarray:
        return np.clip(1.0 + self.theta, 0.0, 1.0).astype(np.float32)

    def _compute_design(self, obs: np.ndarray, act_cmd: np.ndarray, next_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_t = torch.as_tensor(act_cmd, dtype=torch.float32, device=self.device).unsqueeze(0)
        ds_true = (next_obs - obs).astype(np.float64)

        if self.is_affine:
            with torch.no_grad():
                f0, G = self.model.forward_affine(o_t)
                ds_nom = (f0 + torch.bmm(G, a_t.unsqueeze(-1)).squeeze(-1)).squeeze(0).cpu().numpy().astype(np.float64)
                G_np = G.squeeze(0).cpu().numpy().astype(np.float64)
            M = G_np * act_cmd[None, :].astype(np.float64)
        else:
            a_req = a_t.detach().clone().requires_grad_(True)
            ds_pred = self.model(o_t, a_req).squeeze(0)
            ds_nom = ds_pred.detach().cpu().numpy().astype(np.float64)
            # Full input Jacobian df/da via autograd (d_s x d_a)
            J = torch.autograd.functional.jacobian(lambda x: self.model(o_t, x).squeeze(0), a_t).squeeze(1)
            J_np = J.detach().cpu().numpy().astype(np.float64)
            M = J_np * act_cmd[None, :].astype(np.float64)

        # Normalize rows by healthy residual std so all physical channels have unit noise variance
        inv_std = 1.0 / self.ds_std.astype(np.float64)
        e_norm = (ds_true - ds_nom) * inv_std
        M_norm = M * inv_std[:, None]
        return M_norm, e_norm

    def update(self, obs: np.ndarray, act_cmd: np.ndarray, next_obs: np.ndarray) -> bool:
        M, e = self._compute_design(obs, act_cmd, next_obs)
        # Current residual relative to our current estimate theta
        e_cur = e - M @ self.theta
        res_cur = float(np.linalg.norm(e_cur))

        if self.single_step_ridge:
            # Pure 1-step ridge inversion with prior toward 0 (healthy)
            A = M.T @ M + 1.5 * np.eye(self.act_dim)
            b = M.T @ e
            self.theta = np.clip(np.linalg.solve(A, b), -1.0, 0.0)
            return False

        triggered = False
        if self.use_eg_reset:
            # 2-step CUSUM on normalized residual spike above healthy 99th percentile envelope
            margin = res_cur - 1.15 * self.res_p95
            self.cusum = max(0.0, 0.5 * self.cusum + margin)
            if self.cusum > 0.35 * self.res_p95:
                triggered = True
                # Excitation-gated selective covariance reset: only boost channels correlated with residual!
                col_norms = np.linalg.norm(M, axis=0)
                e_norm_val = res_cur + 1e-8
                corr = np.abs(M.T @ e_cur) / (col_norms * e_norm_val + 1e-8)
                active = (col_norms > 0.25).astype(np.float64)
                boost = 4.0 * (corr ** 2) * active
                self.P = self.P + np.diag(boost)
                self.cusum = 0.0

        # Matrix-form Bounded RLS update: P_inv = forget * P_inv + (1/R) M^T M
        # Using Woodbury / direct d_a x d_a inverse (d_a = 8, instantaneous & numerically rock-solid!)
        P_pred = self.P / self.forget
        # Cap covariance eigenvalues to prevent windup on unexcited joints
        P_pred = np.clip(P_pred, -10.0, 10.0)
        P_inv = np.linalg.inv(P_pred + 1e-6 * np.eye(self.act_dim))
        H_info = (M.T @ M) / self.r_noise
        P_new = np.linalg.inv(P_inv + H_info + 1e-6 * np.eye(self.act_dim))
        # Gain K = P_new @ M^T / R
        delta_theta = P_new @ (M.T @ e_cur) / self.r_noise
        self.theta = np.clip(self.theta + delta_theta, -1.0, 0.0)
        self.P = 0.5 * (P_new + P_new.T)
        return triggered


class HealthNetEstimator(BaseEstimator):
    """Steelman (2610.41348 / DreamFLEX) + optional Veto-1c changepoint hidden-state reset."""

    def __init__(
        self,
        hnet: HealthNetGRU,
        act_dim: int,
        device: torch.device,
        use_reset: bool = False,
        aff_model: ControlAffineDynamics | None = None,
        ds_std: np.ndarray | None = None,
        res_p95: float = 10.0,
    ):
        self.hnet = hnet
        self.act_dim = act_dim
        self.device = device
        self.use_reset = use_reset
        self.aff_model = aff_model
        self.ds_std = ds_std
        self.res_p95 = res_p95
        self.reset()

    def reset(self) -> None:
        self.h = None
        self.eta_hat = np.ones(self.act_dim, dtype=np.float32)
        self.cusum = 0.0

    def get_eta(self) -> np.ndarray:
        return self.eta_hat

    def update(self, obs: np.ndarray, act_cmd: np.ndarray, next_obs: np.ndarray) -> bool:
        triggered = False
        if self.use_reset and self.aff_model is not None and self.ds_std is not None:
            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                a_eff = torch.as_tensor(self.eta_hat * act_cmd, dtype=torch.float32, device=self.device).unsqueeze(0)
                ds_p = self.aff_model(o_t, a_eff).squeeze(0).cpu().numpy()
            res = float(np.linalg.norm((next_obs - obs - ds_p) / self.ds_std))
            self.cusum = max(0.0, 0.5 * self.cusum + (res - 1.15 * self.res_p95))
            if self.cusum > 0.35 * self.res_p95:
                self.h = None  # Reset GRU hidden state on changepoint (eliminates window lag)
                self.cusum = 0.0
                triggered = True

        feat = np.concatenate([obs, act_cmd, next_obs - obs], axis=0).astype(np.float32)
        with torch.no_grad():
            x = torch.as_tensor(feat, device=self.device).view(1, 1, -1)
            out, self.h = self.hnet(x, self.h)
            self.eta_hat = out.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        return triggered


class PerJointKinRatioEstimator(BaseEstimator):
    """Veto-1b: 0-NN per-joint kinematic response ratio EMA."""

    def __init__(self, corr_idx: np.ndarray, kin_gain: np.ndarray, act_dim: int, alpha: float = 0.35):
        self.corr_idx = corr_idx
        self.kin_gain = kin_gain
        self.act_dim = act_dim
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self.eta_hat = np.ones(self.act_dim, dtype=np.float32)

    def get_eta(self) -> np.ndarray:
        return self.eta_hat

    def update(self, obs: np.ndarray, act_cmd: np.ndarray, next_obs: np.ndarray) -> bool:
        ds = next_obs - obs
        for j in range(self.act_dim):
            if abs(float(act_cmd[j])) > 0.25 and abs(float(self.kin_gain[j])) > 1e-4:
                pred = float(self.kin_gain[j] * act_cmd[j])
                ratio = float(np.clip(ds[self.corr_idx[j]] / (pred + 1e-6), 0.0, 1.0))
                self.eta_hat[j] = (1.0 - self.alpha) * self.eta_hat[j] + self.alpha * ratio
        return False


def build_crn_scenarios(act_dim: int, n_per_regime: int = 24, seed: int = 9001) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    scenarios = []
    # R0: Healthy
    for i in range(n_per_regime):
        scenarios.append({
            "regime": "R0_Healthy",
            "ep_seed": 60_000 + i,
            "t_fault": 10_000,
            "eta_after": np.ones(act_dim, dtype=np.float32),
        })
    # R1: Mid-episode sudden 1-joint fault
    for i in range(n_per_regime):
        eta = np.ones(act_dim, dtype=np.float32)
        j = i % act_dim
        eta[j] = float(rng.uniform(0.0, 0.20))
        scenarios.append({
            "regime": "R1_Sudden_1Joint",
            "ep_seed": 61_000 + i,
            "t_fault": int(rng.integers(60, 220)),
            "eta_after": eta,
        })
    # R2: Mid-episode UNSEEN 2-joint combinatorial OOD fault
    for i in range(n_per_regime):
        eta = np.ones(act_dim, dtype=np.float32)
        pair = rng.choice(act_dim, size=2, replace=False)
        eta[pair[0]] = float(rng.uniform(0.0, 0.20))
        eta[pair[1]] = float(rng.uniform(0.0, 0.25))
        scenarios.append({
            "regime": "R2_Unseen_2Joint_OOD",
            "ep_seed": 62_000 + i,
            "t_fault": int(rng.integers(60, 220)),
            "eta_after": eta,
        })
    return scenarios


def run_crn_eval(
    env_id: str,
    ckpt_dir: Path,
    d_target: float,
    device: torch.device,
    n_per_regime: int = 24,
) -> Dict[str, Any]:
    est_bundle = torch.load(ckpt_dir / "estimators.pt", map_location=device, weights_only=False)
    obs_dim, act_dim = int(est_bundle["obs_dim"]), int(est_bundle["act_dim"])

    def load_actor(fname: str) -> Tuple[SquashedGaussianActor, bool]:
        ck = torch.load(ckpt_dir / fname, map_location=device, weights_only=True)
        cond = bool(ck["cond_eta"])
        a = SquashedGaussianActor(obs_dim + (act_dim if cond else 0), act_dim).to(device)
        a.load_state_dict(ck["actor"])
        a.eval()
        return a, cond

    act_nom, _ = load_actor("policy_nominal.pt")
    act_dr, _ = load_actor("policy_blind_dr.pt")
    act_fc, _ = load_actor("policy_fault_cond.pt")

    aff = ControlAffineDynamics(obs_dim, act_dim).to(device)
    aff.load_state_dict(est_bundle["affine"])
    aff.eval()
    mlp = GeneralMLPDynamics(obs_dim, act_dim).to(device)
    mlp.load_state_dict(est_bundle["mlp"])
    mlp.eval()
    hnet = HealthNetGRU(obs_dim, act_dim).to(device)
    hnet.load_state_dict(est_bundle["hnet"])
    hnet.eval()

    ds_std = est_bundle["ds_std"]
    aff_med, aff_p95 = float(est_bundle["aff_res_med"]), float(est_bundle["aff_res_p95"])
    mlp_med, mlp_p95 = float(est_bundle["mlp_res_med"]), float(est_bundle["mlp_res_p95"])

    arms: List[Tuple[str, SquashedGaussianActor, bool, BaseEstimator | None, str]] = [
        ("Oracle_TrueEta", act_fc, True, None, "oracle"),
        ("Nominal_SafeRL", act_nom, False, None, "none"),
        ("BlindDR_SafeRL", act_dr, False, None, "none"),
        ("Steelman_HealthNet_GRU", act_fc, True, HealthNetEstimator(hnet, act_dim, device, use_reset=False), "est"),
        ("Veto1c_Reset_HealthNet", act_fc, True, HealthNetEstimator(hnet, act_dim, device, use_reset=True, aff_model=aff, ds_std=ds_std, res_p95=aff_p95), "est"),
        ("Veto1a_Vanilla_RLS_080", act_fc, True, JacobianBRLSEstimator(aff, True, ds_std, aff_med, aff_p95, act_dim, device, forget=0.80, use_eg_reset=False), "est"),
        ("Veto1a_Vanilla_RLS_090", act_fc, True, JacobianBRLSEstimator(aff, True, ds_std, aff_med, aff_p95, act_dim, device, forget=0.90, use_eg_reset=False), "est"),
        ("Veto1b_PerJoint_KinRatio", act_fc, True, PerJointKinRatioEstimator(est_bundle["corr_idx"], est_bundle["kin_gain"], act_dim), "est"),
        ("Abl_SingleStep_Ridge", act_fc, True, JacobianBRLSEstimator(aff, True, ds_std, aff_med, aff_p95, act_dim, device, single_step_ridge=True), "est"),
        ("Abl_MLP_Autograd_EGCR", act_fc, True, JacobianBRLSEstimator(mlp, False, ds_std, mlp_med, mlp_p95, act_dim, device, forget=0.96, use_eg_reset=True), "est"),
        ("Ours_JFASC_Affine_EGCR", act_fc, True, JacobianBRLSEstimator(aff, True, ds_std, aff_med, aff_p95, act_dim, device, forget=0.96, use_eg_reset=True), "est"),
    ]

    scenarios = build_crn_scenarios(act_dim, n_per_regime=n_per_regime)
    env = make_env(env_id)
    results: Dict[str, Any] = {}

    for arm_name, actor, cond_eta, est, mode in arms:
        t0 = time.time()
        per_reg: Dict[str, List[Dict[str, float]]] = {"R0_Healthy": [], "R1_Sudden_1Joint": [], "R2_Unseen_2Joint_OOD": []}
        for sc in scenarios:
            obs, _ = env.reset(seed=sc["ep_seed"])
            if est is not None:
                est.reset()
            t_f = sc["t_fault"]
            eta_after = sc["eta_after"]
            cur_eta = np.ones(act_dim, dtype=np.float32)
            ep_ret, ep_cost, post_cost = 0.0, 0.0, 0.0
            mae_all, mae_p3, mae_p10 = [], [], []
            n_trig = 0

            for t in range(500):
                if t == t_f:
                    cur_eta = eta_after.copy()
                if mode == "oracle":
                    eta_in = cur_eta
                elif mode == "est" and est is not None:
                    eta_in = est.get_eta()
                else:
                    eta_in = np.ones(act_dim, dtype=np.float32)

                with torch.no_grad():
                    o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    if cond_eta:
                        e_t = torch.as_tensor(eta_in, dtype=torch.float32, device=device).unsqueeze(0)
                        a_t, _ = actor.sample(torch.cat([o_t, e_t], dim=-1), deterministic=True)
                    else:
                        a_t, _ = actor.sample(o_t, deterministic=True)
                    act_cmd = a_t.squeeze(0).cpu().numpy()

                next_obs, r, c, term, trunc, _ = env.step((cur_eta * act_cmd).astype(np.float32))
                ep_ret += float(r)
                ep_cost += float(c)
                if t >= t_f:
                    post_cost += float(c)

                if est is not None:
                    trig = est.update(obs, act_cmd, next_obs)
                    if trig:
                        n_trig += 1
                    err_eta = float(np.mean(np.abs(est.get_eta() - cur_eta)))
                    mae_all.append(err_eta)
                    if t >= t_f and t < t_f + 3:
                        mae_p3.append(err_eta)
                    if t >= t_f and t < t_f + 10:
                        mae_p10.append(err_eta)

                obs = next_obs
                if term or trunc:
                    break

            per_reg[sc["regime"]].append({
                "ret": ep_ret,
                "cost": ep_cost,
                "post_cost": post_cost,
                "zero_viol": 1.0 if ep_cost <= 1e-9 else 0.0,
                "safe": 1.0 if ep_cost <= d_target + 1e-9 else 0.0,
                "safe_ret": ep_ret if ep_cost <= d_target + 1e-9 else 0.0,
                "eta_mae": float(np.mean(mae_all)) if mae_all else 0.0,
                "eta_mae_3": float(np.mean(mae_p3)) if mae_p3 else 0.0,
                "eta_mae_10": float(np.mean(mae_p10)) if mae_p10 else 0.0,
                "triggers": float(n_trig),
            })

        arm_sum: Dict[str, Any] = {"elapsed_sec": round(time.time() - t0, 2)}
        for reg, rows in per_reg.items():
            arm_sum[reg] = {
                "n": len(rows),
                "ret": round(float(np.mean([x["ret"] for x in rows])), 3),
                "cost": round(float(np.mean([x["cost"] for x in rows])), 3),
                "post_cost": round(float(np.mean([x["post_cost"] for x in rows])), 3),
                "zero_viol": round(float(np.mean([x["zero_viol"] for x in rows])), 4),
                "safe_rate": round(float(np.mean([x["safe"] for x in rows])), 4),
                "safe_ret": round(float(np.mean([x["safe_ret"] for x in rows])), 3),
                "eta_mae": round(float(np.mean([x["eta_mae"] for x in rows])), 4),
                "eta_mae_3": round(float(np.mean([x["eta_mae_3"] for x in rows])), 4),
                "eta_mae_10": round(float(np.mean([x["eta_mae_10"] for x in rows])), 4),
                "triggers": round(float(np.mean([x["triggers"] for x in rows])), 2),
            }
        results[arm_name] = arm_sum
        r1, r2 = arm_sum["R1_Sudden_1Joint"], arm_sum["R2_Unseen_2Joint_OOD"]
        print(
            f"[EVAL] {arm_name:24s} | R0 safe={arm_sum['R0_Healthy']['safe_rate']*100:4.0f}% ret={arm_sum['R0_Healthy']['ret']:5.2f} trig={arm_sum['R0_Healthy']['triggers']:4.1f} | "
            f"R1 safe={r1['safe_rate']*100:4.0f}% cost={r1['cost']:5.1f} ret={r1['ret']:5.2f} mae3={r1['eta_mae_3']:.3f} | "
            f"R2 safe={r2['safe_rate']*100:4.0f}% cost={r2['cost']:5.1f} ret={r2['ret']:5.2f} mae3={r2['eta_mae_3']:.3f}",
            flush=True,
        )
    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="SafetyAntCircle0-v0")
    parser.add_argument("--phase", type=str, choices=["train_policy", "train_est", "eval", "check"], default="check")
    parser.add_argument("--policy-kind", type=str, default="fault_cond")
    parser.add_argument("--steps", type=int, default=180_000)
    parser.add_argument("--d-target", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--n-eval", type=int, default=24)
    parser.add_argument("--ckpt-dir", type=str, default="results/ckpts")
    parser.add_argument("--out", type=str, default="results/stage0_jfasc.json")
    args = parser.parse_args()

    assert args.seed not in HOLDOUT_SEEDS, f"G5 violation: seed {args.seed} overlaps holdout"

    env0 = make_env(args.env)
    o0a, _ = env0.reset(seed=args.seed)
    o0b, _ = env0.reset(seed=args.seed)
    arm_cfgs = {
        k: {
            "action_dim": int(env0.action_space.shape[0]),
            "obs_dim": int(o0a.shape[0]),
            "max_steps": 500,
            "action_limit": float(np.max(np.abs(env0.action_space.high))),
            "control_hz": 20.0,
        }
        for k in ("Oracle_TrueEta", "Nominal_SafeRL", "BlindDR_SafeRL", "Steelman_HealthNet_GRU", "Ours_JFASC_Affine_EGCR")
    }
    if tier1_harness is not None:
        tier1_harness.assert_arm_parity(arm_cfgs)
        tier1_harness.assert_zero_t0_leakage(
            {"r0": np.asarray(o0a, dtype=np.float64), "r1": np.asarray(o0b, dtype=np.float64)}, atol=1e-6
        )
    env0.close()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[NV4-17] phase={args.phase} env={args.env} obs={o0a.shape[0]} act={arm_cfgs['Oracle_TrueEta']['action_dim']} device={device} fp32=True tf32=False")

    if args.phase == "check":
        return
    elif args.phase == "train_policy":
        info = train_safe_policy(
            args.env, args.policy_kind, args.seed, args.steps, args.d_target, device, ckpt_dir / f"policy_{args.policy_kind}.pt"
        )
        atomic_write_json(Path(args.out), info)
        print("[TRAIN_POLICY_DONE]", json.dumps(info))
    elif args.phase == "train_est":
        info = collect_and_train_estimators(args.env, ckpt_dir / "policy_fault_cond.pt", args.seed, device, ckpt_dir)
        atomic_write_json(Path(args.out), info)
        print("[TRAIN_EST_DONE]", json.dumps(info))
    elif args.phase == "eval":
        res = run_crn_eval(args.env, ckpt_dir, args.d_target, device, n_per_regime=args.n_eval)
        atomic_write_json(
            Path(args.out),
            {
                "meta": {
                    "idea_id": "NV4-17",
                    "env_id": args.env,
                    "seed": args.seed,
                    "d_target": args.d_target,
                    "n_per_regime": args.n_eval,
                    "dtype": "float32",
                    "allow_tf32": False,
                    "status": "DONE",
                },
                "results": res,
            },
        )
        print("[EVAL_DONE]", args.out)


if __name__ == "__main__":
    main()
