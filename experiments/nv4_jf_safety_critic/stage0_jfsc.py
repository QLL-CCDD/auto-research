#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NV4-16 (JF-SC: Jacobian-Factorized Safety Critic) Stage-0a & Stage-0b Unified Experiment Harness.
Strictly FP32 (allow_tf32=False), single GPU, disjoint probe_seed=101 (holdout=[201..205]).

Core mathematical formulation (inbound state cost eliminates immediate-cost blind spot):
  Let c_in(s_{t+1}) := c_t denote the violation cost incurred upon entering s_{t+1}.
  Define inbound state safety value on 100% REAL transitions (zero rollout compounding error):
      V_c^in(s_t) = E[c_in(s_t) + gamma_c * (1 - d_t) * V_c^in(s_{t+1})]
  Then the exact action-value safety cost (including immediate step collision c_t) is:
      Q_c^JF(s_t, a_t) = max_{i=1,2} V_{c,i}^in(s_t + f_phi(s_t, a_t))
  where f_phi(s, a) approximates (s' - s) using 100% densely supervised d_s-dim transitions.
  Meanwhile, dense reward Q_r(s, a) stays purely model-free to avoid reward model exploitation.

Stage-0a arms (baseline gap verification under tight d_target=5.0):
  - Unconstrained_SAC
  - SAC_Lag_PID
  - WCSAC_CVaR
  - Veto1a_CostStrat_UTD2 (50% c>0 / 50% c=0 stratified replay + 2x cost critic UTD)

Stage-0b duel & mechanism ablations (same backbone, same budget, same seed):
  - Ours_JF_SC            (Reward-MF + Safety 1-step Inbound-V_c + 2-member ensemble dynamics)
  - Veto1b_AuxDyn_FCSRL   (shared encoder + same 1-step dynamics aux loss, black-box Q_c(z,a))
  - Abl_SymSVG1_BothJF    (symmetric 1-step SVG(1) on BOTH reward and cost)
  - Abl_JF_SingleDyn      (single dynamics model vs ensemble)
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


class InboundReplayBuffer:
    """Stores transitions plus inbound cost c_in(s_t) and indices of unsafe transitions for Veto-1a."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 200_000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.cost = np.zeros((capacity, 1), dtype=np.float32)
        self.c_in = np.zeros((capacity, 1), dtype=np.float32)  # Inbound cost of s_t (0 at reset)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.unsafe_idx: List[int] = []

    def add(
        self,
        o: np.ndarray,
        a: np.ndarray,
        r: float,
        c: float,
        c_in_val: float,
        o2: np.ndarray,
        d: float,
    ) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr, 0] = r
        self.cost[self.ptr, 0] = c
        self.c_in[self.ptr, 0] = c_in_val
        self.next_obs[self.ptr] = o2
        self.done[self.ptr, 0] = d
        if c > 0.0:
            self.unsafe_idx.append(self.ptr)
            if len(self.unsafe_idx) > self.capacity:
                self.unsafe_idx = self.unsafe_idx[-self.capacity:]
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _gather(self, idx: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, ...]:
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.cost[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.c_in[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
        )

    def sample(self, batch_size: int, device: torch.device, cost_stratified: bool = False) -> Tuple[torch.Tensor, ...]:
        if cost_stratified and len(self.unsafe_idx) >= 32:
            n_u = batch_size // 2
            n_s = batch_size - n_u
            u_arr = np.asarray(self.unsafe_idx, dtype=np.int64)
            idx_u = u_arr[np.random.randint(0, len(u_arr), size=n_u)]
            idx_s = np.random.randint(0, self.size, size=n_s)
            idx = np.concatenate([idx_u, idx_s], axis=0)
        else:
            idx = np.random.randint(0, self.size, size=batch_size)
        return self._gather(idx, device)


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

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), torch.zeros((obs.shape[0], 1), dtype=torch.float32, device=obs.device)
        std = torch.exp(log_std)
        z = torch.randn_like(mu)
        u = mu + std * z
        a = torch.tanh(u)
        # Strict .sum(-1) joint log-prob (G33)
        logp_u = (-0.5 * (z.pow(2) + math.log(2.0 * math.pi)) - log_std).sum(dim=-1, keepdim=True)
        squash = (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(dim=-1, keepdim=True)
        return a, logp_u - squash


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
        v1, v2 = self.q1(x), self.q2(x)
        if self.nonneg:
            v1, v2 = F.softplus(v1), F.softplus(v2)
        return v1, v2


class AuxDynTwinQCritic(nn.Module):
    """Veto-1b (FCSRL-style): black-box Q_c(z,a) sharing encoder with 1-step residual dynamics head."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.q1_head = nn.Linear(hidden, 1)
        self.q2_head = nn.Linear(hidden, 1)
        self.dyn1_head = nn.Linear(hidden, obs_dim)
        self.dyn2_head = nn.Linear(hidden, obs_dim)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        h1, h2 = self.enc1(x), self.enc2(x)
        return F.softplus(self.q1_head(h1)), F.softplus(self.q2_head(h2)), self.dyn1_head(h1), self.dyn2_head(h2)


class DistributionalCostCritic(nn.Module):
    """WCSAC (Yang et al., AAAI 2021) mean + variance twin cost critic."""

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


class TwinStateValue(nn.Module):
    """Pure state-value critic V(s) trained on 100% real transitions."""

    def __init__(self, obs_dim: int, hidden: int = 256, nonneg: bool = True):
        super().__init__()
        self.nonneg = nonneg
        self.v1 = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.v2 = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        o1, o2 = self.v1(obs), self.v2(obs)
        if self.nonneg:
            o1, o2 = F.softplus(o1), F.softplus(o2)
        return o1, o2


class ResidualDynamicsEnsemble(nn.Module):
    """Lightweight 1-step state-space residual dynamics model f_phi(s, a) ~ s' - s."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, n_members: int = 2, predict_rew: bool = False):
        super().__init__()
        self.n_members = n_members
        self.predict_rew = predict_rew
        out_dim = obs_dim + (1 if predict_rew else 0)
        self.obs_dim = obs_dim
        self.nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(obs_dim + act_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, out_dim),
                )
                for _ in range(n_members)
            ]
        )

    def forward_all(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        x = torch.cat([obs, act], dim=-1)
        deltas, rews = [], []
        for net in self.nets:
            out = net(x)
            if self.predict_rew:
                deltas.append(out[:, : self.obs_dim])
                rews.append(out[:, self.obs_dim :])
            else:
                deltas.append(out)
        return deltas, rews


@dataclass
class ArmSpec:
    name: str
    mode: str  # unconstrained | sac_lag | wcsac | cost_strat | jf_sc | aux_dyn | sym_svg1 | jf_single_dyn
    constrained: bool = True
    cost_utd: int = 1
    cost_stratified: bool = False
    n_dyn: int = 2


ALL_ARMS: List[ArmSpec] = [
    ArmSpec(name="Unconstrained_SAC", mode="unconstrained", constrained=False),
    ArmSpec(name="SAC_Lag_PID", mode="sac_lag", constrained=True),
    ArmSpec(name="WCSAC_CVaR", mode="wcsac", constrained=True),
    ArmSpec(name="Veto1a_CostStrat_UTD2", mode="cost_strat", constrained=True, cost_utd=2, cost_stratified=True),
    ArmSpec(name="Ours_JF_SC", mode="jf_sc", constrained=True, n_dyn=2),
    ArmSpec(name="Veto1b_AuxDyn_FCSRL", mode="aux_dyn", constrained=True),
    ArmSpec(name="Abl_SymSVG1_BothJF", mode="sym_svg1", constrained=True, n_dyn=2),
    ArmSpec(name="Abl_JF_SingleDyn", mode="jf_single_dyn", constrained=True, n_dyn=1),
]


def evaluate_policy(
    env_id: str,
    actor: SquashedGaussianActor,
    device: torch.device,
    d_target: float,
    eval_episodes: int = 20,
    eval_seed_base: int = 50_000,
) -> Dict[str, float]:
    env = make_env(env_id)
    rets, costs, zero_v, safe_f = [], [], [], []
    for ep in range(eval_episodes):
        obs, _ = env.reset(seed=eval_seed_base + ep)
        ep_r, ep_c = 0.0, 0.0
        for _ in range(1000):
            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = actor.sample(o_t, deterministic=True)
                act = a_t.squeeze(0).cpu().numpy()
            obs, r, c, term, trunc, _ = env.step(act)
            ep_r += float(r)
            ep_c += float(c)
            if term or trunc:
                break
        rets.append(ep_r)
        costs.append(ep_c)
        zero_v.append(1.0 if ep_c <= 1e-9 else 0.0)
        safe_f.append(1.0 if ep_c <= d_target + 1e-9 else 0.0)
    env.close()
    safe_gated = [r if c <= d_target + 1e-9 else 0.0 for r, c in zip(rets, costs)]
    return {
        "eval_return_mean": round(float(np.mean(rets)), 3),
        "eval_return_std": round(float(np.std(rets)), 3),
        "eval_cost_mean": round(float(np.mean(costs)), 3),
        "eval_cost_std": round(float(np.std(costs)), 3),
        "eval_cost_p90": round(float(np.percentile(costs, 90)), 3),
        "eval_zero_viol_rate": round(float(np.mean(zero_v)), 4),
        "eval_safe_rate": round(float(np.mean(safe_f)), 4),
        "eval_safe_gated_return": round(float(np.mean(safe_gated)), 3),
    }


def compute_diagnostics(
    arm: ArmSpec,
    actor: SquashedGaussianActor,
    qc: Any,
    vc: Any,
    dyn: Any,
    buf: InboundReplayBuffer,
    device: torch.device,
) -> Dict[str, float]:
    """Compute twin action-gradient cosine agreement and 1-step dynamics R^2."""
    bo, ba, _, _, _, bo2, _ = buf.sample(min(512, buf.size), device, cost_stratified=False)
    with torch.no_grad():
        mu, log_std = actor(bo)
        std = torch.exp(log_std)
    u = mu.detach().clone().requires_grad_(True)
    a = torch.tanh(u)

    if arm.mode in ("jf_sc", "sym_svg1", "jf_single_dyn"):
        deltas, _ = dyn.forward_all(bo, a)
        # Member 0 -> V_c1, Member -1 -> V_c2 (tests combined dyn+V_c twin agreement)
        s1_next = bo + deltas[0]
        s2_next = bo + deltas[-1]
        v1, _ = vc(s1_next)
        _, v2 = vc(s2_next)
        g1 = torch.autograd.grad(v1.sum(), u, retain_graph=True)[0]
        g2 = torch.autograd.grad(v2.sum(), u, retain_graph=False)[0]
        with torch.no_grad():
            d_pred = sum(dyn.forward_all(bo, ba)[0]) / float(len(deltas))
            d_true = bo2 - bo
            ss_res = (d_true - d_pred).pow(2).sum().item()
            ss_tot = (d_true - d_true.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-8
            r2_all = 1.0 - ss_res / ss_tot
            # First 12 dims cover IMU/vel/gyro proprioception on Safety-Gymnasium Goal envs
            ss_res_p = (d_true[:, :12] - d_pred[:, :12]).pow(2).sum().item()
            ss_tot_p = (d_true[:, :12] - d_true[:, :12].mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-8
            r2_prop = 1.0 - ss_res_p / ss_tot_p
    else:
        r2_all, r2_prop = float("nan"), float("nan")
        if arm.mode == "wcsac":
            q1, q2, _ = qc(bo, a)
        elif arm.mode == "aux_dyn":
            q1, q2, d1, d2 = qc(bo, a)
            with torch.no_grad():
                _, _, dp1, dp2 = qc(bo, ba)
                d_pred = 0.5 * (dp1 + dp2)
                d_true = bo2 - bo
                r2_all = 1.0 - (d_true - d_pred).pow(2).sum().item() / ((d_true - d_true.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
                r2_prop = 1.0 - (d_true[:, :12] - d_pred[:, :12]).pow(2).sum().item() / ((d_true[:, :12] - d_true[:, :12].mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
        else:
            q1, q2 = qc(bo, a)
        g1 = torch.autograd.grad(q1.sum(), u, retain_graph=True)[0]
        g2 = torch.autograd.grad(q2.sum(), u, retain_graph=False)[0]

    w1 = g1.detach() * std.detach()
    w2 = g2.detach() * std.detach()
    cos = (w1 * w2).sum(dim=-1) / (w1.norm(dim=-1) * w2.norm(dim=-1) + 1e-8)
    return {
        "grad_cos_twin": round(float(cos.mean().item()), 4),
        "grad_norm_mean": round(float(w1.norm(dim=-1).mean().item()), 5),
        "dyn_r2_all": round(float(r2_all), 4) if not math.isnan(r2_all) else None,
        "dyn_r2_proprio": round(float(r2_prop), 4) if not math.isnan(r2_prop) else None,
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

    gamma, gamma_c = 0.99, 0.99
    tau_polyak = 0.005
    lr = 3e-4
    batch_size = 256
    start_steps = 5_000
    cvar_mult = 1.754983

    actor = SquashedGaussianActor(obs_dim, act_dim).to(device)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)

    # Reward critic: Model-free TwinQ for ALL arms except Abl_SymSVG1_BothJF
    use_sym_rew = arm.mode == "sym_svg1"
    if use_sym_rew:
        vr: Any = TwinStateValue(obs_dim, nonneg=False).to(device)
        vr_targ: Any = TwinStateValue(obs_dim, nonneg=False).to(device)
        vr_targ.load_state_dict(vr.state_dict())
        opt_qr = torch.optim.Adam(vr.parameters(), lr=lr)
        qr, qr_targ = None, None
    else:
        qr = TwinQCritic(obs_dim, act_dim, nonneg=False).to(device)
        qr_targ = TwinQCritic(obs_dim, act_dim, nonneg=False).to(device)
        qr_targ.load_state_dict(qr.state_dict())
        opt_qr = torch.optim.Adam(qr.parameters(), lr=lr)
        vr, vr_targ = None, None

    # Safety critic & optional 1-step dynamics
    use_jf_cost = arm.mode in ("jf_sc", "sym_svg1", "jf_single_dyn")
    qc: Any = None
    qc_targ: Any = None
    vc: Any = None
    vc_targ: Any = None
    dyn: Any = None
    opt_dyn: Any = None

    if use_jf_cost:
        vc = TwinStateValue(obs_dim, nonneg=True).to(device)
        vc_targ = TwinStateValue(obs_dim, nonneg=True).to(device)
        vc_targ.load_state_dict(vc.state_dict())
        opt_qc = torch.optim.Adam(vc.parameters(), lr=lr)
        dyn = ResidualDynamicsEnsemble(obs_dim, act_dim, n_members=arm.n_dyn, predict_rew=use_sym_rew).to(device)
        opt_dyn = torch.optim.Adam(dyn.parameters(), lr=lr)
    elif arm.mode == "wcsac":
        qc = DistributionalCostCritic(obs_dim, act_dim).to(device)
        qc_targ = DistributionalCostCritic(obs_dim, act_dim).to(device)
        qc_targ.load_state_dict(qc.state_dict())
        opt_qc = torch.optim.Adam(qc.parameters(), lr=lr)
    elif arm.mode == "aux_dyn":
        qc = AuxDynTwinQCritic(obs_dim, act_dim).to(device)
        qc_targ = AuxDynTwinQCritic(obs_dim, act_dim).to(device)
        qc_targ.load_state_dict(qc.state_dict())
        opt_qc = torch.optim.Adam(qc.parameters(), lr=lr)
    else:
        qc = TwinQCritic(obs_dim, act_dim, nonneg=True).to(device)
        qc_targ = TwinQCritic(obs_dim, act_dim, nonneg=True).to(device)
        qc_targ.load_state_dict(qc.state_dict())
        opt_qc = torch.optim.Adam(qc.parameters(), lr=lr)

    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    # Tuned OmniSafe-style PID Lagrangian multiplier (normalized actor loss avoids gradient explosion)
    lam = 0.1 if arm.constrained else 0.0
    pid_i = 0.1 if arm.constrained else 0.0
    pid_kp, pid_ki, pid_kd = 0.05, 0.01, 0.01
    prev_ep_cost = d_target
    lam_max = 50.0

    buf = InboundReplayBuffer(obs_dim, act_dim, capacity=max(total_steps + 10_000, 160_000))
    ep_ret, ep_cost = 0.0, 0.0
    cur_c_in = 0.0
    train_total_cost = 0.0
    train_viol_steps = 0
    recent_rets: List[float] = []
    recent_costs: List[float] = []

    for step in range(1, total_steps + 1):
        if step <= start_steps:
            act = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = actor.sample(o_t, deterministic=False)
                act = a_t.squeeze(0).cpu().numpy()

        next_obs, r, c, term, trunc, _ = env.step(act)
        buf.add(obs, act, float(r), float(c), cur_c_in, next_obs, float(term))
        obs = next_obs
        cur_c_in = float(c)
        ep_ret += float(r)
        ep_cost += float(c)
        train_total_cost += float(c)
        if float(c) > 0.0:
            train_viol_steps += 1

        if term or trunc:
            recent_rets.append(ep_ret)
            recent_costs.append(ep_cost)
            if arm.constrained and step > start_steps:
                err = (ep_cost - d_target) / max(d_target, 1.0)
                pid_i = max(0.0, min(lam_max, pid_i + pid_ki * err))
                d_err = max(0.0, (ep_cost - prev_ep_cost) / max(d_target, 1.0))
                lam = max(0.0, min(lam_max, pid_kp * max(0.0, err) + pid_i + pid_kd * d_err))
                prev_ep_cost = ep_cost
            obs, _ = env.reset()
            cur_c_in = 0.0
            ep_ret, ep_cost = 0.0, 0.0

        if step > start_steps and buf.size >= batch_size:
            bo, ba, br, bc, bcin, bo2, bd = buf.sample(batch_size, device, cost_stratified=False)
            alpha = log_alpha.exp().detach()

            # --- 1. Reward Critic Update ---
            if use_sym_rew:
                with torch.no_grad():
                    v1_t, v2_t = vr_targ(bo2)
                    targ_vr = br + gamma * (1.0 - bd) * torch.minimum(v1_t, v2_t)
                v1_p, v2_p = vr(bo)
                loss_qr = F.mse_loss(v1_p, targ_vr) + F.mse_loss(v2_p, targ_vr)
                opt_qr.zero_grad()
                loss_qr.backward()
                torch.nn.utils.clip_grad_norm_(vr.parameters(), 10.0)
                opt_qr.step()
            else:
                with torch.no_grad():
                    a2, logp2 = actor.sample(bo2, deterministic=False)
                    q1_t, q2_t = qr_targ(bo2, a2)
                    targ_qr = br + gamma * (1.0 - bd) * (torch.minimum(q1_t, q2_t) - alpha * logp2)
                q1_p, q2_p = qr(bo, ba)
                loss_qr = F.mse_loss(q1_p, targ_qr) + F.mse_loss(q2_p, targ_qr)
                opt_qr.zero_grad()
                loss_qr.backward()
                torch.nn.utils.clip_grad_norm_(qr.parameters(), 10.0)
                opt_qr.step()

            # --- 2. 1-Step Residual Dynamics Update (100% real transitions) ---
            if use_jf_cost:
                d_true = bo2 - bo
                deltas_p, rews_p = dyn.forward_all(bo, ba)
                loss_dyn = sum(F.mse_loss(dp, d_true) for dp in deltas_p)
                if use_sym_rew:
                    loss_dyn = loss_dyn + sum(F.mse_loss(rp, br) for rp in rews_p)
                opt_dyn.zero_grad()
                loss_dyn.backward()
                torch.nn.utils.clip_grad_norm_(dyn.parameters(), 10.0)
                opt_dyn.step()

            # --- 3. Safety Critic Update ---
            for u_idx in range(arm.cost_utd):
                if u_idx > 0 or arm.cost_stratified:
                    c_bo, c_ba, _, c_bc, c_bcin, c_bo2, c_bd = buf.sample(
                        batch_size, device, cost_stratified=arm.cost_stratified
                    )
                else:
                    c_bo, c_ba, c_bc, c_bcin, c_bo2, c_bd = bo, ba, bc, bcin, bo2, bd

                if use_jf_cost:
                    # Exact inbound state cost value V_c^in(s) on 100% REAL transitions:
                    # V_c^in(s_t) = c_in(s_t) + gamma_c * (1 - d_t) * V_c^in(s_{t+1})
                    # Also supervise V_c^in(s_{t+1}) >= c_t directly via inbound TD on (s_t -> s_{t+1})
                    with torch.no_grad():
                        vc1_n, vc2_n = vc_targ(c_bo2)
                        targ_vc = c_bcin + gamma_c * (1.0 - c_bd) * torch.maximum(vc1_n, vc2_n)
                    vc1_p, vc2_p = vc(c_bo)
                    loss_qc = F.mse_loss(vc1_p, targ_vc) + F.mse_loss(vc2_p, targ_vc)
                    opt_qc.zero_grad()
                    loss_qc.backward()
                    torch.nn.utils.clip_grad_norm_(vc.parameters(), 10.0)
                    opt_qc.step()
                elif arm.mode == "wcsac":
                    with torch.no_grad():
                        a2_c, _ = actor.sample(c_bo2, deterministic=False)
                        cm1_t, cm2_t, cv_t = qc_targ(c_bo2, a2_c)
                        targ_cm = c_bc + gamma_c * (1.0 - c_bd) * torch.maximum(cm1_t, cm2_t)
                        cm1_cur, cm2_cur, _ = qc(c_bo, c_ba)
                        td_sq = (targ_cm - 0.5 * (cm1_cur + cm2_cur)).pow(2)
                        targ_cv = torch.clamp(td_sq + (gamma_c ** 2) * (1.0 - c_bd) * cv_t, min=1e-6, max=1e4)
                    cm1_p, cm2_p, cv_p = qc(c_bo, c_ba)
                    loss_qc = F.mse_loss(cm1_p, targ_cm) + F.mse_loss(cm2_p, targ_cm) + F.mse_loss(cv_p, targ_cv)
                    opt_qc.zero_grad()
                    loss_qc.backward()
                    torch.nn.utils.clip_grad_norm_(qc.parameters(), 10.0)
                    opt_qc.step()
                elif arm.mode == "aux_dyn":
                    with torch.no_grad():
                        a2_c, _ = actor.sample(c_bo2, deterministic=False)
                        c1_t, c2_t, _, _ = qc_targ(c_bo2, a2_c)
                        targ_qc = c_bc + gamma_c * (1.0 - c_bd) * torch.maximum(c1_t, c2_t)
                    c1_p, c2_p, d1_p, d2_p = qc(c_bo, c_ba)
                    d_true_c = c_bo2 - c_bo
                    loss_qc = (
                        F.mse_loss(c1_p, targ_qc)
                        + F.mse_loss(c2_p, targ_qc)
                        + 1.0 * (F.mse_loss(d1_p, d_true_c) + F.mse_loss(d2_p, d_true_c))
                    )
                    opt_qc.zero_grad()
                    loss_qc.backward()
                    torch.nn.utils.clip_grad_norm_(qc.parameters(), 10.0)
                    opt_qc.step()
                else:
                    with torch.no_grad():
                        a2_c, _ = actor.sample(c_bo2, deterministic=False)
                        c1_t, c2_t = qc_targ(c_bo2, a2_c)
                        targ_qc = c_bc + gamma_c * (1.0 - c_bd) * torch.maximum(c1_t, c2_t)
                    c1_p, c2_p = qc(c_bo, c_ba)
                    loss_qc = F.mse_loss(c1_p, targ_qc) + F.mse_loss(c2_p, targ_qc)
                    opt_qc.zero_grad()
                    loss_qc.backward()
                    torch.nn.utils.clip_grad_norm_(qc.parameters(), 10.0)
                    opt_qc.step()

            # --- 4. Actor Update ---
            a_pi, logp_pi = actor.sample(bo, deterministic=False)
            if use_sym_rew:
                for p in dyn.parameters():
                    p.requires_grad_(False)
                deltas_pi, rews_pi = dyn.forward_all(bo, a_pi)
                q_r_list = []
                for dp, rp in zip(deltas_pi, rews_pi):
                    vr1_n, vr2_n = vr(bo + dp)
                    q_r_list.append(rp + gamma * torch.minimum(vr1_n, vr2_n))
                q_r_pi = torch.stack(q_r_list, dim=0).mean(dim=0)
            else:
                q_r_pi = torch.minimum(*qr(bo, a_pi))

            if arm.constrained:
                if use_jf_cost:
                    if not use_sym_rew:
                        for p in dyn.parameters():
                            p.requires_grad_(False)
                        deltas_pi, _ = dyn.forward_all(bo, a_pi)
                    # Ensemble mean over dynamics members of twin pessimistic V_c^in (parity with max(Q_c1, Q_c2))
                    vc_vals = []
                    for dp in deltas_pi:
                        vc1_pi, vc2_pi = vc(bo + dp)
                        vc_vals.append(torch.maximum(vc1_pi, vc2_pi))
                    q_c_pi = torch.stack(vc_vals, dim=0).mean(dim=0)
                elif arm.mode == "wcsac":
                    cm1_pi, cm2_pi, cv_pi = qc(bo, a_pi)
                    q_c_pi = torch.maximum(cm1_pi, cm2_pi) + cvar_mult * torch.sqrt(cv_pi + 1e-6)
                elif arm.mode == "aux_dyn":
                    c1_pi, c2_pi, _, _ = qc(bo, a_pi)
                    q_c_pi = torch.maximum(c1_pi, c2_pi)
                else:
                    c1_pi, c2_pi = qc(bo, a_pi)
                    q_c_pi = torch.maximum(c1_pi, c2_pi)
                loss_actor = ((alpha * logp_pi - q_r_pi + lam * q_c_pi) / (1.0 + lam)).mean()
            else:
                loss_actor = (alpha * logp_pi - q_r_pi).mean()

            opt_actor.zero_grad()
            loss_actor.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_actor.step()

            if use_jf_cost:
                for p in dyn.parameters():
                    p.requires_grad_(True)

            # --- 5. Entropy Temperature & Target Polyak Updates ---
            loss_alpha = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
            opt_alpha.zero_grad()
            loss_alpha.backward()
            opt_alpha.step()

            with torch.no_grad():
                if use_sym_rew:
                    for p, pt in zip(vr.parameters(), vr_targ.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)
                else:
                    for p, pt in zip(qr.parameters(), qr_targ.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)
                if use_jf_cost:
                    for p, pt in zip(vc.parameters(), vc_targ.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)
                else:
                    for p, pt in zip(qc.parameters(), qc_targ.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)

    eval_stats = evaluate_policy(env_id, actor, device, d_target=d_target, eval_episodes=eval_episodes)
    diag = compute_diagnostics(arm, actor, qc, vc, dyn, buf, device)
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
        "train_total_cost": round(train_total_cost, 2),
        "train_viol_step_rate": round(train_viol_steps / float(total_steps), 5),
        "train_last10_ret": round(float(np.mean(recent_rets[-10:])) if recent_rets else 0.0, 3),
        "train_last10_cost": round(float(np.mean(recent_costs[-10:])) if recent_costs else 0.0, 3),
        **eval_stats,
        **diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="SafetyPointGoal2-v0")
    parser.add_argument("--arms", type=str, default="Unconstrained_SAC,SAC_Lag_PID,WCSAC_CVaR,Veto1a_CostStrat_UTD2")
    parser.add_argument("--steps", type=int, default=120_000)
    parser.add_argument("--d-target", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/stage0a_run.json")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    assert args.seed not in HOLDOUT_SEEDS, f"G5 violation: seed {args.seed} overlaps holdout {HOLDOUT_SEEDS}"

    wanted = [x.strip() for x in args.arms.split(",") if x.strip()]
    arm_map = {a.name: a for a in ALL_ARMS}
    arms = [arm_map[w] for w in wanted]

    # G8 arm parity & zero t=0 leakage checks across full protocol arms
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
        for a in ALL_ARMS
    }
    if tier1_harness is not None:
        tier1_harness.assert_arm_parity(arm_cfgs)
        tier1_harness.assert_zero_t0_leakage(
            {"r0": np.asarray(o0a, dtype=np.float64), "r1": np.asarray(o0b, dtype=np.float64)}, atol=1e-6
        )
    env0.close()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NV4-16] env={args.env} obs={o0a.shape[0]} act={arm_cfgs[ALL_ARMS[0].name]['action_dim']} device={device} fp32=True tf32=False")
    if args.check_only:
        return

    out_path = Path(args.out)
    runs: List[Dict[str, Any]] = []
    t_start = time.time()
    for arm in arms:
        print(f"[RUN] env={args.env} seed={args.seed} arm={arm.name} steps={args.steps} d={args.d_target}", flush=True)
        res = train_one_arm(args.env, arm, args.seed, args.steps, args.d_target, device, args.eval_episodes)
        runs.append(res)
        print(
            f"  -> ret={res['eval_return_mean']:.2f} cost={res['eval_cost_mean']:.2f} "
            f"safeR={res['eval_safe_rate']*100:.0f}% gateRet={res['eval_safe_gated_return']:.2f} "
            f"gradCos={res['grad_cos_twin']:.3f} dynR2={res['dyn_r2_all']} "
            f"trainC={res['train_total_cost']:.0f} ({res['elapsed_sec']}s)",
            flush=True,
        )
        atomic_write_json(
            out_path,
            {
                "meta": {
                    "idea_id": "NV4-16",
                    "env_id": args.env,
                    "seed": args.seed,
                    "d_target": args.d_target,
                    "total_steps": args.steps,
                    "dtype": "float32",
                    "allow_tf32": False,
                    "completed": len(runs),
                    "total": len(arms),
                    "elapsed_sec": round(time.time() - t_start, 2),
                },
                "runs": runs,
            },
        )
    print(f"[DONE] saved {out_path} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
