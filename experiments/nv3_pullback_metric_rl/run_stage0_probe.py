#!/usr/bin/env python3
"""
NV3-06 (PULLBACK-SAC) Stage-0a/0b 3D Gate-0 Probe — Strict FP32, Reusing tier1_harness.
Core Mechanism (Zero Privileged Health Labels, Zero Source Simulator):
  1) Online Local Control-Affine Dynamics Probe f_psi(s, a) = f_0(s) + B_psi(s) a on active channels
     of the short clean online window D_now (W=2048), giving exact analytic Jacobian J_a(s) = B_psi(s)
     at <0.15 ms/step (zero autograd/jacrev overhead) and scale-invariant Gram matrix G(s) = J_a^T J_a.
  2) Tikhonov-LM Damped Spectral Action Preconditioning:
       P_LM(s) = Q diag( sqrt(g_j)*(1+lam) / (g_j + lam) ) Q^T
     - Nominal (g_j=1): P_LM = I (exact G27 stationary invariance);
     - Oversensitive (g_j >> lam): shrinks step (~1/sqrt(g_j)) to prevent chatter;
     - Degraded (g_j ~ lam): boosts gain to compensate loss;
     - Dead/slipping actuator (g_j -> 0): smoothly damps to 0 (no 1/0 blowup!).
  3) Gaussian-Channel Water-Filling Pushforward Policy-Covariance Entropy (actor-only, NEVER in Bellman!):
       H_push(pi(.|s); G_tilde(s)) = 0.5 * log det( lam * I + diag(sigma_eff) G_tilde(s) diag(sigma_eff) )
     Automatically redirects exploration variance away from dead actuators (g_j -> 0 => grad -> 0)
     toward controllable redundant joints!
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse shared Auto-Research harness (strict FP32, t0 leakage, arm parity, Gate-0, atomic JSON)
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402


@dataclass
class ProbeConfig:
    task_name: str = "Ant-v5"
    num_envs: int = 8
    phase_steps: int = 35_000        # 35k P1 Normal + 35k P2 Coupled-Degraded Shift = 70k total (~5m/arm on 5090!)
    warmup_steps: int = 1_500
    batch_size: int = 256
    critic_updates_per_chunk: int = 4
    eval_every: int = 7_000          # 10 eval checkpoints (5 P1 + 5 P2)
    eval_episodes: int = 8
    lr_sweep_steps: int = 21_000
    lr_candidates: tuple[float, ...] = (1e-4, 3e-4, 6e-4)
    gamma: float = 0.99
    tau_target: float = 0.005
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    hidden_dim: int = 256
    sliding_window_cap: int = 20_000
    micro_window_cap: int = 2_048
    dyn_hidden: int = 128
    dyn_lr: float = 1e-3
    lm_lambda: float = 0.12          # Locked Tikhonov-LM damping scale (G30)
    probe_seeds: tuple[int, ...] = (11,)
    tier1_holdout_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    out_json: str = "results/nv3_06_stage0_probe.json"


# ---------------------------------------------------------------------------
# Physical Coupled-Actuator Degradation + Mass/Friction Shift Controller
# ---------------------------------------------------------------------------
def build_coupling_matrix(a_dim: int, regime: str) -> np.ndarray:
    """
    Physical non-diagonal tendon/differential coupling + extreme asymmetric actuator degradation:
      - 'normal': identity I_8
      - 'shifted': pairwise non-orthogonal coupling [[1, 0.65], [0.65, 1]]/1.25 * diag(g)
        with g = [0.05, 0.08, 0.35, 0.40, 1.0, 1.0, 2.2, 2.2] (1 dead leg, 1 weak leg, 1 nominal, 1 oversensitive).
    """
    if regime == "normal":
        return np.eye(a_dim, dtype=np.float32)
    # Non-orthogonal symmetric pairwise transmission coupling (condition number ~ 4.7x per pair)
    M = np.eye(a_dim, dtype=np.float32)
    for i in range(0, a_dim - 1, 2):
        M[i, i + 1] = 0.65
        M[i + 1, i] = 0.65
    M = M / 1.25
    # Extreme asymmetric per-joint health/gain profile
    base_gains = np.array([0.05, 0.08, 0.35, 0.40, 1.0, 1.0, 2.2, 2.2], dtype=np.float32)
    g = np.resize(base_gains, a_dim)
    return (M @ np.diag(g)).astype(np.float32)


def snapshot_base_physics(model) -> dict[str, np.ndarray]:
    return {
        "body_mass": model.body_mass.copy(),
        "geom_friction": model.geom_friction.copy(),
    }


def apply_physics_regime(model, base_phys: dict[str, np.ndarray], regime: str) -> None:
    model.body_mass[:] = base_phys["body_mass"]
    model.geom_friction[:] = base_phys["geom_friction"]
    if regime == "shifted":
        model.body_mass[:] = base_phys["body_mass"] * 1.4
        model.geom_friction[:, 0] = base_phys["geom_friction"][:, 0] * 0.5
        model.geom_friction[:, 1] = base_phys["geom_friction"][:, 1] * 0.5


# ---------------------------------------------------------------------------
# Networks: Standard LN-SiLU-256-256 SAC + Control-Affine Dynamics Probe
# ---------------------------------------------------------------------------
class CriticNet(nn.Module):
    def __init__(self, s_dim: int, a_dim: int, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim + a_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


class ActorNet(nn.Module):
    def __init__(self, s_dim: int, a_dim: int, h: int = 256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(s_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
        )
        self.mu = nn.Linear(h, a_dim)
        self.log_std = nn.Linear(h, a_dim)

    def forward_params(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(s)
        return self.mu(h), self.log_std(h).clamp(-5.0, 2.0)

    def sample(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, ls = self.forward_params(s)
        std = ls.exp()
        z = mu + std * torch.randn_like(mu)
        a = torch.tanh(z)
        log_prob = (
            -0.5 * ((z - mu) / std).pow(2)
            - ls
            - 0.5 * math.log(2.0 * math.pi)
            - torch.log((1.0 - a.pow(2)).clamp_min(1e-6))
        ).sum(dim=-1)
        det_a = torch.tanh(mu)
        # Effective post-tanh local std for pushforward covariance (protects tanh saturation!)
        sigma_eff = std * (1.0 - det_a.pow(2)).clamp_min(0.05)
        return a, log_prob, det_a, std, sigma_eff


class ControlAffineDynProbe(nn.Module):
    """
    Predicts active-channel normalized delta_s = f_0(s) + B(s) @ a.
    Exact analytic action Jacobian J_a(s) = B(s) in a single forward pass (<0.15 ms)!
    """
    def __init__(self, s_dim: int, a_dim: int, h: int = 128):
        super().__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.trunk = nn.Sequential(
            nn.Linear(s_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
        )
        self.f0 = nn.Linear(h, s_dim)
        self.B_head = nn.Linear(h, s_dim * a_dim)

    def forward_affine(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(s)
        f0 = self.f0(h)
        B = self.B_head(h).view(-1, self.s_dim, self.a_dim)
        return f0, B


def compute_pullback_operators(
    B: torch.Tensor,
    active_f: torch.Tensor,
    tr_ema: float,
    lam: float,
    diag_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float, dict[str, float]]:
    """
    Given analytic Jacobian B [B, s_dim, a_dim] and active channel mask [s_dim]:
      G(s) = B^T diag(active_f) B  [B, a_dim, a_dim]
      G_tilde(s) = (a_dim / tr_ema) * G(s)
      P_LM(s) = Q diag( sqrt(g_j)*(1+lam)/(g_j + lam) ) Q^T
    """
    a_dim = B.shape[-1]
    Bw = B * active_f.view(1, -1, 1)
    G = torch.bmm(Bw.transpose(1, 2), Bw)  # [B, a_dim, a_dim]
    G = 0.5 * (G + G.transpose(1, 2))
    if diag_only:
        d = torch.diagonal(G, dim1=-2, dim2=-1)
        G = torch.diag_embed(d)
    tr_batch = float(torch.diagonal(G, dim1=-2, dim2=-1).sum(dim=-1).mean().item())
    new_tr_ema = tr_batch if tr_ema <= 0.0 else (0.95 * tr_ema + 0.05 * tr_batch)
    scale = float(a_dim) / max(new_tr_ema, 1e-4)
    G_tilde = G * scale

    evals, evecs = torch.linalg.eigh(G_tilde)  # ascending [B, a_dim], [B, a_dim, a_dim]
    evals = evals.clamp_min(1e-6)
    psi = torch.sqrt(evals) * (1.0 + lam) / (evals + lam)
    # Cap max amplification at 2.5x for strict stability
    psi = psi.clamp(0.05, 2.5)
    P_LM = torch.bmm(evecs * psi.unsqueeze(1), evecs.transpose(1, 2))

    # Diagnostics: condition ratio & dead-joint (0,1) vs healthy-joint (4,5) diagonal authority
    diag_g = torch.diagonal(G_tilde, dim1=-2, dim2=-1).mean(dim=0)
    diag_info = {
        "eig_max": round(float(evals[:, -1].mean().item()), 3),
        "eig_min": round(float(evals[:, 0].mean().item()), 4),
        "g_dead_pair": round(float(diag_g[:2].mean().item()), 4),
        "g_healthy_pair": round(float(diag_g[4:6].mean().item()), 4),
        "g_oversens_pair": round(float(diag_g[6:8].mean().item()), 4),
    }
    return P_LM, G_tilde, new_tr_ema, diag_info


def evaluate_policy(
    eval_envs: list[gym.Env],
    eval_base_phys: list[dict[str, np.ndarray]],
    actor: ActorNet,
    regime: str,
    C_mat: np.ndarray,
    eval_seeds: list[int],
    act_scale: float,
    device: torch.device,
) -> float:
    n_ep = len(eval_envs)
    for e, bp in zip(eval_envs, eval_base_phys):
        apply_physics_regime(e.unwrapped.model, bp, regime)
    actor.eval()
    obs = np.stack([np.asarray(e.reset(seed=es)[0], dtype=np.float32) for e, es in zip(eval_envs, eval_seeds)], axis=0)
    rets = np.zeros(n_ep, dtype=np.float64)
    alive = np.ones(n_ep, dtype=np.bool_)
    with torch.no_grad():
        for _ in range(1000):
            if not np.any(alive):
                break
            _, _, det_a, _, _ = actor.sample(torch.from_numpy(obs).to(device))
            raw_a = det_a.cpu().numpy()
            phys_a = np.clip(raw_a @ C_mat.T, -1.0, 1.0) * act_scale
            for i in range(n_ep):
                if alive[i]:
                    o_i, r_i, term_i, trunc_i, _ = eval_envs[i].step(phys_a[i])
                    obs[i] = np.asarray(o_i, dtype=np.float32)
                    rets[i] += float(r_i)
                    if term_i or trunc_i:
                        alive[i] = False
    actor.train()
    return round(float(np.mean(rets)), 2)


def train_arm(
    arm: str,
    lr: float,
    seed: int,
    total_steps: int,
    cfg: ProbeConfig,
    eval_seeds: list[int],
    device: torch.device,
    stationary_g27: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=False)

    envs = [gym.make(cfg.task_name) for _ in range(cfg.num_envs)]
    base_phys = [snapshot_base_physics(e.unwrapped.model) for e in envs]
    eval_envs = [gym.make(cfg.task_name) for _ in range(len(eval_seeds))]
    eval_base_phys = [snapshot_base_physics(e.unwrapped.model) for e in eval_envs]

    s_dim = int(envs[0].observation_space.shape[0])
    a_dim = int(envs[0].action_space.shape[0])
    act_scale = float(envs[0].action_space.high[0])

    actor = ActorNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1 = CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q2 = CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1_t = CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q2_t = CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())

    c_params = list(q1.parameters()) + list(q2.parameters())
    ct_params = list(q1_t.parameters()) + list(q2_t.parameters())
    use_fused = device.type == "cuda"
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    opt_c = torch.optim.AdamW(c_params, lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    uses_pullback = arm in ("Diag_Pullback_Veto1", "Ours_Pullback_LM_Only", "Ours_Pullback_Full")
    uses_push_ent = arm == "Ours_Pullback_Full"
    diag_only = arm == "Diag_Pullback_Veto1"

    # Target entropy aligned so nominal G_tilde=I matches standard SAC scale
    target_ent = -float(a_dim)
    target_push_ent = 0.5 * float(a_dim) * math.log(cfg.lm_lambda + math.exp(-2.0))

    dyn_probe = ControlAffineDynProbe(s_dim, a_dim, cfg.dyn_hidden).to(device) if uses_pullback else None
    opt_dyn = torch.optim.AdamW(dyn_probe.parameters(), lr=cfg.dyn_lr, weight_decay=1e-4, fused=use_fused) if uses_pullback else None

    cap = cfg.sliding_window_cap
    s_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    a_buf = torch.zeros((cap, a_dim), dtype=torch.float32, device=device)
    r_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ns_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    d_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ptr, size = 0, 0

    ncap = cfg.micro_window_cap
    ns_s = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_a = torch.zeros((ncap, a_dim), dtype=torch.float32, device=device)
    ns_ns = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    nptr, nsize = 0, 0

    cur_regime = "normal"
    C_cur = build_coupling_matrix(a_dim, "normal")
    for e_i, bp in zip(envs, base_phys):
        apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)
    obs = np.stack([np.asarray(e.reset(seed=seed + i * 31)[0], dtype=np.float32) for i, e in enumerate(envs)], axis=0)
    rng_act = np.random.default_rng(seed + 777)

    n_iters = total_steps // cfg.num_envs
    checkpoints = []
    tr_ema = 0.0
    td_err_ema = 1.0
    td_base_ema = 1.0
    last_diag: dict[str, float] = {}
    diag_dead_std_p2: list[float] = []
    diag_healthy_std_p2: list[float] = []

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        if not stationary_g27 and env_step > cfg.phase_steps and cur_regime == "normal":
            cur_regime = "shifted"
            if arm == "Oracle_KnownC_Inv":
                # Oracle upper bound: retains known normal actuation (upper bound on Phase-2 solvability under mass/friction shift)
                C_cur = build_coupling_matrix(a_dim, "normal")
            else:
                C_cur = build_coupling_matrix(a_dim, "shifted")
            for e_i, bp in zip(envs, base_phys):
                apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)

        if env_step <= cfg.warmup_steps:
            acts = rng_act.uniform(-1.0, 1.0, size=(cfg.num_envs, a_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _, _, std_t, _ = actor.sample(torch.from_numpy(obs).to(device))
            acts = a_t.cpu().numpy()
            if cur_regime == "shifted" and (it % 100 == 0):
                st_np = std_t.cpu().numpy()
                diag_dead_std_p2.append(float(st_np[:, :2].mean()))
                diag_healthy_std_p2.append(float(st_np[:, 4:6].mean()))

        phys_acts = np.clip(acts @ C_cur.T, -1.0, 1.0) * act_scale
        rews = np.empty(cfg.num_envs, dtype=np.float32)
        terms = np.empty(cfg.num_envs, dtype=np.float32)
        real_nobs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        next_obs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        for e_i, env_i in enumerate(envs):
            no, r_i, term_i, trunc_i, _ = env_i.step(phys_acts[e_i])
            no = np.asarray(no, dtype=np.float32)
            rews[e_i] = float(r_i)
            terms[e_i] = 1.0 if term_i else 0.0
            real_nobs[e_i] = no
            if term_i or trunc_i:
                ro, _ = env_i.reset()
                next_obs[e_i] = np.asarray(ro, dtype=np.float32)
            else:
                next_obs[e_i] = no

        t_obs = torch.from_numpy(obs).to(device)
        t_act = torch.from_numpy(acts).to(device)
        t_rew = torch.from_numpy(rews).to(device)
        t_nobs = torch.from_numpy(real_nobs).to(device)
        t_term = torch.from_numpy(terms).to(device)

        nend = nptr + cfg.num_envs
        ns_s[nptr:nend].copy_(t_obs); ns_a[nptr:nend].copy_(t_act); ns_ns[nptr:nend].copy_(t_nobs)
        nptr = nend % ncap
        nsize = min(nsize + cfg.num_envs, ncap)

        end = ptr + cfg.num_envs
        if end <= cap:
            s_buf[ptr:end].copy_(t_obs); a_buf[ptr:end].copy_(t_act); r_buf[ptr:end].copy_(t_rew)
            ns_buf[ptr:end].copy_(t_nobs); d_buf[ptr:end].copy_(t_term)
        else:
            k1 = cap - ptr; k2 = cfg.num_envs - k1
            s_buf[ptr:].copy_(t_obs[:k1]); s_buf[:k2].copy_(t_obs[k1:])
            a_buf[ptr:].copy_(t_act[:k1]); a_buf[:k2].copy_(t_act[k1:])
            r_buf[ptr:].copy_(t_rew[:k1]); r_buf[:k2].copy_(t_rew[k1:])
            ns_buf[ptr:].copy_(t_nobs[:k1]); ns_buf[:k2].copy_(t_nobs[k1:])
            d_buf[ptr:].copy_(t_term[:k1]); d_buf[:k2].copy_(t_term[k1:])
        ptr = end % cap
        size = min(size + cfg.num_envs, cap)
        obs = next_obs

        # Train Control-Affine Dynamics Probe strictly on clean D_now active channels!
        active_f = None
        if uses_pullback and nsize >= 256:
            with torch.no_grad():
                ds_all = ns_ns[:nsize] - ns_s[:nsize]
                ds_std_raw = ds_all.std(dim=0)
                active_mask = ds_std_raw > 1e-3
                if not active_mask.any():
                    active_mask = torch.ones(s_dim, dtype=torch.bool, device=device)
                active_f = active_mask.float()
                act_denom = active_f.sum().clamp_min(1.0)
                ds_std = ds_std_raw.clamp_min(0.05)

            didx = torch.randint(0, nsize, (256,), device=device)
            f0_p, B_p = dyn_probe.forward_affine(ns_s[didx])
            pred_ds = f0_p + torch.bmm(B_p, ns_a[didx].unsqueeze(-1)).squeeze(-1)
            targ_ds = (ns_ns[didx] - ns_s[didx]) / ds_std
            loss_dyn = ((pred_ds - targ_ds).pow(2) * active_f).sum(dim=-1).mean() / act_denom
            opt_dyn.zero_grad(set_to_none=True)
            loss_dyn.backward()
            nn.utils.clip_grad_norm_(dyn_probe.parameters(), 5.0)
            opt_dyn.step()

        if env_step >= cfg.warmup_steps and size >= cfg.batch_size:
            base_alpha = log_alpha.exp().detach()
            # ICML 2026 AES (Tracking Drift): variation-aware scalar entropy boost via sqrt TD-drift ratio
            if arm == "AES_ScalarEntropy_ICML26":
                drift_ratio = max(1.0, td_err_ema / max(td_base_ema, 1e-3))
                eff_alpha = base_alpha * min(4.0, math.sqrt(drift_ratio))
            else:
                eff_alpha = base_alpha

            for u in range(cfg.critic_updates_per_chunk):
                idx = torch.randint(0, size, (cfg.batch_size,), device=device)
                sb, ab, rb, nsb, db = s_buf[idx], a_buf[idx], r_buf[idx], ns_buf[idx], d_buf[idx]

                with torch.no_grad():
                    na, nlp, _, _, _ = actor.sample(nsb)
                    # Pushforward entropy NEVER enters Bellman target (prevents CIP/chaos hacking!)
                    y = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - eff_alpha * nlp)
                c1, c2 = q1(sb, ab), q2(sb, ab)
                loss_c = F.mse_loss(c1, y) + F.mse_loss(c2, y)

                if u == 0 and arm == "AES_ScalarEntropy_ICML26":
                    cur_td = float((c1 - y).abs().mean().item())
                    td_err_ema = 0.90 * td_err_ema + 0.10 * cur_td
                    td_base_ema = 0.995 * td_base_ema + 0.005 * cur_td

                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm)
                opt_c.step()

                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                # Actor update
                a_pi, lp_pi, _, _, sigma_eff = actor.sample(sb)
                if uses_pullback and active_f is not None and env_step >= cfg.warmup_steps + 500:
                    with torch.no_grad():
                        _, B_b = dyn_probe.forward_affine(sb)
                        P_LM, G_tilde, tr_ema, last_diag = compute_pullback_operators(
                            B_b, active_f, tr_ema, cfg.lm_lambda, diag_only=diag_only
                        )
                    # Compute exact dQ/da at a_pi, then precondition by P_LM(s) (non-diagonal damped natural action gradient!)
                    a_det = a_pi.detach().requires_grad_(True)
                    q_for_grad = torch.minimum(q1(sb, a_det), q2(sb, a_det)).sum()
                    grad_a_q = torch.autograd.grad(q_for_grad, a_det, create_graph=False)[0]  # [B, a_dim]
                    precond_grad = torch.bmm(P_LM, grad_a_q.unsqueeze(-1)).squeeze(-1).detach()
                    q_surrogate = (precond_grad * a_pi).sum(dim=-1).mean()

                    if uses_push_ent:
                        # Gaussian-channel water-filling pushforward policy-covariance entropy (actor-only!)
                        eye_a = torch.eye(a_dim, device=device).unsqueeze(0)
                        # M = lam * I + diag(sigma_eff) @ G_tilde @ diag(sigma_eff)
                        M = cfg.lm_lambda * eye_a + (sigma_eff.unsqueeze(2) * G_tilde * sigma_eff.unsqueeze(1))
                        _, logdet = torch.linalg.slogdet(M)
                        h_push = 0.5 * logdet  # [B]
                        loss_a = -q_surrogate - eff_alpha * h_push.mean()
                        loss_alpha = -(log_alpha * (target_push_ent - h_push.detach())).mean()
                    else:
                        loss_a = -q_surrogate + (eff_alpha * lp_pi).mean()
                        loss_alpha = -(log_alpha * (lp_pi.detach() + target_ent)).mean()
                else:
                    q_pi = torch.minimum(q1(sb, a_pi), q2(sb, a_pi))
                    loss_a = (eff_alpha * lp_pi - q_pi).mean()
                    loss_alpha = -(log_alpha * (lp_pi.detach() + target_ent)).mean()

                opt_a.zero_grad(set_to_none=True)
                loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                opt_a.step()

                opt_alpha.zero_grad(set_to_none=True)
                loss_alpha.backward()
                opt_alpha.step()

        if env_step % cfg.eval_every == 0:
            ev_ret = evaluate_policy(eval_envs, eval_base_phys, actor, cur_regime, C_cur, eval_seeds, act_scale, device)
            checkpoints.append({
                "step": env_step,
                "phase": 1 if (stationary_g27 or env_step <= cfg.phase_steps) else 2,
                "regime": cur_regime,
                "mean_ret": ev_ret,
            })

    for e in envs + eval_envs:
        e.close()

    p1 = [c["mean_ret"] for c in checkpoints if c["phase"] == 1]
    p2 = [c["mean_ret"] for c in checkpoints if c["phase"] == 2]
    return {
        "arm": arm,
        "stationary_g27": stationary_g27,
        "lr": lr,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "p1_auc": round(float(np.mean(p1)), 2) if p1 else 0.0,
        "p2_shift_auc": round(float(np.mean(p2)), 2) if p2 else 0.0,
        "p2_final_ret": round(float(p2[-1]), 2) if p2 else (round(float(p1[-1]), 2) if p1 else 0.0),
        "dead_std_p2": round(float(np.mean(diag_dead_std_p2)), 3) if diag_dead_std_p2 else None,
        "healthy_std_p2": round(float(np.mean(diag_healthy_std_p2)), 3) if diag_healthy_std_p2 else None,
        "pullback_diag": last_diag,
        "checkpoints": checkpoints,
    }


def main() -> None:
    cfg = ProbeConfig()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=cfg.probe_seeds[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [80_000 + k for k in range(cfg.eval_episodes)]
    assert len(set(eval_seeds)) == cfg.eval_episodes
    assert set(cfg.probe_seeds).isdisjoint(set(cfg.tier1_holdout_seeds)), "G5 probe/holdout overlap!"

    # 10s Hard Pre-flight Assertions via tier1_harness (t=0 zero leakage + 5-key arm parity)
    probe_env = gym.make(cfg.task_name)
    s_dim = int(probe_env.observation_space.shape[0])
    a_dim = int(probe_env.action_space.shape[0])
    bp = snapshot_base_physics(probe_env.unwrapped.model)
    apply_physics_regime(probe_env.unwrapped.model, bp, "normal")
    o_norm, _ = probe_env.reset(seed=99999)
    apply_physics_regime(probe_env.unwrapped.model, bp, "shifted")
    o_shft, _ = probe_env.reset(seed=99999)
    probe_env.close()
    t0_chk = tier1_harness.assert_zero_t0_leakage({"normal": o_norm, "shifted": o_shft}, atol=1e-6)

    stage0a_arms = ["Oracle_KnownC_Inv", "SlidingWindow_LN_SAC", "AES_ScalarEntropy_ICML26", "Diag_Pullback_Veto1"]
    stage0b_arms = ["Ours_Pullback_LM_Only", "Ours_Pullback_Full"]
    all_arms = stage0a_arms + stage0b_arms
    parity_chk = tier1_harness.assert_arm_parity({
        a: {"action_dim": a_dim, "obs_dim": s_dim, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20.0}
        for a in all_arms
    })
    print(f"[NV3-06 STAGE-0 PROBE] GPU={fp32_info['gpu_name']} | t0_leak={t0_chk['max_abs_diff']:.1e} | parity={len(parity_chk['arms_checked'])}/6", flush=True)

    # Step 0: Fast 3-LR sweep on SlidingWindow_LN_SAC (21k steps, ~90s each)
    lr_sweep = []
    for lr in cfg.lr_candidates:
        r = train_arm("SlidingWindow_LN_SAC", lr, cfg.probe_seeds[0], cfg.lr_sweep_steps, cfg, eval_seeds, device, stationary_g27=True)
        lr_sweep.append({"lr": lr, "p1_auc": r["p1_auc"], "elapsed_s": r["elapsed_s"]})
        print(f"  [3-LR Sweep] lr={lr:.0e} p1_auc={r['p1_auc']} ({r['elapsed_s']}s)", flush=True)
    best_lr = max(lr_sweep, key=lambda x: x["p1_auc"])["lr"]
    print(f"  [LR-Locked] best_lr={best_lr:.0e}", flush=True)

    total_steps = 2 * cfg.phase_steps
    seed = cfg.probe_seeds[0]
    results: dict[str, Any] = {
        "idea_id": "NV3-06",
        "short_name": "PULLBACK-SAC",
        "gpu_name": fp32_info["gpu_name"],
        "config": asdict(cfg),
        "t0_leakage_check": t0_chk,
        "arm_parity_check": parity_chk,
        "lr_sweep": lr_sweep,
        "best_lr": best_lr,
        "stage0a": {},
        "stage0b": {},
        "g27_stationary": {},
    }

    print("\n=== STAGE-0a: 3D Strong-Baseline Headroom Probe (Coupled-Degraded Ant-v5) ===", flush=True)
    for arm in stage0a_arms:
        r = train_arm(arm, best_lr, seed, total_steps, cfg, eval_seeds, device)
        results["stage0a"][arm] = r
        print(
            f"  [S0a] {arm:24s} | P1={r['p1_auc']:6.1f} | P2_Shift={r['p2_shift_auc']:6.1f} (final={r['p2_final_ret']:6.1f}) "
            f"| std(dead/ok)={r['dead_std_p2']}/{r['healthy_std_p2']} | diag={r['pullback_diag']} ({r['elapsed_s']}s)",
            flush=True,
        )

    oracle_p2 = results["stage0a"]["Oracle_KnownC_Inv"]["p2_shift_auc"]
    best_base_arm = max(stage0a_arms[1:], key=lambda a: results["stage0a"][a]["p2_shift_auc"])
    best_base_p2 = results["stage0a"][best_base_arm]["p2_shift_auc"]
    # Normalize continuous returns to [0, 1] by oracle_p2 for standardized tier1_harness Gate-0 receipt
    denom = max(abs(oracle_p2), 1.0)
    gate0 = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=min(1.0, max(0.0, oracle_p2 / denom)),
        baseline_srs={a: min(1.0, max(0.0, results["stage0a"][a]["p2_shift_auc"] / denom)) for a in stage0a_arms[1:]},
        probe_seeds=list(cfg.probe_seeds),
        tier1_holdout_seeds=list(cfg.tier1_holdout_seeds),
        out_json_path="results/gate0_probe_receipt.json",
    )
    results["gate0_receipt"] = gate0
    print(f"  >>> [GATE-0a] Oracle={oracle_p2:.1f} vs BestBase({best_base_arm})={best_base_p2:.1f} | passed={gate0.get('passed')}", flush=True)

    print("\n=== STAGE-0b: Ours Pullback-LM & Water-Filling Pushforward Entropy Probe ===", flush=True)
    for arm in stage0b_arms:
        r = train_arm(arm, best_lr, seed, total_steps, cfg, eval_seeds, device)
        results["stage0b"][arm] = r
        rel_pct = 100.0 * (r["p2_shift_auc"] - best_base_p2) / max(abs(best_base_p2), 1.0)
        print(
            f"  [S0b] {arm:24s} | P1={r['p1_auc']:6.1f} | P2_Shift={r['p2_shift_auc']:6.1f} ({rel_pct:+.1f}% vs {best_base_arm}) "
            f"| std(dead/ok)={r['dead_std_p2']}/{r['healthy_std_p2']} | diag={r['pullback_diag']} ({r['elapsed_s']}s)",
            flush=True,
        )

    # G27 Stationary Zero-Shift Check (35k steps, ~2.5m each)
    print("\n=== G27 STATIONARY ZERO-SHIFT CONTROL ===", flush=True)
    for arm in ("SlidingWindow_LN_SAC", "Ours_Pullback_Full"):
        r = train_arm(arm, best_lr, seed, cfg.phase_steps, cfg, eval_seeds, device, stationary_g27=True)
        results["g27_stationary"][arm] = r
        print(f"  [G27] {arm:24s} | Stationary_AUC={r['p1_auc']:6.1f} (final={r['p2_final_ret']:6.1f}) ({r['elapsed_s']}s)", flush=True)

    tier1_harness.atomic_write_json_no_bom(cfg.out_json, results)
    print(f"\n[NV3-06 STAGE-0 DONE] saved={cfg.out_json}", flush=True)


if __name__ == "__main__":
    main()
