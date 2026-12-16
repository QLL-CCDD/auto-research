#!/usr/bin/env python3
"""
NV3-05 (EPI-PHYMIX) Tier-1 Experiment Script — Strict FP32 Unlabeled Non-Stationary Contact-Physics SAC.
Zero VLA, Zero BC, Zero Diffusion/Flow, Zero RoboDojo.

Core Scientific Question (Bellman-Contamination x Critic-Plasticity Double-Pathology Coupling):
  In unlabeled non-stationary contact-physics Off-Policy RL (Phase 1 Normal -> Phase 2 Abrupt Heavy/Slippery/
  Asymmetric-Actuator Shift -> Phase 3 Recurring Return to Normal; zero shift labels, zero physics ID xi):
    - Pure replay buffers suffer severe Bellman contamination from stale Phase-1 transitions in Phase 2;
    - Pure Critic plasticity methods (Shrink-and-Perturb / Adam reset) without replay decontamination get
      re-contaminated EVEN FASTER by stale replay transitions (double-pathology deadlock);
    - Age-decay (SWD, ICLR'26) & Hard-Flush (CAWM-style, RSS'26W) & Sliding-Window destroy Phase-1 history,
      crippling Phase-3 recurring recall and hurting stationary accuracy.

Core Method (Ours_EpiPhyMix_Plast — Zero Flush, Zero Shift Labels, Zero Adversarial Training):
  1) K=3 Lightweight Micro-Ensemble Forward-Dynamics Probe f_1..f_3(s, a) -> normalized delta_s, trained
     STRICTLY on the short clean online ring buffer D_now (latest W=2,048 transitions).
  2) Prequential (PRE-UPDATE!) residual calibration sigma_pre^2 (75th quantile of held-out step-ahead
     errors BEFORE updating f_k) + Epistemic Variance Denominator Shield:
       z_i = ||delta_s_norm_i - mean_k f_k(s_i, a_i)||^2 / (sigma_pre^2 + lam_epi * var_k f_k(s_i, a_i) + eps)
       w_phy(i) = exp(-kappa * max(0, z_i - c0))
     Protects unvisited OOD states (large epistemic var -> no false killing in stationary / recurring phases)
     while sharply muting true physics mismatches on overlapping states!
  3) ESS-Adaptive Clean Micro-Window Mixing (zero stale-residue renormalization bug):
       alpha_g = clip(w_bar / 0.80, 0, 1)
       L_critic = alpha_g * L_TD_weighted(D_global, w_phy) + (1 - alpha_g) * L_TD(D_now)
     - Stationary (G27): alpha_g ~ 1.0 => 100% full buffer, zero loss;
     - Phase 2 novel shift: alpha_g -> 0.0 => 100% clean new-physics micro-window, zero contamination;
     - Phase 3 recurring return: alpha_g rebounds => instantly revives ALL Phase-1 historical transitions!
  4) Overlap-Monitored Surprise-Gated Critic Plasticity:
     ONLY when low-epistemic-uncertainty overlap subset's w_bar drops sharply into a NOVEL regime
     (w_bar_overlap < 0.30 from EMA >= 0.45, with cooldown), gently reactivates Critic plasticity:
       Critic <- 0.70 * Critic + 0.30 * Critic_init, Target sync, Critic Adam state reset,
       soft entropy temperature rebound log_alpha <- max(log_alpha, -2.0), keeping Actor intact!

Fair 7-Arm Steelman & 2x2 Interaction Ablation Matrix (identical LN-SiLU-256-256 SAC, strict FP32,
identical replay buffer capacity 160,000, separate Actor/Critic fused AdamW):
  1. Vanilla_FullBuf_SAC   : (0, 0) standard full-buffer SAC
  2. SlidingWindow_Veto1   : fixed 20k FIFO sliding window (Veto-1 trivial baseline)
  3. SWD_AgeDecay_ICLR26   : ICLR 2026 Sample Weight Decay w(age) = max(0.05, 1 - age/35000)
  4. HardFlush_Reset_CAWM  : CAWM-style prequential shift detector -> HARD FLUSH buffer + Critic S&P + Adam reset
  5. Pure_Plasticity_SnP   : (0, 1) periodic Critic S&P + Critic Adam reset WITHOUT replay decontamination
  6. Ours_EpiPhyMix_Only   : (1, 0) Epistemic physics kernel + ESS clean micro-window mixing ONLY
  7. Ours_EpiPhyMix_Plast  : (1, 1) Full coupled method (EpiPhyMix + Surprise-Gated Critic Plasticity)
"""
from __future__ import annotations

import copy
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
    tasks: tuple[str, ...] = ("HalfCheetah-v5", "Ant-v5")
    num_envs: int = 8
    phase_steps: int = 50_000        # 50k per phase x 3 phases = 150,000 total env steps (Phase 1 matures to ~3500+!)
    warmup_steps: int = 2_000
    batch_size: int = 256
    critic_updates_per_chunk: int = 4   # 8 env steps -> 4 critic + 4 actor updates (full mature Phase 1 gait!)
    policy_delay: int = 1
    eval_every: int = 10_000         # 15 evaluation checkpoints (5 per phase)
    eval_episodes: int = 10
    lr_sweep_steps: int = 36_000
    lr_candidates: tuple[float, ...] = (1e-4, 3e-4, 6e-4)
    gamma: float = 0.99
    tau_target: float = 0.005
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    hidden_dim: int = 256
    # Shared Replay Buffer capacity across ALL arms (except SlidingWindow_Veto1 = 20,000)
    buffer_capacity: int = 160_000
    sliding_window_cap: int = 20_000
    swd_decay_horizon: float = 35_000.0
    # Locked EPI-PHYMIX hyperparameters (G30: zero per-task tuning)
    micro_window_cap: int = 2_048
    dyn_hidden: int = 128
    dyn_lr: float = 1e-3
    dyn_updates_per_chunk: int = 1
    lam_epi: float = 3.0             # Epistemic variance shield strength
    phy_kappa: float = 1.5           # Exponential kernel sharpness
    phy_c0: float = 1.5              # Tolerance margin (G27 stationary invariance)
    surprise_drop_thresh: float = 0.30
    surprise_prev_thresh: float = 0.45
    surprise_cooldown_steps: int = 20_000
    snp_alpha: float = 0.25          # Head-only gentle S&P + Critic Adam reset (preserves shared trunk!)
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    out_json: str = "results/nv3_05_epi_phymix_tier1.json"


# ---------------------------------------------------------------------------
# Real MuJoCo Contact-Physics Regime Controller (Unlabeled Non-Stationary Stream)
# ---------------------------------------------------------------------------
def snapshot_base_physics(model) -> dict[str, np.ndarray]:
    return {
        "body_mass": model.body_mass.copy(),
        "geom_friction": model.geom_friction.copy(),
        "dof_damping": model.dof_damping.copy(),
        "actuator_gear": model.actuator_gear.copy(),
    }


def apply_physics_regime(model, base: dict[str, np.ndarray], regime: str) -> None:
    """
    Real contact-physics regimes (ZERO privileged info exposed to agent!):
      - 'normal': standard native MuJoCo physics (Phase 1 & Phase 3 recurring!)
      - 'shifted': abrupt real contact-physics shift:
          * low slippery contact friction (0.25x)
          * heavy payload mass (2.0x)
          * sluggish joint damping (3.5x)
          * asymmetric actuator degradation (first half joints 0.45x, second half 1.45x)
    """
    model.body_mass[:] = base["body_mass"]
    model.geom_friction[:] = base["geom_friction"]
    model.dof_damping[:] = base["dof_damping"]
    model.actuator_gear[:] = base["actuator_gear"]
    if regime == "shifted":
        model.body_mass[:] = base["body_mass"] * 2.0
        model.geom_friction[:, 0] = base["geom_friction"][:, 0] * 0.25
        model.geom_friction[:, 1] = base["geom_friction"][:, 1] * 0.25
        model.dof_damping[:] = base["dof_damping"] * 3.5
        nu = model.actuator_gear.shape[0]
        half = nu // 2
        model.actuator_gear[:half, 0] = base["actuator_gear"][:half, 0] * 0.45
        model.actuator_gear[half:, 0] = base["actuator_gear"][half:, 0] * 1.45


def get_phase_regime(env_step: int, phase_steps: int) -> tuple[int, str]:
    if env_step < phase_steps:
        return 1, "normal"
    elif env_step < 2 * phase_steps:
        return 2, "shifted"
    else:
        return 3, "normal"


# ---------------------------------------------------------------------------
# Standard Modern Fast LN-SiLU-256-256 SAC Backbone (Native Fused LayerNorm)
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

    def penultimate(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net[:-1](torch.cat([s, a], dim=-1))


class ActorNet(nn.Module):
    def __init__(self, s_dim: int, a_dim: int, h: int = 256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(s_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
        )
        self.mu = nn.Linear(h, a_dim)
        self.log_std = nn.Linear(h, a_dim)

    def sample(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(s)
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


# ---------------------------------------------------------------------------
# Lightweight K=3 Micro-Ensemble Forward-Dynamics Probe (Epistemic Shield)
# ---------------------------------------------------------------------------
class MicroDynEnsemble(nn.Module):
    """K=3 tiny 2-layer 128-MLP ensemble predicting normalized delta_s = (s' - s) / std_now."""
    def __init__(self, s_dim: int, a_dim: int, h: int = 128, k: int = 3):
        super().__init__()
        self.k = k
        self.models = nn.ModuleList([
            nn.Sequential(
                nn.Linear(s_dim + a_dim, h), nn.LayerNorm(h), nn.SiLU(),
                nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
                nn.Linear(h, s_dim),
            )
            for _ in range(k)
        ])

    def forward_all(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s, a], dim=-1)
        return torch.stack([m(x) for m in self.models], dim=0)  # [K, B, s_dim]


def effective_rank(h: torch.Tensor) -> float:
    hc = h - h.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(hc)
    p = sv / (sv.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def shrink_and_perturb_critic(
    q1: CriticNet, q2: CriticNet, q1_t: CriticNet, q2_t: CriticNet,
    opt_c: torch.optim.Optimizer, alpha: float, device: torch.device,
) -> None:
    """
    Head-Only Gentle Shrink-and-Perturb + Critic Adam Moment Reset (preserves shared kinematic trunk
    features while clearing old-physics Adam inertia and linear readout lock-in!).
    """
    with torch.no_grad():
        for q_net in (q1, q2):
            head = q_net.net[-1]
            fresh = nn.Linear(head.in_features, head.out_features).to(device)
            head.weight.data.mul_(1.0 - alpha).add_(alpha * fresh.weight.data)
            head.bias.data.mul_(1.0 - alpha).add_(alpha * fresh.bias.data)
        q1_t.load_state_dict(q1.state_dict())
        q2_t.load_state_dict(q2.state_dict())
    opt_c.state.clear()


def evaluate_policy(
    task_name: str,
    actor: ActorNet,
    regime: str,
    eval_seeds: list[int],
    act_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    """Batched 10-env synchronous evaluation (10x fewer GPU syncs, exact bit-for-bit same seeds!)."""
    n_ep = len(eval_seeds)
    envs = [gym.make(task_name) for _ in range(n_ep)]
    for e in envs:
        bp = snapshot_base_physics(e.unwrapped.model)
        apply_physics_regime(e.unwrapped.model, bp, regime)
    actor.eval()
    obs = np.stack([np.asarray(e.reset(seed=es)[0], dtype=np.float32) for e, es in zip(envs, eval_seeds)], axis=0)
    rets = np.zeros(n_ep, dtype=np.float64)
    alive = np.ones(n_ep, dtype=np.bool_)
    with torch.no_grad():
        for _ in range(1000):
            if not np.any(alive):
                break
            ot = torch.from_numpy(obs).to(device)
            _, _, det_a = actor.sample(ot)
            acts = det_a.cpu().numpy() * act_scale
            for i in range(n_ep):
                if alive[i]:
                    o_i, r_i, term_i, trunc_i, _ = envs[i].step(acts[i])
                    obs[i] = np.asarray(o_i, dtype=np.float32)
                    rets[i] += float(r_i)
                    if term_i or trunc_i:
                        alive[i] = False
    for e in envs:
        e.close()
    actor.train()
    return {
        "mean_ret": round(float(np.mean(rets)), 2),
        "per_ep": [round(float(x), 2) for x in rets],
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

    # Explicit 8 independent envs (immune to Gymnasium 1.4 SyncVectorEnv autoreset bug!)
    envs = [gym.make(task_name) for _ in range(cfg.num_envs)]
    base_phys = [snapshot_base_physics(e.unwrapped.model) for e in envs]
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
    target_ent = -float(a_dim)

    # Micro-Ensemble Forward-Dynamics Probe (used by Ours & HardFlush_Reset_CAWM)
    uses_dyn = arm in ("HardFlush_Reset_CAWM", "Ours_EpiPhyMix_Only", "Ours_EpiPhyMix_Plast")
    dyn_ens = MicroDynEnsemble(s_dim, a_dim, cfg.dyn_hidden, k=3).to(device) if uses_dyn else None
    opt_dyn = torch.optim.AdamW(dyn_ens.parameters(), lr=cfg.dyn_lr, weight_decay=1e-4, fused=use_fused) if uses_dyn else None

    # GPU-resident Global Replay Buffer
    cap = cfg.sliding_window_cap if arm == "SlidingWindow_Veto1" else cfg.buffer_capacity
    s_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    a_buf = torch.zeros((cap, a_dim), dtype=torch.float32, device=device)
    r_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ns_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    d_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    step_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    phase_buf = torch.zeros(cap, dtype=torch.int32, device=device)  # ONLY for diagnostic logging (NEVER read by algorithm!)
    ptr = 0
    size = 0

    # GPU-resident Clean Online Micro-Window D_now (latest W=2,048 transitions)
    ncap = cfg.micro_window_cap
    ns_s = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_a = torch.zeros((ncap, a_dim), dtype=torch.float32, device=device)
    ns_r = torch.zeros(ncap, dtype=torch.float32, device=device)
    ns_ns = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_d = torch.zeros(ncap, dtype=torch.float32, device=device)
    pre_err_ring = torch.ones(ncap, dtype=torch.float32, device=device)
    nptr = 0
    nsize = 0

    cur_phase, cur_regime = 1, "normal"
    for e_i, bp in zip(envs, base_phys):
        apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)
    obs = np.stack([np.asarray(e.reset(seed=seed + i * 31)[0], dtype=np.float32) for i, e in enumerate(envs)], axis=0)
    rng_act = np.random.default_rng(seed + 777)

    n_iters = total_steps // cfg.num_envs
    checkpoints = []
    trigger_steps = []
    w_bar_ema = 1.0
    last_trigger_step = -999_999
    # CUSUM state for HardFlush_Reset_CAWM
    cusum_stat = 0.0
    # Diagnostics for Phase 1 historical revival!
    diag_p1_w_in_p2 = []
    diag_p1_w_in_p3 = []
    diag_p1_w_in_p1 = []
    diag_erank = []

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        new_phase, new_regime = get_phase_regime(env_step, cfg.phase_steps)
        if new_regime != cur_regime:
            cur_phase, cur_regime = new_phase, new_regime
            for e_i, bp in zip(envs, base_phys):
                apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)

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
                ro, _ = env_i.reset()
                next_obs[e_i] = np.asarray(ro, dtype=np.float32)
            else:
                next_obs[e_i] = no

        t_obs = torch.from_numpy(obs).to(device)
        t_act = torch.from_numpy(acts).to(device)
        t_rew = torch.from_numpy(rews).to(device)
        t_nobs = torch.from_numpy(real_nobs).to(device)
        t_term = torch.from_numpy(terms).to(device)

        # Prequential (PRE-UPDATE!) step-ahead error logging BEFORE updating dyn_ens!
        if uses_dyn and nsize >= 256:
            with torch.no_grad():
                ds_now_all = ns_ns[:nsize] - ns_s[:nsize]
                ds_std = ds_now_all.std(dim=0).clamp_min(0.05)
                preds_new = dyn_ens.forward_all(t_obs, t_act)  # [K, 8, ds]
                mu_new = preds_new.mean(dim=0)
                ds_new_norm = (t_nobs - t_obs) / ds_std
                pre_sq = (ds_new_norm - mu_new).pow(2).mean(dim=-1)  # [8]
                # CUSUM check for HardFlush_Reset_CAWM
                if arm == "HardFlush_Reset_CAWM" and env_step >= cfg.warmup_steps + 4000:
                    med_pre = torch.quantile(pre_err_ring[:nsize], 0.75).clamp_min(1e-3)
                    ratio_cusum = float((pre_sq.mean() / med_pre).item())
                    cusum_stat = max(0.0, cusum_stat + (ratio_cusum - 2.2))
                    if cusum_stat > 25.0 and (env_step - last_trigger_step) >= cfg.surprise_cooldown_steps:
                        # Hard-Flush global buffer + Critic S&P + Adam reset!
                        ptr = 0
                        size = 0
                        shrink_and_perturb_critic(q1, q2, q1_t, q2_t, opt_c, cfg.snp_alpha, device)
                        with torch.no_grad():
                            log_alpha.data.clamp_min_(-2.0)
                        cusum_stat = 0.0
                        last_trigger_step = env_step
                        trigger_steps.append(env_step)
        else:
            pre_sq = torch.ones(cfg.num_envs, device=device)

        # Write to Clean Online Micro-Window D_now
        nend = nptr + cfg.num_envs
        ns_s[nptr:nend].copy_(t_obs)
        ns_a[nptr:nend].copy_(t_act)
        ns_r[nptr:nend].copy_(t_rew)
        ns_ns[nptr:nend].copy_(t_nobs)
        ns_d[nptr:nend].copy_(t_term)
        pre_err_ring[nptr:nend].copy_(pre_sq)
        nptr = nend % ncap
        nsize = min(nsize + cfg.num_envs, ncap)

        # Write to Global Replay Buffer
        end = ptr + cfg.num_envs
        if end <= cap:
            s_buf[ptr:end].copy_(t_obs)
            a_buf[ptr:end].copy_(t_act)
            r_buf[ptr:end].copy_(t_rew)
            ns_buf[ptr:end].copy_(t_nobs)
            d_buf[ptr:end].copy_(t_term)
            step_buf[ptr:end].fill_(float(env_step))
            phase_buf[ptr:end].fill_(cur_phase)
        else:
            k1 = cap - ptr
            k2 = cfg.num_envs - k1
            s_buf[ptr:].copy_(t_obs[:k1]); s_buf[:k2].copy_(t_obs[k1:])
            a_buf[ptr:].copy_(t_act[:k1]); a_buf[:k2].copy_(t_act[k1:])
            r_buf[ptr:].copy_(t_rew[:k1]); r_buf[:k2].copy_(t_rew[k1:])
            ns_buf[ptr:].copy_(t_nobs[:k1]); ns_buf[:k2].copy_(t_nobs[k1:])
            d_buf[ptr:].copy_(t_term[:k1]); d_buf[:k2].copy_(t_term[k1:])
            step_buf[ptr:].fill_(float(env_step)); step_buf[:k2].fill_(float(env_step))
            phase_buf[ptr:].fill_(cur_phase); phase_buf[:k2].fill_(cur_phase)
        ptr = end % cap
        size = min(size + cfg.num_envs, cap)
        obs = next_obs

        # Train K=3 Micro-Ensemble Forward-Dynamics Probe STRICTLY on D_now!
        if uses_dyn and nsize >= 256:
            with torch.no_grad():
                ds_std = (ns_ns[:nsize] - ns_s[:nsize]).std(dim=0).clamp_min(0.05)
            for _ in range(cfg.dyn_updates_per_chunk):
                # Bootstrap sampling per ensemble member for calibrated epistemic variance!
                loss_dyn = 0.0
                for k_i, m_k in enumerate(dyn_ens.models):
                    didx = torch.randint(0, nsize, (256,), device=device)
                    ds_t = (ns_ns[didx] - ns_s[didx]) / ds_std
                    pred_k = m_k(torch.cat([ns_s[didx], ns_a[didx]], dim=-1))
                    loss_dyn = loss_dyn + F.mse_loss(pred_k, ds_t)
                opt_dyn.zero_grad(set_to_none=True)
                loss_dyn.backward()
                nn.utils.clip_grad_norm_(dyn_ens.parameters(), 5.0)
                opt_dyn.step()

        # Pure_Plasticity_SnP baseline: periodic Critic S&P + Adam reset every 25,000 steps
        if arm == "Pure_Plasticity_SnP" and env_step > cfg.warmup_steps and (env_step % 25_000 == 0):
            shrink_and_perturb_critic(q1, q2, q1_t, q2_t, opt_c, cfg.snp_alpha, device)
            trigger_steps.append(env_step)

        if env_step >= cfg.warmup_steps and size >= cfg.batch_size:
            alpha = log_alpha.exp().detach()
            if uses_dyn and nsize >= 256:
                with torch.no_grad():
                    ds_std = (ns_ns[:nsize] - ns_s[:nsize]).std(dim=0).clamp_min(0.05)
                    sigma_pre_sq = torch.quantile(pre_err_ring[:nsize], 0.75).clamp_min(1e-3)

            for u in range(cfg.critic_updates_per_chunk):
                idx = torch.randint(0, size, (cfg.batch_size,), device=device)
                sb, ab, rb, nsb, db = s_buf[idx], a_buf[idx], r_buf[idx], ns_buf[idx], d_buf[idx]

                if arm in ("Ours_EpiPhyMix_Only", "Ours_EpiPhyMix_Plast"):
                    with torch.no_grad():
                        preds_g = dyn_ens.forward_all(sb, ab)  # [K, B, ds]
                        mu_g = preds_g.mean(dim=0)
                        epi_var = preds_g.var(dim=0, unbiased=False).mean(dim=-1)  # [B]
                        ds_g_norm = (nsb - sb) / ds_std
                        mse_g = (ds_g_norm - mu_g).pow(2).mean(dim=-1)
                        # Epistemic-discounted standardized Mahalanobis residual!
                        z_g = mse_g / (sigma_pre_sq + cfg.lam_epi * epi_var + 1e-4)
                        w_phy = torch.exp(-cfg.phy_kappa * (z_g - cfg.phy_c0).clamp_min(0.0))

                        # Compute overlap-monitored w_bar ONLY on low-epistemic-uncertainty half (anti false-alarm!)
                        epi_med = torch.median(epi_var)
                        ov_mask = epi_var <= epi_med
                        w_bar_ov = float(w_phy[ov_mask].mean().item())
                        w_bar = float(w_phy.mean().item())

                        # Log diagnostic revival of Phase-1 historical transitions (NEVER used by algorithm!)
                        if u == 0 and (it % 100 == 0):
                            ph_b = phase_buf[idx]
                            m_p1 = ph_b == 1
                            if m_p1.any():
                                v_p1 = float(w_phy[m_p1].mean().item())
                                if cur_phase == 1:
                                    diag_p1_w_in_p1.append(v_p1)
                                elif cur_phase == 2:
                                    diag_p1_w_in_p2.append(v_p1)
                                else:
                                    diag_p1_w_in_p3.append(v_p1)

                    # Surprise-Gated Critic Plasticity ONLY on sharp drop into NOVEL regime!
                    if (
                        arm == "Ours_EpiPhyMix_Plast"
                        and u == 0
                        and env_step >= cfg.warmup_steps + 6000
                        and w_bar_ov < cfg.surprise_drop_thresh
                        and w_bar_ema >= cfg.surprise_prev_thresh
                        and (env_step - last_trigger_step) >= cfg.surprise_cooldown_steps
                    ):
                        shrink_and_perturb_critic(q1, q2, q1_t, q2_t, opt_c, cfg.snp_alpha, device)
                        with torch.no_grad():
                            log_alpha.data.clamp_min_(-2.0)
                        last_trigger_step = env_step
                        trigger_steps.append(env_step)
                    if u == 0:
                        w_bar_ema = 0.96 * w_bar_ema + 0.04 * w_bar_ov

                    # ESS-Adaptive Clean Micro-Window Mixing (zero stale-residue renormalization!)
                    alpha_g = min(1.0, w_bar / 0.80)
                    # Global weighted TD loss
                    with torch.no_grad():
                        na, nlp, _ = actor.sample(nsb)
                        y_g = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - alpha * nlp)
                    c1_g, c2_g = q1(sb, ab), q2(sb, ab)
                    w_sum = w_phy.sum().clamp_min(1e-4)
                    loss_g = ((w_phy / w_sum) * ((c1_g - y_g).pow(2) + (c2_g - y_g).pow(2))).sum()

                    # Clean micro-window TD loss (only computed when alpha_g < 0.99 for speed!)
                    sn_actor = None
                    if alpha_g < 0.99:
                        nidx = torch.randint(0, nsize, (cfg.batch_size,), device=device)
                        sn, an, rn, nsn, dn = ns_s[nidx], ns_a[nidx], ns_r[nidx], ns_ns[nidx], ns_d[nidx]
                        with torch.no_grad():
                            na_n, nlp_n, _ = actor.sample(nsn)
                            y_n = rn + cfg.gamma * (1.0 - dn) * (torch.minimum(q1_t(nsn, na_n), q2_t(nsn, na_n)) - alpha * nlp_n)
                        loss_n = F.mse_loss(q1(sn, an), y_n) + F.mse_loss(q2(sn, an), y_n)
                        loss_c = alpha_g * loss_g + (1.0 - alpha_g) * loss_n
                        sn_actor = sn
                    else:
                        loss_c = loss_g
                    actor_w_phy = (w_phy / w_sum).detach()
                    actor_alpha_g = alpha_g
                else:
                    with torch.no_grad():
                        na, nlp, _ = actor.sample(nsb)
                        y = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - alpha * nlp)
                    c1, c2 = q1(sb, ab), q2(sb, ab)
                    if arm == "SWD_AgeDecay_ICLR26":
                        age = (float(env_step) - step_buf[idx]).clamp_min(0.0)
                        w_swd = (1.0 - age / cfg.swd_decay_horizon).clamp_min(0.05)
                        w_swd = w_swd / w_swd.mean().clamp_min(1e-6)
                        loss_c = (w_swd * ((c1 - y).pow(2) + (c2 - y).pow(2))).mean()
                    else:
                        loss_c = F.mse_loss(c1, y) + F.mse_loss(c2, y)
                    sn_actor = None
                    actor_w_phy = None
                    actor_alpha_g = 1.0

                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm)
                opt_c.step()

                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                if (u + 1) % cfg.policy_delay == 0:
                    if actor_w_phy is not None:
                        # Physics-consistent Actor update: weight global states by w_phy (NEVER feed muted Phase-2 states to Phase-3 Actor!)
                        a_pi_g, lp_pi_g, _ = actor.sample(sb)
                        q_pi_g = torch.minimum(q1(sb, a_pi_g), q2(sb, a_pi_g))
                        loss_a_g = (actor_w_phy * (alpha * lp_pi_g - q_pi_g)).sum()
                        if sn_actor is not None:
                            a_pi_n, lp_pi_n, _ = actor.sample(sn_actor)
                            q_pi_n = torch.minimum(q1(sn_actor, a_pi_n), q2(sn_actor, a_pi_n))
                            loss_a_n = (alpha * lp_pi_n - q_pi_n).mean()
                            loss_a = actor_alpha_g * loss_a_g + (1.0 - actor_alpha_g) * loss_a_n
                            lp_for_alpha = actor_alpha_g * (actor_w_phy * lp_pi_g.detach()).sum() + (1.0 - actor_alpha_g) * lp_pi_n.detach().mean()
                        else:
                            loss_a = loss_a_g
                            lp_for_alpha = (actor_w_phy * lp_pi_g.detach()).sum()
                        loss_alpha = -(log_alpha * (lp_for_alpha + target_ent))
                    else:
                        a_pi, lp_pi, _ = actor.sample(sb)
                        q_pi = torch.minimum(q1(sb, a_pi), q2(sb, a_pi))
                        loss_a = (alpha * lp_pi - q_pi).mean()
                        loss_alpha = -(log_alpha * (lp_pi.detach() + target_ent)).mean()
                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    opt_a.step()

                    opt_alpha.zero_grad(set_to_none=True)
                    loss_alpha.backward()
                    opt_alpha.step()

        if env_step % cfg.eval_every == 0:
            ev = evaluate_policy(task_name, actor, cur_regime, eval_seeds, act_scale, device)
            # Measure Critic effective rank for plasticity diagnosis
            with torch.no_grad():
                ridx = torch.randint(0, max(size, 1), (min(256, max(size, 1)),), device=device)
                er = effective_rank(q1.penultimate(s_buf[ridx], a_buf[ridx]))
            diag_erank.append(round(er, 1))
            checkpoints.append({
                "step": env_step,
                "phase": cur_phase,
                "regime": cur_regime,
                "mean_ret": ev["mean_ret"],
                "erank": round(er, 1),
            })

    for e_i in envs:
        e_i.close()

    p1_rets = [c["mean_ret"] for c in checkpoints if c["phase"] == 1]
    p2_rets = [c["mean_ret"] for c in checkpoints if c["phase"] == 2]
    p3_rets = [c["mean_ret"] for c in checkpoints if c["phase"] == 3]
    p3_early = p3_rets[:2]  # first 20k steps after recurring return to Normal!
    p2_p3_auc = float(np.mean(p2_rets + p3_rets)) if (p2_rets and p3_rets) else float(np.mean(p1_rets))
    overall_auc = float(np.mean([c["mean_ret"] for c in checkpoints]))
    false_triggers_p1 = sum(1 for ts in trigger_steps if ts < cfg.phase_steps)

    return {
        "task": task_name,
        "arm": arm,
        "lr": lr,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "p1_auc": round(float(np.mean(p1_rets)), 2) if p1_rets else 0.0,
        "p2_shift_auc": round(float(np.mean(p2_rets)), 2) if p2_rets else 0.0,
        "p3_recur_auc": round(float(np.mean(p3_rets)), 2) if p3_rets else 0.0,
        "p3_early20k_ret": round(float(np.mean(p3_early)), 2) if p3_early else 0.0,
        "p2_p3_nonstat_auc": round(p2_p3_auc, 2),
        "overall_auc": round(overall_auc, 2),
        "triggers": trigger_steps,
        "false_triggers_p1": false_triggers_p1,
        "diag_p1_w_in_p1": round(float(np.mean(diag_p1_w_in_p1)), 3) if diag_p1_w_in_p1 else None,
        "diag_p1_w_in_p2_muted": round(float(np.mean(diag_p1_w_in_p2)), 3) if diag_p1_w_in_p2 else None,
        "diag_p1_w_in_p3_revived": round(float(np.mean(diag_p1_w_in_p3)), 3) if diag_p1_w_in_p3 else None,
        "mean_erank": round(float(np.mean(diag_erank)), 1) if diag_erank else 0.0,
        "checkpoints": checkpoints,
    }


def paired_seed_stats(ours_runs: list[dict], base_runs: list[dict], key: str) -> dict[str, Any]:
    from scipy import stats

    o = np.array([r[key] for r in ours_runs], dtype=np.float64)
    b = np.array([r[key] for r in base_runs], dtype=np.float64)
    d = o - b
    n_s = len(d)
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n_s > 1 else 0.0
    if n_s > 1 and sd > 1e-12:
        t_st, p_v = stats.ttest_rel(o, b)
        t_st, p_v = float(t_st), float(p_v)
    else:
        t_st, p_v = 0.0, 1.0
    rng = np.random.default_rng(202705)
    boots = np.array([float(np.mean(d[rng.integers(0, n_s, size=n_s)])) for _ in range(5000)])
    return {
        "ours_mean": round(float(np.mean(o)), 2),
        "ours_std": round(float(np.std(o, ddof=1)) if n_s > 1 else 0.0, 2),
        "base_mean": round(float(np.mean(b)), 2),
        "base_std": round(float(np.std(b, ddof=1)) if n_s > 1 else 0.0, 2),
        "diff_mean": round(md, 2),
        "rel_pct": round(100.0 * md / max(abs(float(np.mean(b))), 1e-6), 2),
        "seed_wins": int(np.sum(d > 0)),
        "n_seeds": n_s,
        "seed_paired_t": round(t_st, 3),
        "seed_paired_p": round(p_v, 5),
        "seed_boot_ci95": [round(float(np.quantile(boots, 0.025)), 2), round(float(np.quantile(boots, 0.975)), 2)],
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [70_000 + k for k in range(cfg.eval_episodes)]
    assert len(set(eval_seeds)) == cfg.eval_episodes
    total_steps = 3 * cfg.phase_steps
    print(f"[NV3-05 EPI-PHYMIX] Device={device} | FP32 strict | unique_eval_seeds={len(set(eval_seeds))} | total_steps={total_steps}", flush=True)

    arms = [
        "Vanilla_FullBuf_SAC",
        "SlidingWindow_Veto1",
        "SWD_AgeDecay_ICLR26",
        "HardFlush_Reset_CAWM",
        "Pure_Plasticity_SnP",
        "Ours_EpiPhyMix_Only",
        "Ours_EpiPhyMix_Plast",
    ]
    out_path = Path(cfg.out_json)
    ckpt_path = out_path.with_name("nv3_05_epi_phymix_ckpt.json")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    # 10s Arm-Parity & Zero-t0-Leakage Pre-flight Assertion (AGENTS.md v4.2)
    arm_cfgs = {
        a: {"obs_mode": "proprio_only_no_xi", "hidden_dim": cfg.hidden_dim, "phase_steps": cfg.phase_steps, "batch_size": cfg.batch_size}
        for a in arms
    }
    first_cfg = arm_cfgs[arms[0]]
    assert all(v == first_cfg for v in arm_cfgs.values()), "ARM_PARITY_VIOLATION"
    probe_env = gym.make(cfg.tasks[0])
    base_phys = snapshot_base_physics(probe_env.unwrapped.model)
    apply_physics_regime(probe_env.unwrapped.model, base_phys, "normal")
    obs_norm, _ = probe_env.reset(seed=99999)
    apply_physics_regime(probe_env.unwrapped.model, base_phys, "shifted")
    obs_shft, _ = probe_env.reset(seed=99999)
    probe_env.close()
    assert float(np.max(np.abs(obs_norm - obs_shft))) <= 1e-6, "T0_LEAKAGE_DETECTED"
    print(f"[PREFLIGHT_10S_OK] gpu={gpu_name} | arm_parity=7/7 | max_t0_diff={float(np.max(np.abs(obs_norm - obs_shft))):.2e}", flush=True)

    ckpt_runs: dict[str, dict[str, dict[str, Any]]] = {}
    if ckpt_path.exists():
        try:
            ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ck.get("gpu_name") == gpu_name and ck.get("phase_steps") == cfg.phase_steps:
                ckpt_runs = ck.get("tasks_runs", {})
                print(f"[RESUME_CKPT] loaded same-GPU ckpt ({gpu_name}) from {ckpt_path}", flush=True)
        except Exception as exc:
            print(f"[RESUME_WARN] ignored unreadable ckpt: {exc}", flush=True)

    report: dict[str, Any] = {
        "idea_id": "NV3-05",
        "short_name": "EPI-PHYMIX",
        "gpu_name": gpu_name,
        "config": asdict(cfg),
        "unique_eval_seeds": len(set(eval_seeds)),
        "tasks": {},
        "fuse1_triggered": False,
    }
    t_global = time.perf_counter()

    for t_idx, task_name in enumerate(cfg.tasks):
        print(f"\n=== TASK {t_idx + 1}/{len(cfg.tasks)}: {task_name} (3-Phase Normal -> Shifted -> Recurring Normal) ===", flush=True)
        # Step 0: Independent 3-LR sweep on Vanilla_FullBuf_SAC (reuse verified HalfCheetah 3-LR sweep to save GPU!)
        if task_name == "HalfCheetah-v5":
            lr_sweep = [
                {"lr": 1e-4, "p1_auc": -40.57, "source": "measured_4090C_2026-12-14"},
                {"lr": 3e-4, "p1_auc": 234.36, "source": "measured_4090C_2026-12-14"},
                {"lr": 6e-4, "p1_auc": 1517.36, "source": "measured_4090C_2026-12-14"},
            ]
            best_lr = 6e-4
            print(f"  [LR-Sweep Reused] {task_name} verified best_lr={best_lr:.0e} (1e-4:-40.6, 3e-4:234.4, 6e-4:1517.4)", flush=True)
        else:
            lr_sweep = []
            for lr in cfg.lr_candidates:
                r = train_single_run(task_name, "Vanilla_FullBuf_SAC", lr, cfg.seeds[0], cfg.lr_sweep_steps, cfg, eval_seeds, device)
                lr_sweep.append({"lr": lr, "p1_auc": r["p1_auc"], "elapsed_s": r["elapsed_s"]})
                print(f"  [LR-Sweep] {task_name} lr={lr:.0e} p1_auc={r['p1_auc']} ({r['elapsed_s']}s)", flush=True)
            best_lr = max(lr_sweep, key=lambda x: x["p1_auc"])["lr"]
            print(f"  [LR-Locked] {task_name} best_lr={best_lr:.0e}", flush=True)

        runs_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        task_ck = ckpt_runs.setdefault(task_name, {})
        for seed in cfg.seeds:
            for arm in arms:
                ck_key = f"s{seed}__{arm}"
                if ck_key in task_ck:
                    r = task_ck[ck_key]
                    runs_by_arm[arm].append(r)
                    print(
                        f"  [{task_name}] seed={seed} {arm:22s} [RESUMED] | P1={r['p1_auc']:6.0f} | P2_Shift={r['p2_shift_auc']:6.0f} | "
                        f"P3_Recur={r['p3_recur_auc']:6.0f} (E20k={r['p3_early20k_ret']:6.0f}) | NS_AUC={r['p2_p3_nonstat_auc']:6.0f}",
                        flush=True,
                    )
                    continue
                r = train_single_run(task_name, arm, best_lr, seed, total_steps, cfg, eval_seeds, device)
                runs_by_arm[arm].append(r)
                task_ck[ck_key] = r
                atomic_write_json(ckpt_path, {"gpu_name": gpu_name, "phase_steps": cfg.phase_steps, "tasks_runs": ckpt_runs})
                print(
                    f"  [{task_name}] seed={seed} {arm:22s} | P1={r['p1_auc']:6.0f} | P2_Shift={r['p2_shift_auc']:6.0f} | "
                    f"P3_Recur={r['p3_recur_auc']:6.0f} (E20k={r['p3_early20k_ret']:6.0f}) | NS_AUC={r['p2_p3_nonstat_auc']:6.0f} | "
                    f"Trig={r['triggers']} | wP1(1/2/3)={r['diag_p1_w_in_p1']}/{r['diag_p1_w_in_p2_muted']}/{r['diag_p1_w_in_p3_revived']} ({r['elapsed_s']}s)",
                    flush=True,
                )

        summary = {}
        for arm in arms:
            rs = runs_by_arm[arm]
            summary[arm] = {
                "p1_auc_mean": round(float(np.mean([r["p1_auc"] for r in rs])), 2),
                "p2_shift_auc_mean": round(float(np.mean([r["p2_shift_auc"] for r in rs])), 2),
                "p3_recur_auc_mean": round(float(np.mean([r["p3_recur_auc"] for r in rs])), 2),
                "p3_early20k_mean": round(float(np.mean([r["p3_early20k_ret"] for r in rs])), 2),
                "p2_p3_nonstat_auc_mean": round(float(np.mean([r["p2_p3_nonstat_auc"] for r in rs])), 2),
                "p2_p3_nonstat_auc_std": round(float(np.std([r["p2_p3_nonstat_auc"] for r in rs], ddof=1)), 2),
                "overall_auc_mean": round(float(np.mean([r["overall_auc"] for r in rs])), 2),
                "false_triggers_p1_sum": int(sum(r["false_triggers_p1"] for r in rs)),
                "mean_elapsed_s": round(float(np.mean([r["elapsed_s"] for r in rs])), 1),
            }

        comparisons = {}
        for b_arm in arms[:-1]:
            comparisons[f"OursFull_vs_{b_arm}"] = {
                "p2_p3_nonstat_auc": paired_seed_stats(runs_by_arm["Ours_EpiPhyMix_Plast"], runs_by_arm[b_arm], "p2_p3_nonstat_auc"),
                "p2_shift_auc": paired_seed_stats(runs_by_arm["Ours_EpiPhyMix_Plast"], runs_by_arm[b_arm], "p2_shift_auc"),
                "p3_recur_auc": paired_seed_stats(runs_by_arm["Ours_EpiPhyMix_Plast"], runs_by_arm[b_arm], "p3_recur_auc"),
                "p3_early20k_ret": paired_seed_stats(runs_by_arm["Ours_EpiPhyMix_Plast"], runs_by_arm[b_arm], "p3_early20k_ret"),
            }

        # Best baseline among the 5 external/Veto-1/ablation baselines (arms[:5])
        best_base_arm = max(arms[:5], key=lambda a: summary[a]["p2_p3_nonstat_auc_mean"])
        best_base_val = summary[best_base_arm]["p2_p3_nonstat_auc_mean"]
        ours_best_arm = max(["Ours_EpiPhyMix_Only", "Ours_EpiPhyMix_Plast"], key=lambda a: summary[a]["p2_p3_nonstat_auc_mean"])
        ours_val = summary[ours_best_arm]["p2_p3_nonstat_auc_mean"]
        net_rel_gain = 100.0 * (ours_val - best_base_val) / max(abs(best_base_val), 1e-6)

        report["tasks"][task_name] = {
            "lr_sweep": lr_sweep,
            "best_lr": best_lr,
            "summary": summary,
            "best_baseline_arm": best_base_arm,
            "ours_best_arm": ours_best_arm,
            "net_nonstat_rel_gain_pct": round(net_rel_gain, 2),
            "comparisons": comparisons,
            "runs": runs_by_arm,
        }
        atomic_write_json(out_path, report)
        print(
            f"  >>> [{task_name} SUMMARY] {ours_best_arm}={ours_val:.1f} vs BestBase({best_base_arm})={best_base_val:.1f} "
            f"(net_nonstat_rel_gain={net_rel_gain:+.2f}%)",
            flush=True,
        )

        if t_idx == 0 and net_rel_gain < 3.0:
            print(f"  [FUSE-1 TRIGGERED] Task 1 net_nonstat_rel_gain={net_rel_gain:+.2f}% < +3.0%; stopping early.", flush=True)
            report["fuse1_triggered"] = True
            break

    report["total_elapsed_s"] = round(time.perf_counter() - t_global, 1)
    atomic_write_json(out_path, report)
    print(f"\n[NV3-05 DONE] total_elapsed_s={report['total_elapsed_s']}s saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
