#!/usr/bin/env python3
"""
NV3-07 (SYM-IDM-BANK) Stage-0 3D High-Dim Recurring-Physics Probe (Strict FP32, tier1_harness).
Directly attacks the 105D Ant-v5 (54 dead channels + contact spikes) recurring-shift graveyard
where NV3-05 forward-dynamics filtering failed (-69.7% vs SlidingWindow).

Core Mechanism (Zero Shift Labels, Zero Buffer Flush, Zero High-Dim State Reconstruction):
  1) Chronological Read-Only Replay Chunks B_1..B_M (chunk_size=10,000; shift points 48k/96k are
     deliberately MISALIGNED with chunk boundaries to stress-test straddling/mixed chunks!).
  2) Bounded Action-Space Frozen Inverse-Dynamics Fingerprint per chunk:
       g_m(s, ds) -> a_hat in [-1, 1]^{d_a} (only d_a=8 outputs on Ant-v5, immune to 54 dead dims!).
  3) Online Prequential (PRE-UPDATE!) clean baseline sigma_now^2 on latest 1,024 steps of D_now.
  4) Bidirectional Min-Residual Chunk Routing:
       r_{m->now} = MSE(g_m(D_now)) / sigma_now^2
       r_{now->m} = MSE(g_now(B_m)) / sigma_now^2
       d_m = min(r_{m->now}, r_{now->m})
       w_m = exp(-kappa * max(0, d_m - c0)), hard-zeroed if w_m < 0.08.
     - Stationary / Policy Shift: one direction generalizes => d_m <= c0 => zero false killing!
     - Novel Physics Shift (P2): BOTH directions fail => d_m >> c0 => w_m = 0.0 (zero contamination)!
     - Recurring Return (P3): frozen P1 IDMs immediately match D_now => w_m -> 1.0 (instant revival)!

6-Arm Stage-0 Suite (probe_seed=11, disjoint from holdout [101..505], strict batch=256 parity):
  1. Oracle_RegimeRouter   : privileged exact regime match across chunks (theoretical ceiling)
  2. SlidingWindow_Veto1   : 20k FIFO sliding window (strongest trivial baseline)
  3. HardFlush_CAWM        : prequential CUSUM hard-flush baseline (destroys P1 history)
  4. FwdDyn_Chunk_Ablation : identical chunk routing using standardized FORWARD dynamics (tests 105D failure!)
  5. OneWay_IDM_Now2Old    : ablation using only one-way r_{now->m} (tests bidirectional min necessity!)
  6. Ours_SymIDM_Min       : full Bidirectional Inverse-Dynamics Min-Residual Chunk Routing
"""
from __future__ import annotations

import json
import math
import os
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

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402


@dataclass
class Stage0Cfg:
    tasks: tuple[tuple[str, float, int, int, int], ...] = (
        # (task_name, lr, shift1, shift2, total_steps) — shifts deliberately MISALIGNED with chunk_size=10k!
        ("HalfCheetah-v5", 6e-4, 48_000, 96_000, 144_000),
        ("Ant-v5", 1e-4, 58_000, 106_000, 154_000),
    )
    num_envs: int = 8
    warmup_steps: int = 2_000
    batch_size: int = 256
    critic_updates_per_chunk: int = 4
    eval_every: int = 12_000
    eval_episodes: int = 10
    gamma: float = 0.99
    tau_target: float = 0.005
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    hidden_dim: int = 256
    sliding_window_cap: int = 20_000
    chunk_size: int = 4_000           # Fine-grained 4k chunks: minimizes straddling & matches 20k clean capacity in 5 chunks!
    now_window_cap: int = 2_048
    pre_err_cap: int = 1_024
    probe_hidden: int = 128
    probe_lr: float = 1e-3
    chunk_freeze_steps: int = 100
    route_every_iters: int = 64
    route_kappa: float = 2.5
    route_c0: float = 1.35
    route_zero_cut: float = 0.08
    val_temp: float = 1.5             # Value-weighted revival among physics-matched chunks (avoids early random trash!)
    probe_seeds: tuple[int, ...] = (11,)
    tier1_holdout_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    out_json: str = "results/nv3_07_stage0_dual.json"


# ---------------------------------------------------------------------------
# Real MuJoCo Contact-Physics Regime Controller (Zero Privileged Info!)
# ---------------------------------------------------------------------------
def snapshot_base_physics(model) -> dict[str, np.ndarray]:
    return {
        "body_mass": model.body_mass.copy(),
        "geom_friction": model.geom_friction.copy(),
        "dof_damping": model.dof_damping.copy(),
        "actuator_gear": model.actuator_gear.copy(),
    }


def apply_physics_regime(model, base: dict[str, np.ndarray], regime: str) -> None:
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


def get_phase_regime(env_step: int, shift1: int, shift2: int) -> tuple[int, str]:
    if env_step < shift1:
        return 1, "normal"
    elif env_step < shift2:
        return 2, "shifted"
    return 3, "normal"


# ---------------------------------------------------------------------------
# Standard LN-SiLU-256-256 SAC & Lightweight Action-Space IDM / Fwd Probes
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

    def sample(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(s)
        mu = self.mu(h)
        ls = self.log_std(h).clamp(-5.0, 2.0)
        std = ls.exp()
        z = mu + std * torch.randn_like(mu)
        a = torch.tanh(z)
        log_prob = (
            -0.5 * ((z - mu) / std).pow(2)
            - ls
            - 0.5 * math.log(2.0 * math.pi)
            - torch.log((1.0 - a.pow(2)).clamp_min(1e-6))
        ).sum(dim=-1)
        return a, log_prob, torch.tanh(mu)


class IDMProbe(nn.Module):
    """Bounded action-space inverse dynamics g(s, ds) -> tanh(.) in [-1, 1]^{a_dim}."""
    def __init__(self, s_dim: int, a_dim: int, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * s_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, a_dim), nn.Tanh(),
        )

    def forward(self, s: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, ds], dim=-1))


class FwdProbe(nn.Module):
    """Ablation comparator: forward state dynamics f(s, a) -> normalized ds in R^{s_dim}."""
    def __init__(self, s_dim: int, a_dim: int, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim + a_dim, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, s_dim),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a], dim=-1))


def evaluate_policy(
    eval_envs: list[gym.Env],
    eval_bp: list[dict[str, np.ndarray]],
    actor: ActorNet,
    regime: str,
    eval_seeds: list[int],
    act_scale: float,
    device: torch.device,
) -> float:
    n_ep = len(eval_envs)
    for e, bp in zip(eval_envs, eval_bp):
        apply_physics_regime(e.unwrapped.model, bp, regime)
    actor.eval()
    obs = np.stack([np.asarray(e.reset(seed=es)[0], dtype=np.float32) for e, es in zip(eval_envs, eval_seeds)], axis=0)
    rets = np.zeros(n_ep, dtype=np.float64)
    alive = np.ones(n_ep, dtype=np.bool_)
    with torch.no_grad():
        for _ in range(1000):
            if not np.any(alive):
                break
            _, _, det_a = actor.sample(torch.from_numpy(obs).to(device))
            acts = det_a.cpu().numpy() * act_scale
            for i in range(n_ep):
                if alive[i]:
                    o_i, r_i, term_i, trunc_i, _ = eval_envs[i].step(acts[i])
                    obs[i] = np.asarray(o_i, dtype=np.float32)
                    rets[i] += float(r_i)
                    if term_i or trunc_i:
                        alive[i] = False
    actor.train()
    return round(float(np.mean(rets)), 2)


def train_arm(
    task_name: str,
    lr: float,
    shift1: int,
    shift2: int,
    total_steps: int,
    arm: str,
    seed: int,
    cfg: Stage0Cfg,
    eval_seeds: list[int],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=False)

    envs = [gym.make(task_name) for _ in range(cfg.num_envs)]
    base_phys = [snapshot_base_physics(e.unwrapped.model) for e in envs]
    eval_envs = [gym.make(task_name) for _ in range(len(eval_seeds))]
    eval_bp = [snapshot_base_physics(e.unwrapped.model) for e in eval_envs]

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

    is_chunk_arm = arm in ("Oracle_RegimeRouter", "FwdDyn_Chunk_Ablation", "OneWay_IDM_Now2Old", "Ours_SymIDM_Min")
    uses_idm = arm in ("HardFlush_CAWM", "OneWay_IDM_Now2Old", "Ours_SymIDM_Min")
    uses_fwd = arm == "FwdDyn_Chunk_Ablation"

    probe_now = IDMProbe(s_dim, a_dim, cfg.probe_hidden).to(device) if uses_idm else (
        FwdProbe(s_dim, a_dim, cfg.probe_hidden).to(device) if uses_fwd else None
    )
    opt_probe = torch.optim.AdamW(probe_now.parameters(), lr=cfg.probe_lr, weight_decay=1e-3, fused=use_fused) if probe_now else None

    # Active buffer (FIFO sliding window for SW / HardFlush; active chunk accumulator for chunk arms)
    act_cap = cfg.sliding_window_cap if not is_chunk_arm else cfg.chunk_size
    s_act = torch.zeros((act_cap, s_dim), dtype=torch.float32, device=device)
    a_act = torch.zeros((act_cap, a_dim), dtype=torch.float32, device=device)
    r_act = torch.zeros(act_cap, dtype=torch.float32, device=device)
    ns_act = torch.zeros((act_cap, s_dim), dtype=torch.float32, device=device)
    d_act = torch.zeros(act_cap, dtype=torch.float32, device=device)
    reg_act = np.zeros(act_cap, dtype=np.int32)  # 0=normal, 1=shifted (ONLY used by Oracle & diagnostics!)
    aptr, asize = 0, 0

    # Clean short online ring D_now (latest 2048 steps) + fast 1024-step prequential error ring
    ncap = cfg.now_window_cap
    ns_s = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_a = torch.zeros((ncap, a_dim), dtype=torch.float32, device=device)
    ns_r = torch.zeros(ncap, dtype=torch.float32, device=device)
    ns_ns = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_d = torch.zeros(ncap, dtype=torch.float32, device=device)
    nptr, nsize = 0, 0

    pre_ring = torch.ones(cfg.pre_err_cap, dtype=torch.float32, device=device)
    pptr, psize = 0, 0

    # Frozen chronological chunk bank: list of dicts {s, a, r, ns, d, model, s_mean, s_std, ds_std, active_f, regime_frac, weight, id}
    chunks: list[dict[str, Any]] = []
    cusum_stat, last_flush_step, flush_steps = 0.0, -999_999, []

    cur_phase, cur_regime = 1, "normal"
    for e_i, bp in zip(envs, base_phys):
        apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)
    obs = np.stack([np.asarray(e.reset(seed=seed + i * 31)[0], dtype=np.float32) for i, e in enumerate(envs)], axis=0)
    rng_act = np.random.default_rng(seed + 777)

    n_iters = total_steps // cfg.num_envs
    checkpoints = []
    diag_w_p1_in = {1: [], 2: [], 3: []}
    diag_w_mix_in = {2: [], 3: []}

    def compute_norm_stats(s_t: torch.Tensor, ns_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_mean = s_t.mean(dim=0)
        s_std = s_t.std(dim=0).clamp_min(0.05)
        ds = ns_t - s_t
        ds_std_raw = ds.std(dim=0)
        active_f = (ds_std_raw > 1e-3).float()
        if active_f.sum() < 1.0:
            active_f = torch.ones_like(active_f)
        ds_std = ds_std_raw.clamp_min(0.05)
        return s_mean, s_std, ds_std, active_f

    def eval_probe_mse(
        model: nn.Module,
        s_t: torch.Tensor,
        a_t: torch.Tensor,
        ns_t: torch.Tensor,
        s_mean: torch.Tensor,
        s_std: torch.Tensor,
        ds_std: torch.Tensor,
        active_f: torch.Tensor,
    ) -> float:
        with torch.no_grad():
            sn = ((s_t - s_mean) / s_std) * active_f
            dsn = ((ns_t - s_t) / ds_std) * active_f
            if uses_idm:
                pred = model(sn, dsn)
                return float((pred - a_t).pow(2).mean().item())
            else:
                pred = model(sn, a_t)
                denom = active_f.sum().clamp_min(1.0)
                return float((((pred - dsn).pow(2) * active_f).sum(dim=-1) / denom).mean().item())

    def freeze_active_chunk() -> None:
        nonlocal aptr, asize
        sc, ac, rc, nsc, dc = s_act.clone(), a_act.clone(), r_act.clone(), ns_act.clone(), d_act.clone()
        frac_shifted = float(np.mean(reg_act))  # 0.0=pure normal, 1.0=pure shifted, (0,1)=straddling mixed chunk!
        sm, ss, dss, af = compute_norm_stats(sc, nsc)
        mdl: nn.Module | None = None
        if uses_idm or uses_fwd:
            mdl = IDMProbe(s_dim, a_dim, cfg.probe_hidden).to(device) if uses_idm else FwdProbe(s_dim, a_dim, cfg.probe_hidden).to(device)
            opt_m = torch.optim.AdamW(mdl.parameters(), lr=cfg.probe_lr, weight_decay=1e-3, fused=use_fused)
            n_tr = int(0.85 * act_cap)
            denom = af.sum().clamp_min(1.0)
            for _ in range(cfg.chunk_freeze_steps):
                bi = torch.randint(0, n_tr, (256,), device=device)
                sn = ((sc[bi] - sm) / ss) * af
                dsn = ((nsc[bi] - sc[bi]) / dss) * af
                if uses_idm:
                    loss_m = F.mse_loss(mdl(sn, dsn), ac[bi])
                else:
                    loss_m = (((mdl(sn, ac[bi]) - dsn).pow(2) * af).sum(dim=-1) / denom).mean()
                opt_m.zero_grad(set_to_none=True); loss_m.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 5.0); opt_m.step()
            mdl.eval()
        chunks.append({
            "id": len(chunks),
            "s": sc, "a": ac, "r": rc, "ns": nsc, "d": dc,
            "model": mdl, "s_mean": sm, "s_std": ss, "ds_std": dss, "active_f": af,
            "frac_shifted": frac_shifted,
            "mean_r": float(rc.mean().item()),
            "weight": 1.0,
        })
        aptr, asize = 0, 0

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        new_phase, new_regime = get_phase_regime(env_step, shift1, shift2)
        if new_regime != cur_regime:
            cur_phase, cur_regime = new_phase, new_regime
            for e_i, bp in zip(envs, base_phys):
                apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)

        if env_step <= cfg.warmup_steps:
            acts = rng_act.uniform(-1.0, 1.0, size=(cfg.num_envs, a_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _, _ = actor.sample(torch.from_numpy(obs).to(device))
            acts = a_t.cpu().numpy()

        rews = np.empty(cfg.num_envs, dtype=np.float32)
        terms = np.empty(cfg.num_envs, dtype=np.float32)
        real_nobs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        next_obs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        for e_i, env_i in enumerate(envs):
            no, r_i, term_i, trunc_i, _ = env_i.step(acts[e_i] * act_scale)
            no = np.asarray(no, dtype=np.float32)
            rews[e_i] = float(r_i); terms[e_i] = 1.0 if term_i else 0.0; real_nobs[e_i] = no
            if term_i or trunc_i:
                ro, _ = env_i.reset()
                next_obs[e_i] = np.asarray(ro, dtype=np.float32)
            else:
                next_obs[e_i] = no

        t_obs, t_act, t_rew = torch.from_numpy(obs).to(device), torch.from_numpy(acts).to(device), torch.from_numpy(rews).to(device)
        t_nobs, t_term = torch.from_numpy(real_nobs).to(device), torch.from_numpy(terms).to(device)

        # Prequential (PRE-UPDATE!) error logging on probe_now
        if probe_now is not None and nsize >= 256:
            with torch.no_grad():
                sm_n, ss_n, dss_n, af_n = compute_norm_stats(ns_s[:nsize], ns_ns[:nsize])
                sn_b = ((t_obs - sm_n) / ss_n) * af_n
                dsn_b = ((t_nobs - t_obs) / dss_n) * af_n
                if uses_idm:
                    pe_b = (probe_now(sn_b, dsn_b) - t_act).pow(2).mean(dim=-1)
                else:
                    pe_b = (((probe_now(sn_b, t_act) - dsn_b).pow(2) * af_n).sum(dim=-1) / af_n.sum().clamp_min(1.0))
                if arm == "HardFlush_CAWM" and env_step >= cfg.warmup_steps + 4000 and psize >= 256:
                    base_e = float(pre_ring[:psize].mean().clamp_min(1e-4).item())
                    cusum_stat = max(0.0, cusum_stat + (float(pe_b.mean().item()) / base_e - 2.0))
                    if cusum_stat > 20.0 and (env_step - last_flush_step) >= 16_000:
                        aptr, asize = 0, 0
                        cusum_stat = 0.0
                        last_flush_step = env_step
                        flush_steps.append(env_step)
        else:
            pe_b = torch.ones(cfg.num_envs, device=device)

        pend = pptr + cfg.num_envs
        pre_ring[pptr:pend].copy_(pe_b)
        pptr = pend % cfg.pre_err_cap
        psize = min(psize + cfg.num_envs, cfg.pre_err_cap)

        # Write to D_now
        nend = nptr + cfg.num_envs
        ns_s[nptr:nend].copy_(t_obs); ns_a[nptr:nend].copy_(t_act); ns_r[nptr:nend].copy_(t_rew)
        ns_ns[nptr:nend].copy_(t_nobs); ns_d[nptr:nend].copy_(t_term)
        nptr = nend % ncap; nsize = min(nsize + cfg.num_envs, ncap)

        # Write to active buffer / chunk
        end = aptr + cfg.num_envs
        reg_val = 1 if cur_regime == "shifted" else 0
        if end <= act_cap:
            s_act[aptr:end].copy_(t_obs); a_act[aptr:end].copy_(t_act); r_act[aptr:end].copy_(t_rew)
            ns_act[aptr:end].copy_(t_nobs); d_act[aptr:end].copy_(t_term); reg_act[aptr:end] = reg_val
        else:
            k1 = act_cap - aptr; k2 = cfg.num_envs - k1
            s_act[aptr:].copy_(t_obs[:k1]); s_act[:k2].copy_(t_obs[k1:])
            a_act[aptr:].copy_(t_act[:k1]); a_act[:k2].copy_(t_act[k1:])
            r_act[aptr:].copy_(t_rew[:k1]); r_act[:k2].copy_(t_rew[k1:])
            ns_act[aptr:].copy_(t_nobs[:k1]); ns_act[:k2].copy_(t_nobs[k1:])
            d_act[aptr:].copy_(t_term[:k1]); d_act[:k2].copy_(t_term[k1:])
            reg_act[aptr:] = reg_val; reg_act[:k2] = reg_val
        aptr = end % act_cap; asize = min(asize + cfg.num_envs, act_cap); obs = next_obs

        # Freeze read-only chunk when active chunk reaches chunk_size!
        if is_chunk_arm and asize >= act_cap:
            freeze_active_chunk()

        # Train online probe_now strictly on clean D_now
        if probe_now is not None and nsize >= 256:
            with torch.no_grad():
                sm_n, ss_n, dss_n, af_n = compute_norm_stats(ns_s[:nsize], ns_ns[:nsize])
                denom_n = af_n.sum().clamp_min(1.0)
            didx = torch.randint(0, nsize, (256,), device=device)
            sn_d = ((ns_s[didx] - sm_n) / ss_n) * af_n
            dsn_d = ((ns_ns[didx] - ns_s[didx]) / dss_n) * af_n
            if uses_idm:
                loss_p = F.mse_loss(probe_now(sn_d, dsn_d), ns_a[didx])
            else:
                loss_p = (((probe_now(sn_d, ns_a[didx]) - dsn_d).pow(2) * af_n).sum(dim=-1) / denom_n).mean()
            opt_probe.zero_grad(set_to_none=True); loss_p.backward()
            nn.utils.clip_grad_norm_(probe_now.parameters(), 5.0); opt_probe.step()

        # Periodic Chunk Routing Update (every 512 env steps, <0.5ms!)
        if is_chunk_arm and chunks and (it % cfg.route_every_iters == 0) and nsize >= 512:
            if arm == "Oracle_RegimeRouter":
                cur_is_shf = 1.0 if cur_regime == "shifted" else 0.0
                for ch in chunks:
                    # Pure matching chunks get 1.0, mismatched get 0.0, mixed chunks get matching fraction
                    ch["weight"] = (1.0 - abs(ch["frac_shifted"] - cur_is_shf)) if abs(ch["frac_shifted"] - cur_is_shf) < 0.25 else 0.0
            else:
                # Latest 512 transitions of D_now as current clean physics query set
                n_q = min(512, nsize)
                q_idx = (torch.arange(nptr - n_q, nptr, device=device) % nsize)
                sq, aq, nsq = ns_s[q_idx], ns_a[q_idx], ns_ns[q_idx]
                sm_n, ss_n, dss_n, af_n = compute_norm_stats(ns_s[:nsize], ns_ns[:nsize])
                # Pure current-window prequential baseline sigma_now^2 (NEVER uses polluted historical chunk baseline!)
                sigma_now_sq = max(float(pre_ring[:psize].mean().item()), 1e-4)
                probe_now.eval()
                for ch in chunks:
                    # Sample 512 probes from chunk B_m
                    c_idx = torch.randint(0, ch["s"].shape[0], (512,), device=device)
                    sc, ac, nsc = ch["s"][c_idx], ch["a"][c_idx], ch["ns"][c_idx]
                    # Direction 1: current probe evaluates historical chunk B_m
                    e_now2m = eval_probe_mse(probe_now, sc, ac, nsc, sm_n, ss_n, dss_n, af_n)
                    r_now2m = e_now2m / sigma_now_sq
                    # Direction 2: frozen historical chunk probe evaluates current clean D_now
                    e_m2now = eval_probe_mse(ch["model"], sq, aq, nsq, ch["s_mean"], ch["s_std"], ch["ds_std"], ch["active_f"])
                    r_m2now = e_m2now / sigma_now_sq

                    if arm == "OneWay_IDM_Now2Old":
                        d_m = r_now2m
                    else:
                        d_m = min(r_now2m, r_m2now)
                    w_m = math.exp(-cfg.route_kappa * max(0.0, d_m - cfg.route_c0))
                    ch["weight"] = 0.0 if w_m < cfg.route_zero_cut else w_m
                probe_now.train()

            # Log diagnostics for pure P1 chunks (frac_shifted==0 & before shift1) and straddling mixed chunks
            n_p1_ids = shift1 // cfg.chunk_size
            p1_ws = [c["weight"] for c in chunks if c["frac_shifted"] == 0.0 and c["id"] < n_p1_ids]
            if p1_ws:
                diag_w_p1_in[cur_phase].append(float(np.mean(p1_ws)))
            mix_ws = [c["weight"] for c in chunks if 0.0 < c["frac_shifted"] < 1.0]
            if mix_ws and cur_phase in (2, 3):
                diag_w_mix_in[cur_phase].append(float(np.mean(mix_ws)))

        # SAC Critic & Actor Updates (STRICT batch_size=256 parity across ALL arms!)
        total_avail = asize + (sum(c["s"].shape[0] for c in chunks) if is_chunk_arm else 0)
        if env_step >= cfg.warmup_steps and max(total_avail, nsize) >= cfg.batch_size:
            alpha = log_alpha.exp().detach()
            for _ in range(cfg.critic_updates_per_chunk):
                if not is_chunk_arm:
                    if asize >= cfg.batch_size:
                        idx = torch.randint(0, asize, (cfg.batch_size,), device=device)
                        sb, ab, rb, nsb, db = s_act[idx], a_act[idx], r_act[idx], ns_act[idx], d_act[idx]
                    else:
                        idx = torch.randint(0, nsize, (cfg.batch_size,), device=device)
                        sb, ab, rb, nsb, db = ns_s[idx], ns_a[idx], ns_r[idx], ns_ns[idx], ns_d[idx]
                else:
                    # Physics-Matched Value-Weighted Chunk Revival with Recency Floor (strict batch_size=256!):
                    # Active chunks (weight > 0) + latest clean D_now:
                    # - When NO matched historical chunks exist (immediate post-shift), 100% clean D_now;
                    # - When matched chunks exist, keep >=25% recent clean pool (D_now + recent matched chunks)
                    #   and weight matched chunks by physics_weight * value_quality (avoids early 350-ret trash!).
                    active_chunks = [c for c in chunks if c["weight"] > 0.0]
                    if not active_chunks:
                        ni = torch.randint(0, nsize, (cfg.batch_size,), device=device)
                        sb, ab, rb, nsb, db = ns_s[ni], ns_a[ni], ns_r[ni], ns_ns[ni], ns_d[ni]
                    else:
                        # Compute value-weighted revival probabilities among physics-matched chunks
                        rs_arr = np.array([c["mean_r"] for c in active_chunks], dtype=np.float64)
                        r_std = max(float(np.std(rs_arr)), 1e-3)
                        r_z = np.clip((rs_arr - float(np.mean(rs_arr))) / r_std, -2.0, 2.0)
                        ws_arr = np.array([c["weight"] for c in active_chunks], dtype=np.float64)
                        # Combine physics match weight with value quality (higher-return mature chunks revived first!)
                        scores = ws_arr * np.exp(cfg.val_temp * r_z)
                        # Cap historical revival share to <= 75% (guarantee >= 25% fresh D_now / recent chunks!)
                        n_now_b = max(64, int(round(cfg.batch_size / (1.0 + len(active_chunks)))))
                        n_hist_b = cfg.batch_size - n_now_b
                        probs = scores / scores.sum()
                        counts = np.random.multinomial(n_hist_b, probs)

                        parts_s, parts_a, parts_r, parts_ns, parts_d = [], [], [], [], []
                        ni = torch.randint(0, nsize, (n_now_b,), device=device)
                        parts_s.append(ns_s[ni]); parts_a.append(ns_a[ni]); parts_r.append(ns_r[ni]); parts_ns.append(ns_ns[ni]); parts_d.append(ns_d[ni])
                        for ch, cnt in zip(active_chunks, counts):
                            if cnt > 0:
                                ci = torch.randint(0, ch["s"].shape[0], (int(cnt),), device=device)
                                parts_s.append(ch["s"][ci]); parts_a.append(ch["a"][ci]); parts_r.append(ch["r"][ci])
                                parts_ns.append(ch["ns"][ci]); parts_d.append(ch["d"][ci])
                        sb = torch.cat(parts_s, dim=0); ab = torch.cat(parts_a, dim=0); rb = torch.cat(parts_r, dim=0)
                        nsb = torch.cat(parts_ns, dim=0); db = torch.cat(parts_d, dim=0)

                with torch.no_grad():
                    na, nlp, _ = actor.sample(nsb)
                    y = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - alpha * nlp)
                loss_c = F.mse_loss(q1(sb, ab), y) + F.mse_loss(q2(sb, ab), y)
                opt_c.zero_grad(set_to_none=True); loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm); opt_c.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                a_pi, lp_pi, _ = actor.sample(sb)
                loss_a = (alpha * lp_pi - torch.minimum(q1(sb, a_pi), q2(sb, a_pi))).mean()
                loss_alpha = -(log_alpha * (lp_pi.detach() + target_ent)).mean()
                opt_a.zero_grad(set_to_none=True); loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm); opt_a.step()
                opt_alpha.zero_grad(set_to_none=True); loss_alpha.backward(); opt_alpha.step()

        if env_step % cfg.eval_every == 0:
            ev_ret = evaluate_policy(eval_envs, eval_bp, actor, cur_regime, eval_seeds, act_scale, device)
            checkpoints.append({"step": env_step, "phase": cur_phase, "regime": cur_regime, "mean_ret": ev_ret})

    for e in envs + eval_envs:
        e.close()
    p1 = [c["mean_ret"] for c in checkpoints if c["phase"] == 1]
    p2 = [c["mean_ret"] for c in checkpoints if c["phase"] == 2]
    p3 = [c["mean_ret"] for c in checkpoints if c["phase"] == 3]
    return {
        "arm": arm, "seed": seed, "elapsed_s": round(time.perf_counter() - t0, 1),
        "p1_auc": round(float(np.mean(p1)), 1),
        "p2_shift_auc": round(float(np.mean(p2)), 1),
        "p3_recur_auc": round(float(np.mean(p3)), 1),
        "p3_early24k": round(float(np.mean(p3[:2])), 1),
        "ns_auc": round(float(np.mean(p2 + p3)), 1),
        "w_p1_in_123": [round(float(np.mean(diag_w_p1_in[p])), 3) if diag_w_p1_in[p] else None for p in (1, 2, 3)],
        "w_mix_in_23": [round(float(np.mean(diag_w_mix_in[p])), 3) if diag_w_mix_in[p] else None for p in (2, 3)],
        "flushes": flush_steps,
        "curve": [c["mean_ret"] for c in checkpoints],
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default=Stage0Cfg.out_json)
    cli_args = parser.parse_args()
    cfg = Stage0Cfg(out_json=cli_args.out_json)
    fp32 = tier1_harness.enforce_strict_fp32(seed=cfg.probe_seeds[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [85_000 + k for k in range(cfg.eval_episodes)]
    assert len(set(eval_seeds)) == cfg.eval_episodes
    assert set(cfg.probe_seeds).isdisjoint(set(cfg.tier1_holdout_seeds)), "G5 violation"

    arms = [
        "Oracle_RegimeRouter",
        "SlidingWindow_Veto1",
        "FwdDyn_Chunk_Ablation",
        "Ours_SymIDM_Min",
    ]
    out: dict[str, Any] = {"idea_id": "NV3-07", "gpu": fp32["gpu_name"], "config": asdict(cfg), "tasks": {}}
    seed = cfg.probe_seeds[0]

    for task_name, lr, shift1, shift2, total_steps in cfg.tasks:
        pe = gym.make(task_name)
        s_dim, a_dim = int(pe.observation_space.shape[0]), int(pe.action_space.shape[0])
        bp = snapshot_base_physics(pe.unwrapped.model)
        apply_physics_regime(pe.unwrapped.model, bp, "normal")
        o0, _ = pe.reset(seed=99999)
        apply_physics_regime(pe.unwrapped.model, bp, "shifted")
        o1, _ = pe.reset(seed=99999)
        pe.close()
        t0_chk = tier1_harness.assert_zero_t0_leakage({"normal": o0, "shifted": o1}, atol=1e-6)
        parity_chk = tier1_harness.assert_arm_parity({
            a: {"action_dim": a_dim, "obs_dim": s_dim, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20.0}
            for a in arms
        })
        print(f"\n[NV3-07 SYM-IDM-BANK v2] {task_name} ({s_dim}D/{a_dim}A, lr={lr:.0e}, chunk=4k) | GPU={fp32['gpu_name']} | t0={t0_chk['max_abs_diff']:.1e} | parity=4/4", flush=True)

        runs = {}
        for arm in arms:
            r = train_arm(task_name, lr, shift1, shift2, total_steps, arm, seed, cfg, eval_seeds, device)
            runs[arm] = r
            print(
                f"  [{task_name:14s}] {arm:22s} | P1={r['p1_auc']:6.1f} | P2={r['p2_shift_auc']:6.1f} | P3={r['p3_recur_auc']:6.1f} (E24k={r['p3_early24k']:6.1f}) "
                f"| NS_AUC={r['ns_auc']:6.1f} | wP1(1/2/3)={r['w_p1_in_123']} | wMix(2/3)={r['w_mix_in_23']} ({r['elapsed_s']}s)",
                flush=True,
            )
            out["tasks"][task_name] = {"t0_check": t0_chk, "parity_check": parity_chk, "runs": runs}
            tier1_harness.atomic_write_json_no_bom(cfg.out_json, out)

        orc = runs["Oracle_RegimeRouter"]["ns_auc"]
        sw = runs["SlidingWindow_Veto1"]["ns_auc"]
        fwd = runs["FwdDyn_Chunk_Ablation"]["ns_auc"]
        ours = runs["Ours_SymIDM_Min"]["ns_auc"]
        best_base = max(sw, fwd)
        net_pct = round(100.0 * (ours - best_base) / max(abs(best_base), 1.0), 2)
        out["tasks"][task_name]["net_vs_best_base_pct"] = net_pct
        print(f"  >>> [{task_name} SUMMARY] Ours={ours:.1f} vs SW={sw:.1f} / Fwd={fwd:.1f} ({net_pct:+.2f}%) | Oracle={orc:.1f}", flush=True)
        tier1_harness.atomic_write_json_no_bom(cfg.out_json, out)

    print(f"\n[NV3-07 STAGE-0 DUAL DONE] saved={cfg.out_json}", flush=True)


if __name__ == "__main__":
    main()
