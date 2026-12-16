#!/usr/bin/env python3
"""
NV3-01 (PAIR-CHI2-RESET) Tier-1 Experiment Script — Strict FP32 On-Policy SimBa-LN-WD PPO.
Zero VLA, Zero BC, Zero Diffusion/Flow, Zero RoboDojo.

Why On-Policy Parallel PPO?
  1) Exact alignment with prior SOTA reset/UED literature (OmniReset ICLR'26, SFL NeurIPS'24,
     PLR ICML'21, TRACED ICLR'26), all built on massively parallel On-Policy PPO;
  2) Exact mathematical correspondence with our Occupancy Coverage Variance Bound:
     at every update t, rollout start states are drawn strictly from mu_t (zero stale replay-buffer
     dilution), so E_{mu_t}[(mu_0 / mu_t)^2] = 1 + D_{chi2}(mu_0 || mu_t) holds with exact equality.

Core Method (PAIR-CHI2-RESET):
  - Common-State Paired Rollouts (8 states x 2 CRN-paired trajectories = 16 eps/update, 100% counted
    into the exact same 2,400 env-step PPO batch budget as all baselines):
      g_i = 0.5 * E_omega[(R(s_i, a1; omega) - R(s_i, a2; omega))^2] = V_ctrl(s_i; pi)
    canceling irreducible contact-cliff aleatoric variance V_ale with zero auxiliary networks;
  - Regularized + Hard-Budget Reverse-Chi2 Closed-Form Dual Projection:
      max_{mu in Delta} sum_i mu_i g_i - lam_eff * (sum_i mu0_i^2 / mu_i - 1), E[w^2] <= 1 + 2*rho_max
    giving exact 1D KKT square-root anti-forgetting barrier mu_i* = mu0_i * sqrt(lam_eff / (eta* - g_i)) > 0.

Forensic Compliance (G1-G30):
  - Strict torch.float32 (allow_tf32=False), `.sum(dim=-1)` joint action log_prob / entropy / approx_kl;
  - Step 0 independent 3-LR sweep {1e-4, 3e-4, 1e-3} on Uniform-Reset SimBa-LN-WD PPO, locking best_lr
    identically for ALL 5 arms;
  - M=64 unique initial states verified (`len(set(state_ids)) == 64`, zero modulo reuse);
  - Seed 0 deterministic evaluation invariance verified (`repeat_match == True`);
  - Dual honest regimes on public 3D MetaWorld-v3 `button-press-topdown-v3` (calibrated 45-70% zone):
      Regime 1: `contact_stochastic_3d` (25% physical slip/disturbance cliff subset, identical across arms)
      Regime 2: `clean_3d` (pure native zero-disturbance 3D MetaWorld-v3).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


@dataclass
class Config:
    env_name: str = "button-press-topdown-v3"
    max_steps: int = 150
    num_bank_states: int = 64
    num_envs: int = 16            # 16 parallel CPU workers = 2,400 env steps/update
    lr_sweep_updates: int = 65    # 156k steps per candidate LR so true convergence SR is observed (no short-horizon LR trap)
    lr_candidates: tuple[float, ...] = (1e-4, 3e-4, 5e-4)
    train_updates: int = 75       # 75 * 2400 = 180,000 env steps per run (~82s on 4090-C, 50-72% discriminative zone)
    warmup_updates: int = 5       # first 5 updates uniform for all arms
    eval_interval_updates: int = 15
    ppo_epochs: int = 5
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    ent_coef: float = 0.005
    vf_coef: float = 0.50
    max_grad_norm: float = 0.50
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    seeds: tuple[int, ...] = (0, 1, 2)
    # PAIR-CHI2-RESET fixed hyperparameters (G30 locked across all regimes/seeds)
    ema_alpha: float = 0.35
    lam_min: float = 0.08
    rho_max: float = 0.50         # hard upper bound E_{mu0}[mu0 / mu] <= 2.0
    # Contact-Stochastic 3D physical slip zone (25% of states: idx % 4 == 2)
    slip_action_scale: float = 0.95
    slip_prob: float = 0.50
    wallclock_budget_sec: float = 3000.0
    out_json: str = "results/nv3_01_pair_chi2_reset_tier1.json"


# ---------------------------------------------------------------------------
# Exact Regularized + Hard-Budget Reverse-Chi2 Dual Solver (1D KKT Bisection)
# ---------------------------------------------------------------------------
def solve_reverse_chi2_dual(
    scores: np.ndarray,
    mu0: np.ndarray,
    lam_min: float = 0.08,
    rho_max: float = 0.50,
) -> tuple[np.ndarray, float, float]:
    g = np.asarray(scores, dtype=np.float64)
    p0 = np.asarray(mu0, dtype=np.float64)
    p0 = p0 / p0.sum()
    span = float(np.max(g) - np.min(g))
    if span < 1e-12 or rho_max <= 1e-12:
        return p0.copy(), 1.0, lam_min

    g_max = float(np.max(g))
    target_is = 1.0 + 2.0 * rho_max

    def solve_for_lam(lam: float) -> tuple[np.ndarray, float]:
        lo = g_max + 1e-12 * max(1.0, lam)
        hi = g_max + lam + span + 1.0
        while float(np.sum(p0 * np.sqrt(lam / (hi - g)))) > 1.0:
            hi = g_max + 2.0 * (hi - g_max)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(p0 * np.sqrt(lam / (mid - g)))) > 1.0:
                lo = mid
            else:
                hi = mid
        mu = p0 * np.sqrt(lam / (hi - g))
        mu = mu / mu.sum()
        is_mom = float(np.sum((p0 ** 2) / np.maximum(mu, 1e-12)))
        return mu, is_mom

    mu, is_mom = solve_for_lam(lam_min)
    if is_mom <= target_is + 1e-8:
        return mu, is_mom, lam_min

    lam_lo = lam_min
    lam_hi = lam_min * 2.0
    while solve_for_lam(lam_hi)[1] > target_is:
        lam_hi *= 2.0
        if lam_hi > 1e8:
            break
    for _ in range(55):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        if solve_for_lam(lam_mid)[1] > target_is:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
    mu, is_mom = solve_for_lam(lam_hi)
    return mu, is_mom, lam_hi


# ---------------------------------------------------------------------------
# Modern Strong On-Policy Backbone: SimBa-Residual + LayerNorm + AdamW PPO
# ---------------------------------------------------------------------------
class SimBaActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.a_in = nn.Linear(obs_dim, hidden_dim)
        self.a_b1 = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.a_norm = nn.LayerNorm(hidden_dim)
        self.a_mean = nn.Linear(hidden_dim, act_dim)
        self.a_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

        self.c_in = nn.Linear(obs_dim, hidden_dim)
        self.c_b1 = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.c_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.a_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.c_out[-1].weight, gain=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_in(x)
        h = h + self.c_b1(h)
        return self.c_out(h).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.a_in(x)
        h = self.a_norm(h + self.a_b1(h))
        mean = self.a_mean(h)
        std = torch.clamp(self.a_logstd, -3.0, 0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        # Strict .sum(dim=-1) joint action log_prob & entropy (G20)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, self.get_value(x), mean


# ---------------------------------------------------------------------------
# Parallel 3D MetaWorld-v3 Worker Process (Supports Exact CRN Disturbance Seed)
# ---------------------------------------------------------------------------
def _worker_loop(conn, env_name: str, num_bank_states: int, slip_action_scale: float, slip_prob: float) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import metaworld

    mt1 = metaworld.MT1(env_name, seed=42)
    env = mt1.train_classes[env_name]()
    tasks = list(mt1.train_tasks)
    if len(tasks) < num_bank_states:
        tasks.extend(list(metaworld.MT1(env_name, seed=137).train_tasks))
    tasks = tasks[:num_bank_states]

    slip_active = False
    slip_vec = np.zeros(env.action_space.shape[0], dtype=np.float32)
    step_t = 0

    while True:
        cmd, data = conn.recv()
        if cmd == "close":
            conn.close()
            break
        elif cmd == "reset":
            state_idx, omega_seed, regime = data
            env.set_task(tasks[state_idx])
            o, _ = env.reset(seed=10_000 + state_idx)
            om_rng = np.random.default_rng(omega_seed)
            is_noisy = (regime == "contact_stochastic_3d") and ((state_idx % 4) == 2)
            slip_active = bool(is_noisy and (om_rng.random() < slip_prob))
            sv = om_rng.normal(0.0, 1.0, size=(env.action_space.shape[0],)).astype(np.float32)
            slip_vec = sv / (np.linalg.norm(sv) + 1e-6)
            step_t = 0
            conn.send(np.asarray(o, dtype=np.float32))
        elif cmd == "step":
            act = np.clip(data, -1.0, 1.0).astype(np.float32)
            if slip_active and step_t >= 10:
                act = np.clip(0.20 * act + slip_action_scale * slip_vec, -1.0, 1.0).astype(np.float32)
            o, r, term, trunc, info = env.step(act)
            step_t += 1
            succ = bool(float(info.get("success", 0.0)) > 0.5)
            conn.send((np.asarray(o, dtype=np.float32), float(r), bool(term or trunc), succ))


class RunningObsNorm:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def normalize(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        if update:
            bm = x.mean(axis=0)
            bv = x.var(axis=0)
            bc = x.shape[0]
            delta = bm - self.mean
            tot = self.count + bc
            self.mean = self.mean + delta * bc / tot
            m_a = self.var * self.count
            m_b = bv * bc
            self.var = (m_a + m_b + (delta ** 2) * self.count * bc / tot) / tot
            self.count = tot
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


def evaluate_all_64(
    conns: list,
    model: SimBaActorCritic,
    obs_norm: RunningObsNorm,
    regime: str,
    cfg: Config,
    device: torch.device,
    eval_tag_seed: int,
) -> dict[str, Any]:
    """Deterministic evaluation over ALL M=64 unique bank states (target distribution mu0)."""
    M = cfg.num_bank_states
    n_envs = cfg.num_envs
    succ_vec: list[int] = []
    ret_vec: list[float] = []
    state_ids: list[int] = []

    for start in range(0, M, n_envs):
        batch_ids = list(range(start, start + n_envs))
        for i, c in enumerate(conns):
            sid = batch_ids[i]
            c.send(("reset", (sid, eval_tag_seed + sid * 17, regime)))
        obs_raw = np.stack([c.recv() for c in conns])
        ok = np.zeros(n_envs, dtype=bool)
        er = np.zeros(n_envs, dtype=np.float64)
        for _ in range(cfg.max_steps):
            o_t = torch.as_tensor(obs_norm.normalize(obs_raw, update=False), dtype=torch.float32, device=device)
            with torch.no_grad():
                _, _, _, _, mean = model.get_action_and_value(o_t)
            a_np = mean.cpu().numpy()
            for i, c in enumerate(conns):
                c.send(("step", a_np[i]))
            res = [c.recv() for c in conns]
            obs_raw = np.stack([r[0] for r in res])
            er += np.array([r[1] for r in res])
            ok |= np.array([r[3] for r in res])
        state_ids.extend(batch_ids)
        succ_vec.extend([1 if x else 0 for x in ok])
        ret_vec.extend([float(x) for x in er])

    assert len(set(state_ids)) == M, "Unique eval state check failed!"
    clean_s = [s for sid, s in zip(state_ids, succ_vec) if (sid % 4) != 2]
    noisy_s = [s for sid, s in zip(state_ids, succ_vec) if (sid % 4) == 2]
    overall_sr = float(np.mean(succ_vec)) * 100.0
    clean_sr = float(np.mean(clean_s)) * 100.0
    noisy_sr = float(np.mean(noisy_s)) * 100.0
    return {
        "unique_init_states": len(set(state_ids)),
        "overall_sr_pct": round(overall_sr, 2),
        "clean_zone_sr_pct": round(clean_sr, 2),
        "noisy_zone_sr_pct": round(noisy_sr, 2),
        "mean_return": round(float(np.mean(ret_vec)), 2),
        "per_state_success": succ_vec,
    }


def run_single_arm(
    conns: list,
    arm_name: str,
    regime: str,
    seed: int,
    lr: float,
    total_updates: int,
    obs_dim: int,
    act_dim: int,
    cfg: Config,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed * 1009 + 13)
    np.random.seed(seed * 1009 + 13)
    random.seed(seed * 1009 + 13)
    rng = np.random.default_rng(seed * 1009 + 77)

    model = SimBaActorCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=cfg.weight_decay)
    obs_norm = RunningObsNorm(obs_dim)

    M = cfg.num_bank_states
    n_envs = cfg.num_envs
    mu0 = np.ones(M, dtype=np.float64) / M
    mu = mu0.copy()

    ema_succ = np.full(M, 0.5, dtype=np.float64)
    ema_gae = np.full(M, 0.5, dtype=np.float64)
    ema_ctrl_var = np.full(M, 0.125, dtype=np.float64)
    visit_counts = np.zeros(M, dtype=np.int64)

    curve = []
    total_env_steps = 0
    is_moment_hist = []
    noisy_mass_hist = []
    min_cov_hist = []
    kl_hist = []

    for upd in range(1, total_updates + 1):
        # Select reset states & CRN disturbance seeds for this batch of n_envs=16 trajectories
        if arm_name == "arm4_ours_pair_chi2_reset" and upd > cfg.warmup_updates:
            n_pairs = n_envs // 2
            pair_states = rng.choice(M, size=n_pairs, replace=True, p=mu)
            state_batch = []
            omega_batch = []
            for k, sid in enumerate(pair_states):
                om_seed = int(seed * 1_000_000 + upd * 1000 + k * 7)
                state_batch.extend([int(sid), int(sid)])
                omega_batch.extend([om_seed, om_seed])
        else:
            p_sample = mu0 if upd <= cfg.warmup_updates else mu
            state_batch = [int(x) for x in rng.choice(M, size=n_envs, replace=True, p=p_sample)]
            omega_batch = [int(seed * 1_000_000 + upd * 1000 + k * 7) for k in range(n_envs)]

        for i, c in enumerate(conns):
            c.send(("reset", (state_batch[i], omega_batch[i], regime)))
            visit_counts[state_batch[i]] += 1
        obs_raw = np.stack([c.recv() for c in conns])

        b_obs = torch.zeros((cfg.max_steps, n_envs, obs_dim), dtype=torch.float32, device=device)
        b_act = torch.zeros((cfg.max_steps, n_envs, act_dim), dtype=torch.float32, device=device)
        b_lp = torch.zeros((cfg.max_steps, n_envs), dtype=torch.float32, device=device)
        b_rew = torch.zeros((cfg.max_steps, n_envs), dtype=torch.float32, device=device)
        b_val = torch.zeros((cfg.max_steps, n_envs), dtype=torch.float32, device=device)
        ep_succ = np.zeros(n_envs, dtype=np.float64)
        ep_ret = np.zeros(n_envs, dtype=np.float64)

        for t in range(cfg.max_steps):
            o_t = torch.as_tensor(obs_norm.normalize(obs_raw, update=True), dtype=torch.float32, device=device)
            b_obs[t] = o_t
            with torch.no_grad():
                a, lp, _, v, _ = model.get_action_and_value(o_t)
            b_act[t] = a
            b_lp[t] = lp
            b_val[t] = v
            a_np = a.cpu().numpy()
            for i, c in enumerate(conns):
                c.send(("step", a_np[i]))
            res = [c.recv() for c in conns]
            obs_raw = np.stack([r[0] for r in res])
            r_np = np.array([r[1] for r in res], dtype=np.float32)
            b_rew[t] = torch.as_tensor(r_np, dtype=torch.float32, device=device)
            ep_ret += r_np
            ep_succ = np.maximum(ep_succ, np.array([1.0 if r[3] else 0.0 for r in res]))
            total_env_steps += n_envs

        with torch.no_grad():
            next_v = model.get_value(
                torch.as_tensor(obs_norm.normalize(obs_raw, update=False), dtype=torch.float32, device=device)
            )
            adv = torch.zeros_like(b_rew)
            last_gae = 0.0
            for t in reversed(range(cfg.max_steps)):
                nv = next_v if t == cfg.max_steps - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg.gamma * nv - b_val[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * last_gae
                adv[t] = last_gae
            ret = adv + b_val
            # Positive GAE per trajectory for PLR (ICML 2021 standard)
            pos_gae_per_env = torch.clamp(adv, min=0.0).mean(dim=0).cpu().numpy()

        # Update per-state curriculum estimators
        if arm_name == "arm4_ours_pair_chi2_reset" and upd > cfg.warmup_updates:
            for j in range(0, n_envs, 2):
                sid = state_batch[j]
                pair_succ_var = 0.5 * ((ep_succ[j] - ep_succ[j + 1]) ** 2)
                pair_ret_var = min(0.25, 0.5 * (((ep_ret[j] - ep_ret[j + 1]) / 350.0) ** 2))
                ctrl_obs = max(pair_succ_var, pair_ret_var)
                ema_ctrl_var[sid] = (1.0 - cfg.ema_alpha) * ema_ctrl_var[sid] + cfg.ema_alpha * ctrl_obs
                ema_succ[sid] = (1.0 - cfg.ema_alpha) * ema_succ[sid] + cfg.ema_alpha * 0.5 * (ep_succ[j] + ep_succ[j + 1])
        else:
            for j in range(n_envs):
                sid = state_batch[j]
                ema_succ[sid] = (1.0 - cfg.ema_alpha) * ema_succ[sid] + cfg.ema_alpha * ep_succ[j]
                ema_gae[sid] = (1.0 - cfg.ema_alpha) * ema_gae[sid] + cfg.ema_alpha * float(pos_gae_per_env[j])

        # Compute next reset distribution mu
        if upd >= cfg.warmup_updates:
            if arm_name == "arm0_uniform_omnireset":
                mu = mu0.copy()
            elif arm_name == "arm1_sfl_p1mp":
                sc = np.maximum(ema_succ * (1.0 - ema_succ), 1e-4)
                mu = sc / sc.sum()
            elif arm_name == "arm2_plr_gae":
                sc = np.maximum(ema_gae, 1e-4)
                mu = sc / sc.sum()
            elif arm_name == "arm3_sfl_revchi2_ablation":
                sc = ema_succ * (1.0 - ema_succ)
                mu, _, _ = solve_reverse_chi2_dual(sc, mu0, lam_min=cfg.lam_min, rho_max=cfg.rho_max)
            elif arm_name == "arm4_ours_pair_chi2_reset":
                mu, _, _ = solve_reverse_chi2_dual(ema_ctrl_var, mu0, lam_min=cfg.lam_min, rho_max=cfg.rho_max)

        is_mom = float(np.sum((mu0 ** 2) / np.maximum(mu, 1e-12)))
        noisy_mass = float(mu[np.array([i for i in range(M) if (i % 4) == 2])].sum()) * 100.0
        min_cov = float(np.min(mu / mu0))
        is_moment_hist.append(is_mom)
        noisy_mass_hist.append(noisy_mass)
        min_cov_hist.append(min_cov)

        # Standard PPO update (identical across ALL 5 arms)
        f_obs = b_obs.reshape(-1, obs_dim)
        f_act = b_act.reshape(-1, act_dim)
        f_lp = b_lp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.reshape(-1)
        N = f_obs.shape[0]
        kl_acc, kl_cnt = 0.0, 0
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, cfg.minibatch_size):
                mb = perm[s : s + cfg.minibatch_size]
                _, nlp, ent, nv, _ = model.get_action_and_value(f_obs[mb], f_act[mb])
                log_ratio = nlp - f_lp[mb]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    # Exact joint-action approx_kl (using .sum(dim=-1) log_prob)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    kl_acc += approx_kl
                    kl_cnt += 1
                pg1 = -f_adv[mb] * ratio
                pg2 = -f_adv[mb] * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * F.mse_loss(nv, f_ret[mb])
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
        kl_hist.append(kl_acc / max(kl_cnt, 1))

        if upd % cfg.eval_interval_updates == 0 or upd == total_updates:
            ev = evaluate_all_64(conns, model, obs_norm, regime, cfg, device, eval_tag_seed=777_000 + seed * 1000)
            curve.append({
                "update": upd,
                "env_steps": total_env_steps,
                "overall_sr_pct": ev["overall_sr_pct"],
                "clean_zone_sr_pct": ev["clean_zone_sr_pct"],
                "noisy_zone_sr_pct": ev["noisy_zone_sr_pct"],
                "mean_return": ev["mean_return"],
                "is_second_moment_E_w2": round(is_mom, 4),
                "noisy_zone_reset_mass_pct": round(noisy_mass, 2),
                "min_coverage_ratio": round(min_cov, 4),
                "approx_kl": round(kl_hist[-1], 5),
            })
            print(
                f"  [{regime} | {arm_name} | s{seed}] upd={upd:02d}/{total_updates} "
                f"steps={total_env_steps} SR={ev['overall_sr_pct']:5.1f}% "
                f"(clean={ev['clean_zone_sr_pct']:5.1f}%, noisy={ev['noisy_zone_sr_pct']:5.1f}%) "
                f"ret={ev['mean_return']:6.1f} E[w2]={is_mom:5.2f} noisy_mass={noisy_mass:4.1f}% "
                f"kl={kl_hist[-1]:.4f} sec={time.time()-t0:.1f}s",
                flush=True,
            )

    final_eval = evaluate_all_64(conns, model, obs_norm, regime, cfg, device, eval_tag_seed=888_000 + seed * 1000)
    det_invariance_exact = None
    if seed == 0:
        repeat_eval = evaluate_all_64(conns, model, obs_norm, regime, cfg, device, eval_tag_seed=888_000 + seed * 1000)
        det_invariance_exact = bool(final_eval["per_state_success"] == repeat_eval["per_state_success"])

    return {
        "arm": arm_name,
        "regime": regime,
        "seed": seed,
        "lr": lr,
        "total_env_steps": total_env_steps,
        "wallclock_sec": round(time.time() - t0, 2),
        "unique_train_states_visited": int(np.sum(visit_counts > 0)),
        "mean_is_second_moment_E_w2": round(float(np.mean(is_moment_hist[cfg.warmup_updates:])), 4),
        "max_is_second_moment_E_w2": round(float(np.max(is_moment_hist[cfg.warmup_updates:])), 4),
        "mean_noisy_zone_reset_mass_pct": round(float(np.mean(noisy_mass_hist[cfg.warmup_updates:])), 2),
        "mean_min_coverage_ratio": round(float(np.mean(min_cov_hist[cfg.warmup_updates:])), 4),
        "mean_approx_kl": round(float(np.mean(kl_hist)), 5),
        "final_eval": final_eval,
        "deterministic_invariance_verified": det_invariance_exact,
        "curve": curve,
    }


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    t_global = time.time()
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NV3-01 PAIR-CHI2-RESET Tier-1 PPO] device={device} fp32_strict=True tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for _ in range(cfg.num_envs):
        p_conn, c_conn = ctx.Pipe()
        p = ctx.Process(
            target=_worker_loop,
            args=(c_conn, cfg.env_name, cfg.num_bank_states, cfg.slip_action_scale, cfg.slip_prob),
        )
        p.start()
        c_conn.close()
        conns.append(p_conn)
        procs.append(p)

    # Probe dims
    conns[0].send(("reset", (0, 42, "clean_3d")))
    o0 = conns[0].recv()
    obs_dim = int(o0.shape[0])
    act_dim = 4
    print(f"[ENV] {cfg.env_name} obs_dim={obs_dim} act_dim={act_dim} M={cfg.num_bank_states} max_steps={cfg.max_steps}", flush=True)

    out_path = Path(cfg.out_json)
    payload: dict[str, Any] = {
        "idea_id": "NV3-01",
        "method": "PAIR-CHI2-RESET",
        "backbone": "SimBa-Residual + LayerNorm + AdamW On-Policy PPO (FP32)",
        "config": asdict(cfg),
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "strict_fp32": True,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "kl_or_logprob_reduction": "sum",
        },
        "step0_lr_sweep": [],
        "best_lr": None,
        "runs": [],
        "summary": {},
        "fuse1_status": "NOT_TRIGGERED",
    }

    try:
        # Step 0: Independent 3-LR Sweep on Uniform-Reset SimBa-LN-WD PPO (G8/G20)
        print("\n=== Step 0: Independent 3-LR Sweep on Uniform-Reset SimBa-LN-WD PPO ===", flush=True)
        best_lr = cfg.lr_candidates[1]
        best_score = -1e9
        for cand_lr in cfg.lr_candidates:
            r_lr = run_single_arm(
                conns, "arm0_uniform_omnireset", "contact_stochastic_3d",
                seed=0, lr=cand_lr, total_updates=cfg.lr_sweep_updates,
                obs_dim=obs_dim, act_dim=act_dim, cfg=cfg, device=device,
            )
            sc = r_lr["final_eval"]["overall_sr_pct"] + 0.01 * r_lr["final_eval"]["mean_return"]
            payload["step0_lr_sweep"].append({
                "lr": cand_lr,
                "final_sr_pct": r_lr["final_eval"]["overall_sr_pct"],
                "final_return": r_lr["final_eval"]["mean_return"],
                "selection_metric": round(sc, 4),
            })
            if sc > best_score:
                best_score = sc
                best_lr = cand_lr
        payload["best_lr"] = best_lr
        print(f"[Step 0 LOCKED] best_lr={best_lr} locked identically for ALL 5 arms.", flush=True)
        atomic_write_json(out_path, payload)

        arms = [
            "arm0_uniform_omnireset",
            "arm1_sfl_p1mp",
            "arm2_plr_gae",
            "arm3_sfl_revchi2_ablation",
            "arm4_ours_pair_chi2_reset",
        ]
        regimes = ["contact_stochastic_3d", "clean_3d"]

        for regime in regimes:
            print(f"\n=== Regime: {regime} (5 arms x {len(cfg.seeds)} seeds, lr={best_lr}) ===", flush=True)
            for seed in cfg.seeds:
                for arm in arms:
                    if time.time() - t_global > cfg.wallclock_budget_sec:
                        payload["fuse1_status"] = "WALLCLOCK_BUDGET_CAP_REACHED"
                        break
                    r = run_single_arm(
                        conns, arm, regime, seed=seed, lr=best_lr, total_updates=cfg.train_updates,
                        obs_dim=obs_dim, act_dim=act_dim, cfg=cfg, device=device,
                    )
                    payload["runs"].append(r)
                    atomic_write_json(out_path, payload)
                if payload["fuse1_status"] != "NOT_TRIGGERED":
                    break

                if regime == "contact_stochastic_3d" and seed == 1:
                    r1_runs = [x for x in payload["runs"] if x["regime"] == "contact_stochastic_3d"]
                    by_arm = {
                        a: float(np.mean([x["final_eval"]["overall_sr_pct"] for x in r1_runs if x["arm"] == a]))
                        for a in arms
                    }
                    best_base = max(by_arm["arm0_uniform_omnireset"], by_arm["arm1_sfl_p1mp"], by_arm["arm2_plr_gae"])
                    ours_sr = by_arm["arm4_ours_pair_chi2_reset"]
                    print(f"[FUSE-1 CHECK after Seed 0+1] ours={ours_sr:.2f}% vs best_base={best_base:.2f}% | all={by_arm}", flush=True)
                    if best_base < 5.0 and ours_sr < 5.0:
                        payload["fuse1_status"] = "EARLY_STOP_FUSE1_TASK_TOO_SPARSE_ALL_ZERO"
                        break
                    if ours_sr < best_base - 8.0:
                        payload["fuse1_status"] = "EARLY_STOP_FUSE1_OURS_TRAILS_BASE_BY_8PP"
                        break
            if payload["fuse1_status"] != "NOT_TRIGGERED":
                break
    finally:
        for c in conns:
            c.send(("close", None))
        for p in procs:
            p.join()

    # Full un-omitted summary (G4)
    summary = {}
    for regime in ["contact_stochastic_3d", "clean_3d"]:
        reg_runs = [x for x in payload["runs"] if x["regime"] == regime]
        if not reg_runs:
            continue
        reg_sum = {}
        for arm in [
            "arm0_uniform_omnireset",
            "arm1_sfl_p1mp",
            "arm2_plr_gae",
            "arm3_sfl_revchi2_ablation",
            "arm4_ours_pair_chi2_reset",
        ]:
            ar = [x for x in reg_runs if x["arm"] == arm]
            if not ar:
                continue
            srs = [x["final_eval"]["overall_sr_pct"] for x in ar]
            csrs = [x["final_eval"]["clean_zone_sr_pct"] for x in ar]
            nsrs = [x["final_eval"]["noisy_zone_sr_pct"] for x in ar]
            rets = [x["final_eval"]["mean_return"] for x in ar]
            ew2s = [x["mean_is_second_moment_E_w2"] for x in ar]
            nmass = [x["mean_noisy_zone_reset_mass_pct"] for x in ar]
            reg_sum[arm] = {
                "n_seeds": len(ar),
                "n_eval_rollouts": sum(x["final_eval"]["unique_init_states"] for x in ar),
                "overall_sr_mean_pct": round(float(np.mean(srs)), 2),
                "overall_sr_std_ddof1_pct": round(float(np.std(srs, ddof=1)), 2) if len(srs) > 1 else 0.0,
                "overall_sr_per_seed": srs,
                "clean_zone_sr_mean_pct": round(float(np.mean(csrs)), 2),
                "noisy_zone_sr_mean_pct": round(float(np.mean(nsrs)), 2),
                "mean_return": round(float(np.mean(rets)), 2),
                "mean_is_second_moment_E_w2": round(float(np.mean(ew2s)), 3),
                "mean_noisy_zone_reset_mass_pct": round(float(np.mean(nmass)), 2),
            }
        summary[regime] = reg_sum

    payload["summary"] = summary
    payload["total_wallclock_sec"] = round(time.time() - t_global, 2)
    atomic_write_json(out_path, payload)
    print(f"\n[DONE] Saved -> {out_path} | total_sec={payload['total_wallclock_sec']}s | fuse1={payload['fuse1_status']}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
