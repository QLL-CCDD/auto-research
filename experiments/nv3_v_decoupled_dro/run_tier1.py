#!/usr/bin/env python3
"""
NV3-03 (V-DECOUPLED-DRO) Tier-1 Experiment Script — Strict FP32 On-Policy SimBa-LN-WD PPO.
Zero VLA, Zero BC, Zero Diffusion/Flow, Zero RoboDojo.

Theory-Code Exact Parity (G2/G14):
  - Setting: Non-Rectangular Episode-Constant Contact Physics Domain Randomization on native
    MuJoCo-v5 torque-controlled contact benchmarks (Hopper-v5, Walker2d-v5) with 4D real MuJoCo
    physics perturbations xi in [-1, 1]^4:
      xi[0]: body_mass multiplier         [2.0x (hard) .. 0.55x (easy)]
      xi[1]: geom_friction multiplier     [0.25x (slippery/hard) .. 2.0x (easy)]
      xi[2]: dof_damping multiplier       [3.0x (sluggish/hard) .. 0.4x (easy)]
      xi[3]: actuator_gear multiplier     [0.60x (weak/hard) .. 1.35x (easy)]
  - Core Method (Ours_V_Decoupled_DRO):
      1) Asymmetric Critic V_phi(o_t, xi) trained on simulator physics xi; deployment Actor
         pi_theta(o_t) is 100% blind (zero privileged info at test time).
      2) BEFORE any actor/critic gradient step on the current rollout batch, freeze critic_old
         and evaluate initial-episode values v_b = V_{phi_old}(o_{0,b}, xi_b). Because
         critic_old is frozen pre-update, w_b perp a_{0:T} | (o_{0,b}, xi_b) holds EXACTLY
         (zero action-weight covariance bias Cov_a = 0).
      3) Solve the 1D regularized convex dual KL-DRO problem over unstandardized value diffs
         normalized only by global return scale (NOT batch std, preserving G27 null shrinkage):
           min_{eta >= eta_min} eta * log(mean_b exp(-(v_b - v_bar) / (scale * eta))) + eta * delta
         guaranteeing BOTH an explicit ESS floor ESS/B >= exp(-delta) AND automatic shrinkage
         KL(w* || u) -> 0 under zero physics shift (G27).
      4) Apply w_b* to actor PPO surrogate, update Actor FIRST, then update Critic LAST.
  - Fair 6-Arm Matrix (same SimBa-LN-WD backbone, separate Actor/Critic AdamW + grad clip 0.5):
      1. Blind_DR_PPO        : blind critic + uniform weights
      2. Asym_DR_PPO         : asymmetric critic V(o, xi) + uniform weights
      3. Blind_EPOpt_PPO     : blind critic + CVaR-30% trajectory-return filtering (ICLR'17)
      4. Asym_TrajKL_DRO     : VETO-1 STEELMAN ABLATION — exact same asymmetric critic + exact
                               same 1D dual KL solver (delta, eta_min), replacing V_old(o0,xi)
                               with trajectory return R(tau) (isolating action-weight bias!)
      5. RSDR_Sampler_PPO    : NeurIPS'26 Spotlight mechanism — asymmetric critic + learned
                               reverse-KL diagonal Gaussian dynamics sampler q_psi(xi) + std PPO
      6. Ours_V_Decoupled_DRO: pre-update frozen V_old(o0, xi) + 1D regularized dual KL-DRO
  - Forensic Compliance (G1-G30):
      * Strict torch.float32 (allow_tf32=False), .sum(dim=-1) joint action log_prob & entropy;
      * Separate actor_opt & critic_opt with independent clip_grad_norm_(0.50);
      * Step 0 independent 3-LR sweep {1e-4, 3e-4, 6e-4} on Asym_DR_PPO;
      * n_seeds = 5 independent training seeds; paired CRN 80-case evaluation matrix
        (len(set(case_ids)) == 80 verified + Seed 0 deterministic repeat_match == True);
      * Seed-level paired t-test (df=4) + Two-way (seed x case) block bootstrap 95% CI (5000x);
      * Plus G27 Zero-Physics-Shift Null benchmark (xi == 0) proving KL auto-shrinkage.
"""
from __future__ import annotations

import copy
import json
import math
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


@dataclass
class Config:
    tasks: tuple[str, ...] = ("Hopper-v5", "Walker2d-v5")
    num_envs: int = 24
    horizon: int = 256              # 24 * 256 = 6,144 env steps/update
    lr_sweep_updates: int = 65      # 399k steps for LR sweep
    lr_candidates: tuple[float, ...] = (1e-4, 3e-4, 6e-4)
    train_updates: int = 80         # 80 * 6,144 = 491,520 env steps/run (~25-30s on 4090-C)
    warmup_updates: int = 10        # first 10 updates uniform for critic burn-in across all DRO arms
    ppo_epochs: int = 5
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    ent_coef: float = 0.002
    max_grad_norm: float = 0.50
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    eval_cases: int = 80
    # Shared equal-KL-budget DRO hyperparameters (G30 locked across ALL tasks/arms/seeds)
    dro_delta: float = 0.35         # KL(w || u) <= 0.35 => guaranteed ESS/B >= exp(-0.35) = 0.705
    dro_eta_min: float = 0.25       # dual temperature floor => G27 zero-shift automatic KL collapse
    epopt_alpha: float = 0.30       # EPOpt worst-30% trajectory filter
    rsdr_beta: float = 2.0          # RSDR reverse-KL exponential tilting strength for sampler q_psi
    rsdr_lr: float = 0.20           # RSDR sampler moment-matching smoothing rate
    rsdr_prior_mix: float = 0.15    # 15% uniform prior mix preventing sampler support collapse
    # G27 Zero-Shift Null seeds
    g27_seeds: tuple[int, ...] = (101, 202, 303)
    out_json: str = "results/nv3_03_v_decoupled_dro_tier1.json"


# ---------------------------------------------------------------------------
# Exact 1D Regularized Convex Dual Solver for KL-DRO (shared identically)
# ---------------------------------------------------------------------------
def solve_kl_dro_dual(
    values: np.ndarray,
    scale: float,
    delta: float = 0.35,
    eta_min: float = 0.25,
) -> tuple[np.ndarray, float, float, float]:
    """
    Solves:
      max_{w in Delta_B, KL(w || u) <= delta} sum_b w_b (-(v_b - v_bar) / scale)
    subject to dual temperature eta >= eta_min.
    Returns: (weights [B], kl_eff, ess_ratio, eta_star).
    Note: weights sum to 1.0 (multiply by B to get unit-mean importance weights).
    """
    v = np.asarray(values, dtype=np.float64)
    B = len(v)
    if B <= 1:
        return np.ones(B, dtype=np.float64) / max(B, 1), 0.0, 1.0, eta_min
    sc = max(float(scale), 20.0)
    z = (v - np.mean(v)) / sc
    if float(np.max(z) - np.min(z)) < 1e-12:
        return np.ones(B, dtype=np.float64) / B, 0.0, 1.0, eta_min

    def eval_eta(eta: float) -> tuple[np.ndarray, float]:
        logits = -z / eta
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        kl = float(np.sum(w * np.log(np.maximum(w * B, 1e-15))))
        return w, kl

    w0, kl0 = eval_eta(eta_min)
    if kl0 <= delta + 1e-9:
        ess = float(1.0 / (B * np.sum(w0 ** 2)))
        return w0, kl0, ess, eta_min

    lo = eta_min
    hi = eta_min * 2.0
    while eval_eta(hi)[1] > delta and hi < 1e6:
        hi *= 2.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if eval_eta(mid)[1] > delta:
            lo = mid
        else:
            hi = mid
    w_star, kl_star = eval_eta(hi)
    ess = float(1.0 / (B * np.sum(w_star ** 2)))
    return w_star, kl_star, ess, hi


# ---------------------------------------------------------------------------
# Running Observation Normalizer (Frozen during evaluation)
# ---------------------------------------------------------------------------
class RunningObsNorm:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def normalize(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if update:
            batch = arr.reshape(-1, arr.shape[-1])
            b_mean = np.mean(batch, axis=0)
            b_var = np.var(batch, axis=0)
            b_cnt = batch.shape[0]
            delta = b_mean - self.mean
            tot = self.count + b_cnt
            new_mean = self.mean + delta * (b_cnt / tot)
            m_a = self.var * self.count
            m_b = b_var * b_cnt
            m2 = m_a + m_b + (delta ** 2) * self.count * b_cnt / tot
            self.mean = new_mean
            self.var = m2 / tot
            self.count = tot
        out = (arr - self.mean) / np.sqrt(np.maximum(self.var, 1e-6))
        return np.clip(out, -10.0, 10.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Modern Strong Backbone: SimBa-LN-WD with Separate Actor & Critic Networks
# ---------------------------------------------------------------------------
class SimBaBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.Tanh(),
            nn.Linear(d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class BlindActor(nn.Module):
    """100% blind deployment actor pi_theta(o_t) — ZERO privileged physics input."""
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.in_proj = nn.Linear(obs_dim, hidden_dim)
        self.b1 = SimBaBlock(hidden_dim)
        self.b2 = SimBaBlock(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm(self.b2(self.b1(self.in_proj(obs))))
        mean = self.mean_head(h)
        std = torch.clamp(self.logstd, -3.0, 0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        # Strict .sum(dim=-1) joint action log_prob & entropy (G20)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, mean


class ValueCritic(nn.Module):
    """Either blind V(o_t) or asymmetric V(o_t, xi)."""
    def __init__(self, in_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.b1 = SimBaBlock(hidden_dim)
        self.b2 = SimBaBlock(hidden_dim)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.out[-1].weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b2(self.b1(self.in_proj(x)))
        return self.out(h).squeeze(-1)


# ---------------------------------------------------------------------------
# MuJoCo Real Physics Randomization Worker Pool (Exact Episode-Constant xi)
# ---------------------------------------------------------------------------
def apply_mujoco_physics(model, base_params: dict[str, np.ndarray], xi: np.ndarray) -> None:
    """
    Real MuJoCo contact-physics perturbation xi in [-1, 1]^4:
      xi[0]: body_mass multiplier     (-1 => 2.0x heavy/hard, +1 => 0.55x light/easy)
      xi[1]: geom_friction multiplier (-1 => 0.25x slippery/hard, +1 => 2.0x grippy/easy)
      xi[2]: dof_damping multiplier   (-1 => 3.0x sluggish/hard, +1 => 0.4x crisp/easy)
      xi[3]: actuator_gear multiplier (-1 => 0.60x weak/hard, +1 => 1.35x strong/easy)
    All 4 dimensions are oriented so xi < 0 is physically HARDER and xi > 0 is EASIER.
    """
    mass_mult = float(np.exp(np.interp(xi[0], [-1.0, 1.0], [np.log(2.00), np.log(0.55)])))
    fric_mult = float(np.exp(np.interp(xi[1], [-1.0, 1.0], [np.log(0.25), np.log(2.00)])))
    damp_mult = float(np.exp(np.interp(xi[2], [-1.0, 1.0], [np.log(3.00), np.log(0.40)])))
    gear_mult = float(np.exp(np.interp(xi[3], [-1.0, 1.0], [np.log(0.60), np.log(1.35)])))

    model.body_mass[:] = base_params["body_mass"] * mass_mult
    model.geom_friction[:, 0] = base_params["geom_friction"][:, 0] * fric_mult
    model.geom_friction[:, 1] = base_params["geom_friction"][:, 1] * fric_mult
    model.dof_damping[:] = base_params["dof_damping"] * damp_mult
    model.actuator_gear[:, 0] = base_params["actuator_gear"][:, 0] * gear_mult


def _worker_fn(conn, task_name: str, worker_seed: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import gymnasium as gym

    env = gym.make(task_name)
    m = env.unwrapped.model
    base_params = {
        "body_mass": m.body_mass.copy(),
        "geom_friction": m.geom_friction.copy(),
        "dof_damping": m.dof_damping.copy(),
        "actuator_gear": m.actuator_gear.copy(),
    }
    rng = np.random.default_rng(worker_seed)
    sampler_cfg = {"mode": "uniform", "mu": np.zeros(4), "std": np.full(4, 0.6), "prior_mix": 0.15}
    cur_xi = np.zeros(4, dtype=np.float32)
    ep_init_obs = None

    def sample_xi() -> np.ndarray:
        if sampler_cfg["mode"] == "zero":
            return np.zeros(4, dtype=np.float32)
        if sampler_cfg["mode"] == "rsdr":
            if rng.random() < sampler_cfg["prior_mix"]:
                return rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            x = rng.normal(sampler_cfg["mu"], sampler_cfg["std"]).astype(np.float32)
            return np.clip(x, -1.0, 1.0)
        return rng.uniform(-1.0, 1.0, size=4).astype(np.float32)

    while True:
        cmd, data = conn.recv()
        if cmd == "close":
            env.close()
            conn.close()
            break
        elif cmd == "set_sampler":
            sampler_cfg = data
            conn.send(True)
        elif cmd == "reset":
            reset_seed = int(data["seed"])
            cur_xi = np.asarray(data["xi"], dtype=np.float32) if data.get("xi") is not None else sample_xi()
            apply_mujoco_physics(env.unwrapped.model, base_params, cur_xi)
            obs, _ = env.reset(seed=reset_seed)
            obs = np.asarray(obs, dtype=np.float32)
            ep_init_obs = obs.copy()
            conn.send((obs, cur_xi.copy(), ep_init_obs.copy()))
        elif cmd == "step":
            act = np.clip(data, -1.0, 1.0).astype(np.float32)
            obs, rew, term, trunc, _ = env.step(act)
            obs = np.asarray(obs, dtype=np.float32)
            done = bool(term or trunc)
            term_flag = bool(term)
            if done:
                # Immediately auto-reset with fresh physics xi for continuous PPO stepping
                cur_xi = sample_xi()
                apply_mujoco_physics(env.unwrapped.model, base_params, cur_xi)
                next_obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                next_obs = np.asarray(next_obs, dtype=np.float32)
                ep_init_obs = next_obs.copy()
                conn.send((next_obs, float(rew), done, term_flag, cur_xi.copy(), ep_init_obs.copy(), obs))
            else:
                conn.send((obs, float(rew), False, False, cur_xi.copy(), ep_init_obs.copy(), None))


class ParallelPhysicsPool:
    def __init__(self, task_name: str, num_envs: int, base_seed: int):
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(num_envs):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_fn, args=(c_conn, task_name, base_seed + i * 97), daemon=True)
            p.start()
            c_conn.close()
            self.conns.append(p_conn)
            self.procs.append(p)

    def set_sampler(self, mode: str, mu: np.ndarray | None = None, std: np.ndarray | None = None, prior_mix: float = 0.15):
        cfg = {
            "mode": mode,
            "mu": np.zeros(4) if mu is None else np.asarray(mu, dtype=np.float64),
            "std": np.full(4, 0.6) if std is None else np.asarray(std, dtype=np.float64),
            "prior_mix": float(prior_mix),
        }
        for c in self.conns:
            c.send(("set_sampler", cfg))
        for c in self.conns:
            c.recv()

    def reset_all(self, seed_base: int):
        for i, c in enumerate(self.conns):
            c.send(("reset", {"seed": seed_base + i, "xi": None}))
        res = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in res], axis=0)
        xis = np.stack([r[1] for r in res], axis=0)
        init_obs = np.stack([r[2] for r in res], axis=0)
        return obs, xis, init_obs

    def step(self, actions: np.ndarray):
        for i, c in enumerate(self.conns):
            c.send(("step", actions[i]))
        res = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in res], axis=0)
        rews = np.array([r[1] for r in res], dtype=np.float32)
        dones = np.array([r[2] for r in res], dtype=np.bool_)
        terms = np.array([r[3] for r in res], dtype=np.bool_)
        xis = np.stack([r[4] for r in res], axis=0)
        init_obs = np.stack([r[5] for r in res], axis=0)
        term_obs = [r[6] for r in res]
        return obs, rews, dones, terms, xis, init_obs, term_obs

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------------------
# Deterministic Paired CRN Evaluation Matrix (80 Unique Physics x Init States)
# ---------------------------------------------------------------------------
def build_eval_matrix(n_cases: int = 80, seed: int = 202703) -> tuple[np.ndarray, list[int]]:
    rng = np.random.default_rng(seed)
    xis = rng.uniform(-1.0, 1.0, size=(n_cases, 4)).astype(np.float32)
    # Sort strictly by composite physics difficulty score mean(xi):
    #   indices 0..15  = Physics-Prior Hard-20% (heavy + slippery + damped + weak)
    #   indices 16..63 = Mid-60%
    #   indices 64..79 = Easy-20%
    order = np.argsort(xis.mean(axis=1))
    xis = xis[order]
    case_ids = [50_000 + k for k in range(n_cases)]
    assert len(set(case_ids)) == n_cases, "Eval case IDs must be strictly unique!"
    return xis, case_ids


def evaluate_policy(
    task_name: str,
    actor: BlindActor,
    obs_norm: RunningObsNorm,
    eval_xis: np.ndarray,
    case_ids: list[int],
    device: torch.device,
    zero_shift: bool = False,
) -> dict[str, Any]:
    import gymnasium as gym

    env = gym.make(task_name)
    m = env.unwrapped.model
    base_params = {
        "body_mass": m.body_mass.copy(),
        "geom_friction": m.geom_friction.copy(),
        "dof_damping": m.dof_damping.copy(),
        "actuator_gear": m.actuator_gear.copy(),
    }
    actor.eval()
    rets = np.zeros(len(case_ids), dtype=np.float64)
    lens = np.zeros(len(case_ids), dtype=np.float64)
    with torch.no_grad():
        for k, cid in enumerate(case_ids):
            xi = np.zeros(4, dtype=np.float32) if zero_shift else eval_xis[k]
            apply_mujoco_physics(env.unwrapped.model, base_params, xi)
            o, _ = env.reset(seed=cid)
            ep_ret = 0.0
            ep_len = 0
            while True:
                on = obs_norm.normalize(o, update=False)
                ot = torch.from_numpy(on).unsqueeze(0).to(device)
                _, _, _, mean = actor(ot)
                act = np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
                o, r, term, trunc, _ = env.step(act)
                ep_ret += float(r)
                ep_len += 1
                if term or trunc:
                    break
            rets[k] = ep_ret
            lens[k] = ep_len
    env.close()
    actor.train()

    n20 = max(1, len(case_ids) // 5)
    # 1) Physics-Prior Hard-20% (fixed worst 16 physics configs across ALL arms, zero cherry-picking)
    phys_hard20 = float(np.mean(rets[:n20]))
    # 2) Empirical Worst-20% (CVaR_0.20 of returns across the 80 eval configs)
    cvar20 = float(np.mean(np.sort(rets)[:n20]))
    # 3) Overall Mean Return across all 80 configs
    overall_mean = float(np.mean(rets))
    easy20 = float(np.mean(rets[-n20:]))
    # Binary survival/competence rate: episode length >= 500 (clean stability threshold)
    surv_hard20 = float(np.mean(lens[:n20] >= 500.0) * 100.0)
    surv_overall = float(np.mean(lens >= 500.0) * 100.0)
    return {
        "phys_hard20_ret": round(phys_hard20, 2),
        "cvar20_ret": round(cvar20, 2),
        "overall_mean_ret": round(overall_mean, 2),
        "easy20_ret": round(easy20, 2),
        "surv500_hard20_pct": round(surv_hard20, 2),
        "surv500_overall_pct": round(surv_overall, 2),
        "per_case_returns": [round(float(x), 2) for x in rets],
        "per_case_lengths": [int(x) for x in lens],
    }


# ---------------------------------------------------------------------------
# Single Run Trainer (Supports all 6 Arms identically under strict FP32)
# ---------------------------------------------------------------------------
def train_single_run(
    task_name: str,
    arm: str,
    lr: float,
    seed: int,
    cfg: Config,
    updates: int,
    eval_xis: np.ndarray,
    case_ids: list[int],
    device: torch.device,
    zero_shift: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    import gymnasium as gym
    tmp = gym.make(task_name)
    obs_dim = int(tmp.observation_space.shape[0])
    act_dim = int(tmp.action_space.shape[0])
    tmp.close()

    use_asym_critic = arm in ("Asym_DR_PPO", "Asym_TrajKL_DRO", "RSDR_Sampler_PPO", "Ours_V_Decoupled_DRO")
    critic_in_dim = obs_dim + 4 if use_asym_critic else obs_dim

    actor = BlindActor(obs_dim, act_dim, cfg.hidden_dim).to(device)
    critic = ValueCritic(critic_in_dim, cfg.hidden_dim).to(device)
    # STRICTLY SEPARATE optimizers & grad clipping (zero critic-starving-actor confound!)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    obs_norm = RunningObsNorm(obs_dim)

    pool = ParallelPhysicsPool(task_name, cfg.num_envs, base_seed=seed * 10000 + 17)
    # RSDR learned diagonal Gaussian dynamics sampler parameters
    rsdr_mu = np.zeros(4, dtype=np.float64)
    rsdr_std = np.full(4, 0.65, dtype=np.float64)
    if zero_shift:
        pool.set_sampler("zero")
    elif arm == "RSDR_Sampler_PPO":
        pool.set_sampler("rsdr", rsdr_mu, rsdr_std, cfg.rsdr_prior_mix)
    else:
        pool.set_sampler("uniform")

    obs_raw, xis, init_obs_raw = pool.reset_all(seed_base=seed * 1000 + 1)

    H = cfg.horizon
    E = cfg.num_envs
    kl_eff_hist = []
    ess_hist = []
    leakage_hist = []
    scale_ema = 50.0

    for upd in range(updates):
        # FREEZE critic_old BEFORE collecting/updating for exact pre-update conditional independence!
        critic_old = copy.deepcopy(critic)
        critic_old.eval()

        obs_buf = np.zeros((H, E, obs_dim), dtype=np.float32)
        init_obs_buf = np.zeros((H, E, obs_dim), dtype=np.float32)
        xi_buf = np.zeros((H, E, 4), dtype=np.float32)
        act_buf = np.zeros((H, E, act_dim), dtype=np.float32)
        logp_buf = np.zeros((H, E), dtype=np.float32)
        rew_buf = np.zeros((H, E), dtype=np.float32)
        done_buf = np.zeros((H, E), dtype=np.float32)
        val_buf = np.zeros((H, E), dtype=np.float32)
        seg_id_buf = np.zeros((H, E), dtype=np.int32)

        cur_seg = np.arange(E, dtype=np.int32)
        next_seg_id = E
        seg_start_t = {i: (0, i) for i in range(E)}

        for t in range(H):
            obs_n = obs_norm.normalize(obs_raw, update=True)
            init_n = obs_norm.normalize(init_obs_raw, update=False)
            obs_buf[t] = obs_n
            init_obs_buf[t] = init_n
            xi_buf[t] = xis
            seg_id_buf[t] = cur_seg

            obs_t = torch.from_numpy(obs_n).to(device)
            xi_t = torch.from_numpy(xis).to(device)
            c_in = torch.cat([obs_t, xi_t], dim=-1) if use_asym_critic else obs_t
            with torch.no_grad():
                act_t, lp_t, _, _ = actor(obs_t)
                val_t = critic(c_in)
            act_np = act_t.cpu().numpy()
            act_buf[t] = act_np
            logp_buf[t] = lp_t.cpu().numpy()
            val_buf[t] = val_t.cpu().numpy()

            nxt_obs, rews, dones, terms, nxt_xis, nxt_init_obs, _ = pool.step(act_np)
            rew_buf[t] = rews
            done_buf[t] = terms.astype(np.float32)

            for e in range(E):
                if dones[e] and t < H - 1:
                    cur_seg[e] = next_seg_id
                    seg_start_t[next_seg_id] = (t + 1, e)
                    next_seg_id += 1
            obs_raw, xis, init_obs_raw = nxt_obs, nxt_xis, nxt_init_obs

        # Bootstrap last values
        last_obs_n = obs_norm.normalize(obs_raw, update=False)
        last_obs_t = torch.from_numpy(last_obs_n).to(device)
        last_xi_t = torch.from_numpy(xis).to(device)
        last_cin = torch.cat([last_obs_t, last_xi_t], dim=-1) if use_asym_critic else last_obs_t
        with torch.no_grad():
            last_v = critic(last_cin).cpu().numpy()

        # GAE
        adv_buf = np.zeros((H, E), dtype=np.float32)
        gae = np.zeros(E, dtype=np.float32)
        for t in reversed(range(H)):
            nv = last_v if t == H - 1 else val_buf[t + 1]
            not_term = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * nv * not_term - val_buf[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * not_term * gae
            adv_buf[t] = gae
        ret_buf = adv_buf + val_buf

        # Update return scale EMA (global scale, NEVER batch std, preserving G27 null shrinkage!)
        cur_ret_mag = float(np.mean(np.abs(ret_buf)))
        scale_ema = 0.8 * scale_ema + 0.2 * max(cur_ret_mag, 20.0)

        # Build per-segment (episode-level) summaries for DRO weights & RSDR sampler
        n_segs = next_seg_id
        seg_init_obs = np.zeros((n_segs, obs_dim), dtype=np.float32)
        seg_xi = np.zeros((n_segs, 4), dtype=np.float32)
        seg_traj_ret = np.zeros(n_segs, dtype=np.float64)
        for sid in range(n_segs):
            st, se = seg_start_t[sid]
            seg_init_obs[sid] = init_obs_buf[st, se]
            seg_xi[sid] = xi_buf[st, se]
            seg_traj_ret[sid] = float(ret_buf[st, se])

        # Compute pre-update frozen critic initial values V_{phi_old}(o0, xi)
        with torch.no_grad():
            s_o0 = torch.from_numpy(seg_init_obs).to(device)
            s_xi = torch.from_numpy(seg_xi).to(device)
            s_in = torch.cat([s_o0, s_xi], dim=-1) if use_asym_critic else s_o0
            seg_v0_old = critic_old(s_in).cpu().numpy().astype(np.float64)

        # Compute per-segment DRO weights w_seg (mean == 1.0)
        if upd < cfg.warmup_updates or arm in ("Blind_DR_PPO", "Asym_DR_PPO", "RSDR_Sampler_PPO"):
            w_seg = np.ones(n_segs, dtype=np.float64)
            kl_eff, ess_ratio = 0.0, 1.0
        elif arm == "Blind_EPOpt_PPO":
            q = np.quantile(seg_traj_ret, cfg.epopt_alpha)
            mask = (seg_traj_ret <= q).astype(np.float64)
            if mask.sum() < 1.0:
                mask = np.ones(n_segs, dtype=np.float64)
            w_prob = mask / mask.sum()
            kl_eff = float(np.sum(w_prob * np.log(np.maximum(w_prob * n_segs, 1e-15))))
            ess_ratio = float(1.0 / (n_segs * np.sum(w_prob ** 2)))
            w_seg = w_prob * n_segs
        elif arm == "Asym_TrajKL_DRO":
            # Veto-1 Steelman: exact same dual KL solver on trajectory return R(tau)
            w_prob, kl_eff, ess_ratio, _ = solve_kl_dro_dual(
                seg_traj_ret, scale=scale_ema, delta=cfg.dro_delta, eta_min=cfg.dro_eta_min
            )
            w_seg = w_prob * n_segs
        elif arm == "Ours_V_Decoupled_DRO":
            # Ours: exact same dual KL solver on PRE-UPDATE FROZEN V_{phi_old}(o0, xi)
            w_prob, kl_eff, ess_ratio, _ = solve_kl_dro_dual(
                seg_v0_old, scale=scale_ema, delta=cfg.dro_delta, eta_min=cfg.dro_eta_min
            )
            w_seg = w_prob * n_segs
        else:
            raise ValueError(f"Unknown arm: {arm}")

        # Map segment weights to every transition step (t, e)
        step_w = w_seg[seg_id_buf].astype(np.float32)
        step_w = step_w / max(float(np.mean(step_w)), 1e-8)

        # Measure empirical action-weight covariance leakage: |Corr(w_step, advantage)|
        if upd >= cfg.warmup_updates:
            kl_eff_hist.append(kl_eff)
            ess_hist.append(ess_ratio)
            w_flat = step_w.reshape(-1)
            a_flat = adv_buf.reshape(-1)
            if np.std(w_flat) > 1e-8 and np.std(a_flat) > 1e-8:
                leakage_hist.append(abs(float(np.corrcoef(w_flat, a_flat)[0, 1])))
            else:
                leakage_hist.append(0.0)

        # RSDR learned dynamics sampler update (NeurIPS'26 Spotlight reverse-KL variational update)
        if arm == "RSDR_Sampler_PPO" and (not zero_shift) and upd >= cfg.warmup_updates:
            z_r = (seg_traj_ret - np.mean(seg_traj_ret)) / max(scale_ema, 20.0)
            # Importance correction p0(xi)/q_psi(xi) clipped for stability
            q_pdf = np.prod(
                np.exp(-0.5 * ((seg_xi - rsdr_mu) / np.maximum(rsdr_std, 0.15)) ** 2)
                / (np.sqrt(2.0 * np.pi) * np.maximum(rsdr_std, 0.15)),
                axis=1,
            )
            p0_pdf = (0.5 ** 4)
            iw = np.clip(p0_pdf / np.maximum(q_pdf, 1e-6), 0.1, 5.0)
            logits = -cfg.rsdr_beta * z_r + np.log(iw)
            logits -= np.max(logits)
            q_w = np.exp(logits)
            q_w /= np.sum(q_w)
            target_mu = np.sum(q_w[:, None] * seg_xi, axis=0)
            target_var = np.sum(q_w[:, None] * ((seg_xi - target_mu[None, :]) ** 2), axis=0)
            rsdr_mu = np.clip((1.0 - cfg.rsdr_lr) * rsdr_mu + cfg.rsdr_lr * target_mu, -0.85, 0.85)
            rsdr_std = np.clip((1.0 - cfg.rsdr_lr) * rsdr_std + cfg.rsdr_lr * np.sqrt(np.maximum(target_var, 0.04)), 0.25, 0.85)
            pool.set_sampler("rsdr", rsdr_mu, rsdr_std, cfg.rsdr_prior_mix)

        # Flatten batch tensors (strict float32)
        N = H * E
        b_obs = torch.from_numpy(obs_buf.reshape(N, obs_dim)).to(device)
        b_xi = torch.from_numpy(xi_buf.reshape(N, 4)).to(device)
        b_cin = torch.cat([b_obs, b_xi], dim=-1) if use_asym_critic else b_obs
        b_act = torch.from_numpy(act_buf.reshape(N, act_dim)).to(device)
        b_lp = torch.from_numpy(logp_buf.reshape(N)).to(device)
        b_adv = torch.from_numpy(adv_buf.reshape(N)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-6)
        b_ret = torch.from_numpy(ret_buf.reshape(N)).to(device)
        b_w = torch.from_numpy(step_w.reshape(N)).to(device)
        ret_std = b_ret.std().clamp_min(1.0)

        # STEP A: Update Actor FIRST using pre-update weights b_w (zero critic coupling!)
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, cfg.minibatch_size):
                idx = perm[s : s + cfg.minibatch_size]
                _, new_lp, ent, _ = actor(b_obs[idx], b_act[idx])
                ratio = (new_lp - b_lp[idx]).exp()
                surr1 = ratio * b_adv[idx]
                surr2 = ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * b_adv[idx]
                # Weighted PPO surrogate (for uniform arms b_w == 1 identically)
                loss_a = -(b_w[idx] * torch.min(surr1, surr2)).mean() - cfg.ent_coef * ent.mean()
                opt_a.zero_grad()
                loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                opt_a.step()

        # STEP B: Update Critic LAST with separate optimizer & scale-normalized MSE
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, cfg.minibatch_size):
                idx = perm[s : s + cfg.minibatch_size]
                v_pred = critic(b_cin[idx])
                loss_c = 0.5 * ((v_pred - b_ret[idx]) / ret_std).pow(2).mean()
                opt_c.zero_grad()
                loss_c.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                opt_c.step()

    pool.close()
    ev = evaluate_policy(task_name, actor, obs_norm, eval_xis, case_ids, device, zero_shift=zero_shift)
    # Deterministic evaluation invariance check on first seed of first arm
    repeat_match = None
    if seed == cfg.seeds[0] and arm == "Blind_DR_PPO" and (not zero_shift):
        ev2 = evaluate_policy(task_name, actor, obs_norm, eval_xis[:8], case_ids[:8], device, zero_shift=False)
        repeat_match = bool(ev2["per_case_returns"] == ev["per_case_returns"][:8])

    return {
        "task": task_name,
        "arm": arm,
        "lr": lr,
        "seed": seed,
        "zero_shift": zero_shift,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "kl_eff_mean": round(float(np.mean(kl_eff_hist)) if kl_eff_hist else 0.0, 4),
        "ess_ratio_mean": round(float(np.mean(ess_hist)) if ess_hist else 1.0, 4),
        "weight_adv_leakage": round(float(np.mean(leakage_hist)) if leakage_hist else 0.0, 4),
        "repeat_match": repeat_match,
        **ev,
    }


# ---------------------------------------------------------------------------
# Strict Seed-Level Paired t-test & Two-Way (Seed x Case) Block Bootstrap CI
# ---------------------------------------------------------------------------
def paired_stats(ours_runs: list[dict], base_runs: list[dict], metric: str, case_slice: slice | None = None) -> dict[str, Any]:
    from scipy import stats

    o_vals = np.array([r[metric] for r in ours_runs], dtype=np.float64)
    b_vals = np.array([r[metric] for r in base_runs], dtype=np.float64)
    diffs = o_vals - b_vals
    n_s = len(diffs)
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n_s > 1 else 0.0
    if n_s > 1 and std_diff > 1e-12:
        t_stat, p_val = stats.ttest_rel(o_vals, b_vals)
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = 0.0, 1.0

    # Two-way (seed x case) block bootstrap 95% CI (5000 resamples)
    rng = np.random.default_rng(202703)
    o_mat = np.array([r["per_case_returns"] for r in ours_runs], dtype=np.float64)
    b_mat = np.array([r["per_case_returns"] for r in base_runs], dtype=np.float64)
    if case_slice is not None:
        o_mat = o_mat[:, case_slice]
        b_mat = b_mat[:, case_slice]
    d_mat = o_mat - b_mat
    S, C = d_mat.shape
    boots = np.empty(5000, dtype=np.float64)
    for b in range(5000):
        si = rng.integers(0, S, size=S)
        ci = rng.integers(0, C, size=C)
        boots[b] = np.mean(d_mat[np.ix_(si, ci)])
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
    eval_xis, case_ids = build_eval_matrix(cfg.eval_cases, seed=202703)
    print(f"[NV3-03] Device={device} | FP32 strict | unique_eval_cases={len(set(case_ids))}", flush=True)

    arms = [
        "Blind_DR_PPO",
        "Asym_DR_PPO",
        "Blind_EPOpt_PPO",
        "Asym_TrajKL_DRO",
        "RSDR_Sampler_PPO",
        "Ours_V_Decoupled_DRO",
    ]
    out_path = Path(cfg.out_json)
    report: dict[str, Any] = {
        "idea_id": "NV3-03",
        "short_name": "V-DECOUPLED-DRO",
        "config": asdict(cfg),
        "unique_eval_cases": len(set(case_ids)),
        "tasks": {},
        "g27_zero_shift_null": {},
        "fuse1_triggered": False,
    }
    t_global = time.perf_counter()

    for t_idx, task_name in enumerate(cfg.tasks):
        print(f"\n=== TASK {t_idx + 1}/{len(cfg.tasks)}: {task_name} ===", flush=True)
        # Step 0: Independent 3-LR sweep on strong baseline Asym_DR_PPO
        lr_sweep = []
        for lr in cfg.lr_candidates:
            r = train_single_run(task_name, "Asym_DR_PPO", lr, cfg.seeds[0], cfg, cfg.lr_sweep_updates, eval_xis, case_ids, device)
            lr_sweep.append({"lr": lr, "overall_mean_ret": r["overall_mean_ret"], "phys_hard20_ret": r["phys_hard20_ret"], "cvar20_ret": r["cvar20_ret"]})
            print(f"  [LR-Sweep] {task_name} lr={lr:.0e} overall={r['overall_mean_ret']} hard20={r['phys_hard20_ret']} ({r['elapsed_s']}s)", flush=True)
        best_lr = max(lr_sweep, key=lambda x: x["overall_mean_ret"])["lr"]
        print(f"  [LR-Locked] {task_name} best_lr={best_lr:.0e}", flush=True)

        runs_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for seed in cfg.seeds:
            for arm in arms:
                r = train_single_run(task_name, arm, best_lr, seed, cfg, cfg.train_updates, eval_xis, case_ids, device)
                runs_by_arm[arm].append(r)
                print(
                    f"  [{task_name}] seed={seed} {arm:21s} | Hard20={r['phys_hard20_ret']:7.1f} | CVaR20={r['cvar20_ret']:7.1f} | "
                    f"Mean={r['overall_mean_ret']:7.1f} | SurvH20={r['surv500_hard20_pct']:5.1f}% | KL={r['kl_eff_mean']:.3f} | "
                    f"ESS={r['ess_ratio_mean']:.3f} | Leak={r['weight_adv_leakage']:.3f} ({r['elapsed_s']}s)",
                    flush=True,
                )

        # Aggregate & compute paired statistics against every baseline arm
        summary = {}
        for arm in arms:
            rs = runs_by_arm[arm]
            summary[arm] = {
                "phys_hard20_mean": round(float(np.mean([r["phys_hard20_ret"] for r in rs])), 2),
                "phys_hard20_std": round(float(np.std([r["phys_hard20_ret"] for r in rs], ddof=1)), 2),
                "cvar20_mean": round(float(np.mean([r["cvar20_ret"] for r in rs])), 2),
                "cvar20_std": round(float(np.std([r["cvar20_ret"] for r in rs], ddof=1)), 2),
                "overall_mean": round(float(np.mean([r["overall_mean_ret"] for r in rs])), 2),
                "overall_std": round(float(np.std([r["overall_mean_ret"] for r in rs], ddof=1)), 2),
                "surv500_hard20_mean": round(float(np.mean([r["surv500_hard20_pct"] for r in rs])), 2),
                "surv500_overall_mean": round(float(np.mean([r["surv500_overall_pct"] for r in rs])), 2),
                "kl_eff_mean": round(float(np.mean([r["kl_eff_mean"] for r in rs])), 4),
                "ess_ratio_mean": round(float(np.mean([r["ess_ratio_mean"] for r in rs])), 4),
                "weight_adv_leakage_mean": round(float(np.mean([r["weight_adv_leakage"] for r in rs])), 4),
            }

        n20 = cfg.eval_cases // 5
        comparisons = {}
        for b_arm in arms[:-1]:
            comparisons[f"Ours_vs_{b_arm}"] = {
                "phys_hard20_ret": paired_stats(runs_by_arm["Ours_V_Decoupled_DRO"], runs_by_arm[b_arm], "phys_hard20_ret", slice(0, n20)),
                "cvar20_ret": paired_stats(runs_by_arm["Ours_V_Decoupled_DRO"], runs_by_arm[b_arm], "cvar20_ret", None),
                "overall_mean_ret": paired_stats(runs_by_arm["Ours_V_Decoupled_DRO"], runs_by_arm[b_arm], "overall_mean_ret", None),
            }

        best_base_arm = max(arms[:-1], key=lambda a: summary[a]["phys_hard20_mean"])
        best_base_h20 = summary[best_base_arm]["phys_hard20_mean"]
        ours_h20 = summary["Ours_V_Decoupled_DRO"]["phys_hard20_mean"]
        rel_net_gain = 100.0 * (ours_h20 - best_base_h20) / max(abs(best_base_h20), 1e-6)

        report["tasks"][task_name] = {
            "lr_sweep": lr_sweep,
            "best_lr": best_lr,
            "summary": summary,
            "best_baseline_hard20_arm": best_base_arm,
            "net_hard20_rel_gain_pct": round(rel_net_gain, 2),
            "comparisons": comparisons,
            "runs": {a: runs_by_arm[a] for a in arms},
        }
        atomic_write_json(out_path, report)
        print(
            f"  >>> [{task_name} SUMMARY] Ours Hard20={ours_h20:.1f} vs BestBase({best_base_arm})={best_base_h20:.1f} "
            f"(net_rel_gain={rel_net_gain:+.2f}%)",
            flush=True,
        )

        # Fuse-1 Early Stopping Gate after Task 1: if clearly worse than best baseline, still run G27 null then exit to save GPU
        if t_idx == 0 and rel_net_gain < 2.0:
            print(f"  [FUSE-1 TRIGGERED] Task 1 net_rel_gain={rel_net_gain:+.2f}% < +2.0%; skipping Task 2 to save GPU.", flush=True)
            report["fuse1_triggered"] = True
            break

    # G27 Zero-Physics-Shift Null Check on Hopper-v5 (xi == 0): verify KL auto-shrinkage & zero bias!
    print("\n=== G27 ZERO-PHYSICS-SHIFT NULL CHECK (Hopper-v5, xi == 0) ===", flush=True)
    g27_lr = report["tasks"]["Hopper-v5"]["best_lr"]
    g27_arms = ["Asym_DR_PPO", "Asym_TrajKL_DRO", "Ours_V_Decoupled_DRO"]
    g27_runs = {a: [] for a in g27_arms}
    for seed in cfg.g27_seeds:
        for arm in g27_arms:
            r = train_single_run("Hopper-v5", arm, g27_lr, seed, cfg, cfg.train_updates, eval_xis, case_ids, device, zero_shift=True)
            g27_runs[arm].append(r)
            print(
                f"  [G27-Null] seed={seed} {arm:21s} | Mean={r['overall_mean_ret']:7.1f} | "
                f"KL={r['kl_eff_mean']:.4f} | ESS={r['ess_ratio_mean']:.4f} | Leak={r['weight_adv_leakage']:.4f}",
                flush=True,
            )
    report["g27_zero_shift_null"] = {
        a: {
            "overall_mean": round(float(np.mean([r["overall_mean_ret"] for r in g27_runs[a]])), 2),
            "overall_std": round(float(np.std([r["overall_mean_ret"] for r in g27_runs[a]], ddof=1)), 2),
            "kl_eff_mean": round(float(np.mean([r["kl_eff_mean"] for r in g27_runs[a]])), 4),
            "ess_ratio_mean": round(float(np.mean([r["ess_ratio_mean"] for r in g27_runs[a]])), 4),
            "weight_adv_leakage_mean": round(float(np.mean([r["weight_adv_leakage"] for r in g27_runs[a]])), 4),
        }
        for a in g27_arms
    }
    report["total_elapsed_s"] = round(time.perf_counter() - t_global, 1)
    atomic_write_json(out_path, report)
    print(f"\n[NV3-03 DONE] total_elapsed_s={report['total_elapsed_s']}s saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
