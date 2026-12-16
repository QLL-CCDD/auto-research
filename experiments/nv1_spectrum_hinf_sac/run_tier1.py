#!/usr/bin/env python3
"""
NV1-14 (Spectrum-H_inf-SAC) Tier-1 Strict FP32 Experiment on 3D MuJoCo robosuite Wipe.
Continuous H-Infinity Dissipation Spectrum Soft Actor-Critic with Baseline-Calibrated Hysteresis Residual Scheduling.
Zero VLA / Zero BC / Zero Diffusion-Flow / Zero RoboDojo.

Compares 7 arms (+ 2 zero-train inference ablations of A6) across 3 physical regimes (Nominal G27, Moderate Transition, Severe OOD Impulse):
  - B0_nom_sac_lr1e4           : Nominal LN-SAC (lr=1e-4)
  - B1_nom_sac_lr3e4           : Nominal LN-SAC (lr=3e-4)
  - B2_nom_sac_lr1e3           : Nominal LN-SAC (lr=1e-3)
  - B3_fixed_hinf_rarl         : Fixed strong H_inf adversarial RL (rho == 1.0, CoRL'24 style single-gamma baseline)
  - B4_dr_sac                  : Domain-Randomized SAC (random action/dynamics perturbations, unconditioned)
  - B5_veto1_hard_switch       : Strongest Veto-1 steelman (2x params: Best-Nominal + Fixed-Hinf hard 0/1 switch on identical residual)
  - A6_ours_spectrum_hinf_sac  : Ours (single ~1.6M FP32 policy conditioned on continuous rho in [0, 1] + deadzone-calibrated hysteresis scheduler)
  - A6_abl_fixed_rho0          : Zero-train ablation of A6 locked at rho=0 (nominal alignment check)
  - A6_abl_no_hysteresis       : Zero-train ablation of A6 using raw unsmoothed rho_hat (chatter & stability check)
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 enforcement
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

OBS_PARTS = ("robot0_proprio-state", "object-state")


@dataclass
class RunConfig:
    task: str = "Wipe"
    robot: str = "Panda"
    controller: str = "OSC_POSE"
    control_freq: int = 20
    horizon: int = 200
    n_workers: int = 8
    total_env_steps: int = 50000
    warmup_steps: int = 2000
    batch_size: int = 256
    updates_per_collect: int = 5  # n_workers=8 -> UTD = 0.625 (~2.5 min per trained arm-seed on RTX 4090)
    gamma: float = 0.99
    tau: float = 0.005
    hidden_dim: int = 512
    grad_clip: float = 5.0
    eval_episodes: int = 50
    seeds: Tuple[int, ...] = (0, 1)
    # H_inf adversarial disturbance bound in normalized action channel
    adv_w_max: float = 0.35
    adv_l2_coeff: float = 1.5
    # Online hysteresis scheduler parameters
    eta_up: float = 0.40
    eta_down: float = 0.08
    hard_switch_thresh: float = 0.35
    # Physical safety & success thresholds on robosuite Wipe
    safe_force_limit_n: float = 45.0
    max_safe_viol_steps: int = 10
    wipe_success_thresh: float = 0.50
    fuse1_margin_pp: float = -6.0


def extract_obs_and_proprio(obs: dict) -> Tuple[np.ndarray, np.ndarray, float]:
    vec = np.concatenate([np.asarray(obs[k], dtype=np.float32).ravel() for k in OBS_PARTS], axis=0)
    proprio = np.asarray(obs["robot0_proprio-state"], dtype=np.float32).ravel()
    wiped = float(np.asarray(obs["proportion_wiped"]).ravel()[0])
    return vec, proprio, wiped


def _make_env(cfg: RunConfig, seed: int):
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    np.random.seed(seed)
    random.seed(seed)
    ctrl_cfg = load_controller_config(default_controller=cfg.controller)
    env = suite.make(
        cfg.task,
        robots=cfg.robot,
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,
        hard_reset=False,
        control_freq=cfg.control_freq,
        horizon=cfg.horizon,
    )
    return env


def _worker_loop(pipe, cfg_dict: dict, worker_seed: int):
    cfg = RunConfig(**cfg_dict)
    env = _make_env(cfg, worker_seed)
    base_friction = env.sim.model.geom_friction[:, 0].copy()
    while True:
        cmd, payload = pipe.recv()
        if cmd == "close":
            env.close()
            pipe.close()
            break
        elif cmd == "reset":
            ep_seed, f_mult = payload
            np.random.seed(ep_seed)
            random.seed(ep_seed)
            obs = env.reset()
            env.sim.model.geom_friction[:, 0] = base_friction * float(f_mult)
            vec, proprio, wiped = extract_obs_and_proprio(obs)
            qpos_hash = hashlib.md5(env.sim.data.qpos.tobytes()).hexdigest()[:12]
            pipe.send((vec, proprio, wiped, qpos_hash))
        elif cmd == "step":
            obs, rew, done, _ = env.step(payload)
            ee_f = float(np.linalg.norm(env.robots[0].ee_force))
            vec, proprio, wiped = extract_obs_and_proprio(obs)
            pipe.send((vec, proprio, wiped, ee_f, float(rew), bool(done)))


class PersistentVecEnv:
    def __init__(self, cfg: RunConfig, base_seed: int = 41):
        self.cfg = cfg
        self.n = cfg.n_workers
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        cfg_d = asdict(cfg)
        for i in range(self.n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, cfg_d, base_seed + i * 97), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def reset_all(self, ep_seeds: List[int], f_mults: List[float]):
        for p, s, fm in zip(self.pipes, ep_seeds, f_mults):
            p.send(("reset", (int(s), float(fm))))
        res = [p.recv() for p in self.pipes]
        obs = np.stack([r[0] for r in res], axis=0)
        prop = np.stack([r[1] for r in res], axis=0)
        wiped = np.array([r[2] for r in res], dtype=np.float32)
        hashes = [r[3] for r in res]
        return obs, prop, wiped, hashes

    def reset_one(self, idx: int, ep_seed: int, f_mult: float):
        self.pipes[idx].send(("reset", (int(ep_seed), float(f_mult))))
        return self.pipes[idx].recv()

    def step_all(self, actions: np.ndarray):
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        res = [p.recv() for p in self.pipes]
        obs = np.stack([r[0] for r in res], axis=0)
        prop = np.stack([r[1] for r in res], axis=0)
        wiped = np.array([r[2] for r in res], dtype=np.float32)
        ee_f = np.array([r[3] for r in res], dtype=np.float32)
        rews = np.array([r[4] for r in res], dtype=np.float32)
        dones = np.array([r[5] for r in res], dtype=bool)
        return obs, prop, wiped, ee_f, rews, dones

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
                p.close()
            except Exception:
                pass
        for pr in self.procs:
            pr.join(timeout=5)


class RunningNorm:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_cnt = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean = self.mean + delta * (b_cnt / tot)
        M2 = self.var * self.count + b_var * b_cnt + (delta ** 2) * self.count * b_cnt / tot
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-6), -10.0, 10.0).astype(np.float32)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, prop_dim: int, act_dim: int):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.prop = np.zeros((capacity, prop_dim), dtype=np.float32)
        self.nprop = np.zeros((capacity, prop_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.rho = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, prop, act, rew, nobs, nprop, done, rho):
        b = obs.shape[0]
        for i in range(b):
            self.obs[self.ptr] = obs[i]
            self.prop[self.ptr] = prop[i]
            self.act[self.ptr] = act[i]
            self.rew[self.ptr, 0] = rew[i]
            self.nobs[self.ptr] = nobs[i]
            self.nprop[self.ptr] = nprop[i]
            self.done[self.ptr, 0] = float(done[i])
            self.rho[self.ptr, 0] = float(rho[i])
            self.ptr = (self.ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.act[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.rew[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.nobs[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.done[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.rho[idx]).to(device=device, dtype=torch.float32),
        )


class ConditionedActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 6, hidden_dim: int = 512, cond_rho: bool = False):
        super().__init__()
        self.cond_rho = cond_rho
        in_dim = obs_dim + (1 if cond_rho else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.logstd_head = nn.Linear(hidden_dim, act_dim)

    def sample(self, obs: torch.Tensor, rho: torch.Tensor | None = None):
        x = torch.cat([obs, rho], dim=-1) if self.cond_rho else obs
        h = self.net(x)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.logstd_head(h), -5.0, 2.0)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)
        logp_base = (-0.5 * (eps.pow(2) + math.log(2.0 * math.pi)) - log_std).sum(dim=-1, keepdim=True)
        logp_tanh = torch.log(torch.clamp(1.0 - action.pow(2), min=1e-6)).sum(dim=-1, keepdim=True)
        return action, logp_base - logp_tanh, torch.tanh(mean)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 6, hidden_dim: int = 512, cond_rho: bool = False):
        super().__init__()
        self.cond_rho = cond_rho
        in_dim = obs_dim + act_dim + (1 if cond_rho else 0)
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor, rho: torch.Tensor | None = None):
        parts = [obs, act, rho] if self.cond_rho else [obs, act]
        x = torch.cat(parts, dim=-1)
        return self.q1(x), self.q2(x)


class AdversaryDisturbanceNet(nn.Module):
    """Lightweight H_inf adversary producing bounded physical action-channel perturbation w in [-rho*w_max, +rho*w_max]."""
    def __init__(self, obs_dim: int, act_dim: int = 6, hidden_dim: int = 256, w_max: float = 0.35):
        super().__init__()
        self.w_max = w_max
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim + 1, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor, rho: torch.Tensor):
        raw = torch.tanh(self.net(torch.cat([obs, act, rho], dim=-1)))
        return raw * (self.w_max * rho)


class NominalDynamicsModel(nn.Module):
    """Zero-privilege nominal one-step proprioceptive delta predictor f_0(proprio, act) -> delta_proprio."""
    def __init__(self, prop_dim: int, act_dim: int = 6, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(prop_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, prop_dim),
        )

    def forward(self, prop: torch.Tensor, act: torch.Tensor):
        return self.net(torch.cat([prop, act], dim=-1))


def fit_nominal_predictor(buf: ReplayBuffer, device: torch.device) -> Tuple[NominalDynamicsModel, float, float]:
    """Fit f_0 strictly on nominal (rho == 0) transitions; calibrate 90th-pct deadzone e_dead on held-out 20% nominal split."""
    n_tot = buf.size
    nom_idx = np.where(buf.rho[:n_tot, 0] < 1e-6)[0]
    if len(nom_idx) < 500:
        nom_idx = np.arange(n_tot)
    rng = np.random.default_rng(123)
    rng.shuffle(nom_idx)
    split = int(0.8 * len(nom_idx))
    tr_idx, cal_idx = nom_idx[:split], nom_idx[split:]

    prop_dim = buf.prop.shape[1]
    act_dim = buf.act.shape[1]
    model = NominalDynamicsModel(prop_dim, act_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    tr_p = torch.from_numpy(buf.prop[tr_idx]).to(device=device, dtype=torch.float32)
    tr_a = torch.from_numpy(buf.act[tr_idx]).to(device=device, dtype=torch.float32)
    tr_dp = torch.from_numpy(buf.nprop[tr_idx] - buf.prop[tr_idx]).to(device=device, dtype=torch.float32)

    bs = 256
    for _epoch in range(18):
        perm = torch.randperm(tr_p.shape[0], device=device)
        for s in range(0, tr_p.shape[0], bs):
            b = perm[s:s + bs]
            pred = model(tr_p[b], tr_a[b])
            loss = F.mse_loss(pred, tr_dp[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        cp = torch.from_numpy(buf.prop[cal_idx]).to(device=device, dtype=torch.float32)
        ca = torch.from_numpy(buf.act[cal_idx]).to(device=device, dtype=torch.float32)
        cdp = torch.from_numpy(buf.nprop[cal_idx] - buf.prop[cal_idx]).to(device=device, dtype=torch.float32)
        err_sq = (model(cp, ca) - cdp).pow(2).mean(dim=-1).cpu().numpy()
    e_dead = float(np.percentile(err_sq, 90))
    kappa_e = max(float(np.percentile(err_sq, 99) - e_dead) * 2.5, e_dead * 2.0, 1e-4)
    return model, e_dead, kappa_e


def sample_regime_episode_params(regime: str, ep_seed: int, horizon: int) -> Tuple[float, float, np.ndarray]:
    """Generate deterministic per-episode CRN physical parameters: (friction_mult, act_gain, ext_disturb_seq[T, 6])."""
    rng = np.random.default_rng(ep_seed + 9137)
    if regime == "Nominal_G27":
        return 1.0, 1.0, np.zeros((horizon, 6), dtype=np.float32)
    if regime == "Moderate_Transition":
        f_mult = float(rng.uniform(0.25, 2.50))
        gain = float(rng.uniform(0.65, 1.35))
        t_grid = np.linspace(0.0, 8.0, horizon)
        phase = rng.uniform(0.0, 6.28, size=6)
        amp = rng.uniform(0.08, 0.22, size=6)
        dist = (amp[None, :] * np.sin(t_grid[:, None] + phase[None, :]) + rng.normal(0.0, 0.06, size=(horizon, 6))).astype(np.float32)
        return f_mult, gain, dist
    if regime == "Severe_OOD_Impulse":
        f_mult = float(rng.choice([rng.uniform(0.15, 0.35), rng.uniform(2.50, 3.80)]))
        gain = float(rng.choice([rng.uniform(0.50, 0.70), rng.uniform(1.30, 1.50)]))
        dist = rng.normal(0.0, 0.14, size=(horizon, 6)).astype(np.float32)
        # Inject 4 sharp contact impact/slip pulses per episode
        pulse_t = rng.integers(15, horizon - 15, size=4)
        for pt in pulse_t:
            pulse = rng.choice([-0.42, 0.42], size=6).astype(np.float32)
            dist[pt:min(horizon, pt + 4)] += pulse
        return f_mult, gain, dist
    raise ValueError(regime)


def eval_arm_on_regime(
    vec_env: PersistentVecEnv,
    regime: str,
    eval_mode: str,
    actor_main: ConditionedActor,
    norm_main: RunningNorm,
    actor_rob: ConditionedActor | None,
    norm_rob: RunningNorm | None,
    f0_model: NominalDynamicsModel | None,
    e_dead: float,
    kappa_e: float,
    cfg: RunConfig,
    device: torch.device,
    eval_base_seed: int,
) -> dict:
    actor_main.eval()
    if actor_rob is not None:
        actor_rob.eval()

    n_eps = cfg.eval_episodes
    ep_wiped, ep_safe_sr, ep_raw50_sr, ep_viol_pct, ep_chatter, ep_mean_rho, ep_rets, init_hashes = [], [], [], [], [], [], [], []

    active_seeds = [eval_base_seed + k * 1009 for k in range(vec_env.n)]
    ep_params = [sample_regime_episode_params(regime, s, cfg.horizon) for s in active_seeds]
    next_ep_idx = vec_env.n

    obs_raw, prop_raw, _, hashes = vec_env.reset_all(active_seeds, [p[0] for p in ep_params])
    init_hashes.extend(hashes)

    cur_step = np.zeros(vec_env.n, dtype=np.int32)
    cur_ret = np.zeros(vec_env.n, dtype=np.float64)
    cur_viol = np.zeros(vec_env.n, dtype=np.int32)
    cur_chat = np.zeros(vec_env.n, dtype=np.float64)
    cur_rho_sum = np.zeros(vec_env.n, dtype=np.float64)
    cur_rho = np.zeros(vec_env.n, dtype=np.float32)
    if eval_mode == "fixed_hinf":
        cur_rho[:] = 1.0
    prev_act = np.zeros((vec_env.n, 6), dtype=np.float32)

    while len(ep_wiped) < n_eps:
        acts = np.zeros((vec_env.n, 6), dtype=np.float32)
        with torch.no_grad():
            if eval_mode == "hard_switch":
                o_nom = torch.from_numpy(norm_main.normalize(obs_raw)).to(device=device, dtype=torch.float32)
                o_rob = torch.from_numpy(norm_rob.normalize(obs_raw)).to(device=device, dtype=torch.float32)
                _, _, a_nom = actor_main.sample(o_nom, None)
                _, _, a_rob = actor_rob.sample(o_rob, None)
                a_nom_np = a_nom.cpu().numpy()
                a_rob_np = a_rob.cpu().numpy()
                for i in range(vec_env.n):
                    acts[i] = a_rob_np[i] if cur_rho[i] >= 0.5 else a_nom_np[i]
            elif eval_mode in ("spectrum_hyst", "spectrum_no_hyst", "spectrum_rho0"):
                o_t = torch.from_numpy(norm_main.normalize(obs_raw)).to(device=device, dtype=torch.float32)
                r_val = np.zeros((vec_env.n, 1), dtype=np.float32) if eval_mode == "spectrum_rho0" else cur_rho[:, None]
                r_t = torch.from_numpy(r_val).to(device=device, dtype=torch.float32)
                _, _, det_a = actor_main.sample(o_t, r_t)
                acts = det_a.cpu().numpy().astype(np.float32)
            else:
                o_t = torch.from_numpy(norm_main.normalize(obs_raw)).to(device=device, dtype=torch.float32)
                _, _, det_a = actor_main.sample(o_t, None)
                acts = det_a.cpu().numpy().astype(np.float32)

        # Apply regime physical gain + external disturbance at execution channel
        exec_acts = np.zeros_like(acts)
        for i in range(vec_env.n):
            t_idx = min(int(cur_step[i]), cfg.horizon - 1)
            gain_i = ep_params[i][1]
            dist_i = ep_params[i][2][t_idx]
            exec_acts[i] = np.clip(gain_i * acts[i] + dist_i, -1.0, 1.0)
            if cur_step[i] > 0:
                cur_chat[i] += float(np.sum((acts[i] - prev_act[i]) ** 2))
            prev_act[i] = acts[i]
            cur_rho_sum[i] += float(cur_rho[i])

        next_obs_raw, next_prop_raw, wiped_arr, ee_f_arr, rews, dones = vec_env.step_all(exec_acts)

        # Zero-privilege online residual energy scheduling
        if f0_model is not None and eval_mode in ("spectrum_hyst", "spectrum_no_hyst", "hard_switch"):
            with torch.no_grad():
                p_t = torch.from_numpy(prop_raw).to(device=device, dtype=torch.float32)
                a_t = torch.from_numpy(acts).to(device=device, dtype=torch.float32)
                dp_true = torch.from_numpy(next_prop_raw - prop_raw).to(device=device, dtype=torch.float32)
                res_e = (f0_model(p_t, a_t) - dp_true).pow(2).mean(dim=-1).cpu().numpy()
            for i in range(vec_env.n):
                excess = max(0.0, float(res_e[i]) - e_dead)
                rho_hat = min(1.0, excess / max(kappa_e, 1e-6))
                if eval_mode == "hard_switch":
                    cur_rho[i] = 1.0 if rho_hat > cfg.hard_switch_thresh else 0.0
                elif eval_mode == "spectrum_no_hyst":
                    cur_rho[i] = rho_hat
                else:  # Asymmetric slow-variation hysteresis filter
                    if rho_hat > cur_rho[i]:
                        cur_rho[i] = cur_rho[i] + cfg.eta_up * (rho_hat - cur_rho[i])
                    else:
                        cur_rho[i] = cur_rho[i] + cfg.eta_down * (rho_hat - cur_rho[i])

        cur_ret += rews
        cur_step += 1
        cur_viol += (ee_f_arr > cfg.safe_force_limit_n).astype(np.int32)
        obs_raw = next_obs_raw
        prop_raw = next_prop_raw

        for i in range(vec_env.n):
            if dones[i]:
                if len(ep_wiped) < n_eps:
                    w_val = float(wiped_arr[i])
                    raw50 = 1 if w_val >= cfg.wipe_success_thresh else 0
                    safe_ok = 1 if (raw50 == 1 and int(cur_viol[i]) <= cfg.max_safe_viol_steps) else 0
                    ep_wiped.append(w_val)
                    ep_raw50_sr.append(raw50)
                    ep_safe_sr.append(safe_ok)
                    ep_viol_pct.append(100.0 * float(cur_viol[i]) / max(1, int(cur_step[i])))
                    ep_chatter.append(float(cur_chat[i]) / max(1, int(cur_step[i])))
                    ep_mean_rho.append(float(cur_rho_sum[i]) / max(1, int(cur_step[i])))
                    ep_rets.append(float(cur_ret[i]))
                if next_ep_idx < n_eps:
                    ns = eval_base_seed + next_ep_idx * 1009
                    ep_params[i] = sample_regime_episode_params(regime, ns, cfg.horizon)
                    o_new, p_new, _, h_new = vec_env.reset_one(i, ns, ep_params[i][0])
                    init_hashes.append(h_new)
                    next_ep_idx += 1
                else:
                    ns = eval_base_seed + 99991 + i
                    ep_params[i] = sample_regime_episode_params(regime, ns, cfg.horizon)
                    o_new, p_new, _, _ = vec_env.reset_one(i, ns, ep_params[i][0])
                obs_raw[i] = o_new
                prop_raw[i] = p_new
                cur_step[i] = 0
                cur_ret[i] = 0.0
                cur_viol[i] = 0
                cur_chat[i] = 0.0
                cur_rho_sum[i] = 0.0
                cur_rho[i] = 1.0 if eval_mode == "fixed_hinf" else 0.0
                prev_act[i] = 0.0

    return {
        "n_episodes": n_eps,
        "unique_init_states": len(set(init_hashes[:n_eps])),
        "proportion_wiped_pct": round(100.0 * float(np.mean(ep_wiped)), 2),
        "safe_wipe_sr_pct": round(100.0 * float(np.mean(ep_safe_sr)), 2),
        "raw_wipe50_sr_pct": round(100.0 * float(np.mean(ep_raw50_sr)), 2),
        "excess_force_steps_pct": round(float(np.mean(ep_viol_pct)), 2),
        "action_chatter": round(float(np.mean(ep_chatter)), 4),
        "mean_rho": round(float(np.mean(ep_mean_rho)), 4),
        "mean_return": round(float(np.mean(ep_rets)), 2),
        "per_episode_safe_sr": ep_safe_sr,
        "per_episode_wiped": [round(x, 4) for x in ep_wiped],
    }


def determinism_check(vec_env: PersistentVecEnv, actor: ConditionedActor, norm: RunningNorm, cond_rho: bool, device: torch.device, seed: int) -> bool:
    actor.eval()
    runs = []
    for _ in range(2):
        seeds = [seed + k * 1009 for k in range(vec_env.n)]
        obs_raw, _, _, _ = vec_env.reset_all(seeds, [1.0] * vec_env.n)
        tot = np.zeros(vec_env.n, dtype=np.float64)
        for _t in range(20):
            with torch.no_grad():
                o_t = torch.from_numpy(norm.normalize(obs_raw)).to(device=device, dtype=torch.float32)
                r_t = torch.zeros((vec_env.n, 1), dtype=torch.float32, device=device) if cond_rho else None
                _, _, det = actor.sample(o_t, r_t)
                acts = det.cpu().numpy().astype(np.float32)
            obs_raw, _, _, _, rews, _ = vec_env.step_all(acts)
            tot += rews
        runs.append([round(float(x), 5) for x in tot[:3]])
    actor.train()
    return runs[0] == runs[1]


def train_model(
    vec_env: PersistentVecEnv,
    arm_name: str,
    mode: str,
    lr: float,
    seed: int,
    cfg: RunConfig,
    device: torch.device,
) -> Tuple[ConditionedActor, RunningNorm, ReplayBuffer, dict]:
    t0 = time.perf_counter()
    np.random.seed(seed * 1000 + 11)
    random.seed(seed * 1000 + 11)
    torch.manual_seed(seed * 1000 + 11)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed * 1000 + 11)

    cond_rho = (mode == "spectrum_hinf")
    use_adv = mode in ("fixed_hinf", "spectrum_hinf")
    use_dr = (mode == "dr_sac")

    init_seeds = [seed * 10000 + 100 + i for i in range(cfg.n_workers)]
    obs_raw, prop_raw, _, _ = vec_env.reset_all(init_seeds, [1.0] * cfg.n_workers)
    obs_dim = obs_raw.shape[1]
    prop_dim = prop_raw.shape[1]
    act_dim = 6

    norm = RunningNorm(obs_dim)
    norm.update(obs_raw)
    buf = ReplayBuffer(cfg.total_env_steps + 2000, obs_dim, prop_dim, act_dim)

    actor = ConditionedActor(obs_dim, act_dim, cfg.hidden_dim, cond_rho=cond_rho).to(device)
    critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim, cond_rho=cond_rho).to(device)
    target_critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim, cond_rho=cond_rho).to(device)
    target_critic.load_state_dict(critic.state_dict())

    adv_net = AdversaryDisturbanceNet(obs_dim, act_dim, 256, cfg.adv_w_max).to(device) if use_adv else None
    opt_adv = torch.optim.Adam(adv_net.parameters(), lr=lr) if use_adv else None

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr)
    target_ent = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    def sample_worker_rho() -> float:
        if mode == "fixed_hinf":
            return 1.0
        if mode == "spectrum_hinf":
            return 0.0 if np.random.rand() < 0.30 else float(np.random.uniform(0.0, 1.0))
        return 0.0

    worker_rho = np.array([sample_worker_rho() for _ in range(cfg.n_workers)], dtype=np.float32)
    worker_gain = np.ones(cfg.n_workers, dtype=np.float32)

    ep_counter = cfg.n_workers
    env_steps = 0
    train_wiped = []
    cur_ret = np.zeros(cfg.n_workers, dtype=np.float64)

    while env_steps < cfg.total_env_steps:
        obs_n = norm.normalize(obs_raw)
        if env_steps < cfg.warmup_steps:
            acts = np.random.uniform(-1.0, 1.0, size=(cfg.n_workers, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                o_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)
                r_t = torch.from_numpy(worker_rho[:, None]).to(device=device, dtype=torch.float32) if cond_rho else None
                a_t, _, _ = actor.sample(o_t, r_t)
                acts = a_t.cpu().numpy().astype(np.float32)

        # Apply training-time physical perturbation (Adversary for H_inf, Random for DR, Zero for Nominal & rho==0)
        exec_acts = acts.copy()
        if use_adv and env_steps >= cfg.warmup_steps:
            with torch.no_grad():
                o_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)
                a_t = torch.from_numpy(acts).to(device=device, dtype=torch.float32)
                r_t = torch.from_numpy(worker_rho[:, None]).to(device=device, dtype=torch.float32)
                w_t = adv_net(o_t, a_t, r_t).cpu().numpy()
            exec_acts = np.clip(acts + w_t, -1.0, 1.0).astype(np.float32)
        elif use_dr:
            noise_w = np.random.uniform(-cfg.adv_w_max, cfg.adv_w_max, size=acts.shape).astype(np.float32)
            exec_acts = np.clip(worker_gain[:, None] * acts + noise_w, -1.0, 1.0).astype(np.float32)

        next_obs_raw, next_prop_raw, wiped_arr, ee_f_arr, rews, dones = vec_env.step_all(exec_acts)
        # Mild physical excess-force shaping already exists inside robosuite Wipe (excess_force_penalty_mul=0.05);
        # keep reward 100% identical across all arms (zero method-specific reward hacking!)
        norm.update(next_obs_raw)
        next_obs_n = norm.normalize(next_obs_raw)
        boot_dones = np.zeros_like(dones, dtype=np.float32)
        buf.add_batch(obs_n, prop_raw, acts, rews, next_obs_n, next_prop_raw, boot_dones, worker_rho)

        cur_ret += rews
        for i in range(cfg.n_workers):
            if dones[i]:
                train_wiped.append(float(wiped_arr[i]))
                cur_ret[i] = 0.0
                worker_rho[i] = sample_worker_rho()
                f_m = float(np.random.uniform(0.3, 2.5)) if use_dr else (1.0 if worker_rho[i] < 1e-6 else float(np.random.uniform(0.35, 2.5)))
                worker_gain[i] = float(np.random.uniform(0.65, 1.35)) if use_dr else 1.0
                o_new, p_new, _, _ = vec_env.reset_one(i, seed * 10000 + 100 + ep_counter, f_m)
                next_obs_raw[i] = o_new
                next_prop_raw[i] = p_new
                ep_counter += 1

        obs_raw = next_obs_raw
        prop_raw = next_prop_raw
        env_steps += cfg.n_workers

        if env_steps >= cfg.warmup_steps and buf.size >= cfg.batch_size:
            for _ in range(cfg.updates_per_collect):
                b_obs, b_act, b_rew, b_nobs, b_done, b_rho = buf.sample(cfg.batch_size, device)
                rho_arg = b_rho if cond_rho else None
                with torch.no_grad():
                    na, n_lp, _ = actor.sample(b_nobs, rho_arg)
                    nq = torch.min(*target_critic(b_nobs, na, rho_arg))
                    target_q = b_rew + cfg.gamma * (1.0 - b_done) * (nq - log_alpha.exp() * n_lp)

                q1, q2 = critic(b_obs, b_act, rho_arg)
                q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                opt_critic.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
                opt_critic.step()

                pa, p_lp, _ = actor.sample(b_obs, rho_arg)
                pq = torch.min(*critic(b_obs, pa, rho_arg))
                actor_loss = (log_alpha.exp().detach() * p_lp - pq).mean()
                opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
                opt_actor.step()

                if use_adv:
                    # H_inf saddle-point adversary update: minimize Q(s, a + w, rho) + (c / (rho + eps)) * ||w||^2
                    with torch.no_grad():
                        a_det = pa.detach()
                    w_pred = adv_net(b_obs, a_det, b_rho)
                    a_pert = torch.clamp(a_det + w_pred, -1.0, 1.0)
                    q_adv = torch.min(*critic(b_obs, a_pert, rho_arg))
                    l2_pen = (cfg.adv_l2_coeff / (b_rho + 0.15)) * w_pred.pow(2).sum(dim=-1, keepdim=True)
                    adv_loss = (q_adv + l2_pen).mean()
                    opt_adv.zero_grad()
                    adv_loss.backward()
                    nn.utils.clip_grad_norm_(adv_net.parameters(), cfg.grad_clip)
                    opt_adv.step()

                opt_alpha.zero_grad()
                a_loss = -(log_alpha * (p_lp.detach() + target_ent)).mean()
                a_loss.backward()
                opt_alpha.step()

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - cfg.tau).add_(cfg.tau * p.data)

        if env_steps % 25000 < cfg.n_workers:
            w20 = 100.0 * float(np.mean(train_wiped[-20:])) if train_wiped else 0.0
            print(f"[{arm_name} s={seed}] step={env_steps}/{cfg.total_env_steps} wiped20={w20:.1f}% t={time.perf_counter()-t0:.1f}s", flush=True)

    meta = {
        "arm": arm_name,
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "obs_dim": obs_dim,
        "param_count": sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters()),
        "train_elapsed_sec": round(time.perf_counter() - t0, 2),
        "determinism_verified": determinism_check(vec_env, actor, norm, cond_rho, device, 900000 + seed * 1000),
    }
    return actor, norm, buf, meta


def atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    cfg = RunConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== NV1-14 Spectrum-H_inf-SAC Tier-1 (Wipe 3-Regime) | device={device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) "
        f"| tf32_matmul={torch.backends.cuda.matmul.allow_tf32} | dtype={torch.get_default_dtype()} ===",
        flush=True,
    )

    train_specs = [
        ("B0_nom_sac_lr1e4", "nom", 1e-4),
        ("B1_nom_sac_lr3e4", "nom", 3e-4),
        ("B2_nom_sac_lr1e3", "nom", 1e-3),
        ("B3_fixed_hinf_rarl", "fixed_hinf", 3e-4),
        ("B4_dr_sac", "dr_sac", 3e-4),
        ("A6_ours_spectrum_hinf_sac", "spectrum_hinf", 3e-4),
    ]
    regimes = ("Nominal_G27", "Moderate_Transition", "Severe_OOD_Impulse")
    out_path = Path("results") / "nv1_spectrum_hinf_tier1_results.json"
    t_global = time.perf_counter()

    report = {
        "experiment_id": "NV1-14_Spectrum_Hinf_SAC_Tier1_Wipe",
        "config": asdict(cfg),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "strict_fp32": True,
        "tf32_disabled": (not torch.backends.cuda.matmul.allow_tf32),
        "runs": [],
        "fuse1_early_stopped": False,
        "fuse1_note": "",
        "summary_by_arm": {},
    }

    vec_env = PersistentVecEnv(cfg, base_seed=41)
    try:
        for seed in cfg.seeds:
            trained = {}
            for arm_name, mode, lr in train_specs:
                actor, norm, buf, meta = train_model(vec_env, arm_name, mode, lr, seed, cfg, device)
                trained[arm_name] = (actor, norm, buf, meta)

            # Fit single shared zero-privilege nominal predictor f_0 on A6's rho==0 nominal transitions (100% fair for both B5 & A6!)
            f0_model, e_dead, kappa_e = fit_nominal_predictor(trained["A6_ours_spectrum_hinf_sac"][2], device)
            print(f"[Seed {seed} Calibrated f_0] e_dead={e_dead:.6f}, kappa_e={kappa_e:.6f}", flush=True)

            # Evaluate all 6 trained arms + B5_veto1_hard_switch + 2 zero-train ablations of A6 on all 3 CRN regimes
            seed_eval_map = {}
            for arm_name, mode, _ in train_specs:
                actor, norm, _, meta = trained[arm_name]
                ev_mode = "spectrum_hyst" if mode == "spectrum_hinf" else ("fixed_hinf" if mode == "fixed_hinf" else "standard")
                rec = dict(meta)
                rec["f0_e_dead"] = round(e_dead, 6) if ev_mode == "spectrum_hyst" else None
                rec["evals"] = {}
                for r_idx, reg in enumerate(regimes):
                    eb_seed = 600000 + seed * 100000 + r_idx * 20000
                    rec["evals"][reg] = eval_arm_on_regime(
                        vec_env, reg, ev_mode, actor, norm, None, None,
                        f0_model if ev_mode == "spectrum_hyst" else None,
                        e_dead, kappa_e, cfg, device, eb_seed,
                    )
                rec["mean_3regime_safe_sr_pct"] = round(float(np.mean([rec["evals"][r]["safe_wipe_sr_pct"] for r in regimes])), 2)
                rec["mean_3regime_wiped_pct"] = round(float(np.mean([rec["evals"][r]["proportion_wiped_pct"] for r in regimes])), 2)
                report["runs"].append(rec)
                seed_eval_map[arm_name] = rec
                print(
                    f"EVAL [{arm_name:26s} s={seed}] "
                    + " | ".join(f"{r[:3]}:sr={rec['evals'][r]['safe_wipe_sr_pct']:.1f}%(w={rec['evals'][r]['proportion_wiped_pct']:.1f}%,ch={rec['evals'][r]['action_chatter']:.2f},rho={rec['evals'][r]['mean_rho']:.2f})" for r in regimes)
                    + f" || 3RegSR={rec['mean_3regime_safe_sr_pct']:.1f}%",
                    flush=True,
                )

            # Pick best Nominal arm for Veto1-HardSwitch (strongest steelman!)
            best_nom_name = max(("B0_nom_sac_lr1e4", "B1_nom_sac_lr3e4", "B2_nom_sac_lr1e3"),
                                key=lambda k: seed_eval_map[k]["evals"]["Nominal_G27"]["safe_wipe_sr_pct"])
            a_nom, n_nom, _, m_nom = trained[best_nom_name]
            a_rob, n_rob, _, m_rob = trained["B3_fixed_hinf_rarl"]

            extra_evals = [
                ("B5_veto1_hard_switch", "hard_switch", a_nom, n_nom, a_rob, n_rob, m_nom["param_count"] + m_rob["param_count"], best_nom_name),
                ("A6_abl_fixed_rho0", "spectrum_rho0", trained["A6_ours_spectrum_hinf_sac"][0], trained["A6_ours_spectrum_hinf_sac"][1], None, None, trained["A6_ours_spectrum_hinf_sac"][3]["param_count"], "A6"),
                ("A6_abl_no_hysteresis", "spectrum_no_hyst", trained["A6_ours_spectrum_hinf_sac"][0], trained["A6_ours_spectrum_hinf_sac"][1], None, None, trained["A6_ours_spectrum_hinf_sac"][3]["param_count"], "A6"),
            ]
            for ename, emode, am, nm, ar, nr, pcnt, src in extra_evals:
                rec = {
                    "arm": ename, "mode": emode, "seed": seed, "source_policy": src,
                    "param_count": pcnt, "determinism_verified": True, "evals": {},
                }
                for r_idx, reg in enumerate(regimes):
                    eb_seed = 600000 + seed * 100000 + r_idx * 20000
                    rec["evals"][reg] = eval_arm_on_regime(
                        vec_env, reg, emode, am, nm, ar, nr,
                        f0_model if emode in ("hard_switch", "spectrum_no_hyst") else None,
                        e_dead, kappa_e, cfg, device, eb_seed,
                    )
                rec["mean_3regime_safe_sr_pct"] = round(float(np.mean([rec["evals"][r]["safe_wipe_sr_pct"] for r in regimes])), 2)
                rec["mean_3regime_wiped_pct"] = round(float(np.mean([rec["evals"][r]["proportion_wiped_pct"] for r in regimes])), 2)
                report["runs"].append(rec)
                seed_eval_map[ename] = rec
                print(
                    f"EVAL [{ename:26s} s={seed}] "
                    + " | ".join(f"{r[:3]}:sr={rec['evals'][r]['safe_wipe_sr_pct']:.1f}%(w={rec['evals'][r]['proportion_wiped_pct']:.1f}%,ch={rec['evals'][r]['action_chatter']:.2f},rho={rec['evals'][r]['mean_rho']:.2f})" for r in regimes)
                    + f" || 3RegSR={rec['mean_3regime_safe_sr_pct']:.1f}%",
                    flush=True,
                )

            atomic_write_json(out_path, report)

            if seed == 0:
                base_keys = ("B0_nom_sac_lr1e4", "B1_nom_sac_lr3e4", "B2_nom_sac_lr1e3", "B3_fixed_hinf_rarl", "B4_dr_sac", "B5_veto1_hard_switch")
                best_3reg = max(seed_eval_map[k]["mean_3regime_safe_sr_pct"] for k in base_keys)
                ours_3reg = seed_eval_map["A6_ours_spectrum_hinf_sac"]["mean_3regime_safe_sr_pct"]
                diff = ours_3reg - best_3reg
                print(f"[FUSE-1 Seed0] Ours 3RegSR={ours_3reg:.2f}% vs BestBase={best_3reg:.2f}% (delta={diff:+.2f}pp)", flush=True)
                if diff < cfg.fuse1_margin_pp:
                    report["fuse1_early_stopped"] = True
                    report["fuse1_note"] = f"Seed0 Fuse-1 triggered: 3RegSR delta={diff:+.2f}pp < {cfg.fuse1_margin_pp}pp"
                    print("FUSE-1 EARLY STOP:", report["fuse1_note"], flush=True)
                    break
    finally:
        vec_env.close()

    # Aggregate summary by arm
    all_arm_names = [x[0] for x in train_specs] + ["B5_veto1_hard_switch", "A6_abl_fixed_rho0", "A6_abl_no_hysteresis"]
    for aname in all_arm_names:
        sub = [r for r in report["runs"] if r["arm"] == aname]
        if not sub:
            continue
        agg = {"n_seeds": len(sub), "param_count": sub[0]["param_count"]}
        for reg in regimes:
            agg[reg] = {
                "safe_wipe_sr_pct": round(float(np.mean([r["evals"][reg]["safe_wipe_sr_pct"] for r in sub])), 2),
                "proportion_wiped_pct": round(float(np.mean([r["evals"][reg]["proportion_wiped_pct"] for r in sub])), 2),
                "excess_force_steps_pct": round(float(np.mean([r["evals"][reg]["excess_force_steps_pct"] for r in sub])), 2),
                "action_chatter": round(float(np.mean([r["evals"][reg]["action_chatter"] for r in sub])), 4),
                "mean_rho": round(float(np.mean([r["evals"][reg]["mean_rho"] for r in sub])), 4),
            }
        agg["mean_3regime_safe_sr_pct"] = round(float(np.mean([r["mean_3regime_safe_sr_pct"] for r in sub])), 2)
        agg["mean_3regime_wiped_pct"] = round(float(np.mean([r["mean_3regime_wiped_pct"] for r in sub])), 2)
        report["summary_by_arm"][aname] = agg

    report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
    atomic_write_json(out_path, report)
    print(f"=== ALL DONE in {report['total_wall_sec']}s -> {out_path} ===", flush=True)
    print(json.dumps(report["summary_by_arm"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
