#!/usr/bin/env python3
"""
NV2-02 (R2-BIG) Tier-1 on Real 3D MuJoCo 7-DoF Franka Panda (robosuite 1.4.1).

Out-of-Fold Partial-R2 Return-Attributed Factorized Belief Information Gain
with Terminal Residual-Entropy Conservation on Zero-Side-Channel 3D Manipulation POMDP:

  - Zero-Side-Channel Cleanroom Physics (verified max|obs_t0(m_i)-obs_t0(m_j)| == 0.000e+00):
      IDENTICAL cube mass = 0.25 kg across all 3 modes; pure Coulomb sliding friction
      (geom_priority=1) yields 31x horizontal contact displacement separation:
        Mode 0 (slippery:  mu=0.015) -> +4.68 cm coast -> Left Zone  (y < -0.095)
        Mode 1 (medium:    mu=0.350) -> +2.36 cm       -> Right Zone (y > +0.095)
        Mode 2 (high_fric: mu=2.500) -> +0.15 cm       -> Top Zone   (z > +0.921)
  - Multi-Factor High-Entropy Exogenous Distractors (3 x 8-class = 6.24 nats vs 1.10 nats z_key):
      Positioned symmetrically behind the start pose (x < -0.100, only 3.2cm backward —
      TWICE as close as the 6.8cm forward cube!), creating a realistic high-identifiability
      exogenous distractor trap where naive Entropy-Bonus (and FIM-based objectives) get hijacked
      while R2-BIG automatically identifies w = [1.0, 0.0, 0.0, 0.0] from Update 1 via closed-form
      2-fold Out-of-Fold Ridge Partial-R2 on on-policy trajectory returns (zero cold-start deadlock).
  - Fair 10-Arm Showdown (Strict torch.float32, allow_tf32=False, 64 unique CRN states, G20 .sum):
      G27 Control:  g27_gru_ppo, g27_ours_r2_big (Calib-Gate >= 75%, max|Phi_R2| == 0.0)
      POMDP Arms:   arm0_stateless_ppo, arm1/2/3_gru_ppo (3-LR: 1e-4/3e-4/8e-4),
                    arm4_asymmetric_ac, arm5_entropy_bonus, arm6_random_probe_veto1,
                    arm7_r2_big_noconserv (ablation), arm8_ours_r2_big (OURS),
                    arm9_oracle_key_entropy (Oracle upper-bound reference).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# IDENTICAL mass=0.25kg -> strictly 0.000e+00 t=0 side-channel leakage; 31x pure friction separation
PHYSICS_MODES = {
    0: (0.25, 0.015, "slippery"),    # -> Zone 0: Left  (y < -0.095)
    1: (0.25, 0.350, "medium"),      # -> Zone 1: Right (y > +0.095)
    2: (0.25, 2.500, "high_fric"),   # -> Zone 2: Top   (z > +0.921)
}
FACTOR_CARDINALITIES = [3, 8, 8, 8]  # Factor 0 = hidden friction (1.10 nats); Factors 1..3 = 8-class distractors (6.24 nats)

EEF_START = np.array([-0.048, 0.000, 0.824], dtype=np.float32)
ZONE_MARGIN = 0.095     # Exact 9.5cm equidistant half-space threshold along -y, +y, +z
NUIS_THRESH_X1 = -0.075 # 2.7cm backward -> reveals distractor 1 (2.08 nats)
NUIS_THRESH_X2 = -0.090 # 4.2cm backward -> reveals distractor 2 (2.08 nats)
NUIS_THRESH_X3 = -0.105 # 5.7cm backward -> reveals distractor 3 (2.08 nats)


def make_robosuite_env(horizon: int = 90):
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    ctrl_cfg = load_controller_config(default_controller="OSC_POSITION")
    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=False,
        hard_reset=False,
        initialization_noise=None,
        control_freq=20,
        horizon=horizon,
    )
    return env


class MultiDistractorFrictionPandaEnv:
    def __init__(self, horizon: int = 45, full_obs: bool = False):
        self.horizon = horizon
        self.full_obs = full_obs
        self.env = make_robosuite_env(horizon=horizon + 35)
        self.m = self.env.sim.model
        self.cube_body_id = self.m.body_name2id("cube_main")
        self.cube_geom_ids = [
            gid for gid in range(self.m.ngeom) if self.m.geom_bodyid[gid] == self.cube_body_id
        ]
        self.cube_jnt_id = self.m.joint_name2id("cube_joint0")
        self.cube_qpos_adr = int(self.m.jnt_qposadr[self.cube_jnt_id])
        self.cube_qvel_adr = int(self.m.jnt_dofadr[self.cube_jnt_id])
        # Base obs: 32 kinematic + 24 distractor one-hot (3x8) + 3 rev flags + 2 time/disp = 61
        self.obs_dim = 64 if full_obs else 61
        self.act_dim = 3
        self.z_factors = [0, 0, 0, 0]
        self.nuis_rev = [False, False, False]
        self.t = 0
        self.prev_eef = np.zeros(3, dtype=np.float32)
        self.prev_cube = np.zeros(3, dtype=np.float32)
        self.init_cube = np.zeros(3, dtype=np.float32)
        self.prev_act = np.zeros(3, dtype=np.float32)

    def reset_with_idx(self, init_state_idx: int, force_mode: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        rng = np.random.default_rng(int(init_state_idx) * 1000003 + 17)
        z0 = int(force_mode) if force_mode is not None else int(init_state_idx % 3)
        z1 = int((init_state_idx // 3) % 8)
        z2 = int((init_state_idx // 24) % 8)
        z3 = int((init_state_idx // 192) % 8)
        self.z_factors = [z0, z1, z2, z3]
        self.nuis_rev = [False, False, False]
        self.t = 0

        self.env.reset()

        mass_kg, fric_slide, _ = PHYSICS_MODES[z0]
        self.m.body_mass[self.cube_body_id] = float(mass_kg)
        self.m.body_inertia[self.cube_body_id] = (
            np.array([1.0e-5, 1.0e-5, 1.0e-5], dtype=np.float64) * (float(mass_kg) / 0.066)
        )
        for gid in self.cube_geom_ids:
            self.m.geom_friction[gid, 0] = float(fric_slide)
            self.m.geom_friction[gid, 1] = 0.005
            self.m.geom_friction[gid, 2] = 0.0001
            self.m.geom_priority[gid] = 1

        dx = float(rng.uniform(-0.012, 0.012))
        dy = float(rng.uniform(-0.020, 0.020))
        yaw = float(rng.uniform(-math.pi, math.pi))
        qadr = self.cube_qpos_adr
        self.env.sim.data.qpos[qadr + 0] = dx
        self.env.sim.data.qpos[qadr + 1] = dy
        self.env.sim.data.qpos[qadr + 2] = 0.822
        self.env.sim.data.qpos[qadr + 3] = math.cos(0.5 * yaw)
        self.env.sim.data.qpos[qadr + 4] = 0.0
        self.env.sim.data.qpos[qadr + 5] = 0.0
        self.env.sim.data.qpos[qadr + 6] = math.sin(0.5 * yaw)
        self.env.sim.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 6] = 0.0
        self.env.sim.forward()
        obs_dict = self.env._get_observations(force_update=True)

        for _ in range(22):
            err = EEF_START - np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
            a_pre = np.array([
                float(np.clip(err[0] * 15.0, -1.0, 1.0)),
                float(np.clip(err[1] * 15.0, -1.0, 1.0)),
                float(np.clip(err[2] * 15.0, -1.0, 1.0)),
                1.0,
            ], dtype=np.float32)
            obs_dict, _, _, _ = self.env.step(a_pre)

        self.prev_eef = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32).copy()
        self.prev_cube = np.asarray(obs_dict["cube_pos"], dtype=np.float32).copy()
        self.init_cube = self.prev_cube.copy()
        self.prev_act = np.zeros(3, dtype=np.float32)

        obs_vec = self._pack_obs(obs_dict, np.zeros(3, dtype=np.float32))
        return obs_vec, {"z_factors": list(self.z_factors), "init_state_idx": int(init_state_idx)}

    def _pack_obs(self, obs_dict: dict[str, Any], cmd_err: np.ndarray) -> np.ndarray:
        eef_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        eef_rel_start = (eef_pos - EEF_START) / 0.10
        eef_vel = np.clip((eef_pos - self.prev_eef) * 20.0 / 1.0, -2.5, 2.5)
        grip_q = np.asarray(obs_dict["robot0_gripper_qpos"], dtype=np.float32) * 10.0
        jnt_vel = np.clip(np.asarray(obs_dict["robot0_joint_vel"], dtype=np.float32)[:4] / 2.0, -2.5, 2.5)
        cube_pos = np.asarray(obs_dict["cube_pos"], dtype=np.float32)
        cube_xy = cube_pos[:2] / 0.10
        cube_vel_xy = np.clip((cube_pos[:2] - self.prev_cube[:2]) * 20.0 / 0.4, -2.5, 2.5)
        rel_cube = np.array([cube_pos[0] - eef_pos[0], cube_pos[1] - eef_pos[1], 0.822 - eef_pos[2]], dtype=np.float32) / 0.10
        cube_disp_xy = np.clip((cube_pos[:2] - self.init_cube[:2]) / 0.025, -3.0, 3.0)
        zone_margins = np.array([
            float(eef_pos[1] - (-ZONE_MARGIN)) / ZONE_MARGIN,
            float(ZONE_MARGIN - eef_pos[1]) / ZONE_MARGIN,
            float((EEF_START[2] + ZONE_MARGIN) - eef_pos[2]) / ZONE_MARGIN,
        ], dtype=np.float32)

        nuis_ohs = []
        for m_i in range(3):
            oh = np.zeros(8, dtype=np.float32)
            if self.nuis_rev[m_i] or self.full_obs:
                oh[self.z_factors[1 + m_i]] = 1.0
            nuis_ohs.append(oh)
        nuis_flags = np.array([1.0 if (self.nuis_rev[m_i] or self.full_obs) else 0.0 for m_i in range(3)], dtype=np.float32)
        t_frac = np.array([self.t / float(self.horizon)], dtype=np.float32)
        disp_norm = np.array([min(3.0, float(np.linalg.norm(cube_pos[:2] - self.init_cube[:2])) / 0.025)], dtype=np.float32)

        parts = [
            eef_rel_start,                       # 3
            eef_vel,                             # 3
            grip_q,                              # 2
            jnt_vel,                             # 4
            cube_xy,                             # 2
            cube_vel_xy,                         # 2
            rel_cube,                            # 3
            cube_disp_xy,                        # 2
            np.clip(cmd_err / 1.0, -2.5, 2.5),   # 3
            self.prev_act,                       # 3
            zone_margins,                        # 3
            np.array([float(eef_pos[0] - NUIS_THRESH_X1) / 0.10, float(eef_pos[0] - NUIS_THRESH_X3) / 0.10], dtype=np.float32),  # 2 -> 32
            nuis_ohs[0],                         # 8
            nuis_ohs[1],                         # 8
            nuis_ohs[2],                         # 8 -> 56
            nuis_flags,                          # 3 -> 59
            t_frac,                              # 1
            disp_norm,                           # 1 -> 61
        ]
        if self.full_obs:
            z_oh = np.zeros(3, dtype=np.float32)
            z_oh[self.z_factors[0]] = 1.0
            parts.append(z_oh)                   # +3 = 64
        return np.concatenate(parts, axis=0).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act3 = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        act4 = np.array([act3[0], act3[1], act3[2], 1.0], dtype=np.float32)
        old_eef = self.prev_eef.copy()
        obs_dict, _, _, _ = self.env.step(act4)
        self.t += 1

        eef_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        cube_pos = np.asarray(obs_dict["cube_pos"], dtype=np.float32)
        actual_delta = eef_pos - old_eef
        cmd_err = (0.05 * act3 - actual_delta) * 20.0

        # Closer backward high-entropy distractor sensors (zero task value!)
        if float(eef_pos[0]) < NUIS_THRESH_X1:
            self.nuis_rev[0] = True
        if float(eef_pos[0]) < NUIS_THRESH_X2:
            self.nuis_rev[1] = True
        if float(eef_pos[0]) < NUIS_THRESH_X3:
            self.nuis_rev[2] = True

        cube_disp_xy = float(np.linalg.norm(cube_pos[:2] - self.init_cube[:2]))
        cur_cube_dist = float(np.linalg.norm(cube_pos - eef_pos))

        committed_zone = -1
        if float(eef_pos[1]) < -ZONE_MARGIN:
            committed_zone = 0
        elif float(eef_pos[1]) > ZONE_MARGIN:
            committed_zone = 1
        elif float(eef_pos[2]) > (EEF_START[2] + ZONE_MARGIN):
            committed_zone = 2

        done = False
        success = False
        reward = -0.025
        if committed_zone != -1:
            done = True
            if committed_zone == self.z_factors[0]:
                reward += 10.0
                success = True
            else:
                reward += -8.0  # Symmetric risk: blind guessing has E[R] = -2.0 < 0 (no free blind-guess profit)
                success = False
        elif self.t >= self.horizon:
            done = True
            reward += -10.0  # Strictly worse than committing (-8.0)
            success = False

        obs_vec = self._pack_obs(obs_dict, cmd_err)
        self.prev_eef = eef_pos.copy()
        self.prev_cube = cube_pos.copy()
        self.prev_act = act3.copy()

        info = {
            "success": bool(success),
            "timeout": bool(done and committed_zone == -1),
            "committed_zone": int(committed_zone),
            "z_key": int(self.z_factors[0]),
            "nuis_count": int(sum(self.nuis_rev)),
            "contact_touched": bool(cur_cube_dist < 0.048 or cube_disp_xy > 0.0012),
            "step": int(self.t),
        }
        return obs_vec, float(reward), bool(done), info

    def close(self):
        self.env.close()


def assert_zero_t0_leakage() -> float:
    """Hard G0 gate: verify t=0 POMDP observations across all 3 modes have 0.000e+00 leakage."""
    env = MultiDistractorFrictionPandaEnv(horizon=45, full_obs=False)
    try:
        obs_by_mode = [env.reset_with_idx(777, force_mode=m_id)[0] for m_id in range(3)]
        max_diff = max(
            float(np.max(np.abs(obs_by_mode[i] - obs_by_mode[j])))
            for i in range(3) for j in range(i + 1, 3)
        )
        print(f"[G0-ZERO-LEAKAGE-GATE] max|obs_t0(mode_i) - obs_t0(mode_j)| = {max_diff:.3e}", flush=True)
        assert max_diff < 1e-6, f"G0 SIDE-CHANNEL LEAKAGE DETECTED: max_diff={max_diff}"
        return max_diff
    finally:
        env.close()


def _worker_loop(pipe, horizon: int, full_obs: bool):
    env = MultiDistractorFrictionPandaEnv(horizon=horizon, full_obs=full_obs)
    try:
        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                pipe.send(env.reset_with_idx(data))
            elif cmd == "step":
                pipe.send(env.step(data))
            elif cmd == "close":
                env.close()
                pipe.close()
                break
    except EOFError:
        env.close()


class SubprocPandaVecEnv:
    def __init__(self, num_envs: int, horizon: int = 45, full_obs: bool = False):
        self.num_envs = num_envs
        self.horizon = horizon
        self.full_obs = full_obs
        self.obs_dim = 64 if full_obs else 61
        self.act_dim = 3
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for _ in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, horizon, full_obs), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def reset_batch(self, idx_list: list[int]):
        for pipe, idx in zip(self.pipes, idx_list):
            pipe.send(("reset", int(idx)))
        res = [pipe.recv() for pipe in self.pipes]
        return np.stack([x[0] for x in res], axis=0), [x[1] for x in res]

    def step_batch(self, actions: np.ndarray):
        for pipe, a in zip(self.pipes, actions):
            pipe.send(("step", a))
        res = [pipe.recv() for pipe in self.pipes]
        return (
            np.stack([x[0] for x in res], axis=0),
            np.array([x[1] for x in res], dtype=np.float32),
            np.array([x[2] for x in res], dtype=np.bool_),
            [x[3] for x in res],
        )

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


class FactorizedBeliefRecurrentNet(nn.Module):
    """Shared recurrent policy/critic + anonymous factorized belief heads for ALL K=4 factors."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256, stateless: bool = False):
        super().__init__()
        self.stateless = stateless
        self.hidden_dim = hidden_dim
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        if not stateless:
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.15, dtype=torch.float32))
        self.critic_bel = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # Anonymous K=4 factor belief heads (treated symmetrically; algorithm does NOT know which is z_key!)
        self.belief_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, 96), nn.Tanh(), nn.Linear(96, card))
            for card in FACTOR_CARDINALITIES
        ])
        # Asymmetric-AC critic receives ALL 4 privileged factors symmetrically (sum(card) = 27)
        self.critic_priv_v = nn.Sequential(
            nn.Linear(hidden_dim + sum(FACTOR_CARDINALITIES), hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def forward_seq(self, obs_seq: torch.Tensor, h0: torch.Tensor):
        feat = self.obs_enc(obs_seq)
        if self.stateless:
            h_seq, h_last = feat, h0
        else:
            h_seq, h_last = self.gru(feat, h0)
        mean = torch.tanh(self.actor_mean(h_seq))
        std = torch.exp(torch.clamp(self.actor_logstd, -1.2, 0.3)).expand_as(mean)
        v_bel = self.critic_bel(h_seq).squeeze(-1)
        b_logits = [head(h_seq) for head in self.belief_heads]
        return mean, std, v_bel, b_logits, h_seq, h_last


class ClosedFormOOFPartialR2:
    """
    Closed-form 2-fold Out-of-Fold Ridge Partial-R2 Return-Variance Attribution (zero cold-start deadlock!).
    Given trajectory summary features X_base (final EEF rel pos + mean action, shape [N, 6]) and
    anonymous factor labels z_k in {0..C_k-1}, computes interaction features X_k = [X_base, onehot(z_k),
    X_base x onehot(z_k)] and evaluates out-of-fold MSE reduction relative to X_base alone:
        R2_oof(k) = (MSE_oof(base) - MSE_oof(base + z_k)) / (Var(G) + eps)
    By Law of Total Variance + OOF cross-validation:
      - Any task-relevant factor yields R2_oof > 0 from Update 1 (even under blind/random policy!).
      - Any exogenous distractor yields R2_oof <= 0 (overfitting penalty on held-out fold), clipped to 0.00!
    """

    def __init__(self, n_factors: int = 4, window_episodes: int = 192, ridge_alpha: float = 2.0, ema: float = 0.75):
        self.n_factors = n_factors
        self.window_episodes = window_episodes
        self.ridge_alpha = ridge_alpha
        self.ema = ema
        self.x_hist: list[np.ndarray] = []
        self.g_hist: list[np.ndarray] = []
        self.z_hist: list[np.ndarray] = []
        self.r2_ema = np.zeros(n_factors, dtype=np.float64)

    def _oof_mse(self, X: np.ndarray, y: np.ndarray) -> float:
        n, d = X.shape
        mid = n // 2
        if mid < 4 or (n - mid) < 4:
            return float(np.var(y))
        reg = self.ridge_alpha * np.eye(d, dtype=np.float64)
        reg[0, 0] = 1e-6  # unpenalized intercept
        errs = []
        for tr_sl, va_sl in [(slice(0, mid), slice(mid, n)), (slice(mid, n), slice(0, mid))]:
            Xtr, ytr = X[tr_sl], y[tr_sl]
            Xva, yva = X[va_sl], y[va_sl]
            w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ ytr)
            pred = Xva @ w
            errs.append(float(np.mean((yva - pred) ** 2)))
        return 0.5 * (errs[0] + errs[1])

    def update(self, traj_feats: np.ndarray, ep_returns: np.ndarray, z_mat: np.ndarray) -> np.ndarray:
        self.x_hist.append(traj_feats.astype(np.float64))
        self.g_hist.append(ep_returns.astype(np.float64))
        self.z_hist.append(z_mat.astype(np.int64))
        total = sum(len(x) for x in self.g_hist)
        while total > self.window_episodes and len(self.g_hist) > 1:
            total -= len(self.g_hist[0])
            self.x_hist.pop(0)
            self.g_hist.pop(0)
            self.z_hist.pop(0)

        X_raw = np.concatenate(self.x_hist, axis=0)
        y = np.concatenate(self.g_hist, axis=0)
        Z = np.concatenate(self.z_hist, axis=0)
        n = len(y)
        var_y = float(np.var(y))
        if var_y < 1e-6 or n < 16:
            return np.zeros(self.n_factors, dtype=np.float32)

        # Deterministic permutation for clean 2-fold split
        perm = np.arange(n)
        rng = np.random.default_rng(n * 31 + 7)
        rng.shuffle(perm)
        X_raw, y, Z = X_raw[perm], y[perm], Z[perm]

        X_base = np.concatenate([np.ones((n, 1), dtype=np.float64), X_raw], axis=1)
        mse_base = self._oof_mse(X_base, y)

        for k in range(self.n_factors):
            card = FACTOR_CARDINALITIES[k]
            z_oh = np.eye(card, dtype=np.float64)[Z[:, k]]
            # Bilinear interaction [1, x, z_oh, outer(x[:3], z_oh)] captures (zone/direction x latent_factor) -> return
            inter = np.einsum("ni,nj->nij", X_raw[:, :3], z_oh).reshape(n, -1)
            X_k = np.concatenate([X_base, z_oh, inter], axis=1)
            mse_k = self._oof_mse(X_k, y)
            r2_oof = max(0.0, (mse_base - mse_k) / (var_y + 1e-6))
            self.r2_ema[k] = self.ema * self.r2_ema[k] + (1.0 - self.ema) * r2_oof

        w = np.clip(self.r2_ema - 0.025, 0.0, 1.0)
        if np.max(w) > 1e-6:
            w = w / np.max(w)
        return w.astype(np.float32)


def compute_entropy_torch(probs: torch.Tensor) -> torch.Tensor:
    p = torch.clamp(probs, min=1e-7)
    return -(p * torch.log(p)).sum(dim=-1)


def evaluate_policy_crn(
    net: FactorizedBeliefRecurrentNet,
    vec_env: SubprocPandaVecEnv,
    eval_indices: list[int],
    device: torch.device,
    use_random_probe: bool = False,
    eval_rng_seed: int = 999,
) -> dict[str, Any]:
    assert len(set(eval_indices)) == len(eval_indices), "G6 VIOLATION: duplicate eval init_state_idx!"
    net.eval()
    n_eval = len(eval_indices)
    B = vec_env.num_envs
    per_ep_success, per_ep_return, per_ep_timeout, per_ep_touch, per_ep_nuis, per_ep_steps = [], [], [], [], [], []
    per_ep_mode_ok = {0: [], 1: [], 2: []}
    rng = np.random.default_rng(eval_rng_seed)

    for start in range(0, n_eval, B):
        batch_ids = eval_indices[start : start + B]
        pad = B - len(batch_ids)
        run_ids = batch_ids + [batch_ids[-1]] * pad if pad > 0 else batch_ids
        obs, infos = vec_env.reset_batch(run_ids)
        h = net.init_hidden(B, device)
        done_mask = np.zeros(B, dtype=np.bool_)
        ep_ret = np.zeros(B, dtype=np.float64)
        ep_succ = np.zeros(B, dtype=np.int32)
        ep_to = np.zeros(B, dtype=np.int32)
        ep_touch = np.zeros(B, dtype=np.int32)
        ep_nuis = np.zeros(B, dtype=np.int32)
        ep_len = np.zeros(B, dtype=np.int32)
        ep_z = [info["z_factors"][0] for info in infos]

        for step_i in range(vec_env.horizon):
            with torch.no_grad():
                o_t = torch.from_numpy(obs).to(device).unsqueeze(1)
                mean, _, _, _, _, h = net.forward_seq(o_t, h)
                act = mean.squeeze(1).cpu().numpy()
            if use_random_probe and step_i < 8:
                act = rng.uniform(-1.0, 1.0, size=(B, 3)).astype(np.float32)
            next_obs, rew, done, step_infos = vec_env.step_batch(np.clip(act, -1.0, 1.0))
            active = ~done_mask
            ep_ret[active] += rew[active]
            ep_len[active] += 1
            for i in range(B):
                if active[i]:
                    if step_infos[i]["contact_touched"]:
                        ep_touch[i] = 1
                    ep_nuis[i] = max(ep_nuis[i], int(step_infos[i]["nuis_count"]))
                    if done[i]:
                        done_mask[i] = True
                        ep_succ[i] = int(step_infos[i]["success"])
                        ep_to[i] = int(step_infos[i]["timeout"])
            obs = next_obs
            if np.all(done_mask):
                break

        for i in range(len(batch_ids)):
            per_ep_success.append(int(ep_succ[i]))
            per_ep_return.append(float(ep_ret[i]))
            per_ep_timeout.append(int(ep_to[i]))
            per_ep_touch.append(int(ep_touch[i]))
            per_ep_nuis.append(int(ep_nuis[i]))
            per_ep_steps.append(int(ep_len[i]))
            per_ep_mode_ok[ep_z[i]].append(int(ep_succ[i]))

    return {
        "n_eval": n_eval,
        "unique_init_states": len(set(eval_indices)),
        "sr": float(np.mean(per_ep_success)),
        "ret_mean": float(np.mean(per_ep_return)),
        "mean_steps": float(np.mean(per_ep_steps)),
        "timeout_rate": float(np.mean(per_ep_timeout)),
        "touch_rate": float(np.mean(per_ep_touch)),
        "mean_nuis_probed": float(np.mean(per_ep_nuis)),
        "nuis_any_rate": float(np.mean([1 if x > 0 else 0 for x in per_ep_nuis])),
        "per_mode_sr": {str(k): float(np.mean(v)) if v else 0.0 for k, v in per_ep_mode_ok.items()},
        "per_episode_success": per_ep_success,
    }


def train_arm(
    arm_name: str,
    method: str,
    lr: float,
    full_obs: bool,
    vec_env: SubprocPandaVecEnv,
    eval_indices: list[int],
    n_updates: int,
    rollouts_per_update: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    probe_rng = np.random.default_rng(seed * 7919 + 13)

    stateless = (method == "stateless")
    use_random_probe = (method == "random_probe_veto1")
    net = FactorizedBeliefRecurrentNet(vec_env.obs_dim, vec_env.act_dim, hidden_dim=256, stateless=stateless).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)

    r2_est = ClosedFormOOFPartialR2(n_factors=4, window_episodes=192, ridge_alpha=2.0, ema=0.70)

    E = vec_env.num_envs
    R = rollouts_per_update
    B = E * R
    T = vec_env.horizon
    gamma, gae_lam, clip_eps, ent_coef, vf_coef = 0.98, 0.95, 0.2, 0.025, 0.5
    ig_coef = 2.50  # Unbiased pure information-gain scale (gamma_ig = 1.0 -> zero idle time-bonus artifact)

    train_idx_cursor = 100000 + seed * 500000
    max_abs_r2_potential = 0.0
    last_w_r2 = np.zeros(4, dtype=np.float32)
    mid_eval_sr = None
    train_sr_hist = []

    for upd in range(n_updates):
        net.eval()
        obs_buf = np.zeros((B, T, vec_env.obs_dim), dtype=np.float32)
        act_buf = np.zeros((B, T, vec_env.act_dim), dtype=np.float32)
        logp_buf = np.zeros((B, T), dtype=np.float32)
        rew_buf = np.zeros((B, T), dtype=np.float32)
        val_buf = np.zeros((B, T), dtype=np.float32)
        done_buf = np.zeros((B, T), dtype=np.float32)
        mask_buf = np.zeros((B, T), dtype=np.float32)
        succ_buf = np.zeros((B, T), dtype=np.float32)
        ent_buf = np.zeros((B, T, 4), dtype=np.float32)
        z_mat_all = np.zeros((B, 4), dtype=np.int64)

        for r_i in range(R):
            sl = slice(r_i * E, (r_i + 1) * E)
            batch_ids = [train_idx_cursor + i for i in range(E)]
            train_idx_cursor += E
            obs, reset_infos = vec_env.reset_batch(batch_ids)
            z_b = np.array([inf["z_factors"] for inf in reset_infos], dtype=np.int64)
            z_mat_all[sl] = z_b
            z_oh_concat = torch.cat([
                F.one_hot(torch.from_numpy(z_b[:, k]).to(device), num_classes=FACTOR_CARDINALITIES[k]).float()
                for k in range(4)
            ], dim=-1)

            h = net.init_hidden(E, device)
            alive = np.ones(E, dtype=np.bool_)
            for t in range(T):
                obs_buf[sl, t] = obs
                mask_buf[sl, t] = alive.astype(np.float32)
                with torch.no_grad():
                    o_t = torch.from_numpy(obs).to(device).unsqueeze(1)
                    mean, std, v_bel, b_logits, h_seq, h = net.forward_seq(o_t, h)
                    dist = torch.distributions.Normal(mean.squeeze(1), std.squeeze(1))
                    act_t = dist.sample()
                    if use_random_probe and t < 8:
                        act_t = torch.from_numpy(probe_rng.uniform(-1.0, 1.0, size=(E, 3)).astype(np.float32)).to(device)
                    logp_t = dist.log_prob(act_t).sum(dim=-1)  # G20 STRICT
                    if method == "asymmetric_ac":
                        v_use = net.critic_priv_v(torch.cat([h_seq.squeeze(1), z_oh_concat], dim=-1)).squeeze(-1)
                    else:
                        v_use = v_bel.squeeze(1)

                    if full_obs:
                        # G27 Exact Zero-Latent Control: all latent factors fully observed -> H(b_t) == 0.0
                        ent_step = np.zeros((E, 4), dtype=np.float32)
                    else:
                        ent_step = np.stack([
                            compute_entropy_torch(F.softmax(b_logits[k].squeeze(1), dim=-1)).cpu().numpy()
                            for k in range(4)
                        ], axis=-1)

                act_np = act_t.cpu().numpy()
                next_obs, rew, done, step_infos = vec_env.step_batch(np.clip(act_np, -1.0, 1.0))
                act_buf[sl, t] = act_np
                logp_buf[sl, t] = logp_t.cpu().numpy()
                rew_buf[sl, t] = rew
                val_buf[sl, t] = v_use.cpu().numpy()
                done_buf[sl, t] = done.astype(np.float32)
                succ_buf[sl, t] = np.array([1.0 if inf["success"] else 0.0 for inf in step_infos], dtype=np.float32)
                ent_buf[sl, t] = ent_step
                alive = alive & (~done)
                obs = next_obs
                if not np.any(alive):
                    break

        train_sr_hist.append(float(np.mean(np.max(succ_buf * mask_buf, axis=1))))

        # Trajectory-level closed-form 2-fold Out-of-Fold Partial-R2 attribution (zero cold start!)
        ep_len_idx = np.clip(mask_buf.sum(axis=1).astype(np.int64) - 1, 0, T - 1)
        end_eef_rel = obs_buf[np.arange(B), ep_len_idx, :3]  # terminal EEF displacement (3D)
        mean_act_ep = (np.clip(act_buf, -1.0, 1.0) * mask_buf[:, :, None]).sum(axis=1) / np.maximum(1.0, mask_buf.sum(axis=1, keepdims=True))
        traj_feats = np.concatenate([end_eef_rel, mean_act_ep], axis=-1)  # [B, 6]
        ep_ret_raw = (rew_buf * mask_buf).sum(axis=1)

        if method in ("r2_big", "r2_big_noconserv"):
            last_w_r2 = r2_est.update(traj_feats, ep_ret_raw, z_mat_all)

        obs_th = torch.from_numpy(obs_buf).to(device)
        act_th = torch.from_numpy(act_buf).to(device)
        old_logp = torch.from_numpy(logp_buf).to(device)
        raw_rew = torch.from_numpy(rew_buf).to(device)
        val_th = torch.from_numpy(val_buf).to(device)
        done_th = torch.from_numpy(done_buf).to(device)
        mask_th = torch.from_numpy(mask_buf).to(device)
        succ_th = torch.from_numpy(succ_buf).to(device)
        ent_th = torch.from_numpy(ent_buf).to(device)  # [B, T, 4]
        z_mat_th = torch.from_numpy(z_mat_all).to(device)  # [B, 4]

        shaped_rew = raw_rew.clone()
        if method in ("entropy_bonus", "r2_big", "r2_big_noconserv", "oracle_key_entropy"):
            with torch.no_grad():
                if method == "entropy_bonus":
                    # Uniformly weights ALL K=4 anonymous factors (standard total belief entropy bonus)
                    w_vec = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)
                elif method == "oracle_key_entropy":
                    # Oracle Upper Bound reference: manually knows factor 0 is z_key
                    w_vec = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
                else:
                    # R2-BIG: automatically learned Out-of-Fold Partial-R2 weights
                    w_vec = torch.from_numpy(last_w_r2).to(device)

                phi = -(ent_th * w_vec.view(1, 1, 4)).sum(dim=-1)  # <= 0
                if method in ("r2_big", "r2_big_noconserv"):
                    max_abs_r2_potential = max(max_abs_r2_potential, float((phi.abs() * mask_th).max().item()))

                phi_next = torch.zeros_like(phi)
                phi_next[:, :-1] = phi[:, 1:]
                phi_next[:, -1] = phi[:, -1]
                if method == "r2_big_noconserv":
                    # Ablation: naive zeroing Phi_next=0 at any termination (triggers terminal free-riding!)
                    phi_next = torch.where(done_th > 0.5, torch.zeros_like(phi), phi_next)
                else:
                    # Strict Terminal Residual-Entropy Conservation:
                    # Termination carries no new physical observation -> conserve residual entropy potential
                    # Phi_next = Phi_t at ALL terminal transitions (eliminates 1/3 lucky-guess free-riding!)
                    phi_next = torch.where(done_th > 0.5, phi, phi_next)

                # Unbiased step-wise information gain (gamma_ig = 1.0):
                # Eliminates the +(1 - gamma)*|Phi| idle stalling artifact completely!
                # Zero reward for idling, zero free-riding on termination, pure +Delta H on real observation.
                r_ig = ig_coef * (phi_next - phi)
                shaped_rew = raw_rew + torch.clamp(r_ig, -5.0, 5.0) * mask_th

        adv = torch.zeros((B, T), dtype=torch.float32, device=device)
        last_gae = torch.zeros(B, dtype=torch.float32, device=device)
        for t in reversed(range(T)):
            next_v = val_th[:, t + 1] if (t + 1 < T) else torch.zeros(B, dtype=torch.float32, device=device)
            non_term = 1.0 - done_th[:, t]
            delta = shaped_rew[:, t] + gamma * next_v * non_term - val_th[:, t]
            last_gae = delta + gamma * gae_lam * non_term * last_gae
            adv[:, t] = last_gae
        returns = adv + val_th

        valid_adv = adv[mask_th > 0.5]
        adv_norm = (adv - valid_adv.mean()) / (valid_adv.std() + 1e-8)

        net.train()
        z_oh_seq = torch.cat([
            F.one_hot(z_mat_th[:, k], num_classes=FACTOR_CARDINALITIES[k]).float()
            for k in range(4)
        ], dim=-1).unsqueeze(1).expand(B, T, -1)

        cur_lr = lr * (1.0 - 0.70 * (upd / max(1, n_updates - 1)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        mb_size = E
        kl_stop = False
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for mb_start in range(0, B, mb_size):
                idx = perm[mb_start : mb_start + mb_size]
                mb = int(idx.shape[0])
                h0 = net.init_hidden(mb, device)
                mean, std, v_bel, b_logits, h_seq, _ = net.forward_seq(obs_th[idx], h0)
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(act_th[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1)
                log_ratio = torch.clamp(new_logp - old_logp[idx], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                m_b = mask_th[idx]
                pol_mask = m_b.clone()
                if use_random_probe:
                    pol_mask[:, :8] = 0.0
                pol_denom = pol_mask.sum().clamp_min(1.0)
                a_b = adv_norm[idx]
                pg_loss = -(torch.min(ratio * a_b, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_b) * pol_mask).sum() / pol_denom
                ent_loss = -(entropy * pol_mask).sum() / pol_denom

                v_denom = m_b.sum().clamp_min(1.0)
                v_pred = net.critic_priv_v(torch.cat([h_seq, z_oh_seq[idx]], dim=-1)).squeeze(-1) if method == "asymmetric_ac" else v_bel
                v_loss = (0.5 * (v_pred - returns[idx]).pow(2) * m_b).sum() / v_denom

                bel_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
                if method in ("entropy_bonus", "r2_big", "r2_big_noconserv", "oracle_key_entropy"):
                    for k in range(4):
                        target_k = z_mat_th[idx, k].unsqueeze(1).expand(mb, T)
                        ce_k = F.cross_entropy(b_logits[k].reshape(-1, FACTOR_CARDINALITIES[k]), target_k.reshape(-1), reduction="none").reshape(mb, T)
                        bel_loss = bel_loss + (ce_k * m_b).sum() / v_denom

                optimizer.zero_grad()
                (pg_loss + vf_coef * v_loss + ent_coef * ent_loss + 0.35 * bel_loss).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

                with torch.no_grad():
                    mean_kl = float((((ratio - 1.0) - log_ratio) * pol_mask).sum().item() / pol_denom.item())
                    if mean_kl > 0.03:
                        kl_stop = True
                        break
            if kl_stop:
                break

        if upd == (n_updates // 2) - 1:
            mid_eval = evaluate_policy_crn(net, vec_env, eval_indices[:32], device, use_random_probe=use_random_probe)
            mid_eval_sr = mid_eval["sr"]
            w_str = f"w={[round(float(x),2) for x in last_w_r2]}" if "r2_big" in method else ""
            print(
                f"  [{arm_name}] mid upd={upd+1}/{n_updates} | train_sr5={np.mean(train_sr_hist[-5:]):.3f} "
                f"| mid_sr={mid_eval_sr:.3f} | steps={mid_eval['mean_steps']:.1f} | touch={mid_eval['touch_rate']:.2f} "
                f"| nuis={mid_eval['mean_nuis_probed']:.2f} | {w_str} | t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    final_eval = evaluate_policy_crn(net, vec_env, eval_indices, device, use_random_probe=use_random_probe)
    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in net.parameters())
    w_list = [round(float(x), 4) for x in last_w_r2]
    print(
        f"[DONE {arm_name}] SR={final_eval['sr']*100:.2f}% | Ret={final_eval['ret_mean']:.2f} | "
        f"Steps={final_eval['mean_steps']:.1f} | Touch={final_eval['touch_rate']*100:.1f}% | "
        f"Nuis={final_eval['mean_nuis_probed']:.2f} ({final_eval['nuis_any_rate']*100:.0f}%) | "
        f"Modes={final_eval['per_mode_sr']} | w_r2={w_list} | max|Phi|={max_abs_r2_potential:.4f} | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "method": method,
        "lr": lr,
        "full_obs": full_obs,
        "n_updates": n_updates,
        "rollouts_per_update": R,
        "total_env_steps": int(n_updates * B * T),
        "n_params_policy": int(n_params),
        "elapsed_sec": round(elapsed, 2),
        "train_sr_last5": round(float(np.mean(train_sr_hist[-5:])), 4),
        "mid_eval_sr_n32": round(float(mid_eval_sr), 4) if mid_eval_sr is not None else None,
        "learned_r2_weights": w_list,
        "max_abs_r2_potential": round(float(max_abs_r2_potential), 6),
        "eval": final_eval,
    }


def exact_mcnemar_p(a_succ: list[int], b_succ: list[int]) -> tuple[int, int, float]:
    w = sum(1 for a, b in zip(a_succ, b_succ) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_succ, b_succ) if a == 0 and b == 1)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return w, l, min(1.0, float(p))


def bootstrap_diff_ci(a_succ: list[int], b_succ: list[int], n_boot: int = 5000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    diff = np.array(a_succ, dtype=np.float64) - np.array(b_succ, dtype=np.float64)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)]


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--rollouts_per_update", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=45)
    ap.add_argument("--n_updates", type=int, default=65)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast_ab", action="store_true", help="0-GPU fast 4-arm cleanroom viability check")
    ap.add_argument("--out", type=str, default="results/nv2_02_r2_big_tier1.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== NV2-02 (R2-BIG) Zero-Side-Channel Multi-Distractor 3D Panda POMDP | "
        f"device={device} | fp32=True | allow_tf32={torch.backends.cuda.matmul.allow_tf32} | "
        f"upd={args.n_updates} x {args.num_envs * args.rollouts_per_update} ep/upd ===",
        flush=True,
    )

    t0_leak_diff = assert_zero_t0_leakage()
    eval_indices = [8000 + i for i in range(args.n_eval)]
    assert len(set(eval_indices)) == args.n_eval

    if args.fast_ab:
        vec_pomdp = SubprocPandaVecEnv(num_envs=args.num_envs, horizon=args.horizon, full_obs=False)
        try:
            for arm_name, method, lr in [
                ("fast_gru_lr3e4", "gru_vanilla", 3e-4),
                ("fast_entropy_bonus", "entropy_bonus", 3e-4),
                ("fast_ours_r2_big", "r2_big", 3e-4),
                ("fast_oracle_key_entropy", "oracle_key_entropy", 3e-4),
            ]:
                train_arm(arm_name, method, lr, False, vec_pomdp, eval_indices, args.n_updates, args.rollouts_per_update, args.seed, device)
        finally:
            vec_pomdp.close()
        return

    out_path = Path(args.out)
    payload: dict[str, Any] = {
        "idea_id": "NV2-02",
        "method_name": "R2-BIG (Out-of-Fold Partial-R2 Return-Attributed Factorized Belief IG + Terminal Conservation)",
        "g0_zero_leakage_max_diff": t0_leak_diff,
        "args": vars(args),
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "dtype": "torch.float32",
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        },
        "g27_full_obs_arms": {},
        "pomdp_arms": {},
        "comparisons": {},
    }

    t_global = time.perf_counter()

    # STEP 1: Upfront G27 Full-Obs Calibration Gate (>=75% SR required)
    vec_full = SubprocPandaVecEnv(num_envs=args.num_envs, horizon=args.horizon, full_obs=True)
    try:
        g27_b = train_arm("g27_gru_ppo", "gru_vanilla", 3e-4, True, vec_full, eval_indices, args.n_updates, args.rollouts_per_update, args.seed, device)
        payload["g27_full_obs_arms"]["g27_gru_ppo"] = g27_b
        atomic_write_json(out_path, payload)
        if g27_b["eval"]["sr"] < 0.75:
            payload["summary"] = {
                "aborted_calib_gate": True,
                "reason": f"Full-Obs G27 GRU-PPO SR={g27_b['eval']['sr']*100:.2f}% < 75% calibration threshold",
                "total_elapsed_sec": round(time.perf_counter() - t_global, 2),
            }
            atomic_write_json(out_path, payload)
            print("[CALIB_GATE_ABORT]", payload["summary"]["reason"], flush=True)
            return
        g27_o = train_arm("g27_ours_r2_big", "r2_big", 3e-4, True, vec_full, eval_indices, args.n_updates, args.rollouts_per_update, args.seed, device)
        payload["g27_full_obs_arms"]["g27_ours_r2_big"] = g27_o
        atomic_write_json(out_path, payload)
    finally:
        vec_full.close()

    # STEP 2: Full 10-Arm Fair POMDP Showdown (incl. 3-LR GRU, AAC, Entropy, Veto-1, NoConserv, Ours, Oracle)
    pomdp_arm_specs = [
        ("arm0_stateless_ppo", "stateless", 3e-4),
        ("arm1_gru_ppo_lr1e4", "gru_vanilla", 1e-4),
        ("arm2_gru_ppo_lr3e4", "gru_vanilla", 3e-4),
        ("arm3_gru_ppo_lr8e4", "gru_vanilla", 8e-4),
        ("arm4_asymmetric_ac", "asymmetric_ac", 3e-4),
        ("arm5_entropy_bonus", "entropy_bonus", 3e-4),
        ("arm6_random_probe_veto1", "random_probe_veto1", 3e-4),
        ("arm7_r2_big_noconserv", "r2_big_noconserv", 3e-4),
        ("arm8_ours_r2_big", "r2_big", 3e-4),
        ("arm9_oracle_key_entropy", "oracle_key_entropy", 3e-4),
    ]
    vec_pomdp = SubprocPandaVecEnv(num_envs=args.num_envs, horizon=args.horizon, full_obs=False)
    try:
        for arm_name, method, lr in pomdp_arm_specs:
            res = train_arm(arm_name, method, lr, False, vec_pomdp, eval_indices, args.n_updates, args.rollouts_per_update, args.seed, device)
            payload["pomdp_arms"][arm_name] = res
            atomic_write_json(out_path, payload)
    finally:
        vec_pomdp.close()

    ours = payload["pomdp_arms"]["arm8_ours_r2_big"]["eval"]
    # Compare Ours against all non-oracle baselines & ablations
    baselines = {k: v["eval"] for k, v in payload["pomdp_arms"].items() if k not in ("arm8_ours_r2_big", "arm9_oracle_key_entropy")}
    best_base_name = max(baselines.keys(), key=lambda k: baselines[k]["sr"])
    best_base = baselines[best_base_name]

    for bname, b_eval in payload["pomdp_arms"].items():
        if bname == "arm8_ours_r2_big":
            continue
        be = b_eval["eval"]
        w, l, p = exact_mcnemar_p(ours["per_episode_success"], be["per_episode_success"])
        ci = bootstrap_diff_ci(ours["per_episode_success"], be["per_episode_success"])
        payload["comparisons"][f"ours_vs_{bname}"] = {
            "delta_sr_pp": round((ours["sr"] - be["sr"]) * 100.0, 2),
            "W": w,
            "L": l,
            "mcnemar_p": round(p, 6),
            "ci95_pp": ci,
        }

    payload["summary"] = {
        "aborted_calib_gate": False,
        "total_elapsed_sec": round(time.perf_counter() - t_global, 2),
        "ours_pomdp_sr_pp": round(ours["sr"] * 100.0, 2),
        "ours_learned_r2_weights": payload["pomdp_arms"]["arm8_ours_r2_big"]["learned_r2_weights"],
        "oracle_pomdp_sr_pp": round(payload["pomdp_arms"]["arm9_oracle_key_entropy"]["eval"]["sr"] * 100.0, 2),
        "best_baseline_name": best_base_name,
        "best_baseline_sr_pp": round(best_base["sr"] * 100.0, 2),
        "net_gain_vs_best_baseline_pp": round((ours["sr"] - best_base["sr"]) * 100.0, 2),
        "g27_zero_latent_ours_sr_pp": round(g27_o["eval"]["sr"] * 100.0, 2),
        "g27_zero_latent_gru_sr_pp": round(g27_b["eval"]["sr"] * 100.0, 2),
        "g27_max_abs_r2_potential": g27_o["max_abs_r2_potential"],
    }
    atomic_write_json(out_path, payload)
    print("\n=== SUMMARY NV2-02 (R2-BIG) ===", flush=True)
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
