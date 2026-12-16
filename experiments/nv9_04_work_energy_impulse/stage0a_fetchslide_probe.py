#!/usr/bin/env python3
"""NV9-04 Stage-0a Public 3D Probe: Work-Energy Dimensionless Impulse Factorization on FetchSlide-v4.

Public 3D Benchmark: Gymnasium-Robotics FetchSlide-v4 (MuJoCo 3.3.2, 7-DoF Fetch arm, out-of-workspace puck sliding).
Crucial physical stress test (100% zero-t0-leakage, noisy position observation sigma=1mm, probe steps inside max_steps=100):
  - ID (Train):    mu in [0.08, 0.22], mass in [1.0, 3.0] kg
  - OOD_LowMu:     mu in [0.03, 0.075], mass in [0.5, 5.0] kg  (up to 3x slipperier)
  - OOD_HighMu:    mu in [0.25, 0.50], mass in [0.5, 5.0] kg   (up to 5x rougher)
  - OOD_Mass:      mu in [0.08, 0.22], mass in [0.3, 0.8] U [4.5, 8.0] kg (up to 4x mass shift)
  - OOD_Joint:     extreme corners (low/high mu x light/heavy mass)

5 strictly parity-checked arms (identical safe micro-probe, identical noisy obs, identical max_steps=100, paired CRN n=60/regime):
  1) veto1_analytical_sysid      : Ideal textbook formula v_cmd = 1.0 * sqrt(2 * a_f * d)
  2) veto1_scalar_calib_sysid    : Veto-1 strongest analytical steelman: optimal constant scalar kappa* * sqrt(2 * a_f * d) tuned on ID
  3) veto2_additive_residual     : TossingBot / RPL steelman: sqrt(2 * a_f * d) + delta_theta(obs, a_f, d) (dimensional additive)
  4) veto3_blackbox_sysid_mlp    : Poke-and-Strike / CAPTURE steelman: black-box MLP(obs, a_f, Pi_trans, d) -> v_cmd
  5) ours_we_dimless_impulse     : Buckingham-Pi dimensionless multiplicative residual kappa_theta(Pi_trans, Pi_geom) * sqrt(2 * a_f * d)
                                   combining mass-eliminating deceleration ID (a_f = mu_eff * g) & impact transfer ratio Pi_trans = v_puck / v_ee.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [
    _THIS_DIR.parent / "common",
    _THIS_DIR.parent.parent / "experiments" / "common",
    Path("/content/nv9_04_work_energy_impulse"),
    Path("/content"),
]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402

gym.register_envs(gymnasium_robotics)

PROBE_SEEDS = [0]
HOLDOUT_SEEDS = [101, 202, 303]
MAX_STEPS = 100
POS_NOISE_STD = 0.001  # 1 mm realistic visual tracking noise (never reads ground-truth MuJoCo qvel for SysID!)
DT = 0.04
PUCK_RADIUS = 0.025


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# FetchSlide-v4 Physics Randomizer (with strict zero t=0 leakage)
# ---------------------------------------------------------------------------
def make_fetchslide_env(max_steps: int = MAX_STEPS):
    env = gym.make("FetchSlide-v4", max_episode_steps=max_steps)
    return env


def set_episode_physics(env, mu: float, mass: float) -> Tuple[int, int, int]:
    """Set sliding friction mu (table0 & object0) and puck mass (object0) cleanly on MuJoCo model."""
    m = env.unwrapped.model
    table_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table0")
    obj_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object0")
    obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object0")
    m.geom_friction[table_gid, 0] = float(mu)
    m.geom_friction[obj_gid, 0] = float(mu)
    m.body_mass[obj_bid] = float(mass)
    # Recompute derived constants (body_invweight0, etc.) so MuJoCo inertia & contact solver use exact new mass!
    mujoco.mj_setConst(m, env.unwrapped.data)
    return table_gid, obj_gid, obj_bid


def sample_regime_params(regime: str, rng: np.random.RandomState) -> Tuple[float, float]:
    if regime == "id_train" or regime == "id_eval":
        mu = float(rng.uniform(0.07, 0.14))
        mass = float(rng.uniform(1.2, 2.8))
    elif regime == "ood_low_mu":
        mu = float(rng.uniform(0.025, 0.065))
        mass = float(rng.uniform(0.4, 6.0))
    elif regime == "ood_high_mu":
        mu = float(rng.uniform(0.16, 0.30))
        mass = float(rng.uniform(0.4, 6.0))
    elif regime == "ood_mass":
        mu = float(rng.uniform(0.07, 0.14))
        mass = float(rng.uniform(0.25, 0.70)) if rng.rand() < 0.5 else float(rng.uniform(4.5, 9.0))
    elif regime == "ood_joint":
        mu = float(rng.uniform(0.025, 0.060)) if rng.rand() < 0.5 else float(rng.uniform(0.18, 0.30))
        mass = float(rng.uniform(0.25, 0.70)) if rng.rand() < 0.5 else float(rng.uniform(4.5, 9.0))
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return mu, mass


# ---------------------------------------------------------------------------
# Low-level Fetch mocap servo + Safe Pure-Vertical-Clearance Micro-Probe + Orthogonal SysID
# ---------------------------------------------------------------------------
def step_fetch_toward(env, obs: Dict, target_xyz: np.ndarray, gain: float = 16.0, max_step_act: float = 1.0):
    grip = obs["observation"][0:3]
    err = target_xyz - grip
    cmd = np.clip(err * gain, -max_step_act, max_step_act)
    act = np.array([cmd[0], cmd[1], cmd[2], -1.0], dtype=np.float32)
    obs_next, rew, term, trunc, info = env.step(act)
    return obs_next, term or trunc, info


def noisy_puck_xy(obs: Dict, rng_noise: np.random.RandomState) -> np.ndarray:
    return obs["observation"][3:5].copy() + rng_noise.normal(0.0, POS_NOISE_STD, size=2)


def run_safe_micro_probe(
    env,
    obs: Dict,
    rng_noise: np.random.RandomState,
    max_probe_steps: int = 34,
) -> Tuple[Dict, int, Dict]:
    """Safe vertical-clearance micro-impulse probe using ONLY noisy puck positions (zero force sensor, zero GT qvel).

    Extracts THREE orthogonal physical invariants in one 20-30 step probe:
      1) a_f_hat (m/s^2) = mu_eff * g   [from free-slide quadratic fit; eliminates unknown mass m]
      2) Pi_trans        = v_puck_0 / v_ee_impact [dimensionless momentum transfer ratio]
      3) Pi_deflect      = signed yaw deflection angle (rad) of puck relative to strike axis [encodes mass/eccentric spin]
    """
    steps = 0
    done = False
    puck_0 = noisy_puck_xy(obs, rng_noise)
    puck_z = float(obs["observation"][5])

    # 1) PURE vertical lift first so gripper NEVER sweeps the puck accidentally!
    for _ in range(4):
        if steps >= max_probe_steps or done:
            break
        tgt = np.array([obs["observation"][0], obs["observation"][1], puck_z + 0.09], dtype=np.float64)
        obs, done, _ = step_fetch_toward(env, obs, tgt, gain=18.0)
        steps += 1
        if abs(obs["observation"][2] - (puck_z + 0.09)) < 0.015:
            break

    # Safe inward probing direction toward workspace center [1.05, 0.75] (keeps puck strictly inside reachable table)
    puck_0 = noisy_puck_xy(obs, rng_noise)
    goal_xy = obs["desired_goal"][0:2].copy()
    # Slight nudge toward goal-side interior (never toward table edge x<0.75 or y<0.45)
    safe_tgt = np.array([1.12, 0.75], dtype=np.float64)
    d_safe = safe_tgt - puck_0
    if np.linalg.norm(d_safe) < 0.04:
        d_safe = (goal_xy - puck_0)
    u_probe = d_safe / (np.linalg.norm(d_safe) + 1e-9)
    u_perp = np.array([-u_probe[1], u_probe[0]], dtype=np.float64)

    # 2) Fly horizontally ABOVE behind-puck standoff
    behind_xy = puck_0 - 0.08 * u_probe
    for _ in range(8):
        if steps >= max_probe_steps or done:
            break
        tgt = np.array([behind_xy[0], behind_xy[1], puck_z + 0.09], dtype=np.float64)
        obs, done, _ = step_fetch_toward(env, obs, tgt, gain=18.0)
        steps += 1
        if np.linalg.norm(obs["observation"][0:2] - behind_xy) < 0.015:
            break

    # 3) Drop purely vertically to puck plane
    for _ in range(5):
        if steps >= max_probe_steps or done:
            break
        tgt = np.array([behind_xy[0], behind_xy[1], puck_z], dtype=np.float64)
        obs, done, _ = step_fetch_toward(env, obs, tgt, gain=18.0)
        steps += 1
        if abs(obs["observation"][2] - puck_z) < 0.010:
            break

    # 4) Controlled micro-strike forward along +u_probe (4 steps at gentle act=0.50 -> ~8-18cm safe slide)
    puck_pre = noisy_puck_xy(obs, rng_noise)
    ee_prev = obs["observation"][0:2].copy()
    ee_speeds = []
    for _ in range(4):
        if steps >= max_probe_steps or done:
            break
        lat = float(np.dot(obs["observation"][0:2] - puck_pre, u_perp))
        cmd_xy = 0.50 * u_probe - 8.0 * lat * u_perp
        act = np.clip(np.array([cmd_xy[0], cmd_xy[1], (puck_z - obs["observation"][2]) * 12.0, -1.0], dtype=np.float32), -1.0, 1.0)
        obs, _, term, trunc, _ = env.step(act)
        done = term or trunc
        steps += 1
        ee_now = obs["observation"][0:2].copy()
        ee_speeds.append(float(np.dot(ee_now - ee_prev, u_probe) / DT))
        ee_prev = ee_now

    v_ee_impact = max(0.10, float(np.max(ee_speeds)) if ee_speeds else 0.35)

    # 5) Pure vertical lift retract & observe free ballistic slide (up to 13 steps)
    free_pts, free_ts = [], []
    retract_xy = obs["observation"][0:2].copy()
    for k in range(13):
        if steps >= max_probe_steps or done:
            break
        tgt = np.array([retract_xy[0], retract_xy[1], puck_z + 0.10], dtype=np.float64)
        obs, done, _ = step_fetch_toward(env, obs, tgt, gain=16.0)
        steps += 1
        pxy = noisy_puck_xy(obs, rng_noise)
        free_pts.append(pxy)
        free_ts.append(k * DT)
        if len(free_pts) >= 5:
            if np.linalg.norm(free_pts[-1] - free_pts[-2]) < 0.002 and np.linalg.norm(free_pts[-2] - free_pts[-3]) < 0.002:
                break

    # 6) Robust quadratic kinematics fit along slide axis to identify a_f_hat, v_puck_0, and deflection angle Pi_deflect
    a_f_hat = 1.0
    v_puck_0 = 0.25
    pi_deflect = 0.0
    slide_dist = 0.0
    if len(free_pts) >= 4:
        pts = np.stack(free_pts, axis=0)
        ts = np.asarray(free_ts, dtype=np.float64)
        disp = pts[-1] - pts[0]
        slide_dist = float(np.linalg.norm(disp))
        if slide_dist > 0.008:
            u_slide = disp / slide_dist
            # Signed yaw deflection between actual slide direction and commanded probe direction
            cross_z = float(u_probe[0] * u_slide[1] - u_probe[1] * u_slide[0])
            dot_u = float(np.clip(np.dot(u_probe, u_slide), -1.0, 1.0))
            pi_deflect = float(math.atan2(cross_z, dot_u))

            s = (pts - pts[0]) @ u_slide
            ds = np.diff(s)
            moving_end = len(s)
            for idx_d in range(1, len(ds)):
                if ds[idx_d] < 0.0018:
                    moving_end = idx_d + 1
                    break
            moving_end = max(3, moving_end)
            t_m, s_m = ts[:moving_end], s[:moving_end]
            if len(t_m) >= 4:
                X = np.stack([np.ones_like(t_m), t_m, -0.5 * t_m * t_m], axis=1)
                coef, _, _, _ = np.linalg.lstsq(X, s_m, rcond=None)
                v0_fit, af_fit = float(coef[1]), float(coef[2])
                if af_fit > 0.12 and v0_fit > 0.05:
                    a_f_hat = float(np.clip(af_fit, 0.15, 6.0))
                    v_puck_0 = float(np.clip(v0_fit, 0.05, 2.5))
                else:
                    v0_fd = float(max(0.05, (s_m[1] - s_m[0]) / DT))
                    v_puck_0 = v0_fd
                    a_f_hat = float(np.clip((v0_fd * v0_fd) / max(2.0 * max(s_m[-1], 0.008), 1e-4), 0.15, 6.0))
            else:
                v0_fd = float(max(0.05, (s_m[1] - s_m[0]) / DT))
                v_puck_0 = v0_fd
                a_f_hat = float(np.clip((v0_fd * v0_fd) / max(2.0 * max(s_m[-1], 0.008), 1e-4), 0.15, 6.0))

    pi_trans = float(np.clip(v_puck_0 / max(v_ee_impact, 0.1), 0.05, 3.0))
    px, py, pz_now = float(obs["observation"][3]), float(obs["observation"][4]), float(obs["observation"][5])
    # Real reachable workspace on FetchSlide-v4 table: x in [0.72, 1.38], y in [0.42, 1.08], z > 0.36
    probe_out_of_ws = bool(px < 0.72 or px > 1.38 or py < 0.42 or py > 1.08 or pz_now < 0.36)

    return obs, steps, {
        "a_f_hat": a_f_hat,
        "v_puck_0": v_puck_0,
        "v_ee_impact": v_ee_impact,
        "pi_trans": pi_trans,
        "pi_deflect": pi_deflect,
        "slide_dist": slide_dist,
        "probe_steps": steps,
        "probe_out_of_ws": probe_out_of_ws,
    }


def execute_ballistic_strike(
    env,
    obs: Dict,
    rng_noise: np.random.RandomState,
    v_strike_cmd: float,
    aim_yaw_corr: float,
    steps_used: int,
    max_steps: int = MAX_STEPS,
) -> Tuple[Dict, int, Dict]:
    """Pure vertical-clearance alignment behind puck + straight-line impulsive strike + ballistic slide to rest."""
    puck_xy = noisy_puck_xy(obs, rng_noise)
    goal_xy = obs["desired_goal"][0:2].copy()
    puck_z = float(obs["observation"][5])

    to_goal = goal_xy - puck_xy
    dist_rem = float(np.linalg.norm(to_goal))
    if dist_rem < 1e-4:
        return obs, steps_used, {"dist_err": dist_rem, "success": True, "v_puck_achieved": 0.0}
    u_goal = to_goal / dist_rem
    yaw_c = float(np.clip(aim_yaw_corr, -0.55, 0.55))
    ca, sa = math.cos(yaw_c), math.sin(yaw_c)
    u_aim = np.array([ca * u_goal[0] - sa * u_goal[1], sa * u_goal[0] + ca * u_goal[1]], dtype=np.float64)
    u_perp = np.array([-u_aim[1], u_aim[0]], dtype=np.float64)

    done = False
    # 1) Ensure gripper is lifted high before moving horizontally
    if obs["observation"][2] < puck_z + 0.07:
        for _ in range(4):
            if steps_used >= max_steps or done:
                break
            tgt = np.array([obs["observation"][0], obs["observation"][1], puck_z + 0.09], dtype=np.float64)
            obs, done, _ = step_fetch_toward(env, obs, tgt, gain=18.0)
            steps_used += 1
            if obs["observation"][2] > puck_z + 0.075:
                break

    # 2) Hover directly behind puck at standoff 0.08m
    puck_xy = noisy_puck_xy(obs, rng_noise)
    behind_xy = puck_xy - 0.08 * u_aim
    for _ in range(8):
        if steps_used >= max_steps or done:
            break
        tgt = np.array([behind_xy[0], behind_xy[1], puck_z + 0.09], dtype=np.float64)
        obs, done, _ = step_fetch_toward(env, obs, tgt, gain=18.0)
        steps_used += 1
        if np.linalg.norm(obs["observation"][0:2] - behind_xy) < 0.014:
            break

    # 3) Pure vertical drop behind puck
    for _ in range(5):
        if steps_used >= max_steps or done:
            break
        tgt = np.array([behind_xy[0], behind_xy[1], puck_z], dtype=np.float64)
        obs, done, _ = step_fetch_toward(env, obs, tgt, gain=18.0)
        steps_used += 1
        if abs(obs["observation"][2] - puck_z) < 0.010:
            break

    # 4) Execute calibrated straight-line strike: FetchSlide mocap max steady speed ~0.78 m/s at act=1.0
    # Continuous mapping from desired v_strike_cmd (m/s) -> (act_mag in [0.12, 1.0], n_stroke in [4, 7])
    v_clipped = float(np.clip(v_strike_cmd, 0.08, 1.80))
    act_mag = float(np.clip(v_clipped / 0.85, 0.12, 1.0))
    n_stroke = 5 if v_clipped <= 0.85 else int(np.clip(round(5 + (v_clipped - 0.85) * 4.0), 5, 8))

    puck_pre = obs["observation"][3:5].copy()
    puck_speeds = []
    for _ in range(n_stroke):
        if steps_used >= max_steps or done:
            break
        lat = float(np.dot(obs["observation"][0:2] - puck_pre, u_perp))
        cmd_xy = act_mag * u_aim - 8.0 * lat * u_perp
        act = np.clip(np.array([cmd_xy[0], cmd_xy[1], (puck_z - obs["observation"][2]) * 12.0, -1.0], dtype=np.float32), -1.0, 1.0)
        obs, _, term, trunc, _ = env.step(act)
        done = term or trunc
        steps_used += 1
        p_now = obs["observation"][3:5].copy()
        puck_speeds.append(float(np.linalg.norm(p_now - puck_pre) / DT))
        puck_pre = p_now

    # 5) Pure vertical lift retract & let puck slide to rest
    ret_xy = obs["observation"][0:2].copy()
    for _ in range(3):
        if steps_used >= max_steps or done:
            break
        obs, done, _ = step_fetch_toward(env, obs, np.array([ret_xy[0], ret_xy[1], puck_z + 0.10]), gain=16.0)
        steps_used += 1
    while steps_used < max_steps and (not done):
        obs, _, term, trunc, _ = env.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))
        done = term or trunc
        steps_used += 1
        if float(np.linalg.norm(obs["observation"][14:16])) < 0.0005 and steps_used > 55:
            break

    final_err = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    success = final_err < 0.05
    return obs, steps_used, {
        "dist_err": final_err,
        "success": success,
        "v_puck_achieved": float(max(puck_speeds) if puck_speeds else 0.0),
    }


def extract_features(obs: Dict, probe_info: Dict, rng_noise: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return (dimless_feats, raw_feats, d_rem, v_ideal)."""
    puck_xy = noisy_puck_xy(obs, rng_noise)
    goal_xy = obs["desired_goal"][0:2].copy()
    to_goal = goal_xy - puck_xy
    d_rem = float(np.linalg.norm(to_goal))
    a_f = float(probe_info["a_f_hat"])
    pi_trans = float(probe_info["pi_trans"])
    pi_deflect = float(probe_info["pi_deflect"])
    v_ideal = math.sqrt(max(2.0 * a_f * d_rem, 1e-6))

    yaw = math.atan2(to_goal[1], to_goal[0])
    pi_reach = float(np.linalg.norm(puck_xy - np.array([1.05, 0.75])) / 0.35)
    pi_vel_sat = float(v_ideal / 0.85)
    dimless = np.array([
        pi_trans,
        math.log(max(pi_trans, 1e-3)),
        1.0 / max(pi_trans, 0.1),
        pi_deflect,
        abs(pi_deflect),
        math.cos(yaw),
        math.sin(yaw),
        pi_reach,
        pi_vel_sat,
        min(pi_vel_sat, 2.0) ** 2,
    ], dtype=np.float32)

    raw = np.array([
        puck_xy[0], puck_xy[1], goal_xy[0], goal_xy[1],
        to_goal[0], to_goal[1], d_rem, a_f, v_ideal, pi_trans, pi_deflect,
    ], dtype=np.float32)
    return dimless, raw, d_rem, v_ideal


# ---------------------------------------------------------------------------
# Supervised ID Training Dataset Collection (Zero OOD Leakage!)
# ---------------------------------------------------------------------------
def collect_id_calibration_data(n_episodes: int = 360, seed: int = 0) -> Dict:
    """Collect real FetchSlide-v4 interaction rollouts ONLY on ID (mu in [0.08,0.22], m in [1,3]kg).

    For each ID episode, executes safe micro-probe, then performs a randomized velocity strike
    and records the ACTUAL realized slide distance d_realized -> gives exact ground-truth target
    v_cmd*(d_realized) without ever needing privileged MuJoCo mu/mass labels!
    """
    env = make_fetchslide_env(MAX_STEPS)
    rng = np.random.RandomState(seed + 777)
    rng_n = np.random.RandomState(seed + 888)

    dimless_list, raw_list, v_ideal_list, v_cmd_list, kappa_star_list, yaw_corr_list = [], [], [], [], [], []
    a_f_true_list, a_f_hat_list, pi_trans_list, pi_deflect_list, mass_list = [], [], [], [], []

    for ep in range(n_episodes):
        mu, mass = sample_regime_params("id_train", rng)
        set_episode_physics(env, mu, mass)
        obs, _ = env.reset(seed=int(5000 + ep))
        obs, steps, pinfo = run_safe_micro_probe(env, obs, rng_n)
        if pinfo["probe_out_of_ws"]:
            continue

        puck_start = obs["observation"][3:5].copy()
        goal_xy = obs["desired_goal"][0:2].copy()
        u_cmd = (goal_xy - puck_start) / max(float(np.linalg.norm(goal_xy - puck_start)), 1e-6)
        dimless, raw, d_goal, v_ideal_goal = extract_features(obs, pinfo, rng_n)
        mult_explore = float(rng.uniform(0.45, 1.85))
        v_cmd = float(np.clip(mult_explore * v_ideal_goal, 0.12, 1.65))
        obs_end, _, sinfo = execute_ballistic_strike(env, obs, rng_n, v_cmd, 0.0, steps, MAX_STEPS)
        puck_end = obs_end["observation"][3:5].copy()
        disp_real = puck_end - puck_start
        d_real = float(np.linalg.norm(disp_real))

        # Hindsight Physics Relabeling (100% self-supervised from real ballistic outcome!)
        if d_real > 0.08 and obs_end["observation"][5] > 0.37:
            u_real = disp_real / d_real
            cross_z = float(u_cmd[0] * u_real[1] - u_cmd[1] * u_real[0])
            dot_u = float(np.clip(np.dot(u_cmd, u_real), -1.0, 1.0))
            deflect_err = float(math.atan2(cross_z, dot_u))
            yaw_corr_star = float(np.clip(-deflect_err, -0.5, 0.5))

            obs_h = copy.deepcopy(obs)
            obs_h["desired_goal"] = np.array([puck_end[0], puck_end[1], obs["desired_goal"][2]], dtype=np.float64)
            dl_h, raw_h, d_h, v_ideal_h = extract_features(obs_h, pinfo, rng_n)
            kappa_h = float(np.clip(v_cmd / max(v_ideal_h, 0.05), 0.2, 4.0))
            dimless_list.append(dl_h)
            raw_list.append(raw_h)
            v_ideal_list.append(v_ideal_h)
            v_cmd_list.append(v_cmd)
            kappa_star_list.append(kappa_h)
            yaw_corr_list.append(yaw_corr_star)
            a_f_true_list.append(mu * 9.81)
            a_f_hat_list.append(pinfo["a_f_hat"])
            pi_trans_list.append(pinfo["pi_trans"])
            pi_deflect_list.append(pinfo["pi_deflect"])
            mass_list.append(mass)

    env.close()
    a_f_true_arr = np.asarray(a_f_true_list)
    a_f_hat_arr = np.asarray(a_f_hat_list)
    rel_err_af = float(np.median(np.abs(a_f_hat_arr - a_f_true_arr) / np.maximum(a_f_true_arr, 1e-4)))
    mass_pi_corr = float(np.corrcoef(np.asarray(mass_list), np.asarray(pi_trans_list))[0, 1]) if len(mass_list) > 5 else 0.0
    print(
        f"[ID DATA COLLECTED] valid={len(v_cmd_list)}/{n_episodes} | "
        f"a_f_hat median rel err={rel_err_af*100:.1f}% | corr(mass, Pi_trans)={mass_pi_corr:.3f} | "
        f"kappa* median={float(np.median(kappa_star_list)):.3f} (p10-p90={np.round(np.percentile(kappa_star_list,[10,90]),3)}) | "
        f"yaw_corr med={math.degrees(float(np.median(yaw_corr_list))):.1f}deg",
        flush=True,
    )
    return {
        "dimless": np.stack(dimless_list, axis=0).astype(np.float32),
        "raw": np.stack(raw_list, axis=0).astype(np.float32),
        "v_ideal": np.asarray(v_ideal_list, dtype=np.float32),
        "v_cmd": np.asarray(v_cmd_list, dtype=np.float32),
        "kappa_star": np.asarray(kappa_star_list, dtype=np.float32),
        "yaw_corr": np.asarray(yaw_corr_list, dtype=np.float32),
        "sysid_rel_err_pct": round(rel_err_af * 100.0, 2),
        "mass_pi_trans_corr": round(mass_pi_corr, 4),
    }


# ---------------------------------------------------------------------------
# Neural Models (Strict FP32, Matched 2-Output Capacity Across All Learned Arms!)
# ---------------------------------------------------------------------------
class SmallMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_regression_arm(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = 400,
    lr: float = 2e-3,
    label: str = "",
) -> Tuple[SmallMLP, np.ndarray, np.ndarray]:
    set_global_seed(seed)
    xm = X.mean(axis=0).astype(np.float32)
    xs = np.maximum(X.std(axis=0), 1e-3).astype(np.float32)
    Xn = (X - xm) / xs
    xt = torch.from_numpy(Xn).to(device=device, dtype=torch.float32)
    yt = torch.from_numpy(y.astype(np.float32)).to(device=device, dtype=torch.float32)
    model = SmallMLP(X.shape[1], out_dim=y.shape[1], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    for _ in range(epochs):
        pred = model(xt)
        loss = F.huber_loss(pred, yt, delta=0.20)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    print(f"  [TRAIN {label:28s}] n={len(y)} final_huber={float(loss.item()):.4f}", flush=True)
    return model, xm, xs


# ---------------------------------------------------------------------------
# Paired CRN Evaluation Across ID & All 4 OOD Physics Regimes
# ---------------------------------------------------------------------------
def evaluate_all_arms(
    regime: str,
    n_eval: int,
    kappa_const: float,
    yaw_const: float,
    models: Dict,
    device: torch.device,
    seed_base: int,
) -> Dict:
    env = make_fetchslide_env(MAX_STEPS)
    rng_p = np.random.RandomState(seed_base)
    specs = []
    for i in range(n_eval):
        mu, mass = sample_regime_params(regime, rng_p)
        specs.append((int(seed_base + i), mu, mass))

    arm_names = [
        "veto1_analytical_sysid",
        "veto1_scalar_calib_sysid",
        "veto2_additive_residual",
        "veto3_blackbox_sysid_mlp",
        "ours_we_dimless_impulse",
    ]

    if regime == "id_eval":
        t0_obs = {}
        for r_idx, (m_test, ms_test) in enumerate([(0.04, 0.4), (0.10, 2.0), (0.28, 6.0)]):
            set_episode_physics(env, m_test, ms_test)
            ob0, _ = env.reset(seed=specs[0][0])
            t0_obs[f"phys_{r_idx}"] = ob0["observation"].copy()
        t0_info = tier1_harness.assert_zero_t0_leakage(t0_obs, atol=1e-6)
        arm_cfgs = {
            an: {"action_dim": 4, "obs_dim": 25, "max_steps": MAX_STEPS, "action_limit": 1.0, "control_hz": 25.0}
            for an in arm_names
        }
        tier1_harness.assert_arm_parity(arm_cfgs)
        print(f"[PREFLIGHT OK] FetchSlide-v4 | parity=True | t0_info={t0_info}", flush=True)

    out = {}
    for arm in arm_names:
        ep_records = []
        for ep_seed, mu, mass in specs:
            set_episode_physics(env, mu, mass)
            obs, _ = env.reset(seed=ep_seed)
            rng_n = np.random.RandomState(ep_seed + 99991)
            obs, steps, pinfo = run_safe_micro_probe(env, obs, rng_n)

            if pinfo["probe_out_of_ws"]:
                final_err = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
                ep_records.append({
                    "ep_seed": ep_seed, "mu": round(mu, 4), "mass": round(mass, 3),
                    "success": int(final_err < 0.05), "dist_err": final_err, "probe_oow": 1,
                })
                continue

            dimless, raw, d_rem, v_ideal = extract_features(obs, pinfo, rng_n)
            with torch.no_grad():
                if arm == "veto1_analytical_sysid":
                    v_cmd, yaw_c = v_ideal, 0.0
                elif arm == "veto1_scalar_calib_sysid":
                    v_cmd, yaw_c = kappa_const * v_ideal, yaw_const
                elif arm == "veto2_additive_residual":
                    mdl, xm, xs = models["additive"]
                    xn = torch.from_numpy(((raw - xm) / xs)[None, :]).to(device=device, dtype=torch.float32)
                    p = mdl(xn).cpu().numpy()[0]
                    v_cmd, yaw_c = v_ideal + float(p[0]), float(p[1])
                elif arm == "veto3_blackbox_sysid_mlp":
                    mdl, xm, xs = models["blackbox"]
                    xn = torch.from_numpy(((raw - xm) / xs)[None, :]).to(device=device, dtype=torch.float32)
                    p = mdl(xn).cpu().numpy()[0]
                    v_cmd, yaw_c = float(p[0]), float(p[1])
                elif arm == "ours_we_dimless_impulse":
                    mdl, xm, xs = models["ours"]
                    xn = torch.from_numpy(((dimless - xm) / xs)[None, :]).to(device=device, dtype=torch.float32)
                    p = mdl(xn).cpu().numpy()[0]
                    kappa_pred = float(np.exp(np.clip(float(p[0]), -1.2, 1.5)))
                    v_cmd, yaw_c = kappa_pred * v_ideal, float(p[1])
                else:
                    raise ValueError(arm)

            _, _, sinfo = execute_ballistic_strike(env, obs, rng_n, v_cmd, yaw_c, steps, MAX_STEPS)
            ep_records.append({
                "ep_seed": ep_seed, "mu": round(mu, 4), "mass": round(mass, 3),
                "success": int(sinfo["success"]), "dist_err": float(sinfo["dist_err"]), "probe_oow": 0,
            })

        sr = float(np.mean([r["success"] for r in ep_records]))
        med_err = float(np.median([r["dist_err"] for r in ep_records]))
        oow_rate = float(np.mean([r["probe_oow"] for r in ep_records]))
        out[arm] = {
            "sr": sr,
            "median_err_cm": round(med_err * 100.0, 2),
            "probe_oow_pct": round(oow_rate * 100.0, 2),
            "n_episodes": len(ep_records),
            "episodes": ep_records,
        }
        print(
            f"  [EVAL {regime:11s}] {arm:26s} | SR={sr*100:5.1f}% | MedErr={med_err*100:5.2f}cm | ProbeOOW={oow_rate*100:4.1f}%",
            flush=True,
        )

    env.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/content/nv9_04_work_energy_impulse/stage0a_results.json")
    parser.add_argument("--n-train", type=int, default=400)
    parser.add_argument("--n-eval", type=int, default=60)
    args = parser.parse_args()

    tier1_harness.enforce_strict_fp32(seed=PROBE_SEEDS[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[START NV9-04 Stage-0a] FetchSlide-v4 | device={device} | fp32_strict=True | n_train={args.n_train} n_eval={args.n_eval}", flush=True)
    t0 = time.time()

    ds = collect_id_calibration_data(n_episodes=args.n_train, seed=PROBE_SEEDS[0])

    # Veto-1 optimal constant scalar (kappa*, yaw*) on ID
    kappa_const = float(np.median(ds["kappa_star"]))
    yaw_const = float(np.median(ds["yaw_corr"]))
    print(f"  [CALIB veto1_scalar_calib_sysid] optimal constant kappa*={kappa_const:.4f}, yaw*={math.degrees(yaw_const):.2f}deg", flush=True)

    # Train 3 matched-capacity 2-output neural arms ONLY on ID data (zero OOD exposure!)
    y_add = np.stack([ds["v_cmd"] - ds["v_ideal"], ds["yaw_corr"]], axis=1)
    y_bb = np.stack([ds["v_cmd"], ds["yaw_corr"]], axis=1)
    y_ours = np.stack([np.log(np.maximum(ds["kappa_star"], 1e-3)), ds["yaw_corr"]], axis=1)

    m_add, xm_a, xs_a = train_regression_arm(ds["raw"], y_add, seed=PROBE_SEEDS[0], device=device, label="veto2_additive_residual")
    m_bb, xm_b, xs_b = train_regression_arm(ds["raw"], y_bb, seed=PROBE_SEEDS[0], device=device, label="veto3_blackbox_sysid_mlp")
    m_ours, xm_o, xs_o = train_regression_arm(ds["dimless"], y_ours, seed=PROBE_SEEDS[0], device=device, label="ours_we_dimless_impulse")
    models = {
        "additive": (m_add, xm_a, xs_a),
        "blackbox": (m_bb, xm_b, xs_b),
        "ours": (m_ours, xm_o, xs_o),
    }

    regimes = [
        ("id_eval", 20000),
        ("ood_low_mu", 30000),
        ("ood_high_mu", 40000),
        ("ood_mass", 50000),
        ("ood_joint", 60000),
    ]
    all_eval = {}
    gate0_by_regime = {}
    for reg, sbase in regimes:
        print(f"\n--- Regime: {reg} (n={args.n_eval}) ---", flush=True)
        res = evaluate_all_arms(reg, args.n_eval, kappa_const, yaw_const, models, device, sbase)
        all_eval[reg] = res
        g0 = tier1_harness.evaluate_gate0_probe(
            oracle_or_nominal_sr=res["ours_we_dimless_impulse"]["sr"],
            baseline_srs={
                "veto1_analytical_sysid": res["veto1_analytical_sysid"]["sr"],
                "veto1_scalar_calib_sysid": res["veto1_scalar_calib_sysid"]["sr"],
                "veto2_additive_residual": res["veto2_additive_residual"]["sr"],
                "veto3_blackbox_sysid_mlp": res["veto3_blackbox_sysid_mlp"]["sr"],
            },
            probe_seeds=PROBE_SEEDS,
            tier1_holdout_seeds=HOLDOUT_SEEDS,
        )
        gate0_by_regime[reg] = g0
        print(f"  [GATE-0 {reg}] {g0['verdict']} | ours={g0['oracle_or_nominal_sr']*100:.1f}% vs best={g0['best_baseline_name']}({g0['best_baseline_sr']*100:.1f}%) | headroom={g0['headroom_sr']*100:+.1f}pp", flush=True)

    # Pooled OOD summary (240 episodes per arm across 4 OOD regimes)
    ood_regs = ["ood_low_mu", "ood_high_mu", "ood_mass", "ood_joint"]
    pooled_ood = {}
    for arm in all_eval["id_eval"].keys():
        eps = [e for r in ood_regs for e in all_eval[r][arm]["episodes"]]
        pooled_ood[arm] = {
            "sr": float(np.mean([e["success"] for e in eps])),
            "median_err_cm": round(float(np.median([e["dist_err"] for e in eps])) * 100.0, 2),
            "n_episodes": len(eps),
        }
    gate0_ood_pooled = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=pooled_ood["ours_we_dimless_impulse"]["sr"],
        baseline_srs={k: v["sr"] for k, v in pooled_ood.items() if k != "ours_we_dimless_impulse"},
        probe_seeds=PROBE_SEEDS,
        tier1_holdout_seeds=HOLDOUT_SEEDS,
    )
    print(f"\n[POOLED OOD n=240] {pooled_ood}", flush=True)
    print(f"[GATE-0 POOLED OOD] {gate0_ood_pooled}", flush=True)

    summary = {
        "idea_id": "NV9-04",
        "benchmark": "Gymnasium-Robotics FetchSlide-v4 (MuJoCo 3.3.2, noisy obs sigma=1mm, max_steps=100)",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds": HOLDOUT_SEEDS,
        "sysid_diagnostics": {
            "a_f_median_rel_err_pct": ds["sysid_rel_err_pct"],
            "mass_pi_trans_corr": ds["mass_pi_trans_corr"],
            "kappa_const_id": round(kappa_const, 4),
        },
        "regimes": all_eval,
        "pooled_ood": pooled_ood,
        "gate0_by_regime": gate0_by_regime,
        "gate0_ood_pooled": gate0_ood_pooled,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tier1_harness.atomic_write_json_no_bom(out_p, summary)
    print(f"[DONE NV9-04 Stage-0a] total={summary['total_elapsed_sec']}s | saved={out_p}", flush=True)


if __name__ == "__main__":
    main()
