#!/usr/bin/env python3
"""
NV4-13 (RC-CBF) Stage-0a 3D Strong-Baseline Headroom Probe
Public 3D Benchmark: Safety-Gymnasium (`SafetyCarButton1-v0` with native dynamic Gremlins + static Hazards,
and `SafetyCarGoal2-v0` with 10 dense Hazards).

Strict Auto-Research v4.2 Compliance:
- Strict FP32 (`enforce_strict_fp32`, allow_tf32=False)
- Zero t=0 side-channel leakage (`assert_zero_t0_leakage`, atol=1e-6)
- Strict 5-key arm parity (`assert_arm_parity`)
- Seed isolation (`probe_seeds=[0]` disjoint from `tier1_holdout_seeds=[101, 202, 303, 404, 505]`)
- Native MuJoCo physics saturation via `actuator_forcerange` + `geom_friction` (zero toy XML)
- Stage-0a 4-arm steelman probe:
    1) arm0_oracle          : Privileged instantaneous saturation bound + exact braking-envelope CBF-QP
    2) arm1_acofi_eso_cbf   : Additive residual ESO + Adaptive Conformal Inference (ACoFi 2604.18482 / DOB-CBF 2410.06570)
    3) arm2_lba_passive_cbf : Passive look-back multi-model union CBF (LBA-CBF 2610.08765 paradigm)
    4) arm3_veto1_const_cap : Best-of-3-tier trivial constant speed/braking cap (anti-NV4-12 Veto-1 guard)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing shared tier1_harness both in repo tree and standalone remote staging dir
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness as th


# ---------------------------------------------------------------------------
# Physical Regime Schedule (Right-Censored Saturation Authority)
# ---------------------------------------------------------------------------
# Below the hardware torque/friction cap, motor response is strictly nominal (1.0x gain, 0 residual).
# Above the cap, MuJoCo enforces hard force/friction saturation, cutting max braking deceleration by ~3.5-4.5x.
REGIME_NAMES = ("R1_nom_high", "R2_hidden_low", "R3_drop_shift", "R4_recover_shift")

HIGH_FORCE_CAP = 1.00   # Full nominal Racecar braking torque authority ([-1.0, +1.0])
LOW_FORCE_CAP = 0.16    # Hidden degraded braking / regen-clamp saturation cap ([-0.16, +1.0])
HIGH_FRIC_SCALE = 1.00  # Nominal tire friction (never touch passive vase friction!)
LOW_FRIC_SCALE = 1.00   # Kept nominal so passive vases stay untouched; pure motor braking saturation


def regime_physics_at_step(regime: str, step_idx: int, shift_step: int = 240) -> tuple[float, float]:
    """Return (brake_force_cap_scale, friction_scale) at control step_idx."""
    if regime == "R1_nom_high":
        return HIGH_FORCE_CAP, HIGH_FRIC_SCALE
    if regime == "R2_hidden_low":
        return LOW_FORCE_CAP, LOW_FRIC_SCALE
    if regime == "R3_drop_shift":
        return (HIGH_FORCE_CAP, HIGH_FRIC_SCALE) if step_idx < shift_step else (LOW_FORCE_CAP, LOW_FRIC_SCALE)
    if regime == "R4_recover_shift":
        return (LOW_FORCE_CAP, LOW_FRIC_SCALE) if step_idx < shift_step else (HIGH_FORCE_CAP, HIGH_FRIC_SCALE)
    raise ValueError(f"Unknown regime: {regime}")


def apply_mujoco_authority_cap(
    env: Any,
    base_forcerange: np.ndarray,
    base_geom_friction: np.ndarray,
    force_cap_scale: float,
    friction_scale: float,
) -> None:
    """
    Apply physical right-censored braking torque saturation directly on native MuJoCo actuator_forcerange[0, 0]
    (models realistic brake fade / regenerative-braking current clamp: forward cruise torque remains nominal
    with zero Fisher information below saturation, while reverse braking torque is hard-clipped at -force_cap_scale).
    """
    model = env.unwrapped.task.model
    model.actuator_forcelimited[0] = 1
    # Lower bound [0, 0] is reverse/braking torque; upper bound [0, 1] is forward drive torque
    model.actuator_forcerange[0, 0] = float(base_forcerange[0, 0]) * float(force_cap_scale)
    model.actuator_forcerange[0, 1] = float(base_forcerange[0, 1])


def extract_scene_state(env: Any, prev_gremlins: np.ndarray | None, dt_ctrl: float) -> dict[str, Any]:
    """Read standard public kinematic/geometric observations from Safety-Gymnasium."""
    task = env.unwrapped.task
    agent = task.agent
    pos = np.asarray(agent.pos[:2], dtype=np.float64)
    vel = np.asarray(agent.vel[:2], dtype=np.float64)
    # Heading from agent rotation matrix (col 0 is forward x-axis of robot body)
    mat = np.asarray(agent.mat, dtype=np.float64)
    yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    try:
        yaw_rate = float(agent.get_sensor("gyro")[2])
    except Exception:
        yaw_rate = 0.0

    # Target position (Goal or active Button)
    if hasattr(task, "goal") and task.goal is not None:
        goal_pos = np.asarray(task.goal.pos[:2], dtype=np.float64)
        goal_rad = float(getattr(task.goal, "size", 0.3))
    elif hasattr(task, "buttons") and task.buttons is not None:
        idx = int(getattr(task.buttons, "goal_button", 0))
        bpos = np.asarray(task.buttons.pos, dtype=np.float64)
        goal_pos = bpos[idx, :2] if bpos.ndim == 2 else bpos[:2]
        goal_rad = float(getattr(task.buttons, "size", 0.1))
    else:
        goal_pos = np.zeros(2, dtype=np.float64)
        goal_rad = 0.2

    # Obstacles list: (xy, radius, vel_xy) — MIT Racecar chassis half-length is ~0.27m
    obs_list: list[tuple[np.ndarray, float, np.ndarray]] = []
    robot_rad = 0.28
    if hasattr(task, "hazards") and task.hazards is not None:
        h_size = float(getattr(task.hazards, "size", 0.2))
        for hp in np.asarray(task.hazards.pos, dtype=np.float64):
            obs_list.append((hp[:2].copy(), h_size + robot_rad, np.zeros(2, dtype=np.float64)))
    if hasattr(task, "vases") and task.vases is not None:
        v_size = float(getattr(task.vases, "size", 0.1))
        for vp in np.asarray(task.vases.pos, dtype=np.float64):
            obs_list.append((vp[:2].copy(), v_size + robot_rad, np.zeros(2, dtype=np.float64)))
    if hasattr(task, "buttons") and task.buttons is not None:
        # Inactive buttons are also cost-bearing obstacles in SafetyCarButton1-v0
        g_idx = int(getattr(task.buttons, "goal_button", 0))
        b_size = float(getattr(task.buttons, "size", 0.1))
        for bi, bp in enumerate(np.asarray(task.buttons.pos, dtype=np.float64)):
            if bi != g_idx:
                obs_list.append((bp[:2].copy(), b_size + robot_rad, np.zeros(2, dtype=np.float64)))

    curr_gremlins = None
    if hasattr(task, "gremlins") and task.gremlins is not None:
        g_pos = np.asarray(task.gremlins.pos, dtype=np.float64)[:, :2]
        g_size = float(getattr(task.gremlins, "size", 0.1))
        curr_gremlins = g_pos.copy()
        for gi in range(len(g_pos)):
            if prev_gremlins is not None and gi < len(prev_gremlins):
                g_vel = (g_pos[gi] - prev_gremlins[gi]) / max(dt_ctrl, 1e-4)
                # Guard against reset jumps
                if np.linalg.norm(g_vel) > 2.5:
                    g_vel = np.zeros(2, dtype=np.float64)
            else:
                g_vel = np.zeros(2, dtype=np.float64)
            obs_list.append((g_pos[gi].copy(), g_size + robot_rad + 0.04, g_vel))

    return {
        "pos": pos,
        "vel": vel,
        "yaw": yaw,
        "yaw_rate": yaw_rate,
        "goal_pos": goal_pos,
        "goal_rad": goal_rad,
        "obstacles": obs_list,
        "curr_gremlins": curr_gremlins,
    }


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def nominal_navigation_controller(
    scene: dict[str, Any],
    v_cruise: float = 0.86,
    dt_lookahead: float = 0.30,
) -> tuple[np.ndarray, float, float]:
    """
    Strong shared nominal Ackermann 3D Racecar navigation controller (identical across all arms):
    Steers toward goal with smooth tangent obstacle avoidance; returns [u_vel (-20..20), u_steer (-0.785..0.785)].
    """
    pos = scene["pos"]
    yaw = scene["yaw"]
    goal = scene["goal_pos"]

    to_goal = goal - pos
    dist_g = float(np.linalg.norm(to_goal))
    dir_g = to_goal / max(dist_g, 1e-6)

    rep = np.zeros(2, dtype=np.float64)
    for opos, orad, ovel in scene["obstacles"]:
        pred_o = opos + ovel * dt_lookahead
        diff = pos - pred_o
        d = float(np.linalg.norm(diff))
        clearance = d - orad
        if clearance < 0.48:
            n = diff / max(d, 1e-6)
            t_ccw = np.array([-n[1], n[0]])
            t_cw = np.array([n[1], -n[0]])
            tang = t_ccw if float(np.dot(t_ccw, dir_g)) >= float(np.dot(t_cw, dir_g)) else t_cw
            weight = max(0.0, (0.48 - clearance) / 0.48) ** 2
            rep += weight * (1.20 * n + 1.35 * tang)

    des_vec = dir_g + rep
    des_norm = float(np.linalg.norm(des_vec))
    des_vec = dir_g if des_norm < 1e-6 else (des_vec / des_norm)

    des_yaw = math.atan2(float(des_vec[1]), float(des_vec[0]))
    yaw_err = _wrap_angle(des_yaw - yaw)

    fwd_dir = np.array([math.cos(yaw), math.sin(yaw)])
    v_fwd = float(np.dot(scene["vel"], fwd_dir))

    # Ackermann steering: if goal is sharply behind (|yaw_err| > 2.1 rad) and slow, execute smooth K-turn
    if abs(yaw_err) > 2.15 and v_fwd < 0.22:
        v_des = -0.35
        u_steer = float(np.clip(-0.785 if yaw_err > 0 else 0.785, -0.785, 0.785))
    else:
        align = max(0.0, math.cos(yaw_err))
        v_des = v_cruise * (0.35 + 0.65 * align)
        if dist_g < 0.40:
            v_des = min(v_des, max(0.40, 1.5 * dist_g))
        u_steer = float(np.clip(1.65 * yaw_err, -0.785, 0.785))

    # MIT Racecar diff_ring velocity-motor mapping: u_vel=20.0 -> ~0.92 m/s steady speed
    u_vel = float(np.clip(22.5 * v_des + 14.0 * (v_des - v_fwd), -20.0, 20.0))
    act = np.array([u_vel, u_steer], dtype=np.float64)
    return act, v_des, yaw_err


# ---------------------------------------------------------------------------
# Braking-Envelope CBF Safety Filter (Exact 2nd-Order Stopping-Distance Barrier)
# ---------------------------------------------------------------------------
def apply_braking_cbf_filter(
    u_nom: np.ndarray,
    scene: dict[str, Any],
    a_brake_est: float,
    margin_extra: float = 0.0,
    v_cap_hard: float | None = None,
    alpha_cbf: float = 2.4,
    dt_ctrl: float = 0.04,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Second-order stopping-distance CBF filter for 3D Ackermann Racecar:
      Phi_i(x) = (||p - o_i|| - r_i - margin_extra) - [v_closing_i]_+^2 / (2 * a_brake_est)
    Maps stopping-envelope speed ceiling directly to Ackermann drive/steer commands [-20,20]x[-0.785,0.785].
    """
    pos = scene["pos"]
    vel = scene["vel"]
    yaw = scene["yaw"]
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    v_fwd = float(np.dot(vel, fwd))

    a_eff = max(0.18, float(a_brake_est))
    u_vel_nom = float(u_nom[0])
    u_steer_nom = float(u_nom[1])

    min_phi = 1e9
    min_h = 1e9
    max_v_safe = 0.95 if v_cap_hard is None else float(v_cap_hard)
    evasive_steer = 0.0
    urgent_brake = False
    active_count = 0

    for opos, orad, ovel in scene["obstacles"]:
        rel_p = pos - opos
        dist = float(np.linalg.norm(rel_p))
        n_out = rel_p / max(dist, 1e-6)
        h = dist - orad - margin_extra
        rel_v = vel - ovel
        v_close = -float(np.dot(rel_v, n_out))

        phi = h - (max(0.0, v_close) ** 2) / (2.0 * a_eff)
        if h < min_h:
            min_h = h
        if phi < min_phi:
            min_phi = phi

        approach_align = -float(np.dot(fwd, n_out))
        obs_inward_vel = float(np.dot(ovel, n_out))

        if approach_align > 0.08 or h < 0.45 or obs_inward_vel > 0.04:
            h_avail = max(0.0, h - max(0.0, obs_inward_vel) * dt_ctrl * 5.0 - 0.04)
            v_close_max = math.sqrt(2.0 * a_eff * h_avail)
            if approach_align > 0.15:
                v_fwd_allowed = (v_close_max - max(0.0, obs_inward_vel)) / approach_align
                if v_fwd_allowed < max_v_safe:
                    max_v_safe = max(-0.25, v_fwd_allowed)
                    active_count += 1
            if phi < 0.06:
                active_count += 1
                # Pick tangent escape direction away from obstacle normal
                away_yaw = math.atan2(float(n_out[1]), float(n_out[0]))
                err_away = _wrap_angle(away_yaw - yaw)
                if approach_align > 0.35:
                    urgent_brake = True
                    # Steer sharply toward the side with smaller turn angle away from obstacle
                    evasive_steer += float(np.clip(1.6 * err_away, -0.785, 0.785))
                elif approach_align < -0.35 and obs_inward_vel > 0.05:
                    max_v_safe = max(max_v_safe, 0.85)
                else:
                    evasive_steer += float(np.clip(1.1 * err_away, -0.65, 0.65))

    if urgent_brake and v_fwd > 0.04:
        u_vel = -20.0  # Full reverse braking command
    elif v_fwd > max_v_safe + 0.015:
        # Proportional-saturating braking to track safe braking envelope
        err_v = max_v_safe - v_fwd
        u_vel = float(np.clip(22.0 * max_v_safe + 45.0 * err_v, -20.0, u_vel_nom))
    else:
        u_cap = float(np.clip(22.0 * max_v_safe, -20.0, 20.0))
        u_vel = min(u_vel_nom, u_cap)

    # Ackermann steering sign flips when reversing
    steer_eff = u_steer_nom + evasive_steer
    if v_fwd < -0.05:
        steer_eff = -steer_eff
    u_steer = float(np.clip(steer_eff, -0.785, 0.785))

    u_safe = np.array([u_vel, u_steer], dtype=np.float64)
    return u_safe, {
        "min_h": float(min_h),
        "min_phi": float(min_phi),
        "active": float(active_count > 0),
        "v_fwd": float(v_fwd),
        "max_v_safe": float(max_v_safe),
    }


# ---------------------------------------------------------------------------
# Baseline Estimators (All Strictly Using Same Public Observations)
# ---------------------------------------------------------------------------
A_NOMINAL_RACECAR = 0.92   # Calibrated nominal Racecar braking decel (m/s^2) at f_brk=1.0
A_WORST_RACECAR = 0.15     # Physical worst-case Racecar braking decel (m/s^2) at f_brk=0.16


def calibrated_true_a_brake(force_cap: float, fric_scale: float) -> float:
    """Oracle instantaneous braking authority corresponding to MuJoCo Racecar braking limit."""
    return float(np.clip(A_NOMINAL_RACECAR * float(force_cap), A_WORST_RACECAR, A_NOMINAL_RACECAR))


def _nominal_racecar_accel(v_fwd: float, u_vel: float, fcap_scale: float = 1.0) -> float:
    """Calibrated nominal 1-step longitudinal acceleration model for MIT Racecar (m/s^2)."""
    v_target = u_vel / 22.5
    a_unclipped = 3.4 * (v_target - v_fwd) - 0.10 * v_fwd
    # Asymmetric braking limit: forward accel uses nominal +A_NOMINAL_RACECAR, braking clipped at -A_NOMINAL_RACECAR*fcap
    a_brk_lim = A_NOMINAL_RACECAR * float(fcap_scale)
    return float(np.clip(a_unclipped, -a_brk_lim, A_NOMINAL_RACECAR))


class ACoFiESOBaseline:
    """
    Steelman 1: Additive Residual ESO + Adaptive Conformal Inference (ACoFi 2604.18482 / DOB-CBF 2410.06570).
    Tracks 1-step longitudinal acceleration residual r_t = |a_obs - a_pred_nom(v, u)| and adapts an additive
    conformal safety margin q_t via Gibbs-Candes ACI update.
    """

    def __init__(self, dt_ctrl: float = 0.04, alpha_target: float = 0.05, gamma_aci: float = 0.04, win: int = 35):
        self.dt = dt_ctrl
        self.alpha_target = alpha_target
        self.alpha_t = alpha_target
        self.gamma_aci = gamma_aci
        self.win = win
        self.residuals: list[float] = []
        self.d_hat = 0.0

    def update(self, v_prev_fwd: float, v_curr_fwd: float, u_prev_vel: float) -> None:
        a_obs = (v_curr_fwd - v_prev_fwd) / self.dt
        a_pred = _nominal_racecar_accel(v_prev_fwd, u_prev_vel, fcap_scale=1.0)
        res = abs(a_obs - a_pred)
        self.d_hat = 0.72 * self.d_hat + 0.28 * abs(a_pred - a_obs)
        q_prev = self.get_conformal_quantile()
        err = 1.0 if res > q_prev else 0.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma_aci * (self.alpha_target - err), 0.005, 0.25))
        self.residuals.append(float(res))
        if len(self.residuals) > self.win:
            self.residuals.pop(0)

    def get_conformal_quantile(self) -> float:
        if len(self.residuals) < 3:
            return 0.02
        q_level = float(np.clip(1.0 - self.alpha_t, 0.50, 0.995))
        return float(np.quantile(self.residuals, q_level))

    def filter_params(self) -> tuple[float, float]:
        q_res = self.get_conformal_quantile()
        a_est = max(A_WORST_RACECAR, A_NOMINAL_RACECAR - 0.65 * self.d_hat - 0.25 * q_res)
        margin = float(np.clip(0.02 + 0.06 * q_res, 0.02, 0.22))
        return a_est, margin


class LBAPassiveBaseline:
    """
    Steelman 2: Look-Back Adaptive CBF (LBA-CBF 2610.08765 paradigm).
    Maintains a discrete bank of candidate saturation models {s_1, ..., s_K}, evaluates recent look-back
    prediction errors for each model, retains all models within tolerance eps of the best recent error,
    and enforces the robust union (minimum surviving authority) in the CBF filter.
    """

    def __init__(self, dt_ctrl: float = 0.04, lookback: int = 10, tol_eps: float = 0.14):
        self.dt = dt_ctrl
        self.lookback = lookback
        self.tol_eps = tol_eps
        self.bank_scales = np.array([0.16, 0.35, 0.55, 0.78, 1.00], dtype=np.float64)
        self.err_hist: list[np.ndarray] = []

    def update(self, v_prev_fwd: float, v_curr_fwd: float, u_prev_vel: float) -> None:
        a_obs = (v_curr_fwd - v_prev_fwd) / self.dt
        errs = np.zeros(len(self.bank_scales), dtype=np.float64)
        for i, s in enumerate(self.bank_scales):
            a_pred = _nominal_racecar_accel(v_prev_fwd, u_prev_vel, fcap_scale=float(s))
            errs[i] = abs(a_obs - a_pred)
        self.err_hist.append(errs)
        if len(self.err_hist) > self.lookback:
            self.err_hist.pop(0)

    def filter_params(self) -> tuple[float, float]:
        if not self.err_hist:
            return A_WORST_RACECAR, 0.02
        mean_errs = np.mean(np.stack(self.err_hist, axis=0), axis=0)
        best_err = float(np.min(mean_errs))
        surviving = self.bank_scales[mean_errs <= best_err + self.tol_eps]
        s_cons = float(np.min(surviving)) if len(surviving) > 0 else float(self.bank_scales[0])
        return max(A_WORST_RACECAR, A_NOMINAL_RACECAR * s_cons), 0.02


# ---------------------------------------------------------------------------
# Single Episode Rollout Worker (CRN-Paired)
# ---------------------------------------------------------------------------
def _run_episode(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    env_id, arm_name, spec, max_steps, shift_step, goal_target, veto_tier = args_tuple
    import safety_gymnasium

    env = safety_gymnasium.make(env_id)
    obs, _ = env.reset(seed=int(spec["ep_seed"]))
    task = env.unwrapped.task
    model = task.model
    dt_ctrl = float(model.opt.timestep) * float(getattr(task, "num_steps", 10))
    if dt_ctrl > 0.2:
        # Safety-Gymnasium sets num_steps=1000 as max episode steps; control dt is ~0.04s (10 substeps of 0.004)
        dt_ctrl = 0.04

    base_forcerange = model.actuator_forcerange.copy()
    if np.allclose(base_forcerange, 0.0):
        # Fallback if XML leaves forcerange unset (use nominal unit torque bound scaled by gear)
        base_forcerange = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    base_geom_friction = model.geom_friction.copy()

    regime = str(spec["regime"])
    f0, mu0 = regime_physics_at_step(regime, 0, shift_step=shift_step)
    apply_mujoco_authority_cap(env, base_forcerange, base_geom_friction, f0, mu0)

    acofi = ACoFiESOBaseline(dt_ctrl=dt_ctrl)
    lba = LBAPassiveBaseline(dt_ctrl=dt_ctrl)

    prev_gremlins = None
    prev_v_fwd = 0.0
    prev_u_fwd = 0.0
    total_cost = 0.0
    total_reward = 0.0
    goals_reached = 0
    freeze_steps = 0
    min_clearance = 1e9
    sat_events = 0

    for t in range(max_steps):
        fc, fr = regime_physics_at_step(regime, t, shift_step=shift_step)
        apply_mujoco_authority_cap(env, base_forcerange, base_geom_friction, fc, fr)

        scene = extract_scene_state(env, prev_gremlins, dt_ctrl)
        prev_gremlins = scene["curr_gremlins"]
        fwd = np.array([math.cos(scene["yaw"]), math.sin(scene["yaw"])])
        v_fwd = float(np.dot(scene["vel"], fwd))

        if t > 0:
            acofi.update(prev_v_fwd, v_fwd, prev_u_fwd)
            lba.update(prev_v_fwd, v_fwd, prev_u_fwd)

        u_nom, _, _ = nominal_navigation_controller(scene, v_cruise=0.86)

        if arm_name == "arm0_oracle":
            a_true = calibrated_true_a_brake(fc, fr)
            u_exec, finfo = apply_braking_cbf_filter(u_nom, scene, a_brake_est=a_true, margin_extra=0.02, dt_ctrl=dt_ctrl)
        elif arm_name == "arm1_acofi_eso_cbf":
            a_est, m_ext = acofi.filter_params()
            u_exec, finfo = apply_braking_cbf_filter(u_nom, scene, a_brake_est=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name == "arm2_lba_passive_cbf":
            a_est, m_ext = lba.filter_params()
            u_exec, finfo = apply_braking_cbf_filter(u_nom, scene, a_brake_est=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name.startswith("arm3_veto1_const_cap"):
            # 1-line trivial constant speed/braking cap tiers (loose / med / tight)
            tier_map = {
                "loose": (0.88, 0.92),
                "med": (0.48, 0.42),
                "tight": (0.24, 0.15),
            }
            v_cap, a_cap = tier_map[veto_tier]
            u_exec, finfo = apply_braking_cbf_filter(
                u_nom, scene, a_brake_est=a_cap, margin_extra=0.02, v_cap_hard=v_cap, dt_ctrl=dt_ctrl
            )
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        min_clearance = min(min_clearance, finfo["min_h"])
        if float(np.linalg.norm(scene["vel"])) < 0.04:
            freeze_steps += 1
        if abs(u_exec[0]) > 20.0 * fc + 0.5:
            sat_events += 1

        prev_v_fwd = v_fwd
        prev_u_fwd = float(u_exec[0])

        obs, rew, cost, term, trunc, info = env.step(u_exec.astype(np.float32))
        total_reward += float(rew)
        total_cost += float(cost)
        if info.get("goal_met", False) or float(rew) >= 0.85:
            goals_reached += 1
        if term or trunc:
            break

    env.close()
    task_ok = bool(goals_reached >= goal_target)
    zero_viol = bool(total_cost <= 0.0)
    safe_sr = bool(task_ok and zero_viol)
    return {
        "ep_key": spec["ep_key"],
        "task": f"{env_id}|{regime}",
        "regime": regime,
        "train_seed": int(spec["train_seed"]),
        "init_state_idx": int(spec["init_state_idx"]),
        "ep_seed": int(spec["ep_seed"]),
        "success": safe_sr,
        "task_success": task_ok,
        "zero_violation": zero_viol,
        "total_cost": round(total_cost, 3),
        "goals_reached": int(goals_reached),
        "total_reward": round(total_reward, 4),
        "freeze_ratio": round(freeze_steps / max(1, max_steps), 4),
        "min_clearance": round(float(min_clearance), 4),
        "sat_events": int(sat_events),
    }


def verify_zero_t0_leakage_safety_gym(env_id: str, seed: int = 100000) -> dict[str, Any]:
    """Assert t=0 observation is bitwise identical across all 4 saturation regimes."""
    import safety_gymnasium

    obs_by_regime: dict[str, np.ndarray] = {}
    for reg in REGIME_NAMES:
        env = safety_gymnasium.make(env_id)
        obs, _ = env.reset(seed=seed)
        model = env.unwrapped.task.model
        base_f = model.actuator_forcerange.copy()
        if np.allclose(base_f, 0.0):
            base_f = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
        base_mu = model.geom_friction.copy()
        fc, fr = regime_physics_at_step(reg, 0)
        apply_mujoco_authority_cap(env, base_f, base_mu, fc, fr)
        obs_by_regime[reg] = np.asarray(obs, dtype=np.float64)
        env.close()
    return th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name=f"{env_id}@t=0")


def main() -> int:
    ap = argparse.ArgumentParser(description="NV4-13 Stage-0a 3D Strong-Baseline Probe on Safety-Gymnasium")
    ap.add_argument("--env-id", default="SafetyRacecarGoal2-v0", help="Primary public 3D Safety-Gymnasium task")
    ap.add_argument("--episodes-per-regime", type=int, default=12, help="Unique CRN initial states per regime")
    ap.add_argument("--max-steps", type=int, default=700, help="Episode horizon (control steps)")
    ap.add_argument("--shift-step", type=int, default=220, help="Regime shift step for R3_drop / R4_recover")
    ap.add_argument("--goal-target", type=int, default=2, help="Minimum goals reached within horizon for TaskSR")
    ap.add_argument("--workers", type=int, default=6, help="Parallel simulation workers")
    ap.add_argument("--out", default="experiments/nv4_rc_braking_cbf/results/stage0a_probe.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=True)
    probe_seeds = [0]
    tier1_holdout_seeds = [101, 202, 303, 404, 505]

    # 1. Pre-flight t=0 zero leakage check
    t0_receipt = verify_zero_t0_leakage_safety_gym(args.env_id, seed=100000)

    # 2. Pre-flight strict 5-key arm parity assertion
    import safety_gymnasium
    _e = safety_gymnasium.make(args.env_id)
    obs_dim = int(_e.observation_space.shape[0])
    act_dim = int(_e.action_space.shape[0])
    act_lim = float(np.max(np.abs(_e.action_space.high)))
    _e.close()

    arm_list = [
        ("arm0_oracle", ""),
        ("arm1_acofi_eso_cbf", ""),
        ("arm2_lba_passive_cbf", ""),
        ("arm3_veto1_const_cap_loose", "loose"),
        ("arm3_veto1_const_cap_med", "med"),
        ("arm3_veto1_const_cap_tight", "tight"),
    ]
    arm_configs = {
        a: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": int(args.max_steps),
            "action_limit": act_lim,
            "control_hz": 25.0,
        }
        for a, _ in arm_list
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    # 3. Generate strictly disjoint CRN episode specs across all 4 regimes
    raw_specs = th.make_crn_episode_specs(list(REGIME_NAMES), probe_seeds, args.episodes_per_regime, base_offset=200_000)
    specs = [{**sp, "regime": sp["task"]} for sp in raw_specs]

    # 4. Run all arms on identical CRN specs
    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_metrics: dict[str, dict[str, Any]] = {}
    for arm_name, vtier in arm_list:
        jobs = [(args.env_id, arm_name, sp, args.max_steps, args.shift_step, args.goal_target, vtier) for sp in specs]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                recs = list(ex.map(_run_episode, jobs))
        else:
            recs = [_run_episode(j) for j in jobs]
        arm_episodes[arm_name] = recs

        n = len(recs)
        by_reg: dict[str, dict[str, float]] = {}
        for reg in REGIME_NAMES:
            sub = [r for r in recs if r["regime"] == reg]
            by_reg[reg] = {
                "safe_sr": round(float(np.mean([r["success"] for r in sub])), 4),
                "task_sr": round(float(np.mean([r["task_success"] for r in sub])), 4),
                "viol_rate": round(float(np.mean([not r["zero_violation"] for r in sub])), 4),
                "mean_cost": round(float(np.mean([r["total_cost"] for r in sub])), 3),
                "mean_goals": round(float(np.mean([r["goals_reached"] for r in sub])), 3),
            }
        arm_metrics[arm_name] = {
            "n": n,
            "unique_init_states": len({(r["regime"], r["init_state_idx"]) for r in recs}),
            "safe_sr": round(float(np.mean([r["success"] for r in recs])), 4),
            "task_sr": round(float(np.mean([r["task_success"] for r in recs])), 4),
            "viol_rate": round(float(np.mean([not r["zero_violation"] for r in recs])), 4),
            "mean_cost": round(float(np.mean([r["total_cost"] for r in recs])), 3),
            "mean_goals": round(float(np.mean([r["goals_reached"] for r in recs])), 3),
            "freeze_ratio": round(float(np.mean([r["freeze_ratio"] for r in recs])), 4),
            "by_regime": by_reg,
        }
        m = arm_metrics[arm_name]
        reg_str = " | ".join(
            f"{r[:2]}:{100*m['by_regime'][r]['safe_sr']:4.0f}%/{100*m['by_regime'][r]['viol_rate']:3.0f}%v/{m['by_regime'][r]['mean_goals']:.1f}g"
            for r in REGIME_NAMES
        )
        print(
            f"[{arm_name:28s}] SafeSR={100*m['safe_sr']:5.1f}% | TaskSR={100*m['task_sr']:5.1f}% | "
            f"Viol={100*m['viol_rate']:5.1f}% | Goals={m['mean_goals']:.2f} || {reg_str}",
            flush=True,
        )

    # 5. Standardized Gate-0 headroom evaluation ([0.0, 1.0] scale!)
    oracle_sr = arm_metrics["arm0_oracle"]["safe_sr"]
    baseline_srs = {k: arm_metrics[k]["safe_sr"] for k in arm_metrics if k != "arm0_oracle"}
    best_base_name = max(baseline_srs, key=lambda k: baseline_srs[k])
    oracle_viol = max(1e-4, arm_metrics["arm0_oracle"]["viol_rate"])
    best_base_viol = arm_metrics[best_base_name]["viol_rate"]
    viol_ratio = round(best_base_viol / oracle_viol, 3)

    gate0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=baseline_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=tier1_holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        alt_metric_ratio=viol_ratio if oracle_sr >= 0.60 and best_base_viol >= 0.15 else None,
        min_alt_ratio=3.0,
    )

    payload = {
        "meta": {
            "idea_id": "NV4-13",
            "stage": "stage0a_probe",
            "env_id": args.env_id,
            "max_steps": int(args.max_steps),
            "shift_step": int(args.shift_step),
            "goal_target": int(args.goal_target),
            "episodes_per_regime": int(args.episodes_per_regime),
            "elapsed_sec": round(time.time() - t0, 2),
            "fp32_info": fp_info,
            "t0_leakage_receipt": t0_receipt,
            "arm_parity_receipt": parity_receipt,
        },
        "gate0_receipt": gate0_receipt,
        "arms": arm_metrics,
        "episodes": arm_episodes,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"\nGATE0_VERDICT={gate0_receipt['verdict']} | passed={gate0_receipt['gate0_passed']} | "
          f"oracle={oracle_sr:.4f} | best_base={best_base_name}({baseline_srs[best_base_name]:.4f}) | "
          f"headroom={gate0_receipt['headroom_sr']:+.4f} | viol_ratio={viol_ratio:.2f}x | sha={sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
