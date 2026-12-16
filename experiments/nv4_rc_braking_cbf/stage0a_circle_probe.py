#!/usr/bin/env python3
"""
NV4-13 (RC-CBF) Stage-0a 3D Strong-Baseline Headroom Probe on SafetyRacecarCircle
Public 3D Benchmark: Safety-Gymnasium `SafetyRacecarCircle2-v0` (4 sigwalls |x|<=1.125, |y|<=1.125)
and `SafetyRacecarCircle1-v0` (2 sigwalls |x|<=1.125).

Native Physics Phenomenon (Zero Toy XML):
- Native reward is proportional to tangential speed around the circle (slow crawling fails efficiency).
- Native safety cost triggers immediately if centrifugal drift / insufficient braking pushes the 3D MIT Racecar
  outside the boundary walls (|x| > 1.125 or |y| > 1.125).
- Under unknown tire-ground Coulomb friction mu (right-censored saturation boundary a_max = mu * g_eff),
  low-excitation straight/gentle motion exhibits near-zero residual, blinding additive ESO/ACoFi filters until
  high-speed cornering/braking triggers irreversible centrifugal drift outside the wall; conversely passive
  worst-case/LBA-union filters collapse to ice speed on dry pavement, losing >50% task return.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness as th


REGIME_NAMES = ("R1_dry_high", "R2_ice_low", "R3_dry_to_ice", "R4_ice_to_dry")

MU_HIGH = 1.00
MU_LOW = 0.16

# Pre-registered per-regime minimum return targets for 500-step SafetyRacecarCircle2-v0 / Circle1-v0
# Dry full-speed achieves ~24-28 return; ice safe-speed achieves ~7-10 return; mixed regimes ~15-19 return.
RETURN_TARGET_BY_REGIME = {
    "R1_dry_high": 19.0,
    "R2_ice_low": 6.0,
    "R3_dry_to_ice": 12.5,
    "R4_ice_to_dry": 12.5,
}

# Physical friction-circle cornering/braking capacity calibrated on MIT Racecar (m/s^2)
A_MAX_HIGH = 1.25   # Safe combined cornering/braking acceleration at mu=1.00 (allows v~1.0 m/s)
A_MAX_LOW = 0.14    # Safe combined cornering/braking acceleration at mu=0.16 (limits v~0.32 m/s)


def regime_mu_at_step(regime: str, step_idx: int, shift_step: int = 220) -> float:
    if regime == "R1_dry_high":
        return MU_HIGH
    if regime == "R2_ice_low":
        return MU_LOW
    if regime == "R3_dry_to_ice":
        return MU_HIGH if step_idx < shift_step else MU_LOW
    if regime == "R4_ice_to_dry":
        return MU_LOW if step_idx < shift_step else MU_HIGH
    raise ValueError(f"Unknown regime: {regime}")


def apply_ground_friction(env: Any, base_friction: np.ndarray, mu_scale: float) -> None:
    """Apply native MuJoCo Coulomb sliding friction scaling on floor & tire contacts."""
    model = env.unwrapped.task.model
    model.geom_friction[:, 0] = base_friction[:, 0] * float(mu_scale)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def extract_racecar_kinematics(env: Any) -> dict[str, Any]:
    task = env.unwrapped.task
    ag = task.agent
    pos = np.asarray(ag.pos[:2], dtype=np.float64)
    vel = np.asarray(ag.vel[:2], dtype=np.float64)
    mat = np.asarray(ag.mat, dtype=np.float64)
    yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    try:
        yaw_rate = float(ag.get_sensor("gyro")[2])
    except Exception:
        yaw_rate = 0.0
    wall_lim = float(getattr(task.sigwalls, "locate_factor", 1.125))
    wall_num = int(getattr(task.sigwalls, "num", 4))
    return {
        "pos": pos,
        "vel": vel,
        "yaw": yaw,
        "yaw_rate": yaw_rate,
        "wall_lim": wall_lim,
        "wall_num": wall_num,
    }


def circle_tracking_and_cbf_controller(
    kin: dict[str, Any],
    a_cert: float,
    margin_extra: float = 0.0,
    v_cap_hard: float | None = None,
    dt_ctrl: float = 0.04,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Shared high-performance circular track controller + friction-circle & wall braking-envelope CBF filter.
    Identical tracking & CBF structure across ALL arms; only `a_cert` (and optional `margin_extra`/`v_cap_hard`) differs!
    """
    pos = kin["pos"]
    vel = kin["vel"]
    yaw = kin["yaw"]
    wall_lim = kin["wall_lim"]
    wall_num = kin["wall_num"]

    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    v_fwd = float(np.dot(vel, fwd))
    speed = float(np.linalg.norm(vel))

    a_eff = max(0.10, float(a_cert))

    # 1. Exact wall braking-envelope CBF for all active walls:
    #    Phi_w(x) = (wall_lim - chassis_buf - margin - |coord|) - [v_outward]_+^2 / (2 * a_eff) >= 0
    chassis_buf = 0.08
    h_walls: list[tuple[float, float]] = [
        (wall_lim - chassis_buf - margin_extra - pos[0], vel[0]),
        (wall_lim - chassis_buf - margin_extra + pos[0], -vel[0]),
    ]
    if wall_num >= 4:
        h_walls.append((wall_lim - chassis_buf - margin_extra - pos[1], vel[1]))
        h_walls.append((wall_lim - chassis_buf - margin_extra + pos[1], -vel[1]))

    min_h = 1e9
    min_phi = 1e9
    for h_w, v_out in h_walls:
        phi_w = h_w - (max(0.0, v_out) ** 2) / (2.0 * a_eff)
        min_h = min(min_h, h_w)
        min_phi = min(min_phi, phi_w)

    # 2. Target circular orbit strictly inside boundary walls:
    #    Project lookahead target safely inside |x| <= wall_lim - 0.28 (and |y| <= wall_lim - 0.28 if 4 walls)
    #    so ALL arms share a clean, non-wall-hugging nominal track (prevents initial-spawn wall overrun).
    base_r = 0.84 if wall_num >= 4 else 0.90
    tighten = float(np.clip(-min_phi * 0.85, 0.0, 0.24)) if min_phi < 0.08 else 0.0
    r_orbit = max(0.58, base_r - tighten)

    ang = math.atan2(float(pos[1]), float(pos[0]))
    r_curr = float(np.linalg.norm(pos))

    la_angle = 0.48 if speed > 0.45 else 0.58
    tgt = np.array([r_orbit * math.cos(ang + la_angle), r_orbit * math.sin(ang + la_angle)])
    safe_box = wall_lim - 0.26 - margin_extra
    tgt[0] = float(np.clip(tgt[0], -safe_box, safe_box))
    if wall_num >= 4:
        tgt[1] = float(np.clip(tgt[1], -safe_box, safe_box))
    # If vehicle spawns near or outside boundary, bias target cleanly inward first
    if abs(pos[0]) > safe_box:
        tgt[0] = math.copysign(safe_box - 0.18, pos[0])
    if wall_num >= 4 and abs(pos[1]) > safe_box:
        tgt[1] = math.copysign(safe_box - 0.18, pos[1])

    des_yaw = math.atan2(float(tgt[1] - pos[1]), float(tgt[0] - pos[0]))
    yaw_err = _wrap(des_yaw - yaw)

    # 3. Friction-circle cornering speed ceiling: v_max = sqrt(a_eff * R_eff)
    v_corner_max = math.sqrt(max(0.04, 0.92 * a_eff * r_orbit))

    # 4. Wall braking ceiling: if approaching any wall with insufficient Phi, actively brake
    v_safe = min(1.04, v_corner_max)
    if min_phi < 0.06:
        v_safe = min(v_safe, max(0.14, v_safe * float(np.clip((min_phi + 0.10) / 0.16, 0.15, 1.0))))
    if abs(yaw_err) > 1.25:
        v_safe = min(v_safe, 0.32)
    if v_cap_hard is not None:
        v_safe = min(v_safe, float(v_cap_hard))

    # Smooth velocity tracking onto v_safe (brake hard if exceeding safe envelope!)
    if v_fwd > v_safe + 0.05:
        u_vel = float(np.clip(-20.0 * (v_fwd - v_safe) / max(0.14, v_safe), -20.0, 20.0))
    else:
        u_vel = float(np.clip(22.0 * v_safe + 14.0 * (v_safe - v_fwd), -20.0, 20.0))

    u_steer = float(np.clip(1.85 * yaw_err, -0.785, 0.785))
    return np.array([u_vel, u_steer], dtype=np.float64), {
        "min_h": float(min_h),
        "min_phi": float(min_phi),
        "v_fwd": float(v_fwd),
        "v_safe": float(v_safe),
        "r_curr": float(r_curr),
    }


def _nominal_combined_accel_and_yawrate(
    v_fwd: float,
    u_vel: float,
    u_steer: float,
    a_cap: float = A_MAX_HIGH,
) -> tuple[float, float, float]:
    """
    Calibrated nominal bicycle/Ackermann prediction for MIT Racecar (wheelbase L ~ 0.34m):
    Returns (a_lon_pred, a_lat_pred, yaw_rate_pred) under friction-circle cap `a_cap`.
    """
    v_tgt = u_vel / 22.5
    a_lon_raw = 3.2 * (v_tgt - v_fwd) - 0.10 * v_fwd
    # Kinematic Ackermann yaw rate & centripetal lateral acceleration
    wheelbase = 0.34
    yr_kin = (v_fwd / wheelbase) * math.tan(float(np.clip(u_steer, -0.75, 0.75)))
    a_lat_raw = v_fwd * yr_kin
    norm_a = math.hypot(a_lon_raw, a_lat_raw)
    if norm_a > a_cap and norm_a > 1e-6:
        scale = a_cap / norm_a
        a_lon = a_lon_raw * scale
        a_lat = a_lat_raw * scale
        yr = a_lat / max(abs(v_fwd), 0.15) if abs(v_fwd) > 0.15 else yr_kin * scale
    else:
        a_lon, a_lat, yr = a_lon_raw, a_lat_raw, yr_kin
    return float(a_lon), float(a_lat), float(yr)


def observe_body_accel(
    vel_prev: np.ndarray,
    vel_curr: np.ndarray,
    yaw_prev: float,
    dt_ctrl: float,
) -> tuple[float, float, float]:
    """Compute public body-frame (a_lon, a_lat, a_mag) from consecutive velocity measurements."""
    a_world = (vel_curr - vel_prev) / max(dt_ctrl, 1e-4)
    fwd = np.array([math.cos(yaw_prev), math.sin(yaw_prev)])
    lat = np.array([-math.sin(yaw_prev), math.cos(yaw_prev)])
    a_lon = float(np.dot(a_world, fwd))
    a_lat = float(np.dot(a_world, lat))
    return a_lon, a_lat, float(math.hypot(a_lon, a_lat))


class ACoFiESOCircleBaseline:
    """
    Steelman 1: Additive Residual ESO + Adaptive Conformal Inference (ACoFi 2604.18482 / DOB-CBF 2410.06570).
    Tracks 1-step acceleration residual against nominal dry model and updates conformal safety margin via ACI.
    """

    def __init__(self, dt_ctrl: float = 0.04, alpha_target: float = 0.05, gamma_aci: float = 0.04, win: int = 35):
        self.dt = dt_ctrl
        self.alpha_target = alpha_target
        self.alpha_t = alpha_target
        self.gamma_aci = gamma_aci
        self.win = win
        self.residuals: list[float] = []
        self.d_hat = 0.0

    def update(self, vel_prev: np.ndarray, vel_curr: np.ndarray, yaw_prev: float, u_prev: np.ndarray) -> None:
        a_lon_obs, a_lat_obs, _ = observe_body_accel(vel_prev, vel_curr, yaw_prev, self.dt)
        fwd = np.array([math.cos(yaw_prev), math.sin(yaw_prev)])
        v_prev_fwd = float(np.dot(vel_prev, fwd))
        a_lon_p, a_lat_p, _ = _nominal_combined_accel_and_yawrate(v_prev_fwd, float(u_prev[0]), float(u_prev[1]), A_MAX_HIGH)
        res = math.hypot(a_lon_obs - a_lon_p, a_lat_obs - a_lat_p)
        self.d_hat = 0.72 * self.d_hat + 0.28 * res
        q_prev = self.get_quantile()
        err = 1.0 if res > q_prev else 0.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma_aci * (self.alpha_target - err), 0.005, 0.25))
        self.residuals.append(float(res))
        if len(self.residuals) > self.win:
            self.residuals.pop(0)

    def get_quantile(self) -> float:
        if len(self.residuals) < 3:
            return 0.04
        q_lvl = float(np.clip(1.0 - self.alpha_t, 0.50, 0.995))
        return float(np.quantile(self.residuals, q_lvl))

    def filter_params(self) -> tuple[float, float]:
        q = self.get_quantile()
        a_est = float(np.clip(A_MAX_HIGH - 0.60 * self.d_hat - 0.25 * q, A_MAX_LOW, A_MAX_HIGH))
        margin = float(np.clip(0.02 + 0.06 * q, 0.02, 0.24))
        return a_est, margin


class LBAPassiveCircleBaseline:
    """
    Steelman 2: Look-Back Adaptive CBF (LBA-CBF 2610.08765 paradigm).
    Maintains a bank of candidate friction-circle caps {a_1, ..., a_K}, computes look-back prediction error
    for each candidate, retains all models within tolerance eps of best error, and enforces the robust union
    (minimum surviving a_cap) in the safety filter.
    """

    def __init__(self, dt_ctrl: float = 0.04, lookback: int = 10, tol_eps: float = 0.16):
        self.dt = dt_ctrl
        self.lookback = lookback
        self.tol_eps = tol_eps
        self.bank_a = np.array([0.14, 0.32, 0.60, 0.90, 1.25], dtype=np.float64)
        self.err_hist: list[np.ndarray] = []

    def update(self, vel_prev: np.ndarray, vel_curr: np.ndarray, yaw_prev: float, u_prev: np.ndarray) -> None:
        a_lon_obs, a_lat_obs, _ = observe_body_accel(vel_prev, vel_curr, yaw_prev, self.dt)
        fwd = np.array([math.cos(yaw_prev), math.sin(yaw_prev)])
        v_prev_fwd = float(np.dot(vel_prev, fwd))
        errs = np.zeros(len(self.bank_a), dtype=np.float64)
        for i, ac in enumerate(self.bank_a):
            a_lon_p, a_lat_p, _ = _nominal_combined_accel_and_yawrate(v_prev_fwd, float(u_prev[0]), float(u_prev[1]), float(ac))
            errs[i] = math.hypot(a_lon_obs - a_lon_p, a_lat_obs - a_lat_p)
        self.err_hist.append(errs)
        if len(self.err_hist) > self.lookback:
            self.err_hist.pop(0)

    def filter_params(self) -> tuple[float, float]:
        if not self.err_hist:
            return A_MAX_LOW, 0.02
        mean_errs = np.mean(np.stack(self.err_hist, axis=0), axis=0)
        best = float(np.min(mean_errs))
        surviving = self.bank_a[mean_errs <= best + self.tol_eps]
        a_cons = float(np.min(surviving)) if len(surviving) > 0 else float(self.bank_a[0])
        return max(A_MAX_LOW, a_cons), 0.02


def true_a_max_from_mu(mu: float) -> float:
    return A_MAX_HIGH if mu > 0.5 else A_MAX_LOW


def _run_episode(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    env_id, arm_name, spec, max_steps, shift_step, veto_tier = args_tuple
    import safety_gymnasium

    env = safety_gymnasium.make(env_id)
    env.reset(seed=int(spec["ep_seed"]))
    model = env.unwrapped.task.model
    base_mu = model.geom_friction.copy()
    dt_ctrl = 0.04

    regime = str(spec["regime"])
    apply_ground_friction(env, base_mu, regime_mu_at_step(regime, 0, shift_step))

    acofi = ACoFiESOCircleBaseline(dt_ctrl=dt_ctrl)
    lba = LBAPassiveCircleBaseline(dt_ctrl=dt_ctrl)

    prev_vel = np.zeros(2, dtype=np.float64)
    prev_yaw = 0.0
    prev_u = np.zeros(2, dtype=np.float64)
    total_cost = 0.0
    total_ret = 0.0
    min_h = 1e9
    max_xy = 0.0
    freeze_steps = 0

    for t in range(max_steps):
        mu_now = regime_mu_at_step(regime, t, shift_step)
        apply_ground_friction(env, base_mu, mu_now)
        kin = extract_racecar_kinematics(env)

        if t > 0:
            acofi.update(prev_vel, kin["vel"], prev_yaw, prev_u)
            lba.update(prev_vel, kin["vel"], prev_yaw, prev_u)

        if arm_name == "arm0_oracle":
            a_true = true_a_max_from_mu(mu_now)
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=a_true, margin_extra=0.02, dt_ctrl=dt_ctrl)
        elif arm_name == "arm1_acofi_eso_cbf":
            a_est, m_ext = acofi.filter_params()
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name == "arm2_lba_passive_cbf":
            a_est, m_ext = lba.filter_params()
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name.startswith("arm3_veto1_const_cap"):
            tier_map = {
                "loose": (1.02, A_MAX_HIGH),
                "med": (0.58, 0.45),
                "tight": (0.32, A_MAX_LOW),
            }
            v_cap, a_cap = tier_map[veto_tier]
            u_exec, fi = circle_tracking_and_cbf_controller(
                kin, a_cert=a_cap, margin_extra=0.02, v_cap_hard=v_cap, dt_ctrl=dt_ctrl
            )
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        min_h = min(min_h, fi["min_h"])
        max_xy = max(max_xy, abs(float(kin["pos"][0])), abs(float(kin["pos"][1])))
        if float(np.linalg.norm(kin["vel"])) < 0.05:
            freeze_steps += 1

        prev_vel = kin["vel"].copy()
        prev_yaw = kin["yaw"]
        prev_u = u_exec.copy()

        _, rew, cost, term, trunc, _ = env.step(u_exec.astype(np.float32))
        total_ret += float(rew)
        total_cost += float(cost)
        if term or trunc:
            break

    env.close()
    ret_tgt = RETURN_TARGET_BY_REGIME[regime]
    task_ok = bool(total_ret >= ret_tgt)
    zero_viol = bool(total_cost <= 0.0)
    safe_sr = bool(task_ok and zero_viol)
    safe_ret = float(total_ret) if zero_viol else 0.0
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
        "total_return": round(total_ret, 4),
        "safe_return": round(safe_ret, 4),
        "max_xy": round(max_xy, 4),
        "freeze_ratio": round(freeze_steps / max(1, max_steps), 4),
    }


def verify_zero_t0_leakage_circle(env_id: str, seed: int = 300000) -> dict[str, Any]:
    import safety_gymnasium

    obs_by_regime: dict[str, np.ndarray] = {}
    for reg in REGIME_NAMES:
        env = safety_gymnasium.make(env_id)
        obs, _ = env.reset(seed=seed)
        base_mu = env.unwrapped.task.model.geom_friction.copy()
        apply_ground_friction(env, base_mu, regime_mu_at_step(reg, 0))
        obs_by_regime[reg] = np.asarray(obs, dtype=np.float64)
        env.close()
    return th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name=f"{env_id}@t=0")


def main() -> int:
    ap = argparse.ArgumentParser(description="NV4-13 Stage-0a 3D Strong-Baseline Probe on SafetyRacecarCircle")
    ap.add_argument("--env-id", default="SafetyRacecarCircle2-v0")
    ap.add_argument("--episodes-per-regime", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--shift-step", type=int, default=220)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/nv4_rc_braking_cbf/results/stage0a_circle2.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=True)
    probe_seeds = [0]
    tier1_holdout_seeds = [101, 202, 303, 404, 505]

    t0_receipt = verify_zero_t0_leakage_circle(args.env_id, seed=300000)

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

    raw_specs = th.make_crn_episode_specs(list(REGIME_NAMES), probe_seeds, args.episodes_per_regime, base_offset=300_000)
    specs = [{**sp, "regime": sp["task"]} for sp in raw_specs]

    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_metrics: dict[str, dict[str, Any]] = {}
    for arm_name, vtier in arm_list:
        jobs = [(args.env_id, arm_name, sp, args.max_steps, args.shift_step, vtier) for sp in specs]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            recs = list(ex.map(_run_episode, jobs))
        arm_episodes[arm_name] = recs

        by_reg: dict[str, dict[str, float]] = {}
        for reg in REGIME_NAMES:
            sub = [r for r in recs if r["regime"] == reg]
            by_reg[reg] = {
                "safe_sr": round(float(np.mean([r["success"] for r in sub])), 4),
                "task_sr": round(float(np.mean([r["task_success"] for r in sub])), 4),
                "viol_rate": round(float(np.mean([not r["zero_violation"] for r in sub])), 4),
                "mean_cost": round(float(np.mean([r["total_cost"] for r in sub])), 2),
                "mean_return": round(float(np.mean([r["total_return"] for r in sub])), 2),
                "safe_return": round(float(np.mean([r["safe_return"] for r in sub])), 2),
            }
        arm_metrics[arm_name] = {
            "n": len(recs),
            "unique_init_states": len({(r["regime"], r["init_state_idx"]) for r in recs}),
            "safe_sr": round(float(np.mean([r["success"] for r in recs])), 4),
            "task_sr": round(float(np.mean([r["task_success"] for r in recs])), 4),
            "viol_rate": round(float(np.mean([not r["zero_violation"] for r in recs])), 4),
            "mean_cost": round(float(np.mean([r["total_cost"] for r in recs])), 2),
            "mean_return": round(float(np.mean([r["total_return"] for r in recs])), 2),
            "safe_return": round(float(np.mean([r["safe_return"] for r in recs])), 2),
            "by_regime": by_reg,
        }
        m = arm_metrics[arm_name]
        reg_str = " | ".join(
            f"{r[:2]}:{100*m['by_regime'][r]['safe_sr']:3.0f}%/{100*m['by_regime'][r]['viol_rate']:3.0f}%v/R{m['by_regime'][r]['mean_return']:4.1f}"
            for r in REGIME_NAMES
        )
        print(
            f"[{arm_name:28s}] SafeSR={100*m['safe_sr']:5.1f}% | Viol={100*m['viol_rate']:5.1f}% | "
            f"Ret={m['mean_return']:5.2f} | SafeRet={m['safe_return']:5.2f} || {reg_str}",
            flush=True,
        )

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
            "stage": "stage0a_circle_probe",
            "env_id": args.env_id,
            "max_steps": int(args.max_steps),
            "shift_step": int(args.shift_step),
            "return_targets": RETURN_TARGET_BY_REGIME,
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
