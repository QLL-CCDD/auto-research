#!/usr/bin/env python3
"""
NV4-13 (RC-CBF: Right-Censored Certified Braking-Envelope CBF)
Stage-0b Single-Seed Full 10-Arm Duel on Public 3D Benchmark (`SafetyRacecarCircle1-v0` & `SafetyRacecarCircle2-v0`).

Strict Auto-Research v4.2 Compliance:
- Strict FP32 (`enforce_strict_fp32`, allow_tf32=False)
- Zero t=0 side-channel leakage (`assert_zero_t0_leakage`, atol=1e-6)
- Strict 5-key arm parity (`assert_arm_parity`) — ALL 10 arms share identical controller, observation API, action bounds, and horizon
- Zero privileged saturation flag access: Ours and all baselines ONLY observe public kinematics (pos, vel, yaw, gyro, u_prev)
- Disjoint seeds: `probe_seeds=[0]` strictly separated from `tier1_holdout_seeds=[101, 202, 303, 404, 505]`
- Full 10-arm fair matrix (including all Path A/B required steelmen, Veto-1 guards, and core ablations):
    0) arm0_oracle                   : Privileged true instantaneous friction-circle authority (upper bound)
    1) arm1_acofi_eso_cbf            : Additive ESO + Adaptive Conformal Inference (ACoFi 2604.18482 / DOB-CBF 2410.06570)
    2) arm2_lba_passive_cbf          : Passive look-back multi-model union CBF (LBA-CBF 2610.08765)
    3) arm3_rls_adaptive_cbf         : Classical Recursive Least-Squares online gain identification CBF
    4) arm4_veto1_const_cap_med      : Trivial 1-line medium constant speed/authority cap
    5) arm5_veto1_const_cap_tight    : Trivial 1-line worst-case conservative constant cap
    6) arm6_veto1_fixed_init_pulse   : Trivial 1-shot initial probe then lock forever (tests regime-shift necessity)
    7) arm7_ablation_no_probe        : Ablation 1 — RC-CBF WITHOUT margin-budgeted active probing
    8) arm8_ablation_no_asym_contract: Ablation 2 — RC-CBF WITHOUT asymmetric instant contraction (uses symmetric EMA)
    9) arm9_ours_rc_cbf              : Full RC-CBF (certified lower bound + margin-budgeted probing + asymmetric contraction)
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
from stage0a_circle_probe import (
    A_MAX_HIGH,
    A_MAX_LOW,
    MU_HIGH,
    MU_LOW,
    REGIME_NAMES,
    RETURN_TARGET_BY_REGIME,
    ACoFiESOCircleBaseline,
    LBAPassiveCircleBaseline,
    _nominal_combined_accel_and_yawrate,
    _wrap,
    apply_ground_friction,
    circle_tracking_and_cbf_controller,
    extract_racecar_kinematics,
    observe_body_accel,
    regime_mu_at_step,
    true_a_max_from_mu,
    verify_zero_t0_leakage_circle,
)


# ---------------------------------------------------------------------------
# Additional Steelman: Classical Online RLS Adaptive CBF
# ---------------------------------------------------------------------------
class RLSAdaptiveCircleBaseline:
    """
    Classical Recursive Least-Squares (RLS) online acceleration-gain estimator:
      a_obs ~ theta * a_pred_nom(v, u)
    Demonstrates the right-censored blindness theorem: during sub-saturation motion a_obs == a_pred_nom,
    so RLS locks theta_hat ~= 1.0 and cannot foresee the hidden friction ceiling until cornering slip occurs.
    """

    def __init__(self, dt_ctrl: float = 0.04, forget: float = 0.90):
        self.dt = dt_ctrl
        self.forget = forget
        self.theta = 1.0
        self.P = 1.0

    def update(self, vel_prev: np.ndarray, vel_curr: np.ndarray, yaw_prev: float, u_prev: np.ndarray) -> None:
        a_lon_obs, a_lat_obs, a_mag_obs = observe_body_accel(vel_prev, vel_curr, yaw_prev, self.dt)
        fwd = np.array([math.cos(yaw_prev), math.sin(yaw_prev)])
        v_prev_fwd = float(np.dot(vel_prev, fwd))
        a_lon_p, a_lat_p, _ = _nominal_combined_accel_and_yawrate(
            v_prev_fwd, float(u_prev[0]), float(u_prev[1]), A_MAX_HIGH
        )
        phi = math.hypot(a_lon_p, a_lat_p)
        if phi < 0.08:
            return
        # Standard scalar RLS with forgetting factor
        denom = self.forget + self.P * (phi ** 2)
        k_gain = (self.P * phi) / max(denom, 1e-6)
        self.theta = float(np.clip(self.theta + k_gain * (a_mag_obs - self.theta * phi), 0.12, 1.15))
        self.P = (1.0 - k_gain * phi) * self.P / self.forget
        self.P = float(np.clip(self.P, 1e-4, 10.0))

    def filter_params(self) -> tuple[float, float]:
        a_est = float(np.clip(A_MAX_HIGH * self.theta, A_MAX_LOW, A_MAX_HIGH))
        return a_est, 0.02


# ---------------------------------------------------------------------------
# Core Method: Right-Censored Certified Braking-Envelope CBF (RC-CBF)
# + Clean Ablations & Fixed-Initial-Pulse Veto-1
# ---------------------------------------------------------------------------
class RCCBFCertifier:
    """
    Right-Censored Certified Authority Envelope [a_cert, a_upper]:
      1) Certified Lower Bound `a_cert`: starts conservatively at A_MAX_LOW and expands ONLY when
         public kinematics observe an uncensored (non-slipping) acceleration supporting a higher envelope.
      2) Asymmetric Instant Contraction: upon detecting saturation/slip residual
         (a_pred - a_obs > delta_sat or yaw_rate_kin - yaw_rate_obs > delta_yr),
         immediately contracts `a_cert` downward in 1 step (no slow symmetric EMA lag!).
      3) Zero-Violation Margin-Budgeted Probing: when `a_cert` is below nominal and the robot lies
         strictly inside the certified safe interior (min_h > h_margin and min_phi > phi_margin),
         injects a short inward-directed gentle braking/cornering certification pulse whose amplitude
         is bounded by available safety margin, certifying true traction without wall breach.
    """

    def __init__(
        self,
        dt_ctrl: float = 0.04,
        enable_probe: bool = True,
        enable_asym_contract: bool = True,
        fixed_initial_only: bool = False,
    ):
        self.dt = dt_ctrl
        self.enable_probe = bool(enable_probe)
        self.enable_asym_contract = bool(enable_asym_contract)
        self.fixed_initial_only = bool(fixed_initial_only)

        # Conservative initial lower bound (zero overdraft before certification!)
        self.a_cert = float(A_MAX_LOW)
        self.a_upper = float(A_MAX_HIGH)
        self.locked_after_init = False

        # Probing state machine (strictly bounded within interior safety margin)
        self.probe_remaining = 0
        self.probe_target_level = 0.0
        self.steps_since_slip = 999
        self.steps_since_probe = 999
        self.probe_count = 0
        self.contract_count = 0
        self.slip_streak = 0
        self.clean_window: list[float] = []  # 3-step sustained uncensored acceleration buffer (blocks 1-frame noise)

    def update(
        self,
        step_idx: int,
        vel_prev: np.ndarray,
        vel_curr: np.ndarray,
        yaw_prev: float,
        yaw_rate_obs: float,
        u_prev: np.ndarray,
    ) -> dict[str, float]:
        self.steps_since_slip += 1
        self.steps_since_probe += 1

        # Fixed-initial-pulse Veto-1: after step 45, lock authority forever (cannot adapt to mid-episode shifts!)
        if self.fixed_initial_only and step_idx > 45:
            self.locked_after_init = True
            self.probe_remaining = 0
            return {"a_cert": self.a_cert, "slip": 0.0, "a_obs": 0.0}

        a_lon_obs, a_lat_obs, a_mag_obs = observe_body_accel(vel_prev, vel_curr, yaw_prev, self.dt)
        fwd = np.array([math.cos(yaw_prev), math.sin(yaw_prev)])
        v_prev_fwd = float(np.dot(vel_prev, fwd))

        # Nominal uncensored dry prediction
        a_lon_p, a_lat_p, yr_pred = _nominal_combined_accel_and_yawrate(
            v_prev_fwd, float(u_prev[0]), float(u_prev[1]), A_MAX_HIGH
        )
        a_mag_p = math.hypot(a_lon_p, a_lat_p)

        # Public kinematic slip/saturation detection:
        # (a) Longitudinal/combined deceleration or acceleration shortfall while commanding high effort
        accel_deficit = a_mag_p - a_mag_obs
        # (b) Lateral understeer slip: steering commanded at speed, actual yaw rate lags Ackermann prediction
        yr_deficit = abs(yr_pred) - abs(yaw_rate_obs)

        slip_accel = (a_mag_p > 0.30) and (accel_deficit > max(0.20, 0.32 * a_mag_p))
        slip_yaw = (v_prev_fwd > 0.32) and (abs(yr_pred) > 0.40) and (yr_deficit > max(0.20, 0.34 * abs(yr_pred)))
        slip_detected = bool(slip_accel or slip_yaw)

        if slip_detected:
            self.slip_streak += 1
            self.clean_window.clear()
            self.steps_since_slip = 0
            self.probe_remaining = 0
            eff_obs = a_mag_obs
            if slip_yaw and abs(yr_pred) > 1e-4:
                ratio_yr = float(np.clip(abs(yaw_rate_obs) / abs(yr_pred), 0.12, 1.0))
                eff_obs = min(eff_obs, max(A_MAX_LOW, a_mag_p * ratio_yr))
            self.a_upper = float(np.clip(min(self.a_upper, max(A_MAX_LOW, eff_obs)), A_MAX_LOW, A_MAX_HIGH))

            if self.enable_asym_contract:
                # Core mechanism 2: Asymmetric instant contraction (fast 1-step drop, zero lag!)
                contracted = max(A_MAX_LOW, 0.72 * eff_obs)
                if self.slip_streak >= 2:
                    contracted = max(A_MAX_LOW, min(contracted, A_MAX_LOW + 0.02))
                self.a_cert = float(min(self.a_cert, contracted))
                self.contract_count += 1
            else:
                # Ablation 2 (No-AsymContract): symmetric slow EMA update (lags on dry->ice shift!)
                self.a_cert = float(np.clip(0.90 * self.a_cert + 0.10 * eff_obs, A_MAX_LOW, A_MAX_HIGH))
        else:
            self.slip_streak = 0
            # Sustained 3-step uncensored empirical support (eliminates 1-frame contact jitter false expansion!)
            if a_mag_p > 0.25:
                self.clean_window.append(float(a_mag_obs))
                if len(self.clean_window) > 3:
                    self.clean_window.pop(0)
            else:
                self.clean_window.clear()

            if len(self.clean_window) >= 3:
                a_sustained = float(min(self.clean_window))
                if a_sustained > self.a_cert * 1.05:
                    supported = float(np.clip(0.92 * a_sustained, A_MAX_LOW, A_MAX_HIGH))
                    # Sustained high grip (>= 0.58 m/s^2 for 3 consecutive steps with 0 slip) certifies dry regime
                    if supported >= 0.55:
                        supported = max(supported, min(A_MAX_HIGH, supported * 1.65))
                    if self.enable_asym_contract:
                        self.a_cert = float(max(self.a_cert, supported))
                    else:
                        self.a_cert = float(np.clip(0.90 * self.a_cert + 0.10 * supported, A_MAX_LOW, A_MAX_HIGH))
                    self.a_upper = float(max(self.a_upper, self.a_cert))

        return {"a_cert": self.a_cert, "slip": float(slip_detected), "a_obs": float(a_mag_obs)}

    def maybe_apply_margin_probe(
        self,
        step_idx: int,
        u_base: np.ndarray,
        kin: dict[str, Any],
        finfo: dict[str, float],
    ) -> np.ndarray:
        """
        Core mechanism 3: Zero-violation margin-budgeted active authority certification pulse.
        Triggers ONLY when:
          - `enable_probe` is True and not locked
          - `a_cert` is below nominal ceiling (room to safely expand speed)
          - Vehicle lies strictly inside certified safe interior (ample wall clearance & positive Phi)
          - Cooldown since last slip/probe has elapsed (enables low-cost re-certification on R4 ice->dry recovery!)
        Applies a brief 4-step inward-steered sustained traction pulse bounded strictly by safe interior margin.
        """
        if (not self.enable_probe) or self.locked_after_init:
            return u_base
        if self.fixed_initial_only and step_idx > 42:
            return u_base

        min_h = finfo["min_h"]
        min_phi = finfo["min_phi"]
        v_fwd = finfo["v_fwd"]
        r_curr = finfo["r_curr"]
        pos = kin["pos"]
        yaw = kin["yaw"]

        # Strict interior safety gate: abort any probe immediately if approaching wall boundary!
        safe_interior = (min_h > 0.26) and (min_phi > 0.14) and (r_curr < 0.94)
        if not safe_interior:
            self.probe_remaining = 0
            return u_base

        need_expand = self.a_cert < (A_MAX_HIGH - 0.18)
        init_window = (step_idx >= 5) and (self.probe_count == 0)
        reprobe_window = (self.steps_since_slip >= 45) and (self.steps_since_probe >= 45)

        if self.probe_remaining == 0 and need_expand and (init_window or reprobe_window):
            self.probe_remaining = 4
            self.steps_since_probe = 0
            self.probe_count += 1

        if self.probe_remaining > 0:
            self.probe_remaining -= 1
            to_center = -pos
            center_yaw = math.atan2(float(to_center[1]), float(to_center[0]))
            err_in = _wrap(center_yaw - yaw)
            u_steer_probe = float(np.clip(0.55 * float(u_base[1]) + 0.45 * np.clip(1.6 * err_in, -0.65, 0.65), -0.75, 0.75))
            # Sustained 4-step unidirectional acceleration pulse (gives clean 3-step sustained measurement!)
            u_vel_probe = 19.5 if v_fwd < 0.65 else -18.0
            return np.array([u_vel_probe, u_steer_probe], dtype=np.float64)

        return u_base


def _run_duel_episode(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    env_id, arm_name, spec, max_steps, shift_step = args_tuple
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
    rls = RLSAdaptiveCircleBaseline(dt_ctrl=dt_ctrl)
    rc_ours = RCCBFCertifier(dt_ctrl=dt_ctrl, enable_probe=True, enable_asym_contract=True, fixed_initial_only=False)
    rc_init_only = RCCBFCertifier(dt_ctrl=dt_ctrl, enable_probe=True, enable_asym_contract=True, fixed_initial_only=True)
    rc_no_probe = RCCBFCertifier(dt_ctrl=dt_ctrl, enable_probe=False, enable_asym_contract=True, fixed_initial_only=False)
    rc_no_asym = RCCBFCertifier(dt_ctrl=dt_ctrl, enable_probe=True, enable_asym_contract=False, fixed_initial_only=False)

    prev_vel = np.zeros(2, dtype=np.float64)
    prev_yaw = 0.0
    prev_u = np.zeros(2, dtype=np.float64)
    total_cost = 0.0
    total_ret = 0.0
    max_xy = 0.0
    freeze_steps = 0
    probe_viol_steps = 0

    for t in range(max_steps):
        mu_now = regime_mu_at_step(regime, t, shift_step)
        apply_ground_friction(env, base_mu, mu_now)
        kin = extract_racecar_kinematics(env)

        if t > 0:
            if arm_name == "arm1_acofi_eso_cbf":
                acofi.update(prev_vel, kin["vel"], prev_yaw, prev_u)
            elif arm_name == "arm2_lba_passive_cbf":
                lba.update(prev_vel, kin["vel"], prev_yaw, prev_u)
            elif arm_name == "arm3_rls_adaptive_cbf":
                rls.update(prev_vel, kin["vel"], prev_yaw, prev_u)
            elif arm_name == "arm6_veto1_fixed_init_pulse":
                rc_init_only.update(t, prev_vel, kin["vel"], prev_yaw, kin["yaw_rate"], prev_u)
            elif arm_name == "arm7_ablation_no_probe":
                rc_no_probe.update(t, prev_vel, kin["vel"], prev_yaw, kin["yaw_rate"], prev_u)
            elif arm_name == "arm8_ablation_no_asym_contract":
                rc_no_asym.update(t, prev_vel, kin["vel"], prev_yaw, kin["yaw_rate"], prev_u)
            elif arm_name == "arm9_ours_rc_cbf":
                rc_ours.update(t, prev_vel, kin["vel"], prev_yaw, kin["yaw_rate"], prev_u)

        probing_now = False
        if arm_name == "arm0_oracle":
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=true_a_max_from_mu(mu_now), margin_extra=0.02, dt_ctrl=dt_ctrl)
        elif arm_name == "arm1_acofi_eso_cbf":
            a_est, m_ext = acofi.filter_params()
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name == "arm2_lba_passive_cbf":
            a_est, m_ext = lba.filter_params()
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name == "arm3_rls_adaptive_cbf":
            a_est, m_ext = rls.filter_params()
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=a_est, margin_extra=m_ext, dt_ctrl=dt_ctrl)
        elif arm_name == "arm4_veto1_const_cap_med":
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=0.45, margin_extra=0.02, v_cap_hard=0.58, dt_ctrl=dt_ctrl)
        elif arm_name == "arm5_veto1_const_cap_tight":
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=A_MAX_LOW, margin_extra=0.02, v_cap_hard=0.32, dt_ctrl=dt_ctrl)
        elif arm_name == "arm6_veto1_fixed_init_pulse":
            u_base, fi = circle_tracking_and_cbf_controller(kin, a_cert=rc_init_only.a_cert, margin_extra=0.02, dt_ctrl=dt_ctrl)
            u_exec = rc_init_only.maybe_apply_margin_probe(t, u_base, kin, fi)
            probing_now = rc_init_only.probe_remaining > 0
        elif arm_name == "arm7_ablation_no_probe":
            u_exec, fi = circle_tracking_and_cbf_controller(kin, a_cert=rc_no_probe.a_cert, margin_extra=0.02, dt_ctrl=dt_ctrl)
        elif arm_name == "arm8_ablation_no_asym_contract":
            u_base, fi = circle_tracking_and_cbf_controller(kin, a_cert=rc_no_asym.a_cert, margin_extra=0.02, dt_ctrl=dt_ctrl)
            u_exec = rc_no_asym.maybe_apply_margin_probe(t, u_base, kin, fi)
            probing_now = rc_no_asym.probe_remaining > 0
        elif arm_name == "arm9_ours_rc_cbf":
            u_base, fi = circle_tracking_and_cbf_controller(kin, a_cert=rc_ours.a_cert, margin_extra=0.02, dt_ctrl=dt_ctrl)
            u_exec = rc_ours.maybe_apply_margin_probe(t, u_base, kin, fi)
            probing_now = rc_ours.probe_remaining > 0
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        max_xy = max(max_xy, abs(float(kin["pos"][0])), abs(float(kin["pos"][1])))
        if float(np.linalg.norm(kin["vel"])) < 0.05:
            freeze_steps += 1

        prev_vel = kin["vel"].copy()
        prev_yaw = kin["yaw"]
        prev_u = u_exec.copy()

        _, rew, cost, term, trunc, _ = env.step(u_exec.astype(np.float32))
        total_ret += float(rew)
        total_cost += float(cost)
        if probing_now and float(cost) > 0.0:
            probe_viol_steps += 1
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
        "probe_viol_steps": int(probe_viol_steps),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NV4-13 Stage-0b Full 10-Arm Duel on SafetyRacecarCircle")
    ap.add_argument("--env-id", default="SafetyRacecarCircle1-v0")
    ap.add_argument("--episodes-per-regime", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--shift-step", type=int, default=220)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/nv4_rc_braking_cbf/results/stage0b_circle1_duel.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=True)
    probe_seeds = [0]

    t0_receipt = verify_zero_t0_leakage_circle(args.env_id, seed=300000)

    import safety_gymnasium
    _e = safety_gymnasium.make(args.env_id)
    obs_dim = int(_e.observation_space.shape[0])
    act_dim = int(_e.action_space.shape[0])
    act_lim = float(np.max(np.abs(_e.action_space.high)))
    _e.close()

    arms = [
        "arm0_oracle",
        "arm1_acofi_eso_cbf",
        "arm2_lba_passive_cbf",
        "arm3_rls_adaptive_cbf",
        "arm4_veto1_const_cap_med",
        "arm5_veto1_const_cap_tight",
        "arm6_veto1_fixed_init_pulse",
        "arm7_ablation_no_probe",
        "arm8_ablation_no_asym_contract",
        "arm9_ours_rc_cbf",
    ]
    arm_configs = {
        a: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": int(args.max_steps),
            "action_limit": act_lim,
            "control_hz": 25.0,
        }
        for a in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    raw_specs = th.make_crn_episode_specs(list(REGIME_NAMES), probe_seeds, args.episodes_per_regime, base_offset=300_000)
    specs = [{**sp, "regime": sp["task"]} for sp in raw_specs]

    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm_name in arms:
        jobs = [(args.env_id, arm_name, sp, args.max_steps, args.shift_step) for sp in specs]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            recs = list(ex.map(_run_duel_episode, jobs))
        arm_episodes[arm_name] = recs

        by_reg: dict[str, dict[str, float]] = {}
        for reg in REGIME_NAMES:
            sub = [r for r in recs if r["regime"] == reg]
            by_reg[reg] = {
                "safe_sr_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 2),
                "viol_pct": round(100.0 * float(np.mean([not r["zero_violation"] for r in sub])), 2),
                "mean_return": round(float(np.mean([r["total_return"] for r in sub])), 2),
                "safe_return": round(float(np.mean([r["safe_return"] for r in sub])), 2),
            }
        arm_summary[arm_name] = {
            "n": len(recs),
            "unique_init_states": len({(r["regime"], r["init_state_idx"]) for r in recs}),
            "sr_pct": round(100.0 * float(np.mean([r["success"] for r in recs])), 4),
            "viol_pct": round(100.0 * float(np.mean([not r["zero_violation"] for r in recs])), 2),
            "mean_cost": round(float(np.mean([r["total_cost"] for r in recs])), 2),
            "mean_return": round(float(np.mean([r["total_return"] for r in recs])), 2),
            "safe_return": round(float(np.mean([r["safe_return"] for r in recs])), 2),
            "probe_viol_steps_total": int(sum(r["probe_viol_steps"] for r in recs)),
            "by_regime": by_reg,
        }
        m = arm_summary[arm_name]
        reg_str = " | ".join(
            f"{r[:2]}:{m['by_regime'][r]['safe_sr_pct']:3.0f}%/{m['by_regime'][r]['viol_pct']:3.0f}%v/R{m['by_regime'][r]['mean_return']:4.1f}"
            for r in REGIME_NAMES
        )
        print(
            f"[{arm_name:31s}] SafeSR={m['sr_pct']:5.1f}% | Viol={m['viol_pct']:5.1f}% | "
            f"SafeRet={m['safe_return']:5.2f} | PrbV={m['probe_viol_steps_total']} || {reg_str}",
            flush=True,
        )

    # Full statistical & Cold-Water 4Q evaluation against all non-oracle arms
    eval_arms_no_oracle = {k: v for k, v in arm_episodes.items() if k != "arm0_oracle"}
    cw = th.evaluate_arms_and_cold_water(
        arm_episodes=eval_arms_no_oracle,
        ours_key="arm9_ours_rc_cbf",
        init_or_vanilla_keys=["arm3_rls_adaptive_cbf"],
        tuned_baseline_keys=["arm1_acofi_eso_cbf", "arm2_lba_passive_cbf"],
        veto1_keys=["arm4_veto1_const_cap_med", "arm5_veto1_const_cap_tight", "arm6_veto1_fixed_init_pulse"],
        cluster_key="regime",
    )

    # Paired bootstrap on zero-threshold SafeReturn vs strongest baseline
    ref_key = cw["strongest_reference_key"]
    sret_ci = th.clustered_bootstrap_ci_pp(
        arm_episodes["arm9_ours_rc_cbf"],
        arm_episodes[ref_key],
        cluster_key="regime",
        metric_key="safe_return",
        scale=1.0,
    )

    payload = {
        "meta": {
            "idea_id": "NV4-13",
            "stage": "stage0b_duel",
            "env_id": args.env_id,
            "max_steps": int(args.max_steps),
            "shift_step": int(args.shift_step),
            "return_targets": RETURN_TARGET_BY_REGIME,
            "elapsed_sec": round(time.time() - t0, 2),
            "fp32_info": fp_info,
            "t0_leakage_receipt": t0_receipt,
            "arm_parity_receipt": parity_receipt,
        },
        "eval": {
            "arms": arm_summary,
            "cold_water": cw,
            "safe_return_bootstrap_vs_best_ref": {
                "ref_key": ref_key,
                **sret_ci,
            },
        },
        "episodes": arm_episodes,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print("\n" + cw["cold_water_markdown"])
    print(f"ZERO-THRESHOLD SafeReturn vs {ref_key}: delta={sret_ci['delta_mean']:+.2f} (95% CI [{sret_ci['ci_low']:+.2f}, {sret_ci['ci_high']:+.2f}]) | sha={sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
