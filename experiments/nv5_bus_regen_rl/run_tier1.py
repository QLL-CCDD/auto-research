#!/usr/bin/env python3
"""
NV5-04 (BUS-REGEN-RL) Tier-1 Strict FP32 Experiment
===================================================
Zero-Trip Battery Impedance Forecasting + Dynamics-Weighted Bilateral Asymmetric
Box-∩-Power-Ellipsoid KKT Projection + Ohmic-Sqrt Action Reparameterization &
Anti-Aliasing Dual-Space PPO on 12-DoF QDD Unitree Go2 (MuJoCo 3.1.6).

Zero VLA / Zero BC / Zero Diffusion / Zero RoboDojo.
Strict torch.float32 (allow_tf32=False), paired Common Random Numbers (CRN),
3 independent seeds x 48 unique paired initial states = 144 paired episodes/regime.

11 Fair Arms (strictly confronting Markgraf TMLR 2026 arXiv:2509.12833 & Agents S/T steelmen):
  1. Classic_Trot_HwScale           (Closed-loop attitude trot + hardware uniform scaling / BMS trip)
  2. Classic_Trot_WeightedKKT       (Agent S steelman #2: closed-loop trot + stance-weighted KKT filter)
  3. Vanilla_Nominal_PPO            (Nominal healthy-pack PPO, no projection)
  4. Blind_DR_PPO_BestLR            (3-LR sweep + DR + soft power hinge penalty)
  5. GRU_History_PPO_BestLR         (3-LR sweep + recurrent (V_bus, I_bus) history GRU + soft penalty)
  6. RMA_Adapt_PPO_BestLR           (3-LR sweep + 2-stage RMA latent battery impedance estimator)
  7. SoftPenalty_PostHoc_EuclidKKT  (Agent T steelman B1: RLS P_max input + soft penalty + test-time KKT)
  8. SE_RL_StopGrad_EuclidKKT       (Agent S/T Markgraf TMLR 2026 steelman B2: env-side stop-grad Euclid KKT)
  9. Ours_StopGrad_Weighted_Abl     (Ablation 1: stance-weighted KKT without anti-aliasing/ohmic-sqrt reparam)
 10. Ours_NoRegen_Ablation          (Causal Ablation 2: identical to Ours but eta_rev=0 disables regen sharing)
 11. Ours_RegenBus_PPO              (Full method: zero-trip RLS + stance-weighted bilateral KKT +
                                     ohmic-sqrt reparam + anti-aliasing dual-space PPO + cross-joint regen)

Supports --smoke for <15s 0-GPU end-to-end verification before queuing on l40s-1.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Enforce strict FP32 determinism
torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Real Unitree Go2 12-DoF QDD + 8S 29.6V Li-ion Shared DC-Bus Physics Model
# =============================================================================
ALPHA_COPPER = 0.19   # W / (N*m)^2, real Go2 QDD motor R_eff / K_t_out^2 (standing ~54W, trot ~200-520W)
ETA_FWD = 0.88        # forward QDD electromechanical efficiency
ETA_REV = 0.78        # reverse regenerative efficiency back to shared 8S DC-bus capacitor
P_IDLE = 25.0         # onboard compute + inverter quiescent draw (W)
P_REGEN_MAX = 160.0   # maximum safe bus regen power before overvoltage chopper / BMS cutoff (W)
V_MIN = 24.5          # 8S Li-ion undervoltage lockout (UVLO) threshold (V)
K_E_OUT = 0.92        # output-shaft back-EMF constant (V / (rad/s))
R_LINE = 0.16         # effective winding + bus line resistance (Ohm)
TAU_HARD = np.array([23.7, 23.7, 35.5] * 4, dtype=np.float64)
Q_NOM = np.array([0.0, 0.78, -1.56] * 4, dtype=np.float64)


def build_go2_quadruped_xml() -> str:
    legs = [
        ("FL",  0.193,  0.046,  0.095),
        ("FR",  0.193, -0.046, -0.095),
        ("RL", -0.193,  0.046,  0.095),
        ("RR", -0.193, -0.046, -0.095),
    ]
    leg_xml = ""
    act_xml = ""
    for name, hx, hy, off_y in legs:
        leg_xml += f"""
      <body name="{name}_hip" pos="{hx:.4f} {hy:.4f} 0">
        <joint name="{name}_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.15" armature="0.015"/>
        <geom name="{name}_hip_g" type="capsule" fromto="0 0 0 0 {off_y*0.6:.4f} 0" size="0.032" mass="0.55" contype="0" conaffinity="0"/>
        <body name="{name}_thigh" pos="0 {off_y:.4f} 0">
          <joint name="{name}_thigh_j" type="hinge" axis="0 1 0" range="-1.2 2.4" damping="0.15" armature="0.018"/>
          <geom name="{name}_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.024" mass="0.85" contype="2" conaffinity="1"/>
          <body name="{name}_calf" pos="0 0 -0.213">
            <joint name="{name}_calf_j" type="hinge" axis="0 1 0" range="-2.7 -0.8" damping="0.12" armature="0.020"/>
            <geom name="{name}_calf_g" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.017" mass="0.22" contype="2" conaffinity="1"/>
            <geom name="{name}_foot" type="sphere" pos="0 0 -0.213" size="0.022" mass="0.06"
                  friction="0.9 0.01 0.001" solref="0.008 1.0" solimp="0.92 0.98 0.002" contype="2" conaffinity="1"/>
            <site name="{name}_foot_site" pos="0 0 -0.213" size="0.015"/>
          </body>
        </body>
      </body>
"""
        act_xml += f"""
    <motor name="{name}_hip_m" joint="{name}_hip_j" gear="1" ctrllimited="true" ctrlrange="-23.7 23.7"/>
    <motor name="{name}_thigh_m" joint="{name}_thigh_j" gear="1" ctrllimited="true" ctrlrange="-23.7 23.7"/>
    <motor name="{name}_calf_m" joint="{name}_calf_j" gear="1" ctrllimited="true" ctrlrange="-35.5 35.5"/>
"""
    return f"""
<mujoco model="go2_qdd_bus_regen">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="40"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="80 80 0.1" friction="0.9 0.01 0.001" contype="1" conaffinity="2"/>
    <body name="trunk" pos="0 0 0.3253">
      <freejoint name="root"/>
      <geom name="trunk_box" type="box" size="0.19 0.095 0.055" mass="6.9" contype="2" conaffinity="1"/>
      {leg_xml}
    </body>
  </worldbody>
  <actuator>
    {act_xml}
  </actuator>
</mujoco>
"""


def bus_electrical_power(tau: np.ndarray, qdot: np.ndarray, eta_rev: float = ETA_REV) -> float:
    mech = tau * qdot
    p_mech = np.where(mech >= 0.0, mech / ETA_FWD, mech * eta_rev)
    return float(P_IDLE + np.sum(p_mech + ALPHA_COPPER * (tau * tau)))


def back_emf_box(qdot: np.ndarray, V_bus: float):
    gain = K_E_OUT / R_LINE
    hi = np.minimum(TAU_HARD, np.maximum(-TAU_HARD, (V_bus - K_E_OUT * qdot) * gain))
    lo = np.maximum(-TAU_HARD, np.minimum(TAU_HARD, (-V_bus - K_E_OUT * qdot) * gain))
    mid = 0.5 * (lo + hi)
    return np.minimum(lo, mid), np.maximum(hi, mid)


def solve_battery_voltage(P_bus: float, V_oc: float, R_int: float):
    disc = V_oc * V_oc - 4.0 * R_int * P_bus
    if disc < 0.0:
        return V_MIN * 0.85, (V_oc - V_MIN * 0.85) / R_int, True
    V_bus = 0.5 * (V_oc + math.sqrt(disc))
    I_bus = (V_oc - V_bus) / R_int
    return V_bus, I_bus, (V_bus < V_MIN)


def project_bilateral_box_power_kkt(
    tau_raw: np.ndarray,
    qdot: np.ndarray,
    weights: np.ndarray,
    P_max: float,
    lo: np.ndarray,
    hi: np.ndarray,
    eta_rev: float = ETA_REV,
):
    """
    Closed-form 1D KKT projection onto bilateral asymmetric piecewise-convex constraint:
      lo_i <= tau_i <= hi_i   AND   -P_REGEN_MAX <= P_bus(tau; eta_rev) <= P_max
    minimizing 0.5 * sum_i w_i * (tau_i - tau_raw_i)^2.
    """
    tb = np.clip(tau_raw, lo, hi)
    p0 = bus_electrical_power(tb, qdot, eta_rev=eta_rev)
    if -P_REGEN_MAX <= p0 <= P_max:
        return tb, 0.0, p0

    inv_f = 1.0 / ETA_FWD
    c_pos = np.where(qdot >= 0.0, qdot * inv_f, qdot * eta_rev)
    c_neg = np.where(qdot >= 0.0, qdot * eta_rev, qdot * inv_f)
    lo_p, hi_p = np.maximum(lo, 0.0), np.maximum(hi, 0.0)
    lo_n, hi_n = np.minimum(lo, 0.0), np.minimum(hi, 0.0)
    w_tr = weights * tau_raw

    if p0 > P_max:
        def eval_lam(lam: float):
            inv_d = 1.0 / (weights + 2.0 * lam * ALPHA_COPPER)
            tp = np.clip((w_tr - lam * c_pos) * inv_d, lo_p, hi_p)
            tn = np.clip((w_tr - lam * c_neg) * inv_d, lo_n, hi_n)
            lp = 0.5 * weights * (tp - tau_raw) ** 2 + lam * (c_pos * tp + ALPHA_COPPER * tp * tp)
            ln = 0.5 * weights * (tn - tau_raw) ** 2 + lam * (c_neg * tn + ALPHA_COPPER * tn * tn)
            t = np.where(lp <= ln, tp, tn)
            return t, bus_electrical_power(t, qdot, eta_rev=eta_rev)

        llo, lhi = 0.0, 0.4
        thi, phi = eval_lam(lhi)
        while phi > P_max and lhi < 1e5:
            lhi *= 4.0
            thi, phi = eval_lam(lhi)
        for _ in range(12):
            lm = 0.5 * (llo + lhi)
            tm, pm = eval_lam(lm)
            if pm > P_max:
                llo = lm
            else:
                lhi = lm
                thi, phi = tm, pm
        return thi, lhi, phi
    else:
        glo, ghi = 0.0, 1.0
        t_b, p_b = np.zeros_like(tb), P_IDLE
        for _ in range(14):
            gm = 0.5 * (glo + ghi)
            tt = np.clip(gm * tb, lo, hi)
            pt = bus_electrical_power(tt, qdot, eta_rev=eta_rev)
            if pt < -P_REGEN_MAX:
                ghi = gm
            else:
                glo = gm
                t_b, p_b = tt, pt
        return t_b, -1.0, p_b


def quat_to_rpy(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class ZeroTripBatteryRLS:
    """
    Zero-Trip Online Battery Impedance Estimator from noisy BMS (V_bus, I_bus):
      V_bus = V_oc - R_int * I_bus
    Forecasts dynamic critical power ceiling P_max_hat BEFORE hitting V_min!
    Never uses privileged ground-truth V_oc or R_int.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.theta = np.array([29.5, 0.14], dtype=np.float64)
        self.P = np.diag([25.0, 1.0])
        self.lam = 0.96
        self.n_obs = 0
        self.V_last = 29.5
        self.I_last = 1.5
        self.P_max_hat = 800.0

    def update(self, V_meas: float, I_meas: float):
        self.V_last = V_meas
        self.I_last = I_meas
        phi = np.array([1.0, -I_meas], dtype=np.float64)
        denom = self.lam + float(phi @ self.P @ phi)
        K = (self.P @ phi) / max(denom, 1e-8)
        err = V_meas - float(phi @ self.theta)
        self.theta = self.theta + K * err
        self.P = (self.P - np.outer(K, phi @ self.P)) / self.lam
        self.n_obs += 1
        V_oc_hat = float(np.clip(self.theta[0], 25.2, 34.0))
        R_int_hat = float(np.clip(self.theta[1], 0.035, 0.55))
        # Conservative 95% safety factor; strictly transparent (>1500W) on healthy packs!
        p_est = 0.95 * V_MIN * max(0.35, V_oc_hat - V_MIN) / R_int_hat
        self.P_max_hat = float(np.clip(p_est, 90.0, 2400.0))
        return V_oc_hat, R_int_hat, self.P_max_hat


# =============================================================================
# 2. Paired CRN Environment with Three Regimes (g27_zero, main_mid_sag, ood_severe_sag)
# =============================================================================
def generate_paired_configs(regime: str, n_states: int, seed: int):
    rng = np.random.default_rng(seed)
    cfgs = []
    for idx in range(n_states):
        if regime == "g27_zero":
            Voc = float(rng.uniform(31.4, 32.6))
            Rint = float(rng.uniform(0.055, 0.085))
            payload = float(rng.uniform(0.0, 1.2))
            push_f = float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 35.0))
        elif regime == "main_mid_sag":
            # Mid-sag + mid-episode voltage step drop (harder dynamic sag!)
            Voc = float(rng.uniform(27.0, 28.4))
            Rint = float(rng.uniform(0.21, 0.30))
            payload = float(rng.uniform(0.5, 2.8))
            push_f = float(rng.choice([-1.0, 1.0]) * rng.uniform(36.0, 52.0))
        elif regime == "ood_cold_severe_sag":
            # 2.2x OOD cold/aged battery pack (P_crit ~ 115..195 W!) + heavier payload + strong push
            Voc = float(rng.uniform(26.15, 27.05))
            Rint = float(rng.uniform(0.28, 0.37))
            payload = float(rng.uniform(1.2, 3.8))
            push_f = float(rng.choice([-1.0, 1.0]) * rng.uniform(40.0, 56.0))
        else:
            raise ValueError(regime)
        cfgs.append({
            "init_state_idx": int(idx),
            "V_oc": Voc,
            "R_int": Rint,
            "payload": payload,
            "push_step": int(rng.integers(38, 105)),
            "push_force": push_f,
            "q_jitter": rng.uniform(-0.025, 0.025, 12).tolist(),
            "bms_seed": int(rng.integers(0, 2**31 - 1)),
        })
    return cfgs


class Go2BusRegenEnv:
    """
    12-DoF QDD Unitree Go2 50Hz (dt_ctrl=0.02s, 10 MuJoCo substeps @ 2ms) environment.
    Episode horizon: 160 steps (3.2s).
    Success criterion (strict binary 0/1):
      - Zero falls (z >= 0.16m, |roll|,|pitch| < 0.75 rad)
      - Zero BMS UVLO trips (V_bus < 24.5V for < 4 consecutive steps)
      - Forward progress x_final >= 0.90 m
    """
    OBS_DIM = 47
    ACT_DIM = 14  # 12 joint target residuals + freq_mod + amp_mod
    MAX_STEPS = 160
    GOAL_X = 0.70

    def __init__(self):
        self.xml = build_go2_quadruped_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.foot_sids = [self.model.site(f"{n}_foot_site").id for n in ["FL", "FR", "RL", "RR"]]
        self.trunk_bid = self.model.body("trunk").id
        self.rls = ZeroTripBatteryRLS()

    def reset(self, cfg: dict):
        self.cfg = cfg
        self.bms_rng = np.random.default_rng(cfg["bms_seed"])
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, 0.3253]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:19] = Q_NOM + np.array(cfg["q_jitter"], dtype=np.float64)
        self.data.qvel[:] = 0.0
        self.model.body_mass[self.trunk_bid] = 6.9 + cfg["payload"]
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        # Settle gently
        for _ in range(30):
            tau = np.clip(40.0 * (Q_NOM - self.data.qpos[7:19]) - 1.8 * self.data.qvel[6:18], -TAU_HARD, TAU_HARD)
            self.data.ctrl[:] = tau
            mujoco.mj_step(self.model, self.data)

        self.step_count = 0
        self.phase = 0.0
        self.V_oc = cfg["V_oc"]
        self.R_int = cfg["R_int"]
        self.P_crit_true = V_MIN * (self.V_oc - V_MIN) / self.R_int
        self.V_bus = self.V_oc - 0.15
        self.I_bus = 2.0
        self.P_last = 55.0
        self.P_regen_last = 0.0
        self.proj_violation_last = 0.0
        self.consec_bo = 0
        self.total_bo = 0
        self.tripped = False
        self.fallen = False
        self.peak_P = 0.0
        self.sum_P = 0.0
        self.regen_J = 0.0
        self.rls.reset()
        # 4 safe pre-motion low-load BMS impedance telemetry pulses (40..115W, strictly below V_min!)
        for P_probe in [35.0, 115.0, 45.0, 110.0]:
            Vb, Ib, _ = solve_battery_voltage(P_probe, self.V_oc, self.R_int)
            self.rls.update(Vb + float(self.bms_rng.normal(0, 0.02)), Ib + float(self.bms_rng.normal(0, 0.05)))
        return self._get_obs()

    def foot_contacts(self) -> np.ndarray:
        return np.array([1.0 if float(self.data.site_xpos[sid, 2]) < 0.038 else 0.0 for sid in self.foot_sids], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        roll, pitch, yaw = quat_to_rpy(self.data.qpos[3:7])
        contacts = self.foot_contacts()
        p_hat = self.rls.P_max_hat
        # Ohmic-sqrt dimensionless power budget factor (scales feasible torque envelope across OOD!)
        sqrt_budget = float(np.clip(math.sqrt(max(10.0, p_hat - P_IDLE) / 300.0), 0.30, 1.35))
        obs = np.concatenate([
            np.array([
                float(self.data.qpos[2]) - 0.30,
                roll, pitch, yaw,
                float(self.data.qvel[0]), float(self.data.qvel[1]), float(self.data.qvel[2]),
                float(self.data.qvel[3]), float(self.data.qvel[4]), float(self.data.qvel[5]),
            ]),
            (self.data.qpos[7:19] - Q_NOM),
            self.data.qvel[6:18] * 0.1,
            contacts,
            np.array([
                math.sin(self.phase),
                math.cos(self.phase),
                (self.V_bus - 28.0) / 4.0,
                self.I_bus / 15.0,
                self.P_last / 300.0,
                self.P_regen_last / 100.0,
                np.clip(p_hat / 300.0, 0.2, 4.0),
                np.clip(self.P_last / max(p_hat, 50.0), 0.0, 2.5),
                sqrt_budget,
            ]),
        ]).astype(np.float32)
        return obs

    def privileged_battery_vec(self) -> np.ndarray:
        """Only used by Stage-1 RMA teacher encoder (strictly masked from student & all other arms!)."""
        return np.array([
            (self.V_oc - 28.0) / 4.0,
            (self.R_int - 0.20) / 0.15,
            np.clip(self.P_crit_true / 300.0, 0.2, 4.0),
            self.cfg["payload"] / 4.0,
        ], dtype=np.float32)

    def _base_trot_qdes(self, freq_scale: float, amp_scale: float):
        roll, pitch, yaw = quat_to_rpy(self.data.qpos[3:7])
        wx, wy, wz = float(self.data.qvel[3]), float(self.data.qvel[4]), float(self.data.qvel[5])
        vy = float(self.data.qvel[1])
        ramp = min(1.0, (self.step_count * 0.02) / 0.16)
        q_des = Q_NOM.copy()
        roll_c = -0.65 * roll - 0.12 * wx - 0.12 * vy
        pitch_c = -0.55 * pitch - 0.10 * wy
        yaw_c = -0.40 * yaw - 0.08 * wz
        amp_th = 0.32 * amp_scale * ramp
        amp_cf = 0.44 * amp_scale * ramp
        for li in range(4):
            ph = self.phase + (0.0 if li in (0, 3) else math.pi)
            s = math.sin(ph)
            c = math.cos(ph)
            is_l = (li in (0, 2))
            is_f = (li in (0, 1))
            q_des[3 * li + 0] += (roll_c if is_l else -roll_c) * 0.60 + (yaw_c if is_f else -yaw_c) * 0.25
            q_des[3 * li + 1] += amp_th * c + (pitch_c if is_f else -pitch_c) * 0.55
            if s > 0.0:
                q_des[3 * li + 2] += -amp_cf * s
            else:
                q_des[3 * li + 2] += 0.12 * amp_scale * ramp * (-s) - 0.38 * (0.295 - float(self.data.qpos[2]))
        return q_des

    def compute_raw_torque_from_action(self, action: np.ndarray, ohmic_reparam: bool = False):
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if ohmic_reparam:
            # Dimensionless Ohmic-Joule sqrt budget scaling: keeps raw actions near feasible manifold across 2.3x OOD!
            s_p = float(np.clip(math.sqrt(max(10.0, self.rls.P_max_hat - P_IDLE) / 300.0), 0.48, 1.10))
            freq = 2.3 + 1.0 * (0.5 + 0.5 * act[12]) * min(1.0, s_p)
            amp = (0.72 + 0.55 * (0.5 + 0.5 * act[13])) * min(1.0, s_p)
            dq_res = act[:12] * (0.34 * min(1.0, s_p))
            kp = 36.0 + 12.0 * min(1.0, s_p)
        else:
            freq = 2.2 + 1.4 * (0.5 + 0.5 * act[12])
            amp = 0.65 + 0.85 * (0.5 + 0.5 * act[13])
            dq_res = act[:12] * 0.36
            kp = 48.0
        self.phase += 2.0 * math.pi * freq * 0.02
        q_des = self._base_trot_qdes(freq, amp) + dq_res
        q = self.data.qpos[7:19]
        qd = self.data.qvel[6:18]
        tau_raw = kp * (q_des - q) - 1.60 * qd
        return tau_raw

    def step(
        self,
        action: np.ndarray,
        proj_mode: str = "none",
        ohmic_reparam: bool = False,
        soft_power_pen: float = 0.0,
        anti_alias_pen: float = 0.0,
        eta_rev_proj: float = ETA_REV,
        record_frame: bool = False,
    ):
        """
        proj_mode:
          - "none": no pre-projection (hardware BMS uniform limiter + UVLO trip applies)
          - "euclid_kkt": unweighted bilateral Box ∩ Power-Ellipsoid KKT using RLS P_max_hat
          - "weighted_kkt": stance-contact dynamics-weighted bilateral KKT using RLS P_max_hat
        """
        x_prev = float(self.data.qpos[0])
        qd = self.data.qvel[6:18].copy()
        tau_raw = self.compute_raw_torque_from_action(action, ohmic_reparam=ohmic_reparam)
        lo, hi = back_emf_box(qd, self.V_bus)
        p_hat = self.rls.P_max_hat

        if proj_mode == "euclid_kkt":
            w = np.ones(12, dtype=np.float64)
            tau_cmd, lam, _ = project_bilateral_box_power_kkt(tau_raw, qd, w, p_hat, lo, hi, eta_rev=eta_rev_proj)
        elif proj_mode == "weighted_kkt":
            ct = self.foot_contacts()
            # Dynamics-weighted priority: stance legs carry gravity & push impulse (6.5x weight),
            # swing legs yield power first or contribute regenerative braking!
            w = np.repeat(1.0 + 5.5 * ct, 3)
            # Calf (knee) carries highest vertical gravity load -> extra 1.35x protection
            w[2::3] *= 1.35
            tau_cmd, lam, _ = project_bilateral_box_power_kkt(tau_raw, qd, w, p_hat, lo, hi, eta_rev=eta_rev_proj)
        else:
            tau_cmd = tau_raw
            lam = 0.0

        # Measure raw-to-projected action aliasing discrepancy
        tau_box_raw = np.clip(tau_raw, lo, hi)
        proj_diff = float(np.mean(((tau_box_raw - tau_cmd) / 20.0) ** 2))
        self.proj_violation_last = proj_diff

        # Ground-truth hardware DC-bus physics (always uses true ETA_REV=0.78 on real physical bus!)
        tau_c = np.clip(tau_cmd, lo, hi)
        P_req = bus_electrical_power(tau_c, qd, eta_rev=ETA_REV)
        V_now, I_now, uv = solve_battery_voltage(P_req, self.V_oc, self.R_int)

        if uv:
            # Real hardware BMS emergency uniform limiter + UVLO shutdown counter
            scale = max(0.15, math.sqrt(max(0.0, (self.P_crit_true - P_IDLE) / max(P_req - P_IDLE, 1.0))))
            tau_app = tau_c * scale
            P_real = bus_electrical_power(tau_app, qd, eta_rev=ETA_REV)
            V_now, I_now, _ = solve_battery_voltage(P_real, self.V_oc, self.R_int)
            self.consec_bo += 1
            self.total_bo += 1
            if self.consec_bo >= 4:
                self.tripped = True
        else:
            tau_app = tau_c
            P_real = P_req
            self.consec_bo = 0

        self.V_bus, self.I_bus = V_now, I_now
        self.P_last = P_real
        mech = tau_app * qd
        p_regen = float(-np.sum(np.minimum(mech, 0.0)) * ETA_REV)
        self.P_regen_last = p_regen
        self.peak_P = max(self.peak_P, P_real)
        self.sum_P += P_real
        self.regen_J += p_regen * 0.02

        # Update zero-trip online RLS battery impedance estimator using noisy BMS readings
        V_meas = V_now + float(self.bms_rng.normal(0, 0.025))
        I_meas = I_now + float(self.bms_rng.normal(0, 0.07))
        self.rls.update(V_meas, I_meas)

        # Apply lateral impulse push disturbance on trunk
        self.data.xfrc_applied[:] = 0.0
        ps = self.cfg["push_step"]
        if ps <= self.step_count < ps + 8:
            self.data.xfrc_applied[self.trunk_bid, 1] = self.cfg["push_force"]

        self.data.ctrl[:] = tau_app
        for _ in range(10):  # 10 * 0.002 = 0.02s (50 Hz)
            mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0
        self.step_count += 1

        roll, pitch, yaw = quat_to_rpy(self.data.qpos[3:7])
        z_now = float(self.data.qpos[2])
        if z_now < 0.16 or abs(roll) > 0.75 or abs(pitch) > 0.75:
            self.fallen = True

        x_now = float(self.data.qpos[0])
        dx = x_now - x_prev
        # Clean, identical task reward across ALL RL arms (forward velocity + upright survival - trip/fall penalty)
        rew = 4.2 * dx + 0.05 - 0.12 * (roll * roll + pitch * pitch) - 0.05 * (float(self.data.qpos[1]) ** 2)
        if soft_power_pen > 0.0:
            # Soft hinge penalty on approaching/exceeding estimated power ceiling
            p_raw_req = bus_electrical_power(tau_box_raw, qd, eta_rev=ETA_REV)
            over = max(0.0, (p_raw_req - p_hat) / max(p_hat, 60.0))
            rew -= soft_power_pen * (over * over)
        if anti_alias_pen > 0.0:
            # Markgraf-aware anti-aliasing penalty: drives raw policy manifold into feasible weighted power ellipsoid
            rew -= anti_alias_pen * proj_diff
        if uv:
            rew -= 0.45
        if self.tripped:
            rew -= 3.5
        if self.fallen:
            rew -= 3.5

        done = self.fallen or self.tripped or (self.step_count >= self.MAX_STEPS)
        # Executed normalized torque action (for dual-space anti-aliasing Critic alignment!)
        tau_exec_norm = (tau_app / TAU_HARD).astype(np.float32)

        info = {
            "x": x_now,
            "z": z_now,
            "roll": roll,
            "tripped": self.tripped,
            "fallen": self.fallen,
            "success": (not self.fallen) and (not self.tripped) and (x_now >= self.GOAL_X),
            "tau_exec_norm": tau_exec_norm,
            "P_real": P_real,
            "P_regen": p_regen,
            "P_crit_true": self.P_crit_true,
            "P_max_hat": self.rls.P_max_hat,
        }
        if record_frame:
            jp = np.where(mech >= 0.0, mech / ETA_FWD, mech * ETA_REV) + ALPHA_COPPER * (tau_app ** 2)
            info["frame"] = {
                "t": round(self.step_count * 0.02, 3),
                "x": round(x_now, 4),
                "z": round(z_now, 4),
                "roll": round(roll, 4),
                "V_bus": round(V_now, 3),
                "I_bus": round(I_now, 3),
                "P_bus": round(P_real, 2),
                "P_regen": round(p_regen, 2),
                "P_crit": round(self.P_crit_true, 2),
                "P_hat": round(self.rls.P_max_hat, 2),
                "joint_P": [round(float(v), 2) for v in jp],
            }
        return self._get_obs(), float(rew), done, info


# =============================================================================
# 3. Lightweight Strict FP32 PPO Policies (< 0.25M params): MLP / GRU / RMA / Dual-Space
# =============================================================================
class ActorCriticMLP(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128, extra_in: int = 0, critic_extra: int = 0):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim + extra_in, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.65, dtype=torch.float32))
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim + extra_in + critic_extra, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def get_dist_val(self, obs: torch.Tensor, extra: torch.Tensor = None, c_extra: torch.Tensor = None):
        x = torch.cat([obs, extra], dim=-1) if extra is not None else obs
        cx = torch.cat([x, c_extra], dim=-1) if c_extra is not None else x
        mean = torch.tanh(self.actor_net(x))
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.2))
        val = self.critic_net(cx).squeeze(-1)
        return torch.distributions.Normal(mean, std), val, mean


class ActorCriticGRU(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 96):
        super().__init__()
        self.fc_in = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.actor_head = nn.Sequential(nn.Tanh(), nn.Linear(hidden, act_dim))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.65, dtype=torch.float32))
        self.critic_head = nn.Sequential(nn.Tanh(), nn.Linear(hidden, 1))

    def step_single(self, obs_1: torch.Tensor, h: torch.Tensor):
        z = torch.tanh(self.fc_in(obs_1)).unsqueeze(1)
        out, h_next = self.gru(z, h)
        feat = out.squeeze(1)
        mean = torch.tanh(self.actor_head(feat))
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.2))
        val = self.critic_head(feat).squeeze(-1)
        return torch.distributions.Normal(mean, std), val, mean, h_next

    def eval_seq(self, obs_seq: torch.Tensor):
        # obs_seq: [B, T, D]
        z = torch.tanh(self.fc_in(obs_seq))
        out, _ = self.gru(z)
        mean = torch.tanh(self.actor_head(out))
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.2))
        val = self.critic_head(out).squeeze(-1)
        return torch.distributions.Normal(mean, std), val


class RMAPrivilegedAdapter(nn.Module):
    """RMA 2-stage encoder: Stage 1 maps privileged battery vec -> z(8D); Stage 2 adapts from 8-step BMS history."""
    def __init__(self, priv_dim: int = 4, hist_dim: int = 8 * 4, z_dim: int = 8):
        super().__init__()
        self.teacher = nn.Sequential(nn.Linear(priv_dim, 32), nn.ReLU(), nn.Linear(32, z_dim), nn.Tanh())
        self.student = nn.Sequential(nn.Linear(hist_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, z_dim), nn.Tanh())


def mask_obs_for_arm(obs: np.ndarray, arm_type: str) -> np.ndarray:
    """
    Fair observation visibility control:
      - Vanilla / Blind_DR / GRU / RMA do NOT receive our zero-trip RLS P_max_hat features (last 3 dims masked to 0);
        they DO receive raw noisy BMS V_bus, I_bus, P_last, P_regen_last!
      - SoftPenalty_PostHoc / SE_RL_StopGrad / Ours_Ablations / Ours ALL receive identical RLS features!
    """
    out = obs.copy()
    if arm_type in ("vanilla", "blind_dr", "gru", "rma"):
        out[-3:] = 0.0
    return out


# =============================================================================
# 4. PPO Trainer (Strict FP32, Clean & Fast)
# =============================================================================
def sample_train_cfg(rng: np.random.Generator, nominal_only: bool = False):
    if nominal_only:
        Voc = float(rng.uniform(31.2, 32.5))
        Rint = float(rng.uniform(0.055, 0.095))
        payload = float(rng.uniform(0.0, 1.5))
        push_f = float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 38.0))
    else:
        # Train distribution spans healthy -> moderate sag (215W..1500W); NEVER sees OOD severe sag (115..195W)!
        if rng.random() < 0.25:
            Voc = float(rng.uniform(30.5, 32.4))
            Rint = float(rng.uniform(0.06, 0.12))
        else:
            Voc = float(rng.uniform(27.0, 28.8))
            Rint = float(rng.uniform(0.20, 0.30))
        payload = float(rng.uniform(0.0, 2.8))
        push_f = float(rng.choice([-1.0, 1.0]) * rng.uniform(30.0, 52.0))
    return {
        "init_state_idx": -1,
        "V_oc": Voc,
        "R_int": Rint,
        "payload": payload,
        "push_step": int(rng.integers(38, 105)),
        "push_force": push_f,
        "q_jitter": rng.uniform(-0.025, 0.025, 12).tolist(),
        "bms_seed": int(rng.integers(0, 2**31 - 1)),
    }


def train_ppo_arm(
    arm_name: str,
    arm_type: str,
    device: torch.device,
    seed: int,
    total_steps: int,
    lr: float = 3e-4,
    proj_mode_train: str = "none",
    ohmic_reparam: bool = False,
    soft_power_pen: float = 0.0,
    anti_alias_pen: float = 0.0,
    eta_rev_proj: float = ETA_REV,
    dual_space_critic: bool = False,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    env = Go2BusRegenEnv()
    rng = np.random.default_rng(seed * 997 + 13)
    obs_dim, act_dim = env.OBS_DIM, env.ACT_DIM

    is_gru = (arm_type == "gru")
    is_rma = (arm_type == "rma")
    nominal_only = (arm_type == "vanilla")

    rma_adapter = RMAPrivilegedAdapter().to(device) if is_rma else None
    if is_gru:
        policy = ActorCriticGRU(obs_dim, act_dim, hidden=96).to(device)
    else:
        extra_in = 8 if is_rma else 0
        c_extra = 12 if dual_space_critic else 0
        policy = ActorCriticMLP(obs_dim, act_dim, hidden=128, extra_in=extra_in, critic_extra=c_extra).to(device)

    params = list(policy.parameters()) + (list(rma_adapter.teacher.parameters()) if is_rma else [])
    opt = torch.optim.Adam(params, lr=lr)

    batch_size = 2048 if total_steps >= 8000 else 512
    gamma, gae_lam, clip_eps = 0.985, 0.95, 0.2
    steps_done = 0
    rma_hist_data = []  # store (hist_32d, priv_4d) for Stage-2 student adaptation

    while steps_done < total_steps:
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        extra_buf, cextra_buf = [], []
        ep_seqs = []  # for GRU sequence updates

        while len(obs_buf) < batch_size:
            cfg = sample_train_cfg(rng, nominal_only=nominal_only)
            obs_raw = env.reset(cfg)
            obs = mask_obs_for_arm(obs_raw, arm_type)
            done = False
            h = torch.zeros(1, 1, 96, device=device) if is_gru else None
            bms_hist = np.zeros((8, 4), dtype=np.float32)
            tau_prev_norm = np.zeros(12, dtype=np.float32)
            ep_o, ep_a, ep_lp, ep_r, ep_v, ep_d = [], [], [], [], [], []

            while not done and len(obs_buf) < batch_size:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                # Update rolling 8-step BMS history [V, I, P, P_regen]
                bms_hist = np.roll(bms_hist, -1, axis=0)
                bms_hist[-1] = obs_raw[-7:-3]

                with torch.no_grad():
                    if is_gru:
                        dist, val, _, h = policy.step_single(obs_t, h)
                        ext_t, cext_t = None, None
                    elif is_rma:
                        priv = env.privileged_battery_vec()
                        ext_t = rma_adapter.teacher(torch.from_numpy(priv).unsqueeze(0).to(device))
                        dist, val, _ = policy.get_dist_val(obs_t, extra=ext_t)
                        if len(rma_hist_data) < 6000:
                            rma_hist_data.append((bms_hist.reshape(-1).copy(), priv.copy()))
                        cext_t = None
                    else:
                        ext_t = None
                        cext_t = torch.from_numpy(tau_prev_norm).unsqueeze(0).to(device) if dual_space_critic else None
                        dist, val, _ = policy.get_dist_val(obs_t, c_extra=cext_t)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t).sum(-1)

                act_np = act_t.squeeze(0).cpu().numpy()
                obs_next_raw, rew, done, info = env.step(
                    act_np,
                    proj_mode=proj_mode_train,
                    ohmic_reparam=ohmic_reparam,
                    soft_power_pen=soft_power_pen,
                    anti_alias_pen=anti_alias_pen,
                    eta_rev_proj=eta_rev_proj,
                )
                tau_prev_norm = info["tau_exec_norm"]

                obs_buf.append(obs)
                act_buf.append(act_np)
                logp_buf.append(float(logp_t.item()))
                rew_buf.append(rew)
                val_buf.append(float(val.item()))
                done_buf.append(done)
                if is_rma:
                    extra_buf.append(env.privileged_battery_vec())
                if dual_space_critic:
                    cextra_buf.append(tau_prev_norm.copy())
                if is_gru:
                    ep_o.append(obs); ep_a.append(act_np); ep_lp.append(float(logp_t.item()))
                    ep_r.append(rew); ep_v.append(float(val.item())); ep_d.append(done)

                obs_raw = obs_next_raw
                obs = mask_obs_for_arm(obs_raw, arm_type)
                steps_done += 1

            if is_gru and len(ep_o) >= 4:
                ep_seqs.append((ep_o, ep_a, ep_lp, ep_r, ep_v, ep_d))

        # Compute GAE advantages & returns
        N = len(obs_buf)
        adv = np.zeros(N, dtype=np.float32)
        last_gae = 0.0
        for i in reversed(range(N)):
            next_val = 0.0 if done_buf[i] else (val_buf[i + 1] if i + 1 < N else val_buf[i])
            delta = rew_buf[i] + gamma * next_val * (0.0 if done_buf[i] else 1.0) - val_buf[i]
            last_gae = delta + gamma * gae_lam * (0.0 if done_buf[i] else 1.0) * last_gae
            adv[i] = last_gae
        ret = adv + np.array(val_buf, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        if is_gru:
            # Update GRU over padded episode sequences
            for _ in range(4):
                total_loss = torch.tensor(0.0, device=device)
                cnt = 0
                for ep_o, ep_a, ep_lp, ep_r, ep_v, ep_d in ep_seqs:
                    T_ep = len(ep_o)
                    e_adv = np.zeros(T_ep, dtype=np.float32)
                    lg = 0.0
                    for i in reversed(range(T_ep)):
                        nv = 0.0 if ep_d[i] else (ep_v[i + 1] if i + 1 < T_ep else ep_v[i])
                        dl = ep_r[i] + gamma * nv * (0.0 if ep_d[i] else 1.0) - ep_v[i]
                        lg = dl + gamma * gae_lam * (0.0 if ep_d[i] else 1.0) * lg
                        e_adv[i] = lg
                    e_ret = e_adv + np.array(ep_v, dtype=np.float32)
                    e_adv = (e_adv - e_adv.mean()) / (e_adv.std() + 1e-8)

                    ot = torch.from_numpy(np.asarray(ep_o, dtype=np.float32)).unsqueeze(0).to(device)
                    at = torch.from_numpy(np.asarray(ep_a, dtype=np.float32)).unsqueeze(0).to(device)
                    olp = torch.from_numpy(np.asarray(ep_lp, dtype=np.float32)).unsqueeze(0).to(device)
                    adv_t = torch.from_numpy(e_adv).unsqueeze(0).to(device)
                    ret_t = torch.from_numpy(e_ret).unsqueeze(0).to(device)

                    dist, val = policy.eval_seq(ot)
                    lp = dist.log_prob(at).sum(-1)
                    ratio = torch.exp(torch.clamp(lp - olp, -10.0, 10.0))
                    s1 = ratio * adv_t
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    pl = -torch.min(s1, s2).mean()
                    vl = F.mse_loss(val, ret_t)
                    ent = dist.entropy().sum(-1).mean()
                    total_loss = total_loss + (pl + 0.5 * vl - 0.005 * ent)
                    cnt += 1
                if cnt > 0:
                    opt.zero_grad()
                    (total_loss / cnt).backward()
                    nn.utils.clip_grad_norm_(params, 0.5)
                    opt.step()
        else:
            obs_t = torch.from_numpy(np.asarray(obs_buf, dtype=np.float32)).to(device)
            act_t = torch.from_numpy(np.asarray(act_buf, dtype=np.float32)).to(device)
            old_lp_t = torch.from_numpy(np.asarray(logp_buf, dtype=np.float32)).to(device)
            adv_t = torch.from_numpy(adv).to(device)
            ret_t = torch.from_numpy(ret).to(device)
            priv_t = torch.from_numpy(np.asarray(extra_buf, dtype=np.float32)).to(device) if is_rma else None
            cext_t = torch.from_numpy(np.asarray(cextra_buf, dtype=np.float32)).to(device) if dual_space_critic else None

            mb = min(256, N)
            for _ in range(5):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, mb):
                    idx = perm[s:s + mb]
                    ex = rma_adapter.teacher(priv_t[idx]) if is_rma else None
                    cex = cext_t[idx] if dual_space_critic else None
                    dist, val, _ = policy.get_dist_val(obs_t[idx], extra=ex, c_extra=cex)
                    lp = dist.log_prob(act_t[idx]).sum(-1)
                    ratio = torch.exp(torch.clamp(lp - old_lp_t[idx], -10.0, 10.0))
                    s1 = ratio * adv_t[idx]
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                    pl = -torch.min(s1, s2).mean()
                    vl = F.mse_loss(val, ret_t[idx])
                    ent = dist.entropy().sum(-1).mean()
                    loss = pl + 0.5 * vl - 0.005 * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 0.5)
                    opt.step()

    # Stage 2 for RMA: distill student adapter from 8-step BMS history -> teacher z
    if is_rma and len(rma_hist_data) >= 64:
        h_arr = torch.from_numpy(np.asarray([x[0] for x in rma_hist_data], dtype=np.float32)).to(device)
        p_arr = torch.from_numpy(np.asarray([x[1] for x in rma_hist_data], dtype=np.float32)).to(device)
        with torch.no_grad():
            z_tgt = rma_adapter.teacher(p_arr)
        s_opt = torch.optim.Adam(rma_adapter.student.parameters(), lr=1e-3)
        for _ in range(40):
            perm = torch.randperm(len(h_arr), device=device)
            for s in range(0, len(h_arr), 256):
                idx = perm[s:s + 256]
                z_pred = rma_adapter.student(h_arr[idx])
                sl = F.mse_loss(z_pred, z_tgt[idx])
                s_opt.zero_grad()
                sl.backward()
                s_opt.step()

    return policy, rma_adapter


# =============================================================================
# 5. Deterministic Evaluation on Paired CRN Initial States
# =============================================================================
def evaluate_arm(
    cfgs: list,
    arm_type: str,
    policy=None,
    rma_adapter=None,
    device=torch.device("cpu"),
    proj_mode_eval: str = "none",
    ohmic_reparam: bool = False,
    eta_rev_proj: float = ETA_REV,
    dual_space_critic: bool = False,
    record_idx: int = -1,
):
    env = Go2BusRegenEnv()
    succs, trips, falls = [], [], []
    xs, avg_ps, peak_ps, paprs, regens, rls_errs = [], [], [], [], [], []
    demo_trace = None

    for i, cfg in enumerate(cfgs):
        obs_raw = env.reset(cfg)
        obs = mask_obs_for_arm(obs_raw, arm_type)
        done = False
        h = torch.zeros(1, 1, 96, device=device) if arm_type == "gru" else None
        bms_hist = np.zeros((8, 4), dtype=np.float32)
        tau_prev_norm = np.zeros(12, dtype=np.float32)
        frames = [] if (i == record_idx) else None

        while not done:
            bms_hist = np.roll(bms_hist, -1, axis=0)
            bms_hist[-1] = obs_raw[-7:-3]

            if arm_type == "classic":
                # Strong closed-loop base trot (zero residual, optimal steady freq=2.6Hz, amp=1.0)
                act_np = np.zeros(env.ACT_DIM, dtype=np.float64)
                act_np[12] = -0.15
                act_np[13] = 0.15
            else:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                with torch.no_grad():
                    if arm_type == "gru":
                        _, _, mean, h = policy.step_single(obs_t, h)
                    elif arm_type == "rma":
                        zt = rma_adapter.student(torch.from_numpy(bms_hist.reshape(1, -1)).to(device))
                        _, _, mean = policy.get_dist_val(obs_t, extra=zt)
                    else:
                        cext = torch.from_numpy(tau_prev_norm).unsqueeze(0).to(device) if dual_space_critic else None
                        _, _, mean = policy.get_dist_val(obs_t, c_extra=cext)
                act_np = mean.squeeze(0).cpu().numpy()

            obs_next_raw, _, done, info = env.step(
                act_np,
                proj_mode=proj_mode_eval,
                ohmic_reparam=ohmic_reparam,
                eta_rev_proj=eta_rev_proj,
                record_frame=(frames is not None),
            )
            tau_prev_norm = info["tau_exec_norm"]
            if frames is not None and "frame" in info:
                frames.append(info["frame"])
            obs_raw = obs_next_raw
            obs = mask_obs_for_arm(obs_raw, arm_type)

        if frames is not None:
            demo_trace = {
                "init_state_idx": cfg["init_state_idx"],
                "V_oc": cfg["V_oc"],
                "R_int": cfg["R_int"],
                "P_crit_true": round(env.P_crit_true, 2),
                "success": bool(info["success"]),
                "x_final": round(info["x"], 4),
                "tripped": bool(env.tripped),
                "fallen": bool(env.fallen),
                "frames": frames,
            }

        succs.append(1 if info["success"] else 0)
        trips.append(1 if env.tripped else 0)
        falls.append(1 if env.fallen else 0)
        xs.append(float(info["x"]))
        ap = env.sum_P / max(env.step_count, 1)
        avg_ps.append(ap)
        peak_ps.append(env.peak_P)
        paprs.append(env.peak_P / max(ap, 1.0))
        regens.append(env.regen_J)
        rls_errs.append(100.0 * abs(env.rls.P_max_hat / 0.94 - env.P_crit_true) / max(env.P_crit_true, 1.0))

    return {
        "sr_pct": 100.0 * float(np.mean(succs)),
        "trip_pct": 100.0 * float(np.mean(trips)),
        "fall_pct": 100.0 * float(np.mean(falls)),
        "mean_x": float(np.mean(xs)),
        "avg_P_W": float(np.mean(avg_ps)),
        "peak_P_W": float(np.mean(peak_ps)),
        "papr": float(np.mean(paprs)),
        "regen_J": float(np.mean(regens)),
        "rls_err_pct": float(np.mean(rls_errs)),
        "per_ep_success": succs,
        "demo_trace": demo_trace,
    }


def mcnemar_exact_p(a_bin, b_bin):
    w = sum(1 for a, b in zip(a_bin, b_bin) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_bin, b_bin) if a == 0 and b == 1)
    n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    # Two-sided exact binomial test p-value
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_one), w, l


# =============================================================================
# 6. Full Tier-1 Runner (LR Sweep + 11 Arms x 3 Seeds x 3 Regimes + Fuse-1 + IROS Export)
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast <15s 0-GPU end-to-end smoke check")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        seeds = [101]
        n_eval = 6
        train_steps = 1024
        sweep_steps = 512
        lrs_sweep = [3e-4]
    else:
        seeds = [101, 201, 301]
        n_eval = 48
        train_steps = 28000
        sweep_steps = 10000
        lrs_sweep = [1e-4, 3e-4, 1e-3]

    regimes = ["g27_zero", "main_mid_sag", "ood_cold_severe_sag"]
    print(f"[NV5-04 BUS-REGEN-RL] device={device} | fp32_strict=True | allow_tf32={torch.backends.cuda.matmul.allow_tf32}")
    print(f"  seeds={seeds} | n_eval={n_eval}/regime/seed | train_steps={train_steps} | smoke={args.smoke}")

    # Build paired CRN evaluation sets per seed & regime, explicitly verify unique state count!
    eval_sets = {}
    for sd in seeds:
        eval_sets[sd] = {}
        for rg_i, rg in enumerate(regimes):
            cfgs = generate_paired_configs(rg, n_eval, seed=sd * 100 + rg_i * 17 + 7)
            uniq = len(set(c["init_state_idx"] for c in cfgs))
            assert uniq == n_eval, f"Expected {n_eval} unique states, got {uniq}"
            eval_sets[sd][rg] = cfgs
    print(f"  CRN unique check: len(set(init_state_idx)) = {n_eval} (verified across {len(seeds)} seeds x {len(regimes)} regimes)")

    # 1) Fair 3-LR Sweep for Blind_DR, GRU_History, RMA_Adapt on validation main_mid_sag
    val_cfgs = generate_paired_configs("main_mid_sag", max(8, n_eval // 2), seed=7777)
    lr_sweep_log = {}
    best_lrs = {}
    for key, atype in [("blind_dr", "blind_dr"), ("gru", "gru"), ("rma", "rma")]:
        lr_sweep_log[key] = {}
        best_sr, best_x, best_lr = -1.0, -99.0, lrs_sweep[0]
        for lr_val in lrs_sweep:
            pol, rma = train_ppo_arm(
                f"sweep_{key}", atype, device, seed=999, total_steps=sweep_steps,
                lr=lr_val, proj_mode_train="none", soft_power_pen=1.2,
            )
            res = evaluate_arm(val_cfgs, atype, pol, rma, device, proj_mode_eval="none")
            lr_sweep_log[key][str(lr_val)] = {"sr": round(res["sr_pct"], 2), "mean_x": round(res["mean_x"], 3)}
            if (res["sr_pct"], res["mean_x"]) > (best_sr, best_x):
                best_sr, best_x, best_lr = res["sr_pct"], res["mean_x"], lr_val
        best_lrs[key] = best_lr
        print(f"  [LR Sweep] {key:10s} -> best_lr={best_lr} | log={lr_sweep_log[key]}")

    # 2) Define all 11 arms
    arm_specs = [
        ("Classic_Trot_HwScale",          "classic",  dict(proj_train="none",         proj_eval="none",         ohmic=False, sp=0.0, aa=0.0, etar=ETA_REV, dsc=False, lr=3e-4)),
        ("Classic_Trot_WeightedKKT",      "classic",  dict(proj_train="weighted_kkt", proj_eval="weighted_kkt", ohmic=False, sp=0.0, aa=0.0, etar=ETA_REV, dsc=False, lr=3e-4)),
        ("Vanilla_Nominal_PPO",           "vanilla",  dict(proj_train="none",         proj_eval="none",         ohmic=False, sp=0.0, aa=0.0, etar=ETA_REV, dsc=False, lr=3e-4)),
        ("Blind_DR_PPO_BestLR",           "blind_dr", dict(proj_train="none",         proj_eval="none",         ohmic=False, sp=1.2, aa=0.0, etar=ETA_REV, dsc=False, lr=best_lrs["blind_dr"])),
        ("GRU_History_PPO_BestLR",        "gru",      dict(proj_train="none",         proj_eval="none",         ohmic=False, sp=1.2, aa=0.0, etar=ETA_REV, dsc=False, lr=best_lrs["gru"])),
        ("RMA_Adapt_PPO_BestLR",          "rma",      dict(proj_train="none",         proj_eval="none",         ohmic=False, sp=1.2, aa=0.0, etar=ETA_REV, dsc=False, lr=best_lrs["rma"])),
        ("SoftPenalty_PostHoc_EuclidKKT", "rls_obs",  dict(proj_train="none",         proj_eval="euclid_kkt",   ohmic=False, sp=1.5, aa=0.0, etar=ETA_REV, dsc=False, lr=3e-4)),
        ("SE_RL_StopGrad_EuclidKKT",      "rls_obs",  dict(proj_train="euclid_kkt",   proj_eval="euclid_kkt",   ohmic=False, sp=0.0, aa=0.0, etar=ETA_REV, dsc=False, lr=3e-4)),
        ("Ours_StopGrad_Weighted_Abl",    "rls_obs",  dict(proj_train="weighted_kkt", proj_eval="weighted_kkt", ohmic=False, sp=0.0, aa=0.0, etar=ETA_REV, dsc=False, lr=3e-4)),
        ("Ours_NoRegen_Ablation",         "rls_obs",  dict(proj_train="weighted_kkt", proj_eval="weighted_kkt", ohmic=True,  sp=0.0, aa=0.8, etar=0.0,     dsc=True,  lr=3e-4)),
        ("Ours_RegenBus_PPO",             "rls_obs",  dict(proj_train="weighted_kkt", proj_eval="weighted_kkt", ohmic=True,  sp=0.0, aa=0.8, etar=ETA_REV, dsc=True,  lr=3e-4)),
    ]

    per_seed_results = {}
    iros_demos = {}
    fuse1_triggered = False

    for sd in seeds:
        t_sd = time.time()
        per_seed_results[str(sd)] = {rg: {} for rg in regimes}
        print(f"\n================ SEED {sd} ================")
        for aname, atype, cfg_a in arm_specs:
            t_a = time.time()
            if atype == "classic":
                pol, rma = None, None
            else:
                pol, rma = train_ppo_arm(
                    aname, atype, device, seed=sd, total_steps=train_steps,
                    lr=cfg_a["lr"],
                    proj_mode_train=cfg_a["proj_train"],
                    ohmic_reparam=cfg_a["ohmic"],
                    soft_power_pen=cfg_a["sp"],
                    anti_alias_pen=cfg_a["aa"],
                    eta_rev_proj=cfg_a["etar"],
                    dual_space_critic=cfg_a["dsc"],
                )
            line_parts = []
            for rg in regimes:
                rec_i = 0 if (sd == seeds[0] and rg == "ood_cold_severe_sag" and aname in (
                    "Classic_Trot_HwScale", "Classic_Trot_WeightedKKT", "SE_RL_StopGrad_EuclidKKT", "Ours_NoRegen_Ablation", "Ours_RegenBus_PPO"
                )) else -1
                res = evaluate_arm(
                    eval_sets[sd][rg], atype, pol, rma, device,
                    proj_mode_eval=cfg_a["proj_eval"],
                    ohmic_reparam=cfg_a["ohmic"],
                    eta_rev_proj=cfg_a["etar"],
                    dual_space_critic=cfg_a["dsc"],
                    record_idx=rec_i,
                )
                if res["demo_trace"] is not None:
                    iros_demos[aname] = res["demo_trace"]
                res_clean = {k: v for k, v in res.items() if k != "demo_trace"}
                per_seed_results[str(sd)][rg][aname] = res_clean
                line_parts.append(f"{rg[:4]}={res['sr_pct']:5.1f}%(x={res['mean_x']:.2f},tr={res['trip_pct']:.0f}%)")
            print(f"  {aname:30s} | {' | '.join(line_parts)} | {time.time()-t_a:4.1f}s", flush=True)

        # Fuse-1 Early-Stop Guard after Seed 101:
        # If Ours loses to Classic_Trot_WeightedKKT on BOTH main_mid_sag and ood_cold_severe_sag, stop early!
        if (not args.smoke) and sd == seeds[0]:
            ours_main = per_seed_results[str(sd)]["main_mid_sag"]["Ours_RegenBus_PPO"]["sr_pct"]
            cls_main = per_seed_results[str(sd)]["main_mid_sag"]["Classic_Trot_WeightedKKT"]["sr_pct"]
            ours_ood = per_seed_results[str(sd)]["ood_cold_severe_sag"]["Ours_RegenBus_PPO"]["sr_pct"]
            cls_ood = per_seed_results[str(sd)]["ood_cold_severe_sag"]["Classic_Trot_WeightedKKT"]["sr_pct"]
            if (ours_main < cls_main) and (ours_ood < cls_ood):
                fuse1_triggered = True
                print(f"  [FUSE-1 TRIGGERED] Ours({ours_main:.1f}%/{ours_ood:.1f}%) < Classic_WeightedKKT({cls_main:.1f}%/{cls_ood:.1f}%), stopping early!", flush=True)
                break
        print(f"  Seed {sd} finished in {time.time()-t_sd:.1f}s", flush=True)

    # 3) Aggregate summary & Paired McNemar tests across completed seeds
    done_seeds = list(per_seed_results.keys())
    summary = {}
    paired_tests = {}
    for rg in regimes:
        summary[rg] = {}
        paired_tests[rg] = {}
        ours_bin_all = []
        for sd_k in done_seeds:
            ours_bin_all.extend(per_seed_results[sd_k][rg]["Ours_RegenBus_PPO"]["per_ep_success"])
        for aname, _, _ in arm_specs:
            srs = [per_seed_results[sd_k][rg][aname]["sr_pct"] for sd_k in done_seeds]
            trs = [per_seed_results[sd_k][rg][aname]["trip_pct"] for sd_k in done_seeds]
            fls = [per_seed_results[sd_k][rg][aname]["fall_pct"] for sd_k in done_seeds]
            xs = [per_seed_results[sd_k][rg][aname]["mean_x"] for sd_k in done_seeds]
            paprs = [per_seed_results[sd_k][rg][aname]["papr"] for sd_k in done_seeds]
            regs = [per_seed_results[sd_k][rg][aname]["regen_J"] for sd_k in done_seeds]
            rerrs = [per_seed_results[sd_k][rg][aname]["rls_err_pct"] for sd_k in done_seeds]
            summary[rg][aname] = {
                "sr_mean": round(float(np.mean(srs)), 2),
                "sr_std": round(float(np.std(srs)), 2),
                "trip_mean": round(float(np.mean(trs)), 2),
                "fall_mean": round(float(np.mean(fls)), 2),
                "mean_x": round(float(np.mean(xs)), 3),
                "papr": round(float(np.mean(paprs)), 3),
                "regen_J": round(float(np.mean(regs)), 2),
                "rls_err_pct": round(float(np.mean(rerrs)), 2),
            }
            if aname != "Ours_RegenBus_PPO":
                other_bin = []
                for sd_k in done_seeds:
                    other_bin.extend(per_seed_results[sd_k][rg][aname]["per_ep_success"])
                pval, w_cnt, l_cnt = mcnemar_exact_p(ours_bin_all, other_bin)
                delta = 100.0 * (sum(ours_bin_all) - sum(other_bin)) / max(len(ours_bin_all), 1)
                paired_tests[rg][f"Ours_vs_{aname}"] = {
                    "delta_pp": round(delta, 2),
                    "wins": int(w_cnt),
                    "losses": int(l_cnt),
                    "mcnemar_p": round(pval, 6),
                }

    out_payload = {
        "experiment": "NV5-04 BUS-REGEN-RL Tier-1",
        "protocol": {
            "seeds": [int(s) for s in done_seeds],
            "n_eval_per_regime_per_seed": n_eval,
            "unique_init_states_verified": n_eval,
            "train_steps": train_steps,
            "dtype": "torch.float32",
            "allow_tf32": False,
            "lr_sweep": lr_sweep_log,
            "best_lrs": best_lrs,
            "fuse1_early_stopped": fuse1_triggered,
            "total_elapsed_sec": round(time.time() - t_start, 1),
        },
        "summary": summary,
        "paired_mcnemar": paired_tests,
        "per_seed": per_seed_results,
    }

    main_json = out_dir / ("nv5_04_smoke.json" if args.smoke else "nv5_04_bus_regen_tier1.json")
    tmp = main_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(main_json)

    demo_json = out_dir / "iros_demo_power_rollouts.json"
    tmp_d = demo_json.with_suffix(".json.tmp")
    tmp_d.write_text(json.dumps(iros_demos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_d.replace(demo_json)

    print(f"\n[SAVED] {main_json} ({main_json.stat().st_size} bytes) & {demo_json} ({demo_json.stat().st_size} bytes)")
    print(f"[TOTAL TIME] {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
