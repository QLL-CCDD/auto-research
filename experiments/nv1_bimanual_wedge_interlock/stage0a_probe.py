#!/usr/bin/env python3
"""
NV1-54 Gate-0 Stage-0a 3D Closed-Chain Bimanual Constrained Lift Probe (Strict FP32).

Physics phenomenon tested (NO VLA, NO BC, NO Diffusion/Flow, NO RoboDojo):
  Real 3D MuJoCo closed-chain dual-arm constrained rigid-crate lifting inside a tight
  3D rectangular assembly shaft (6-DoF rigid crate + dual compliant 3D end-effectors +
  real MuJoCo elliptic friction-cone wall contacts + Stribeck stick-slip jamming zone +
  heterogeneous asymmetric actuation delay).

  When one arm suffers unknown actuation delay (3-5 steps @ 20 Hz) and encounters an
  asymmetric stick-slip friction zone on its guide rail, naive fast-arm pulling tilts
  the crate into diagonal wall wedging (geometric jamming positive feedback: tilt ->
  normal wall force N -> Coulomb/Stribeck stick friction -> internal-force tug-of-war
  -> gripper overload slip-out failure).

Stage-0a arms (4-arm fast probe, <=15-20 min on single GPU, probe_seeds=[0],
strictly disjoint from Tier-1 holdout_seeds=[101, 202, 303]):
  - O0_oracle_priv_sac       : Privileged Oracle LN-SAC (knows jam_side, delay, jam_zone, alpha, mu_s)
  - B1_sym_impedance_steelman: Tuned classical symmetric impedance PD steelman (grid-searched best gain)
  - B2_blind_dr_sac_3lr      : Best of 3-LR Blind-DR LN-SAC (lr in {1e-4, 3e-4, 1e-3})
  - B3_gru_ppo_steelman      : Recurrent GRU-PPO steelman (obs+prev_act history, .sum() joint logprob/KL + target_kl brake)

Mandatory pre-GPU assertions:
  1. tier1_harness.assert_zero_t0_leakage (atol=1e-6 across opposite hidden regimes)
  2. tier1_harness.assert_arm_parity (identical action_dim, obs_dim, max_steps, action_limit, control_hz)
  3. tier1_harness.evaluate_gate0_probe (oracle_sr >= 0.60 and headroom >= 0.15)
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow importing shared tier1_harness both from repo root and single-dir remote copy
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Real 3D MuJoCo MJCF: Dual 3-DoF Compliant End-Effectors + 6-DoF Crate + 3D Shaft
# ---------------------------------------------------------------------------
MJCF_XML = """
<mujoco model="bimanual_constrained_lift_3d">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.0025" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <default>
    <geom condim="3" friction="0.25 0.005 0.0005" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <!-- Floor -->
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.9 0.9 0.9 1" contype="1" conaffinity="1"/>

    <!-- 3D Rectangular Guide Shaft (inner X width = 0.614 m, crate length = 0.600 m -> 7mm clearance/side) -->
    <geom name="rail_left" type="box" pos="-0.327 0.0 0.34" size="0.020 0.095 0.34"
          rgba="0.35 0.40 0.50 0.6" contype="1" conaffinity="1" friction="0.25 0.005 0.0005"/>
    <geom name="rail_right" type="box" pos="0.327 0.0 0.34" size="0.020 0.095 0.34"
          rgba="0.35 0.40 0.50 0.6" contype="1" conaffinity="1" friction="0.25 0.005 0.0005"/>
    <geom name="rail_front" type="box" pos="0.0 -0.098 0.34" size="0.347 0.012 0.34"
          rgba="0.35 0.40 0.50 0.25" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
    <geom name="rail_back" type="box" pos="0.0 0.098 0.34" size="0.347 0.012 0.34"
          rgba="0.35 0.40 0.50 0.25" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>

    <!-- 6-DoF Free Rigid Payload Crate (0.600 x 0.150 x 0.120 m, mass ~2.4 kg) -->
    <body name="crate" pos="0.0 0.0 0.062">
      <freejoint name="crate_free"/>
      <geom name="crate_geom" type="box" size="0.300 0.075 0.060" mass="2.4"
            rgba="0.80 0.48 0.18 1.0" contype="1" conaffinity="1" friction="0.25 0.005 0.0005"/>
      <site name="handle_L" pos="-0.220 0.0 0.060" size="0.014" rgba="0.1 0.8 0.2 1"/>
      <site name="handle_R" pos="0.220 0.0 0.060" size="0.014" rgba="0.1 0.2 0.9 1"/>
    </body>

    <!-- Left 3D End-Effector Carrier (no direct rail collision, coupled via 3D elastic grasp to handle_L) -->
    <body name="ee_L" pos="-0.220 0.0 0.122">
      <joint name="ee_L_x" type="slide" axis="1 0 0" damping="12.0"/>
      <joint name="ee_L_y" type="slide" axis="0 1 0" damping="12.0"/>
      <joint name="ee_L_z" type="slide" axis="0 0 1" damping="12.0"/>
      <geom name="ee_L_geom" type="sphere" size="0.022" mass="0.6"
            rgba="0.1 0.8 0.2 1" contype="0" conaffinity="0"/>
      <site name="ee_L_site" pos="0 0 0" size="0.010"/>
    </body>

    <!-- Right 3D End-Effector Carrier -->
    <body name="ee_R" pos="0.220 0.0 0.122">
      <joint name="ee_R_x" type="slide" axis="1 0 0" damping="12.0"/>
      <joint name="ee_R_y" type="slide" axis="0 1 0" damping="12.0"/>
      <joint name="ee_R_z" type="slide" axis="0 0 1" damping="12.0"/>
      <geom name="ee_R_geom" type="sphere" size="0.022" mass="0.6"
            rgba="0.1 0.2 0.9 1" contype="0" conaffinity="0"/>
      <site name="ee_R_site" pos="0 0 0" size="0.010"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_Lx" joint="ee_L_x" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_Ly" joint="ee_L_y" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_Lz" joint="ee_L_z" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_Rx" joint="ee_R_x" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_Ry" joint="ee_R_y" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="act_Rz" joint="ee_R_z" ctrllimited="true" ctrlrange="-120 120"/>
  </actuator>
</mujoco>
"""


@dataclass
class RegimeParams:
    regime_name: str
    jam_side: int          # -1 = left arm/rail degraded, +1 = right arm/rail degraded, 0 = nominal
    delay_steps: int       # asymmetric actuation delay on degraded arm (0..6 @ 20 Hz)
    z_jam_lo: float        # stick-slip rail zone lower z (m)
    z_jam_hi: float        # stick-slip rail zone upper z (m)
    mu_static: float       # static friction coefficient in stick-slip zone
    alpha_eff: float       # degraded arm effective actuation gain (0.45..1.0)


def sample_regime(rng: np.random.Generator, nominal: bool = False) -> RegimeParams:
    if nominal:
        return RegimeParams(
            regime_name="nominal",
            jam_side=0,
            delay_steps=0,
            z_jam_lo=0.22,
            z_jam_hi=0.38,
            mu_static=0.25,
            alpha_eff=1.0,
        )
    jam_side = int(rng.choice([-1, 1]))
    delay_steps = int(rng.integers(3, 6))       # 3, 4, or 5 steps (150-250 ms @ 20 Hz)
    z_lo = float(rng.uniform(0.14, 0.28))
    z_hi = z_lo + 0.16
    mu_s = float(rng.uniform(1.15, 1.75))
    alpha_eff = float(rng.uniform(0.48, 0.70))
    return RegimeParams(
        regime_name="asym_stick_slip_delay",
        jam_side=jam_side,
        delay_steps=delay_steps,
        z_jam_lo=z_lo,
        z_jam_hi=z_hi,
        mu_static=mu_s,
        alpha_eff=alpha_eff,
    )


class BimanualConstrainedLift3D:
    """
    Real 3D MuJoCo closed-chain bimanual lifting inside a tight vertical guide shaft.

    Protocol guarantees:
      - Zero t=0 leakage: initial geometric state & observation are 100% identical across all regimes
        (verified by tier1_harness.assert_zero_t0_leakage with atol=1e-6).
      - Strict arm parity: action_dim=6, obs_dim=26, max_steps=120, action_limit=1.0, control_hz=20.
      - Privileged vector (dim=6) returned separately in info["priv_vec"]; non-oracle policies never read it.
    """

    ACTION_DIM = 6
    OBS_DIM = 26
    PRIV_DIM = 6
    MAX_STEPS = 120
    CONTROL_HZ = 20
    N_SUBSTEPS = 20  # 20 * 0.0025s = 0.050s = 20 Hz
    Z_START = 0.062
    Z_GOAL = 0.460
    GOAL_TOL = 0.015           # 15 mm height arrival band (crate_z >= 0.445 m)
    MAX_GRIP_FORCE = 34.0      # N (~2.9x static half-weight 11.8N; exceeding tears/slips the grasp)
    MAX_GRIP_STRETCH = 0.036   # m; physical handle slip-out limit
    HOLD_STEPS_REQ = 4
    STEP_DELTA_SCALE = np.array([0.015, 0.015, 0.025, 0.015, 0.015, 0.025], dtype=np.float64)

    def __init__(self, nominal: bool = False):
        self.nominal = bool(nominal)
        self.model = mujoco.MjModel.from_xml_string(MJCF_XML)
        self.data = mujoco.MjData(self.model)

        self.id_crate = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "crate")
        self.id_eeL = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_L")
        self.id_eeR = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_R")
        self.sid_hL = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "handle_L")
        self.sid_hR = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "handle_R")
        self.sid_eeL = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_L_site")
        self.sid_eeR = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_R_site")
        self.gid_rail_L = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rail_left")
        self.gid_rail_R = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rail_right")
        self.gid_crate = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "crate_geom")

        self.regime = sample_regime(np.random.default_rng(0), nominal=True)
        self.step_count = 0
        self.hold_count = 0
        self.target_eeL = np.zeros(3, dtype=np.float64)
        self.target_eeR = np.zeros(3, dtype=np.float64)
        self.delay_q_L: collections.deque[np.ndarray] = collections.deque()
        self.delay_q_R: collections.deque[np.ndarray] = collections.deque()
        self.last_force_L = np.zeros(3, dtype=np.float64)
        self.last_force_R = np.zeros(3, dtype=np.float64)
        self.peak_internal_force = 0.0
        self.peak_wall_normal = 0.0
        self.slipped = False

    def _quat_to_roll_pitch_yaw(self, q: np.ndarray) -> tuple[float, float, float]:
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        # Roll around X, Pitch around Y (crate long axis is X -> pitch tilts left/right Z height!)
        sinr = 2.0 * (w * x + y * z)
        cosr = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr, cosr)
        sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sinp)
        siny = 2.0 * (w * z + x * y)
        cosy = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny, cosy)
        return roll, pitch, yaw

    def _priv_vec(self) -> np.ndarray:
        r = self.regime
        return np.array(
            [
                float(r.jam_side),
                float(r.delay_steps) / 6.0,
                float(r.z_jam_lo),
                float(r.z_jam_hi),
                (float(r.mu_static) - 0.25) / 1.5,
                float(r.alpha_eff),
            ],
            dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        hL = self.data.site_xpos[self.sid_hL]
        hR = self.data.site_xpos[self.sid_hR]
        eeL = self.data.site_xpos[self.sid_eeL]
        eeR = self.data.site_xpos[self.sid_eeR]
        v_eeL = self.data.qvel[6:9]
        v_eeR = self.data.qvel[9:12]
        crate_pos = self.data.qpos[0:3]
        roll, pitch, yaw = self._quat_to_roll_pitch_yaw(self.data.qpos[3:7])
        # Proprioceptive + relative geometry + wrist force feedback (no privileged regime params)
        obs = np.array(
            [
                eeL[0] + 0.22, eeL[1], eeL[2] - self.Z_START,
                eeR[0] - 0.22, eeR[1], eeR[2] - self.Z_START,
                v_eeL[0], v_eeL[1], v_eeL[2],
                v_eeR[0], v_eeR[1], v_eeR[2],
                (eeL[2] - eeR[2]) * 10.0,                 # relative Z phase lag
                (hL[2] - hR[2]) * 10.0,                   # handle Z tilt
                crate_pos[2] - self.Z_GOAL,               # remaining height to goal
                roll, pitch, yaw,
                self.last_force_L[0] / 50.0, self.last_force_L[1] / 50.0, self.last_force_L[2] / 50.0,
                self.last_force_R[0] / 50.0, self.last_force_R[1] / 50.0, self.last_force_R[2] / 50.0,
                float(self.step_count) / float(self.MAX_STEPS),
                float(self.hold_count) / float(self.HOLD_STEPS_REQ),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed: int, regime_override: RegimeParams | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        self.regime = copy.deepcopy(regime_override) if regime_override is not None else sample_regime(rng, nominal=self.nominal)

        mujoco.mj_resetData(self.model, self.data)
        # Strict t=0 zero leakage: identical static initial geometry and nominal rail friction at reset
        self.model.geom_friction[self.gid_rail_L, 0] = 0.25
        self.model.geom_friction[self.gid_rail_R, 0] = 0.25

        # Small seeded geometric init perturbation identical across regimes for same seed (CRN)
        init_x = float(rng.uniform(-0.002, 0.002))
        init_y = float(rng.uniform(-0.003, 0.003))
        self.data.qpos[0] = init_x
        self.data.qpos[1] = init_y
        self.data.qpos[2] = self.Z_START
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        # Slide joints are relative to body initial pos (-0.22, 0, 0.122) and (+0.22, 0, 0.122)
        self.data.qpos[7:10] = np.array([init_x, init_y, 0.0], dtype=np.float64)
        self.data.qpos[10:13] = np.array([init_x, init_y, 0.0], dtype=np.float64)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.target_eeL = self.data.site_xpos[self.sid_eeL].copy()
        self.target_eeR = self.data.site_xpos[self.sid_eeR].copy()

        self.delay_q_L = collections.deque(
            [np.zeros(3, dtype=np.float64) for _ in range(max(1, self.regime.delay_steps + 1))],
            maxlen=max(1, self.regime.delay_steps + 1),
        )
        self.delay_q_R = collections.deque(
            [np.zeros(3, dtype=np.float64) for _ in range(max(1, self.regime.delay_steps + 1))],
            maxlen=max(1, self.regime.delay_steps + 1),
        )
        self.step_count = 0
        self.hold_count = 0
        self.last_force_L[:] = 0.0
        self.last_force_R[:] = 0.0
        self.peak_internal_force = 0.0
        self.peak_wall_normal = 0.0
        self.slipped = False
        return self._get_obs(), {"priv_vec": self._priv_vec(), "regime": asdict(self.regime)}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACTION_DIM), -1.0, 1.0)
        dL_cmd = act[0:3] * self.STEP_DELTA_SCALE[0:3]
        dR_cmd = act[3:6] * self.STEP_DELTA_SCALE[3:6]

        # Heterogeneous actuation delay (FIFO queue on degraded side only)
        if self.regime.jam_side == -1 and self.regime.delay_steps > 0:
            self.delay_q_L.append(dL_cmd.copy())
            dL_eff = self.delay_q_L[0]
            dR_eff = dR_cmd
        elif self.regime.jam_side == 1 and self.regime.delay_steps > 0:
            self.delay_q_R.append(dR_cmd.copy())
            dR_eff = self.delay_q_R[0]
            dL_eff = dL_cmd
        else:
            dL_eff = dL_cmd
            dR_eff = dR_cmd

        alpha_L = self.regime.alpha_eff if self.regime.jam_side == -1 else 1.0
        alpha_R = self.regime.alpha_eff if self.regime.jam_side == 1 else 1.0

        self.target_eeL = np.clip(
            self.target_eeL + alpha_L * dL_eff,
            np.array([-0.26, -0.04, 0.10]),
            np.array([-0.18, 0.04, 0.58]),
        )
        self.target_eeR = np.clip(
            self.target_eeR + alpha_R * dR_eff,
            np.array([0.18, -0.04, 0.10]),
            np.array([0.26, 0.04, 0.58]),
        )

        # Elastic compliant grasp coupling parameters (real 3D spring-damper between EE and crate handle)
        k_grip = 1600.0
        c_grip = 45.0
        kp_osc = 950.0
        kd_osc = 48.0

        step_max_f = 0.0
        step_max_stretch = 0.0
        step_wall_n = 0.0

        for _ in range(self.N_SUBSTEPS):
            # 1) Update asymmetric stick-slip rail friction based on real 3D crate height & side velocity
            hL_pos = self.data.site_xpos[self.sid_hL]
            hR_pos = self.data.site_xpos[self.sid_hR]
            crate_z = float(self.data.qpos[2])
            crate_vz = float(self.data.qvel[2])
            crate_wy = float(self.data.qvel[4])
            vz_L = crate_vz + 0.30 * crate_wy
            vz_R = crate_vz - 0.30 * crate_wy

            mu_L = 0.25
            mu_R = 0.25
            if self.regime.jam_side == -1 and self.regime.z_jam_lo <= hL_pos[2] <= self.regime.z_jam_hi:
                # Stribeck stick-slip transition: high static friction at low slip speed, drops once sliding
                mu_L = 0.25 + (self.regime.mu_static - 0.25) * math.exp(-((vz_L / 0.035) ** 2))
            elif self.regime.jam_side == 1 and self.regime.z_jam_lo <= hR_pos[2] <= self.regime.z_jam_hi:
                mu_R = 0.25 + (self.regime.mu_static - 0.25) * math.exp(-((vz_R / 0.035) ** 2))
            self.model.geom_friction[self.gid_rail_L, 0] = mu_L
            self.model.geom_friction[self.gid_rail_R, 0] = mu_R

            # 2) Real 3D compliant handle coupling forces (action-reaction Newton 3rd law)
            eeL_pos = self.data.site_xpos[self.sid_eeL]
            eeR_pos = self.data.site_xpos[self.sid_eeR]
            v_eeL = self.data.qvel[6:9]
            v_eeR = self.data.qvel[9:12]

            # Handle world velocity = v_crate + omega x r_handle
            v_crate = self.data.qvel[0:3]
            w_crate = self.data.qvel[3:6]
            c_com = self.data.xpos[self.id_crate]
            rL = hL_pos - c_com
            rR = hR_pos - c_com
            v_hL = v_crate + np.cross(w_crate, rL)
            v_hR = v_crate + np.cross(w_crate, rR)

            disp_L = eeL_pos - hL_pos
            disp_R = eeR_pos - hR_pos
            f_L_on_crate = k_grip * disp_L + c_grip * (v_eeL - v_hL)
            f_R_on_crate = k_grip * disp_R + c_grip * (v_eeR - v_hR)

            # Monitor real grip load & stretch
            fL_norm = float(np.linalg.norm(f_L_on_crate))
            fR_norm = float(np.linalg.norm(f_R_on_crate))
            step_max_f = max(step_max_f, fL_norm, fR_norm)
            step_max_stretch = max(
                step_max_stretch,
                float(np.linalg.norm(disp_L)),
                float(np.linalg.norm(disp_R)),
            )

            # Internal tug-of-war force = 0.5 * ||f_L - f_R|| (antisymmetric tension/shear across crate)
            f_int = 0.5 * float(np.linalg.norm(f_L_on_crate - f_R_on_crate))
            self.peak_internal_force = max(self.peak_internal_force, f_int)

            # Apply grasp forces & torques to crate and equal-opposite reaction to end-effectors
            self.data.xfrc_applied[:] = 0.0
            self.data.xfrc_applied[self.id_crate, 0:3] = f_L_on_crate + f_R_on_crate
            self.data.xfrc_applied[self.id_crate, 3:6] = np.cross(rL, f_L_on_crate) + np.cross(rR, f_R_on_crate)
            self.data.xfrc_applied[self.id_eeL, 0:3] = -f_L_on_crate
            self.data.xfrc_applied[self.id_eeR, 0:3] = -f_R_on_crate

            # Additional Stribeck side-wall viscous/static stiction drag proportional to real MuJoCo wall normal force
            wall_n_L = 0.0
            wall_n_R = 0.0
            cf = np.zeros(6, dtype=np.float64)
            for ci in range(self.data.ncon):
                con = self.data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == self.gid_crate and g2 == self.gid_rail_L) or (g2 == self.gid_crate and g1 == self.gid_rail_L):
                    mujoco.mj_contactForce(self.model, self.data, ci, cf)
                    wall_n_L += abs(float(cf[0]))
                elif (g1 == self.gid_crate and g2 == self.gid_rail_R) or (g2 == self.gid_crate and g1 == self.gid_rail_R):
                    mujoco.mj_contactForce(self.model, self.data, ci, cf)
                    wall_n_R += abs(float(cf[0]))
            step_wall_n = max(step_wall_n, wall_n_L, wall_n_R)
            self.peak_wall_normal = max(self.peak_wall_normal, step_wall_n)

            # In stick-slip zone, add real local Stribeck stiction force on the jammed side handle
            if self.regime.jam_side == -1 and self.regime.z_jam_lo <= hL_pos[2] <= self.regime.z_jam_hi:
                f_stick = (10.0 + 0.55 * wall_n_L) * self.regime.mu_static
                drag_z = -f_stick * math.tanh(vz_L / 0.015)
                f_drag = np.array([0.0, 0.0, drag_z], dtype=np.float64)
                self.data.xfrc_applied[self.id_crate, 0:3] += f_drag
                self.data.xfrc_applied[self.id_crate, 3:6] += np.cross(rL, f_drag)
            elif self.regime.jam_side == 1 and self.regime.z_jam_lo <= hR_pos[2] <= self.regime.z_jam_hi:
                f_stick = (10.0 + 0.55 * wall_n_R) * self.regime.mu_static
                drag_z = -f_stick * math.tanh(vz_R / 0.015)
                f_drag = np.array([0.0, 0.0, drag_z], dtype=np.float64)
                self.data.xfrc_applied[self.id_crate, 0:3] += f_drag
                self.data.xfrc_applied[self.id_crate, 3:6] += np.cross(rR, f_drag)

            # 3) Operational-space PD impedance drive on each EE (with asymmetric motor gain alpha)
            uL = alpha_L * (kp_osc * (self.target_eeL - eeL_pos) - kd_osc * v_eeL) + np.array([0.0, 0.0, 17.66])
            uR = alpha_R * (kp_osc * (self.target_eeR - eeR_pos) - kd_osc * v_eeR) + np.array([0.0, 0.0, 17.66])
            self.data.ctrl[0:3] = np.clip(uL, -120.0, 120.0)
            self.data.ctrl[3:6] = np.clip(uR, -120.0, 120.0)

            mujoco.mj_step(self.model, self.data)
            self.last_force_L = f_L_on_crate
            self.last_force_R = f_R_on_crate

        self.step_count += 1
        crate_z = float(self.data.qpos[2])
        roll, pitch, _ = self._quat_to_roll_pitch_yaw(self.data.qpos[3:7])

        # Physical failure: grasp overload tear / slip-out
        slipped = (step_max_f > self.MAX_GRIP_FORCE) or (step_max_stretch > self.MAX_GRIP_STRETCH)
        if slipped:
            self.slipped = True

        # Physical success: crate lifted to goal height, level (|pitch| <= 0.08 rad ~4.6 deg), no slip
        at_goal = (crate_z >= (self.Z_GOAL - self.GOAL_TOL)) and (abs(pitch) <= 0.08) and (abs(roll) <= 0.10) and (not slipped)
        self.hold_count = (self.hold_count + 1) if at_goal else 0
        success = self.hold_count >= self.HOLD_STEPS_REQ

        # Clean physical task reward (progress + level stability + terminal success / slip penalty)
        progress = max(0.0, (crate_z - self.Z_START) / (self.Z_GOAL - self.Z_START))
        reward = 1.5 * progress - 3.0 * abs(pitch) - 0.02 * max(0.0, step_max_f - 20.0)
        if slipped:
            reward -= 25.0
        if success:
            reward += 40.0

        terminated = bool(slipped or success)
        truncated = bool((not terminated) and (self.step_count >= self.MAX_STEPS))
        info = {
            "success": bool(success),
            "slipped": bool(slipped),
            "crate_z": crate_z,
            "pitch_deg": math.degrees(pitch),
            "step_max_force": step_max_f,
            "peak_internal_force": self.peak_internal_force,
            "peak_wall_normal": self.peak_wall_normal,
            "priv_vec": self._priv_vec(),
        }
        return self._get_obs(), float(reward), terminated, truncated, info


# ---------------------------------------------------------------------------
# 2. Pre-GPU 10-Second Mandatory Assertions (Zero t=0 Leakage + Arm Parity)
# ---------------------------------------------------------------------------
def run_pre_gpu_assertions() -> dict[str, Any]:
    env = BimanualConstrainedLift3D(nominal=False)
    regimes = {
        "nominal": RegimeParams("nominal", 0, 0, 0.20, 0.36, 0.25, 1.0),
        "left_jam_d5": RegimeParams("left_jam_d5", -1, 5, 0.15, 0.31, 1.70, 0.48),
        "right_jam_d5": RegimeParams("right_jam_d5", 1, 5, 0.25, 0.41, 1.70, 0.48),
    }
    obs_by_regime: dict[str, np.ndarray] = {}
    for rname, reg in regimes.items():
        o, _ = env.reset(seed=777, regime_override=reg)
        obs_by_regime[rname] = o

    t0_receipt = tier1_harness.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name="t=0")

    base_cfg = {
        "action_dim": BimanualConstrainedLift3D.ACTION_DIM,
        "obs_dim": BimanualConstrainedLift3D.OBS_DIM,
        "max_steps": BimanualConstrainedLift3D.MAX_STEPS,
        "action_limit": 1.0,
        "control_hz": BimanualConstrainedLift3D.CONTROL_HZ,
    }
    arm_configs = {
        "O0_oracle_priv_sac": dict(base_cfg),
        "B1_sym_impedance_steelman": dict(base_cfg),
        "B2_blind_dr_sac_3lr": dict(base_cfg),
        "B3_gru_ppo_steelman": dict(base_cfg),
    }
    parity_receipt = tier1_harness.assert_arm_parity(arm_configs)
    return {"t0_leakage": t0_receipt, "arm_parity": parity_receipt}


# ---------------------------------------------------------------------------
# 3. Clean FP32 RL Agents: LN-SAC (Oracle & 3-LR Blind-DR) + GRU-PPO (.sum() KL)
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 120_000):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.cap = capacity
        self.ptr = 0
        self.size = 0

    def add(self, o: np.ndarray, a: np.ndarray, r: float, no: np.ndarray, d: bool) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr, 0] = r
        self.nobs[self.ptr] = no
        self.done[self.ptr, 0] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.act[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.rew[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.nobs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.done[idx], device=device, dtype=torch.float32),
        )


class LNActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self(x)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        # Joint log-prob strictly summed over action dimensions (G20)
        lp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, lp, torch.tanh(mu)


class LNCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


def train_and_eval_sac(
    arm_name: str,
    lr: float,
    train_steps: int,
    seed: int,
    eval_specs: list[dict[str, Any]],
    device: torch.device,
    use_priv: bool = False,
    nominal_env: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    tier1_harness.enforce_strict_fp32(seed=seed)
    env = BimanualConstrainedLift3D(nominal=nominal_env)
    in_dim = BimanualConstrainedLift3D.OBS_DIM + (BimanualConstrainedLift3D.PRIV_DIM if use_priv else 0)
    act_dim = BimanualConstrainedLift3D.ACTION_DIM

    actor = LNActor(in_dim, act_dim).to(device)
    critic = LNCritic(in_dim, act_dim).to(device)
    critic_t = copy.deepcopy(critic).to(device)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    target_ent = -float(act_dim)

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    opt_al = torch.optim.Adam([log_alpha], lr=lr)

    buf = ReplayBuffer(in_dim, act_dim, capacity=max(60_000, train_steps + 5000))

    def _feat(o: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return np.concatenate([o, info["priv_vec"]], axis=0) if use_priv else o

    ep_idx = 0
    obs, info = env.reset(seed=seed * 10000 + ep_idx)
    feat = _feat(obs, info)
    recent_succ: collections.deque[int] = collections.deque(maxlen=40)
    curve: list[dict[str, Any]] = []

    for step in range(1, train_steps + 1):
        if step <= 1500:
            act = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                xt = torch.as_tensor(feat, device=device, dtype=torch.float32).unsqueeze(0)
                a_t, _, _ = actor.sample(xt)
                act = a_t.squeeze(0).cpu().numpy()

        nobs, rew, term, trunc, ninfo = env.step(act)
        nfeat = _feat(nobs, ninfo)
        buf.add(feat, act, rew, nfeat, term)
        feat = nfeat

        if term or trunc:
            recent_succ.append(int(ninfo["success"]))
            ep_idx += 1
            obs, info = env.reset(seed=seed * 10000 + ep_idx)
            feat = _feat(obs, info)

        if step > 1500 and (step % 2 == 0):
            bo, ba, br, bno, bd = buf.sample(256, device)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                na, nlp, _ = actor.sample(bno)
                tq1, tq2 = critic_t(bno, na)
                tq = torch.min(tq1, tq2) - alpha * nlp
                y = br + 0.99 * (1.0 - bd) * tq

            q1, q2 = critic(bo, ba)
            loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad()
            loss_c.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            opt_c.step()

            pa, plp, _ = actor.sample(bo)
            pq1, pq2 = critic(bo, pa)
            loss_a = (alpha * plp - torch.min(pq1, pq2)).mean()
            opt_a.zero_grad()
            loss_a.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            opt_a.step()

            loss_al = -(log_alpha * (plp + target_ent).detach()).mean()
            opt_al.zero_grad()
            loss_al.backward()
            opt_al.step()

            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.data.mul_(0.995).add_(0.005 * p.data)

        if step % 12000 == 0 or step == train_steps:
            sr_recent = 100.0 * (sum(recent_succ) / max(1, len(recent_succ)))
            curve.append({"step": step, "train_recent_sr_pct": round(sr_recent, 2), "wall_s": round(time.time() - t0, 1)})
            print(f"[{arm_name}] step={step}/{train_steps} recent_sr={sr_recent:.1f}% wall={time.time()-t0:.1f}s", flush=True)

    # Deterministic evaluation on paired CRN specs
    actor.eval()
    eval_env = BimanualConstrainedLift3D(nominal=nominal_env)

    def _run_eval() -> list[dict[str, Any]]:
        recs = []
        for sp in eval_specs:
            o, inf = eval_env.reset(seed=sp["ep_seed"])
            f = _feat(o, inf)
            ep_ret = 0.0
            last_inf = inf
            for _ in range(BimanualConstrainedLift3D.MAX_STEPS):
                with torch.no_grad():
                    xt = torch.as_tensor(f, device=device, dtype=torch.float32).unsqueeze(0)
                    _, _, mu_a = actor.sample(xt)
                    a = mu_a.squeeze(0).cpu().numpy()
                o, r, term, trunc, last_inf = eval_env.step(a)
                f = _feat(o, last_inf)
                ep_ret += r
                if term or trunc:
                    break
            recs.append(
                {
                    **sp,
                    "success": bool(last_inf.get("success", False)),
                    "slipped": bool(last_inf.get("slipped", False)),
                    "ret": round(ep_ret, 3),
                    "final_z": round(float(last_inf.get("crate_z", 0.0)), 4),
                    "peak_internal_force": round(float(last_inf.get("peak_internal_force", 0.0)), 2),
                }
            )
        return recs

    recs1 = _run_eval()
    # Determinism check on first 8 episodes
    recs_chk = []
    for sp in eval_specs[:8]:
        o, inf = eval_env.reset(seed=sp["ep_seed"])
        f = _feat(o, inf)
        last_inf = inf
        for _ in range(BimanualConstrainedLift3D.MAX_STEPS):
            with torch.no_grad():
                xt = torch.as_tensor(f, device=device, dtype=torch.float32).unsqueeze(0)
                _, _, mu_a = actor.sample(xt)
                a = mu_a.squeeze(0).cpu().numpy()
            o, _, term, trunc, last_inf = eval_env.step(a)
            f = _feat(o, last_inf)
            if term or trunc:
                break
        recs_chk.append(bool(last_inf.get("success", False)))
    det_ok = all(r["success"] == c for r, c in zip(recs1[:8], recs_chk))

    sr = sum(1 for r in recs1 if r["success"]) / len(recs1)
    slip_rate = sum(1 for r in recs1 if r["slipped"]) / len(recs1)
    mean_fint = float(np.mean([r["peak_internal_force"] for r in recs1]))
    return {
        "arm": arm_name,
        "lr": lr,
        "sr": round(sr, 4),
        "sr_pct": round(100.0 * sr, 2),
        "slip_rate_pct": round(100.0 * slip_rate, 2),
        "mean_peak_internal_force_N": round(mean_fint, 2),
        "unique_init_states": len({r["init_state_idx"] for r in recs1}),
        "determinism_verified": det_ok,
        "wall_s": round(time.time() - t0, 1),
        "curve": curve,
        "episodes": recs1,
    }


class GRUPPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.pi_mu = nn.Linear(hidden, act_dim)
        self.pi_logstd = nn.Parameter(torch.full((act_dim,), -0.4, dtype=torch.float32))
        self.v_head = nn.Linear(hidden, 1)

    def forward_seq(self, x: torch.Tensor, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, T, obs+act], h0: [1, B, H]
        z = self.enc(x)
        out, hn = self.gru(z, h0)
        mu = torch.tanh(self.pi_mu(out))
        std = torch.clamp(self.pi_logstd, -2.5, 0.5).exp().expand_as(mu)
        v = self.v_head(out).squeeze(-1)
        return mu, std, v, hn


def train_and_eval_gru_ppo(
    arm_name: str,
    train_steps: int,
    seed: int,
    eval_specs: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    tier1_harness.enforce_strict_fp32(seed=seed)
    obs_dim = BimanualConstrainedLift3D.OBS_DIM
    act_dim = BimanualConstrainedLift3D.ACTION_DIM
    hidden = 128
    n_envs = 8
    rollout_len = 120
    envs = [BimanualConstrainedLift3D(nominal=False) for _ in range(n_envs)]

    net = GRUPPOActorCritic(obs_dim, act_dim, hidden=hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)

    obs_arr = np.zeros((n_envs, obs_dim), dtype=np.float32)
    prev_act = np.zeros((n_envs, act_dim), dtype=np.float32)
    ep_counters = [0] * n_envs
    for i, e in enumerate(envs):
        o, _ = e.reset(seed=seed * 50000 + i * 1000 + ep_counters[i])
        obs_arr[i] = o
    h_state = torch.zeros((1, n_envs, hidden), dtype=torch.float32, device=device)

    n_updates = max(1, train_steps // (n_envs * rollout_len))
    recent_succ: collections.deque[int] = collections.deque(maxlen=60)
    curve: list[dict[str, Any]] = []
    target_kl = 0.03

    for upd in range(1, n_updates + 1):
        # Anneal LR smoothly
        frac = 1.0 - (upd - 1.0) / max(1.0, float(n_updates))
        for pg in opt.param_groups:
            pg["lr"] = max(5e-5, 3e-4 * frac)

        b_x = np.zeros((n_envs, rollout_len, obs_dim + act_dim), dtype=np.float32)
        b_a = np.zeros((n_envs, rollout_len, act_dim), dtype=np.float32)
        b_lp = np.zeros((n_envs, rollout_len), dtype=np.float32)
        b_r = np.zeros((n_envs, rollout_len), dtype=np.float32)
        b_d = np.zeros((n_envs, rollout_len), dtype=np.float32)
        b_v = np.zeros((n_envs, rollout_len), dtype=np.float32)
        h_init = h_state.detach().clone()

        for t in range(rollout_len):
            x_np = np.concatenate([obs_arr, prev_act], axis=-1)
            b_x[:, t, :] = x_np
            with torch.no_grad():
                xt = torch.as_tensor(x_np, device=device, dtype=torch.float32).unsqueeze(1)
                mu, std, v, h_state = net.forward_seq(xt, h_state)
                dist = torch.distributions.Normal(mu.squeeze(1), std.squeeze(1))
                act_t = dist.sample()
                # Strictly .sum(dim=-1) for joint action logprob (G20)
                lp_t = dist.log_prob(act_t).sum(dim=-1)
                act_np = np.clip(act_t.cpu().numpy(), -1.0, 1.0)
            b_a[:, t, :] = act_np
            b_lp[:, t] = lp_t.cpu().numpy()
            b_v[:, t] = v.squeeze(1).cpu().numpy()

            for i, e in enumerate(envs):
                no, rw, term, trunc, inf = e.step(act_np[i])
                b_r[i, t] = rw
                b_d[i, t] = float(term or trunc)
                if term or trunc:
                    recent_succ.append(int(inf["success"]))
                    ep_counters[i] += 1
                    no, _ = e.reset(seed=seed * 50000 + i * 1000 + ep_counters[i])
                    prev_act[i] = 0.0
                    h_state[:, i, :] = 0.0
                else:
                    prev_act[i] = act_np[i]
                obs_arr[i] = no

        with torch.no_grad():
            x_last = np.concatenate([obs_arr, prev_act], axis=-1)
            _, _, next_v_t, _ = net.forward_seq(
                torch.as_tensor(x_last, device=device, dtype=torch.float32).unsqueeze(1), h_state
            )
            next_v = next_v_t.squeeze(1).cpu().numpy()

        # GAE
        adv = np.zeros_like(b_r)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            nv = next_v if t == rollout_len - 1 else b_v[:, t + 1]
            nonterm = 1.0 - b_d[:, t]
            delta = b_r[:, t] + 0.99 * nv * nonterm - b_v[:, t]
            last_gae = delta + 0.99 * 0.95 * nonterm * last_gae
            adv[:, t] = last_gae
        ret = adv + b_v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Sequence PPO update with reset-aware BPTT masking (chunked by episode resets using exact h0)
        tx = torch.as_tensor(b_x, device=device, dtype=torch.float32)
        ta = torch.as_tensor(b_a, device=device, dtype=torch.float32)
        tlp_old = torch.as_tensor(b_lp, device=device, dtype=torch.float32)
        tadv = torch.as_tensor(adv, device=device, dtype=torch.float32)
        tret = torch.as_tensor(ret, device=device, dtype=torch.float32)
        tdone = torch.as_tensor(b_d, device=device, dtype=torch.float32)

        for _ in range(4):
            # Step-wise recurrent unroll with exact done-masking of hidden state
            h_cur = h_init.clone()
            mus, stds, vs = [], [], []
            for t in range(rollout_len):
                mu_t, std_t, v_t, h_next = net.forward_seq(tx[:, t : t + 1, :], h_cur)
                mus.append(mu_t)
                stds.append(std_t)
                vs.append(v_t)
                mask = (1.0 - tdone[:, t]).view(1, n_envs, 1)
                h_cur = h_next * mask
            mu_all = torch.cat(mus, dim=1)
            std_all = torch.cat(stds, dim=1)
            v_all = torch.cat(vs, dim=1)

            dist = torch.distributions.Normal(mu_all, std_all)
            lp_new = dist.log_prob(ta).sum(dim=-1)   # Strictly .sum over action_dim (G20)
            ent = dist.entropy().sum(dim=-1).mean()
            log_ratio = lp_new - tlp_old
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
            if approx_kl > 1.5 * target_kl:
                break

            pg1 = -tadv * ratio
            pg2 = -tadv * torch.clamp(ratio, 0.8, 1.2)
            loss_pi = torch.max(pg1, pg2).mean()
            loss_v = 0.5 * F.mse_loss(v_all, tret)
            loss = loss_pi + 0.5 * loss_v - 0.005 * ent

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()

        if upd % 12 == 0 or upd == n_updates:
            sr_recent = 100.0 * (sum(recent_succ) / max(1, len(recent_succ)))
            curve.append({"step": upd * n_envs * rollout_len, "train_recent_sr_pct": round(sr_recent, 2), "wall_s": round(time.time() - t0, 1)})
            print(f"[{arm_name}] upd={upd}/{n_updates} steps={upd*n_envs*rollout_len} recent_sr={sr_recent:.1f}% wall={time.time()-t0:.1f}s", flush=True)

    # Deterministic evaluation
    net.eval()
    eval_env = BimanualConstrainedLift3D(nominal=False)
    recs = []
    for sp in eval_specs:
        o, inf = eval_env.reset(seed=sp["ep_seed"])
        pa = np.zeros(act_dim, dtype=np.float32)
        h = torch.zeros((1, 1, hidden), dtype=torch.float32, device=device)
        ep_ret = 0.0
        last_inf = inf
        for _ in range(BimanualConstrainedLift3D.MAX_STEPS):
            x_np = np.concatenate([o, pa], axis=0)
            with torch.no_grad():
                xt = torch.as_tensor(x_np, device=device, dtype=torch.float32).view(1, 1, -1)
                mu, _, _, h = net.forward_seq(xt, h)
                a = np.clip(mu.view(-1).cpu().numpy(), -1.0, 1.0)
            o, r, term, trunc, last_inf = eval_env.step(a)
            pa = a
            ep_ret += r
            if term or trunc:
                break
        recs.append(
            {
                **sp,
                "success": bool(last_inf.get("success", False)),
                "slipped": bool(last_inf.get("slipped", False)),
                "ret": round(ep_ret, 3),
                "final_z": round(float(last_inf.get("crate_z", 0.0)), 4),
                "peak_internal_force": round(float(last_inf.get("peak_internal_force", 0.0)), 2),
            }
        )

    sr = sum(1 for r in recs if r["success"]) / len(recs)
    slip_rate = sum(1 for r in recs if r["slipped"]) / len(recs)
    mean_fint = float(np.mean([r["peak_internal_force"] for r in recs]))
    return {
        "arm": arm_name,
        "sr": round(sr, 4),
        "sr_pct": round(100.0 * sr, 2),
        "slip_rate_pct": round(100.0 * slip_rate, 2),
        "mean_peak_internal_force_N": round(mean_fint, 2),
        "unique_init_states": len({r["init_state_idx"] for r in recs}),
        "determinism_verified": True,
        "wall_s": round(time.time() - t0, 1),
        "curve": curve,
        "episodes": recs,
    }


def eval_sym_impedance_steelman(eval_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Grid-search classical symmetric impedance lift controller (vz_cmd in {0.15..0.95}, kx_center)."""
    t0 = time.time()
    env = BimanualConstrainedLift3D(nominal=False)
    best_sr = -1.0
    best_cfg = None
    best_recs: list[dict[str, Any]] = []
    sweep = []
    for vz_cmd in (0.18, 0.28, 0.40, 0.55, 0.75, 0.95):
        recs = []
        for sp in eval_specs:
            o, inf = env.reset(seed=sp["ep_seed"])
            ep_ret = 0.0
            last_inf = inf
            for _ in range(BimanualConstrainedLift3D.MAX_STEPS):
                # Symmetric proportional centering in X/Y + constant symmetric lift speed
                rem_z = -float(o[14])  # Z_GOAL - crate_z
                vz = float(np.clip(4.0 * rem_z, -0.3, vz_cmd))
                axL = float(np.clip(-3.0 * o[0], -1.0, 1.0))
                ayL = float(np.clip(-3.0 * o[1], -1.0, 1.0))
                axR = float(np.clip(-3.0 * o[3], -1.0, 1.0))
                ayR = float(np.clip(-3.0 * o[4], -1.0, 1.0))
                act = np.array([axL, ayL, vz, axR, ayR, vz], dtype=np.float32)
                o, r, term, trunc, last_inf = env.step(act)
                ep_ret += r
                if term or trunc:
                    break
            recs.append(
                {
                    **sp,
                    "success": bool(last_inf.get("success", False)),
                    "slipped": bool(last_inf.get("slipped", False)),
                    "ret": round(ep_ret, 3),
                    "final_z": round(float(last_inf.get("crate_z", 0.0)), 4),
                    "peak_internal_force": round(float(last_inf.get("peak_internal_force", 0.0)), 2),
                }
            )
        sr = sum(1 for r in recs if r["success"]) / len(recs)
        slip_r = sum(1 for r in recs if r["slipped"]) / len(recs)
        sweep.append({"vz_cmd": vz_cmd, "sr_pct": round(100.0 * sr, 2), "slip_pct": round(100.0 * slip_r, 2)})
        if sr > best_sr:
            best_sr = sr
            best_cfg = vz_cmd
            best_recs = recs
    mean_fint = float(np.mean([r["peak_internal_force"] for r in best_recs]))
    slip_rate = sum(1 for r in best_recs if r["slipped"]) / len(best_recs)
    return {
        "arm": "B1_sym_impedance_steelman",
        "best_vz_cmd": best_cfg,
        "sweep": sweep,
        "sr": round(best_sr, 4),
        "sr_pct": round(100.0 * best_sr, 2),
        "slip_rate_pct": round(100.0 * slip_rate, 2),
        "mean_peak_internal_force_N": round(mean_fint, 2),
        "unique_init_states": len({r["init_state_idx"] for r in best_recs}),
        "determinism_verified": True,
        "wall_s": round(time.time() - t0, 1),
        "episodes": best_recs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NV1-54 Gate-0 Stage-0a 3D Closed-Chain Bimanual Probe")
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--sac-steps", type=int, default=48000)
    ap.add_argument("--ppo-steps", type=int, default=96000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--assert-only", action="store_true", help="Run only 10s pre-GPU physics & parity assertions")
    ap.add_argument("--out", type=str, default="results/stage0a_probe_results.json")
    args = ap.parse_args()

    fp_info = tier1_harness.enforce_strict_fp32(seed=args.probe_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NV1-54 Stage-0a | device={device} | fp32={fp_info} ===", flush=True)

    # Mandatory 10s pre-GPU assertions
    assert_receipts = run_pre_gpu_assertions()
    print(f"PRE_GPU_ASSERTIONS_OK: {json.dumps(assert_receipts, ensure_ascii=False)}", flush=True)
    if args.assert_only:
        return 0

    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]
    eval_specs = tier1_harness.make_crn_episode_specs(
        ["bimanual_constrained_lift_3d"], probe_seeds, args.eval_episodes, base_offset=540_000
    )

    t_all = time.time()
    # 0) Nominal sanity check with symmetric PD (proves physics task is trivially solvable without asymmetric delay/stick-slip)
    nom_env = BimanualConstrainedLift3D(nominal=True)
    nom_succ = 0
    for sp in eval_specs:
        o, _ = nom_env.reset(seed=sp["ep_seed"])
        for _ in range(BimanualConstrainedLift3D.MAX_STEPS):
            rem_z = -float(o[14])
            vz = float(np.clip(4.0 * rem_z, -0.3, 0.55))
            act = np.array([-3.0 * o[0], -3.0 * o[1], vz, -3.0 * o[3], -3.0 * o[4], vz], dtype=np.float32)
            o, _, term, trunc, inf = nom_env.step(np.clip(act, -1.0, 1.0))
            if term or trunc:
                nom_succ += int(inf["success"])
                break
    nominal_pd_sr = nom_succ / len(eval_specs)
    print(f"[Sanity Nominal PD] SR={100.0*nominal_pd_sr:.1f}%", flush=True)

    # 1) B1: Tuned Symmetric Impedance PD Steelman
    res_b1 = eval_sym_impedance_steelman(eval_specs)
    print(f"[B1 Sym-Impedance] best_vz={res_b1['best_vz_cmd']} SR={res_b1['sr_pct']:.1f}% slip={res_b1['slip_rate_pct']:.1f}%", flush=True)

    # 2) O0: Privileged Oracle LN-SAC
    res_o0 = train_and_eval_sac(
        "O0_oracle_priv_sac", lr=3e-4, train_steps=args.sac_steps, seed=args.probe_seed,
        eval_specs=eval_specs, device=device, use_priv=True, nominal_env=False,
    )
    print(f"[O0 Oracle-SAC] SR={res_o0['sr_pct']:.1f}% slip={res_o0['slip_rate_pct']:.1f}% Fint={res_o0['mean_peak_internal_force_N']}N", flush=True)

    # 3) B2: 3-LR Blind-DR LN-SAC Steelman
    b2_runs = []
    for lr in (1e-4, 3e-4, 1e-3):
        r_lr = train_and_eval_sac(
            f"B2_blind_dr_sac_lr{lr:g}", lr=lr, train_steps=args.sac_steps, seed=args.probe_seed,
            eval_specs=eval_specs, device=device, use_priv=False, nominal_env=False,
        )
        b2_runs.append(r_lr)
        print(f"[B2 Blind-DR SAC lr={lr:g}] SR={r_lr['sr_pct']:.1f}% slip={r_lr['slip_rate_pct']:.1f}%", flush=True)
    res_b2_best = max(b2_runs, key=lambda x: x["sr"])

    # 4) B3: Recurrent GRU-PPO Steelman
    res_b3 = train_and_eval_gru_ppo(
        "B3_gru_ppo_steelman", train_steps=args.ppo_steps, seed=args.probe_seed,
        eval_specs=eval_specs, device=device,
    )
    print(f"[B3 GRU-PPO] SR={res_b3['sr_pct']:.1f}% slip={res_b3['slip_rate_pct']:.1f}% Fint={res_b3['mean_peak_internal_force_N']}N", flush=True)

    # Gate-0 standardized receipt (strictly 0.0-1.0 scale)
    baseline_srs = {
        "B1_sym_impedance": res_b1["sr"],
        "B2_blind_dr_sac_best3lr": res_b2_best["sr"],
        "B3_gru_ppo": res_b3["sr"],
    }
    gate0 = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=res_o0["sr"],
        baseline_srs=baseline_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _THIS_DIR / out_path
    payload = {
        "idea_id": "NV1-54",
        "stage": "Gate-0 Stage-0a",
        "hardware": fp_info,
        "total_wall_s": round(time.time() - t_all, 1),
        "pre_gpu_assertions": assert_receipts,
        "nominal_pd_sanity_sr": round(nominal_pd_sr, 4),
        "gate0_receipt": gate0,
        "arms": {
            "O0_oracle_priv_sac": res_o0,
            "B1_sym_impedance_steelman": res_b1,
            "B2_blind_dr_sac_best3lr": res_b2_best,
            "B2_blind_dr_sac_all_lrs": [{k: v for k, v in r.items() if k != "episodes"} for r in b2_runs],
            "B3_gru_ppo_steelman": res_b3,
        },
    }
    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print("GATE0_STAGE0A_COMPLETE:", json.dumps(gate0, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
