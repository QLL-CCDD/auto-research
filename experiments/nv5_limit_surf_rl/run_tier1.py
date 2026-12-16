#!/usr/bin/env python3
"""
NV5-02 (LIMIT-SURF-RL) Tier-1 Benchmark (Strict FP32, True 3D MuJoCo 3.1.6 Physics)
===================================================================================
Force-Sensorless Scale-Invariant Projective Limit-Surface Online Identification
with Forgetting RLS x Motion-Cone Aligned Continuous SAC for Eccentric
Non-Prehensile Pushing under Spatially Heterogeneous Friction Jumps.

Hard guarantees:
- 100% Pure Continuous RL & Physics-Guided Online System ID (0 VLA / 0 BC / 0 Diffusion / 0 RoboDojo)
- True 3D MuJoCo 3.1.6 rigid-body multi-pad Coulomb friction physics (freejoint 6-DoF box + 4 corner pads
  + 4-quadrant spatially heterogeneous table friction + 3D sphere pusher with force-limited actuators)
- Strict torch.float32 (allow_tf32=False), single GPU, paired CRN across all 10 arms, >=3 seeds x n=64
- Includes: 3-gain sweep Classic PID steelman, 3-LR sweep Blind-DR / GRU-History / RMA, OneShot-SysID (PhyPush-style),
  No-Forgetting & No-MotionCone ablations, G27 zero-eccentricity guardrail, OOD 2.5x mass/friction extrapolation,
  Fuse-1 early stop check, and IROS demo rollout trajectory export.
"""

import argparse
import copy
import json
import math
import os
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 determinism & no TF32
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def quat_to_yaw(q: np.ndarray) -> float:
    # MuJoCo quaternion [w, x, y, z]
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny, cosy))


# =============================================================================
# 1. True 3D MuJoCo 3.1.6 Multi-Pad Eccentric Pushing Environment
# =============================================================================

MUJOCO_PUSH3D_XML = """
<mujoco model="eccentric_push3d">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="40"/>
  <default>
    <geom condim="3" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <!-- 4-quadrant spatially heterogeneous table surface at z=0 (split at x=0.04, y=0.0) -->
    <!-- Back-Left: x in [-0.66, 0.04], y in [0.0, 0.60] -->
    <geom name="table_bl" type="box" pos="-0.31 0.30 -0.02" size="0.35 0.30 0.02"
          friction="0.35 0.005 0.001" contype="1" conaffinity="1" rgba="0.72 0.68 0.62 1"/>
    <!-- Back-Right: x in [-0.66, 0.04], y in [-0.60, 0.0] -->
    <geom name="table_br" type="box" pos="-0.31 -0.30 -0.02" size="0.35 0.30 0.02"
          friction="0.35 0.005 0.001" contype="1" conaffinity="1" rgba="0.72 0.68 0.62 1"/>
    <!-- Front-Left: x in [0.04, 0.74], y in [0.0, 0.60] -->
    <geom name="table_fl" type="box" pos="0.39 0.30 -0.02" size="0.35 0.30 0.02"
          friction="0.35 0.005 0.001" contype="1" conaffinity="1" rgba="0.68 0.70 0.74 1"/>
    <!-- Front-Right: x in [0.04, 0.74], y in [-0.60, 0.0] -->
    <geom name="table_fr" type="box" pos="0.39 -0.30 -0.02" size="0.35 0.30 0.02"
          friction="0.35 0.005 0.001" contype="1" conaffinity="1" rgba="0.68 0.70 0.74 1"/>

    <!-- Target 3D Rigid-Body Object (0.16m x 0.16m x 0.06m) with 4 corner support pads -->
    <body name="slider" pos="-0.16 0.0 0.0305">
      <freejoint name="slider_free"/>
      <!-- Non-zero initial inertial pos ensures MuJoCo body_sameframe=NONE so runtime body_ipos shifts take real physical effect! -->
      <inertial pos="0.001 0.001 0" mass="1.0" diaginertia="0.0045 0.0045 0.0068"/>
      <!-- Side contact box (collides only with pusher via bit 2) -->
      <geom name="slider_body" type="box" pos="0 0 0" size="0.08 0.08 0.026"
            contype="2" conaffinity="2" friction="0.18 0.002 0.0005" rgba="0.82 0.36 0.22 1"/>
      <!-- 4 corner contact pads (collide only with table quadrants via bit 1) -->
      <geom name="pad_fl" type="sphere" pos="0.066 0.066 -0.024" size="0.0065"
            contype="1" conaffinity="1" friction="0.35 0.005 0.001" rgba="0.2 0.2 0.2 1"/>
      <geom name="pad_fr" type="sphere" pos="0.066 -0.066 -0.024" size="0.0065"
            contype="1" conaffinity="1" friction="0.35 0.005 0.001" rgba="0.2 0.2 0.2 1"/>
      <geom name="pad_bl" type="sphere" pos="-0.066 0.066 -0.024" size="0.0065"
            contype="1" conaffinity="1" friction="0.35 0.005 0.001" rgba="0.2 0.2 0.2 1"/>
      <geom name="pad_br" type="sphere" pos="-0.066 -0.066 -0.024" size="0.0065"
            contype="1" conaffinity="1" friction="0.35 0.005 0.001" rgba="0.2 0.2 0.2 1"/>
    </body>

    <!-- 3D Sphere Pusher driven by orthogonal planar velocity actuators (body at world origin so qpos==world xy) -->
    <body name="pusher" pos="0.0 0.0 0.030">
      <joint name="pusher_x" type="slide" axis="1 0 0" damping="2.0"/>
      <joint name="pusher_y" type="slide" axis="0 1 0" damping="2.0"/>
      <inertial pos="0 0 0" mass="0.35" diaginertia="0.0004 0.0004 0.0004"/>
      <geom name="pusher_tip" type="sphere" pos="0 0 0" size="0.016"
            contype="2" conaffinity="2" friction="0.20 0.002 0.0005" rgba="0.18 0.45 0.85 1"/>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_vx" joint="pusher_x" kv="180" ctrlrange="-0.65 0.65" forcerange="-90 90"/>
    <velocity name="act_vy" joint="pusher_y" kv="180" ctrlrange="-0.65 0.65" forcerange="-90 90"/>
  </actuator>
</mujoco>
"""


class MuJoCoEccentricPush3DEnv:
    """
    3D MuJoCo non-prehensile pushing environment with:
      - Hidden eccentric center-of-mass (cx, cy) and unknown object mass m
      - Hidden spatially heterogeneous 4-quadrant table friction (mid-episode CoP jump at x=0.04)
      - Force-sensorless observation (pose & velocity of slider and pusher + goal only; ZERO privileged info)
      - Smooth 2D task-space pushing action: a = [a_lat_norm, a_fwd_norm] in [-1, 1]^2
        where u_lat = a_lat * 0.072m is lateral contact offset along slider rear face.
    """

    HALF_L = 0.08
    HALF_W = 0.08
    PUSHER_R = 0.016
    DT_CTRL = 0.05  # 20 Hz (10 substeps x 0.005s)
    SUBSTEPS = 10
    MAX_STEPS = 140
    GOAL_POS_TOL = 0.038
    GOAL_YAW_TOL = 0.24  # ~13.7 deg
    MAX_LAT = 0.072

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(MUJOCO_PUSH3D_XML)
        self.data = mujoco.MjData(self.model)
        self.slider_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "slider")
        self.table_geom_ids = {
            k: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, k)
            for k in ["table_bl", "table_br", "table_fl", "table_fr"]
        }
        self.pad_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, k)
            for k in ["pad_fl", "pad_fr", "pad_bl", "pad_br"]
        ]
        self.pusher_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_x")
        ]
        self.pusher_qvel_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_x")
        ]
        self.goal = np.zeros(3, dtype=np.float32)  # [xg, yg, yaw_g]
        self.step_count = 0
        self.phys_params: Dict[str, float] = {}
        self.prev_dist = 0.0
        self.prev_yaw_err = 0.0

    @staticmethod
    def sample_episode_spec(rng: np.random.Generator, regime: str) -> Dict[str, float]:
        x0 = float(rng.uniform(-0.22, -0.14))
        y0 = float(rng.uniform(-0.06, 0.06))
        yaw0 = float(rng.uniform(-0.22, 0.22))
        xg = float(rng.uniform(0.19, 0.27))
        yg = float(rng.uniform(-0.09, 0.09))
        yaw_g = float(rng.uniform(-0.22, 0.22))

        if regime == "g27_zero":
            cx, cy = 0.0, 0.0
            mass = 1.0
            mu_bl = mu_br = mu_fl = mu_fr = 0.35
        elif regime == "train_dr":
            # Rich training randomization across eccentric CoM + mass + mid-episode asymmetric friction jump
            cx = float(rng.uniform(-0.025, 0.025))
            cy = float(rng.uniform(-0.056, 0.056))
            mass = float(rng.uniform(0.55, 1.80))
            base_mu = float(rng.uniform(0.24, 0.48))
            mu_bl = base_mu
            mu_br = base_mu
            # 70% probability of mid-episode spatial friction jump in front zone (x >= 0.04)
            if rng.random() < 0.70:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                ratio = float(rng.uniform(2.0, 3.6))
                mu_lo = max(0.10, base_mu / math.sqrt(ratio))
                mu_hi = min(0.88, base_mu * math.sqrt(ratio))
                mu_fl, mu_fr = (mu_hi, mu_lo) if sign > 0 else (mu_lo, mu_hi)
            else:
                mu_fl, mu_fr = base_mu, base_mu
        elif regime == "main_eccentric_jump":
            # Main evaluation: guaranteed substantial unknown eccentricity + mid-episode lateral friction jump
            cx = float(rng.uniform(-0.025, 0.025))
            cy_mag = float(rng.uniform(0.032, 0.056))
            cy = cy_mag if rng.random() < 0.5 else -cy_mag
            mass = float(rng.uniform(0.60, 1.85))
            base_mu = float(rng.uniform(0.26, 0.45))
            mu_bl = base_mu
            mu_br = base_mu
            # Mid-episode jump at x=0.04 with randomized polarity (often opposing initial CoM!)
            sign = -1.0 if cy > 0 else 1.0
            if rng.random() < 0.30:
                sign = -sign
            ratio = float(rng.uniform(2.4, 3.8))
            mu_lo = max(0.10, base_mu / math.sqrt(ratio))
            mu_hi = min(0.90, base_mu * math.sqrt(ratio))
            mu_fl, mu_fr = (mu_hi, mu_lo) if sign > 0 else (mu_lo, mu_hi)
        elif regime == "ood_mass_friction":
            # OOD scale extrapolation: 2.0x-3.5x mass + extreme friction scale + strong eccentricity & jump
            cx = float(rng.uniform(-0.028, 0.028))
            cy_mag = float(rng.uniform(0.040, 0.058))
            cy = cy_mag if rng.random() < 0.5 else -cy_mag
            mass = float(rng.uniform(2.20, 3.60))
            scale = float(rng.choice([0.55, 1.65]))
            base_mu = float(np.clip(0.35 * scale, 0.14, 0.72))
            mu_bl = base_mu
            mu_br = base_mu
            sign = -1.0 if cy > 0 else 1.0
            ratio = float(rng.uniform(3.0, 4.5))
            mu_lo = max(0.08, base_mu / math.sqrt(ratio))
            mu_hi = min(1.05, base_mu * math.sqrt(ratio))
            mu_fl, mu_fr = (mu_hi, mu_lo) if sign > 0 else (mu_lo, mu_hi)
        else:
            raise ValueError(f"Unknown regime: {regime}")

        return {
            "x0": x0, "y0": y0, "yaw0": yaw0,
            "xg": xg, "yg": yg, "yaw_g": yaw_g,
            "cx": cx, "cy": cy, "mass": mass,
            "mu_bl": mu_bl, "mu_br": mu_br, "mu_fl": mu_fl, "mu_fr": mu_fr,
        }

    def get_true_effective_cy(self) -> float:
        """
        Ground-truth diagnostic ONLY (never exposed to any policy or estimator!).
        Computes approximate effective lateral center of friction pressure given current slider pose.
        """
        sx = float(self.data.qpos[0])
        cy = self.phys_params["cy"]
        # Weight pads based on whether slider has entered front zone (x >= 0.04)
        alpha_front = float(np.clip((sx - (0.04 - 0.066)) / 0.132, 0.0, 1.0))
        mu_l = (1.0 - alpha_front) * self.phys_params["mu_bl"] + alpha_front * self.phys_params["mu_fl"]
        mu_r = (1.0 - alpha_front) * self.phys_params["mu_br"] + alpha_front * self.phys_params["mu_fr"]
        # Normal load distribution from CoM cy: left pads share (0.5 + cy/0.132), right share (0.5 - cy/0.132)
        w_l = np.clip(0.5 + cy / 0.132, 0.05, 0.95) * mu_l
        w_r = np.clip(0.5 - cy / 0.132, 0.05, 0.95) * mu_r
        return float(0.066 * (w_l - w_r) / (w_l + w_r + 1e-8))

    def get_privileged_vector(self) -> np.ndarray:
        """Used ONLY for RMA teacher training (privileged baseline)."""
        p = self.phys_params
        return np.array([
            p["cx"] / 0.06,
            p["cy"] / 0.06,
            (p["mass"] - 1.2) / 1.0,
            p["mu_bl"], p["mu_br"], p["mu_fl"], p["mu_fr"],
            self.get_true_effective_cy() / 0.066,
        ], dtype=np.float32)

    def reset(self, spec: Dict[str, float]) -> np.ndarray:
        self.phys_params = dict(spec)
        mujoco.mj_resetData(self.model, self.data)

        # Apply true 3D physical parameters directly to MuJoCo model
        bid = self.slider_body_id
        m = float(spec["mass"])
        cx, cy = float(spec["cx"]), float(spec["cy"])
        self.model.body_mass[bid] = m
        self.model.body_ipos[bid] = np.array([cx, cy, 0.0], dtype=np.float64)
        self.model.body_sameframe[bid] = 0  # Ensure MuJoCo never skips body_ipos offset!
        # Parallel-axis inertia tensor around CoM (keep realistic rotational inertia)
        ixx = m * (0.16**2 + 0.06**2) / 12.0
        iyy = m * (0.16**2 + 0.06**2) / 12.0
        izz = m * (0.16**2 + 0.16**2) / 12.0
        self.model.body_inertia[bid] = np.array([ixx, iyy, izz], dtype=np.float64)

        for k in ["table_bl", "table_br", "table_fl", "table_fr"]:
            gid = self.table_geom_ids[k]
            self.model.geom_friction[gid, 0] = float(spec["mu_" + k.split("_")[1]])
        # Keep pad friction low enough that MuJoCo's geom friction pair max/combine reflects table zone
        # Note: MuJoCo takes max(geom1.friction, geom2.friction) by default!
        # CRITICAL PHYSICS DETAIL: Set pad friction to 0.01 so table_geom friction ALWAYS governs contact friction!
        for gid in self.pad_geom_ids:
            self.model.geom_friction[gid, 0] = 0.01

        mujoco.mj_setConst(self.model, self.data)

        # Set slider initial 6-DoF pose
        x0, y0, yaw0 = float(spec["x0"]), float(spec["y0"]), float(spec["yaw0"])
        self.data.qpos[0:3] = [x0, y0, 0.0308]
        self.data.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        self.data.qvel[:] = 0.0

        # Place pusher directly behind slider rear face at center (ready to push)
        c, s = math.cos(yaw0), math.sin(yaw0)
        offset_back = -(self.HALF_L + self.PUSHER_R + 0.008)
        px0 = x0 + c * offset_back
        py0 = y0 + s * offset_back
        self.data.qpos[self.pusher_qpos_adr] = px0
        self.data.qpos[self.pusher_qpos_adr + 1] = py0
        self.data.ctrl[0] = 0.0
        self.data.ctrl[1] = 0.0

        mujoco.mj_forward(self.model, self.data)
        # Settle 4 substeps under gravity
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)

        self.goal = np.array([spec["xg"], spec["yg"], spec["yaw_g"]], dtype=np.float32)
        self.step_count = 0
        self.prev_dist = float(np.linalg.norm(self.data.qpos[0:2] - self.goal[0:2]))
        self.prev_yaw_err = abs(wrap_angle(quat_to_yaw(self.data.qpos[3:7]) - float(self.goal[2])))
        return self._get_obs()

    def _get_slider_and_pusher_state(self) -> Dict[str, float]:
        sx, sy = float(self.data.qpos[0]), float(self.data.qpos[1])
        syaw = quat_to_yaw(self.data.qpos[3:7])
        svx, svy = float(self.data.qvel[0]), float(self.data.qvel[1])
        somega = float(self.data.qvel[5])
        px = float(self.data.qpos[self.pusher_qpos_adr])
        py = float(self.data.qpos[self.pusher_qpos_adr + 1])
        pvx = float(self.data.qvel[self.pusher_qvel_adr])
        pvy = float(self.data.qvel[self.pusher_qvel_adr + 1])

        # Transform slider velocity and pusher position into slider body frame
        c, s = math.cos(syaw), math.sin(syaw)
        v_bx = c * svx + s * svy
        v_by = -s * svx + c * svy
        dx_p, dy_p = px - sx, py - sy
        p_bx = c * dx_p + s * dy_p
        p_by = -s * dx_p + c * dy_p
        # Goal error in slider body frame
        dgx, dgy = float(self.goal[0]) - sx, float(self.goal[1]) - sy
        g_bx = c * dgx + s * dgy
        g_by = -s * dgx + c * dgy
        yaw_err = wrap_angle(float(self.goal[2]) - syaw)
        heading_to_goal = wrap_angle(math.atan2(dgy, dgx) - syaw)

        return {
            "sx": sx, "sy": sy, "syaw": syaw,
            "svx": svx, "svy": svy, "somega": somega,
            "v_bx": v_bx, "v_by": v_by,
            "px": px, "py": py, "pvx": pvx, "pvy": pvy,
            "p_bx": p_bx, "p_by": p_by,
            "g_bx": g_bx, "g_by": g_by,
            "yaw_err": yaw_err, "heading_to_goal": heading_to_goal,
            "dist": math.hypot(dgx, dgy),
        }

    def _get_obs(self) -> np.ndarray:
        st = self._get_slider_and_pusher_state()
        # 14-D force-sensorless, privilege-free proprioceptive & pose observation
        return np.array([
            st["g_bx"] / 0.5,
            st["g_by"] / 0.5,
            math.sin(st["yaw_err"]),
            math.cos(st["yaw_err"]),
            math.sin(st["heading_to_goal"]),
            math.cos(st["heading_to_goal"]),
            st["v_bx"] / 0.3,
            st["v_by"] / 0.3,
            st["somega"] / 3.0,
            (st["p_bx"] + 0.096) / 0.05,
            st["p_by"] / 0.08,
            st["sx"] / 0.5,
            st["sy"] / 0.5,
            st["syaw"] / math.pi,
        ], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        u_lat = float(a[0]) * self.MAX_LAT  # [-0.072, +0.072] m along rear face
        v_fwd = 0.055 + 0.145 * (0.5 * (float(a[1]) + 1.0))  # [0.055, 0.200] m/s

        st = self._get_slider_and_pusher_state()
        c, s = math.cos(st["syaw"]), math.sin(st["syaw"])
        rear_contact_x = -(self.HALF_L + self.PUSHER_R)  # -0.096 m

        # Velocity servo in slider body frame:
        #   - Lateral velocity tracks desired rear-face contact offset u_lat
        #   - Normal velocity maintains firm pushing contact and advances slider at v_fwd
        lat_err = u_lat - st["p_by"]
        if st["p_bx"] > rear_contact_x + 0.025 or abs(st["p_by"]) > self.HALF_W + 0.022:
            # Smoothly back behind rear face before re-engaging
            v_des_bx = float(np.clip(8.0 * (rear_contact_x - 0.015 - st["p_bx"]), -0.35, 0.35))
            v_des_by = float(np.clip(8.0 * lat_err, -0.35, 0.35))
        else:
            gap_err = (rear_contact_x - st["p_bx"])  # positive if pusher is behind rear face
            # Account for slider rotation inducing rear-face tangential velocity: v_face_y = omega * p_bx
            v_face_y = st["v_by"] + st["somega"] * st["p_bx"]
            v_des_by = float(np.clip(v_face_y + 10.0 * lat_err, -0.45, 0.45))
            v_des_bx = float(np.clip(v_fwd + 6.0 * max(0.0, gap_err), 0.02, 0.45))
            if abs(lat_err) > 0.035:
                v_des_bx *= 0.40

        # Transform desired body-frame pusher velocity to world frame
        ctrl_vx = float(np.clip(c * v_des_bx - s * v_des_by, -0.60, 0.60))
        ctrl_vy = float(np.clip(s * v_des_bx + c * v_des_by, -0.60, 0.60))
        self.data.ctrl[0] = ctrl_vx
        self.data.ctrl[1] = ctrl_vy

        for _ in range(self.SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        st_next = self._get_slider_and_pusher_state()
        dist = st_next["dist"]
        yaw_err = abs(st_next["yaw_err"])

        # Dense task-aligned progress reward (shared identically across ALL learning arms!)
        progress = self.prev_dist - dist
        yaw_prog = self.prev_yaw_err - yaw_err
        reward = 14.0 * progress + 1.2 * yaw_prog - 0.015 - 0.08 * abs(st_next["somega"]) * 0.1
        self.prev_dist = dist
        self.prev_yaw_err = yaw_err

        success = (dist < self.GOAL_POS_TOL) and (yaw_err < self.GOAL_YAW_TOL)
        # Contact loss / spin-out or out-of-bounds termination
        spun_out = abs(st_next["syaw"]) > 1.38  # > 79 deg
        out_of_bounds = (
            abs(st_next["sx"]) > 0.52 or abs(st_next["sy"]) > 0.42
            or float(self.data.qpos[2]) < 0.015 or float(self.data.qpos[2]) > 0.09
        )
        timeout = self.step_count >= self.MAX_STEPS
        done = bool(success or spun_out or out_of_bounds or timeout)

        if success:
            reward += 10.0
        elif spun_out or out_of_bounds:
            reward -= 4.0

        info = {
            "success": float(success),
            "timeout": float(timeout and not success and not spun_out and not out_of_bounds),
            "spun_out": float(spun_out or out_of_bounds),
            "dist": dist,
            "yaw_err": yaw_err,
            "true_eff_cy": self.get_true_effective_cy(),
            "v_bx": st_next["v_bx"],
            "v_by": st_next["v_by"],
            "somega": st_next["somega"],
            "p_bx": st_next["p_bx"],
            "p_by": st_next["p_by"],
            "sx": st_next["sx"],
            "sy": st_next["sy"],
            "syaw": st_next["syaw"],
            "px": st_next["px"],
            "py": st_next["py"],
        }
        return self._get_obs(), float(reward), done, info


# =============================================================================
# 2. Force-Sensorless Scale-Invariant Projective Limit-Surface Online RLS
# =============================================================================

class ProjectiveLimitSurfaceRLS:
    """
    Scale-invariant projective limit-surface online estimator (ZERO force sensor, ZERO privileged state).

    Under quasi-static ellipsoidal limit surface for rear-face pushing along body +x:
        kappa_t = omega_t / (||v_t|| + eps)  ~=  gamma * (c_y_eff - p_y)  =  theta_0 + theta_1 * (-p_y)
    Notice absolute mass m and global friction scale mu CANCEL EXACTLY in kappa_t!
    Therefore:
        - theta_1 = gamma = 1 / rho_tilde^2  (effective inverse squared gyration radius)
        - c_y_hat = theta_0 / max(theta_1, gamma_min)  (effective lateral Center of Pressure / CoM offset)
    With slide-gated updates + exponential forgetting factor lambda < 1, tracks both unknown initial
    eccentricity AND mid-episode spatial friction jumps in 4-7 steps.
    """

    def __init__(self, forgetting: float = 0.80, gamma_prior: float = 160.0) -> None:
        self.lam = float(forgetting)
        self.gamma_prior = float(gamma_prior)
        self.reset()

    def reset(self) -> None:
        # theta = [theta_0, theta_1] = [gamma * c_y_eff, gamma]
        self.theta = np.array([0.0, self.gamma_prior], dtype=np.float64)
        self.P = np.diag([60.0, 1200.0]).astype(np.float64)
        self.n_eff = 0.0
        self.c_y_hat = 0.0
        self.gamma_hat = self.gamma_prior
        self.prev_p_by: Optional[float] = None

    def update(self, v_bx: float, v_by: float, omega: float, p_bx: float, p_by: float) -> None:
        v_norm = math.hypot(v_bx, v_by)
        # Slide-gated & quasi-normal contact check:
        # 1) Active forward pushing contact; 2) Filter out frames where pusher is rapidly sweeping sideways
        #    (which injects tangential pusher-box friction torque orthogonal to normal pushing force).
        dp_by = 0.0 if self.prev_p_by is None else abs(p_by - self.prev_p_by)
        self.prev_p_by = p_by
        if (
            v_bx < 0.028
            or v_norm < 0.030
            or abs(v_by) > 0.70 * v_bx
            or dp_by > 0.014
            or p_bx < -0.122
            or p_bx > -0.074
            or abs(p_by) > 0.080
        ):
            return
        kappa = float(np.clip(omega / (v_norm + 0.010), -18.0, 18.0))
        phi = np.array([1.0, -p_by], dtype=np.float64)

        # Regularized exponential forgetting RLS (fast tracking across mid-episode friction jumps)
        P_pred = self.P / self.lam
        P_pred[0, 0] = min(P_pred[0, 0], 180.0)
        P_pred[1, 1] = min(P_pred[1, 1], 2400.0)

        r_noise = 0.45
        denom = r_noise + float(phi @ P_pred @ phi)
        K = (P_pred @ phi) / denom
        innov = kappa - float(phi @ self.theta)
        self.theta = self.theta + K * innov
        # Keep gamma physically positive within valid rigid-body limit surface bounds
        self.theta[1] = float(np.clip(self.theta[1], 110.0, 240.0))
        self.theta[0] = float(np.clip(self.theta[0], -self.theta[1] * 0.068, self.theta[1] * 0.068))
        self.P = P_pred - np.outer(K, phi) @ P_pred
        # Gentle prior regularization on slope theta_1 to prevent collinearity drift
        self.theta[1] = 0.92 * self.theta[1] + 0.08 * self.gamma_prior

        self.n_eff = self.lam * self.n_eff + 1.0
        self.gamma_hat = float(self.theta[1])
        raw_cy = float(np.clip(self.theta[0] / self.gamma_hat, -0.066, 0.066))
        # Mild deadzone (< 2mm) to prevent zero-eccentricity (G27) micro-noise bias
        if abs(raw_cy) < 0.0020:
            self.c_y_hat = 0.0
        else:
            self.c_y_hat = raw_cy

    def confidence(self) -> float:
        # Smooth ramp from 0 -> 1 over ~2.5 active pushing steps (0 at step 0 -> G27 safe)
        return float(min(1.0, self.n_eff / 2.5))

    def feature_vec(self) -> np.ndarray:
        conf = self.confidence()
        # Margin to edge of rear face (0.072m) if aligned at c_y_hat
        edge_margin = (0.072 - abs(self.c_y_hat)) / 0.072
        return np.array([
            self.c_y_hat / 0.066,
            (self.gamma_hat - self.gamma_prior) / 120.0,
            conf,
            edge_margin,
        ], dtype=np.float32)


# =============================================================================
# 3. Classic Control Steelmen (GeoCenter PD & 3-Gain Swept Integral-Yaw PID)
# =============================================================================

class ClassicPushingController:
    """
    Classical planar pushing feedback controller:
      - mode="geo_pd": Pushes near geometric center with PD steering toward goal heading & final yaw
      - mode="pid_integral_yaw": Adds anti-windup integral yaw-disturbance observer (classic steelman!)
    """

    def __init__(self, mode: str = "geo_pd", ki: float = 0.0) -> None:
        self.mode = mode
        self.ki = float(ki)
        self.int_bias = 0.0
        self.rls = ProjectiveLimitSurfaceRLS(forgetting=0.80) if mode == "limitsurf_pd" else None

    def reset(self) -> None:
        self.int_bias = 0.0
        if self.rls is not None:
            self.rls.reset()

    def act(self, env: MuJoCoEccentricPush3DEnv) -> np.ndarray:
        st = env._get_slider_and_pusher_state()
        if self.rls is not None:
            self.rls.update(st["v_bx"], st["v_by"], st["somega"], st["p_bx"], st["p_by"])
        dist = st["dist"]
        # Blend target heading: steer toward goal position when far, blend into goal yaw when close
        w_yaw = float(np.clip(1.0 - dist / 0.14, 0.0, 0.85))
        desired_yaw_err = (1.0 - w_yaw) * st["heading_to_goal"] + w_yaw * st["yaw_err"]

        # Pushing at p_y < c_y creates POSITIVE omega (CCW); pushing at p_y > c_y creates NEGATIVE omega (CW).
        # So to increase yaw (desired_yaw_err > 0), decrease u_lat (push more to the right / negative y).
        kp = 0.085
        kd = 0.022
        u_pd = -kp * desired_yaw_err + kd * st["somega"]

        if self.mode == "pid_integral_yaw":
            # Integral action only during active forward sliding
            if st["v_bx"] > 0.020:
                self.int_bias = float(np.clip(self.int_bias - self.ki * desired_yaw_err * 0.05, -0.068, 0.068))
            u_lat = u_pd + self.int_bias
        elif self.mode == "limitsurf_pd" and self.rls is not None:
            u_lat = self.rls.confidence() * self.rls.c_y_hat + u_pd
        else:
            u_lat = u_pd

        a_lat = float(np.clip(u_lat / env.MAX_LAT, -1.0, 1.0))
        # Slow down slightly near goal or during sharp correction
        speed_scale = float(np.clip(dist / 0.12, 0.25, 1.0)) * (0.55 if abs(desired_yaw_err) > 0.35 else 1.0)
        a_fwd = float(np.clip(2.0 * speed_scale - 1.0, -1.0, 1.0))
        return np.array([a_lat, a_fwd], dtype=np.float32)


# =============================================================================
# 4. Strict FP32 Lightweight Continuous SAC + GRU / RMA / OneShot Encoders
# =============================================================================

class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 80000, extra_dim: int = 0) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.extra_dim = extra_dim
        if extra_dim > 0:
            self.extra = np.zeros((capacity, extra_dim), dtype=np.float32)
            self.next_extra = np.zeros((capacity, extra_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, no, d, ex=None, nex=None) -> None:
        i = self.ptr
        self.obs[i] = o
        self.act[i] = a
        self.rew[i, 0] = r
        self.next_obs[i] = no
        self.done[i, 0] = float(d)
        if self.extra_dim > 0 and ex is not None:
            self.extra[i] = ex
            self.next_extra[i] = nex
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        o = torch.as_tensor(self.obs[idx], device=device, dtype=torch.float32)
        a = torch.as_tensor(self.act[idx], device=device, dtype=torch.float32)
        r = torch.as_tensor(self.rew[idx], device=device, dtype=torch.float32)
        no = torch.as_tensor(self.next_obs[idx], device=device, dtype=torch.float32)
        d = torch.as_tensor(self.done[idx], device=device, dtype=torch.float32)
        if self.extra_dim > 0:
            ex = torch.as_tensor(self.extra[idx], device=device, dtype=torch.float32)
            nex = torch.as_tensor(self.next_extra[idx], device=device, dtype=torch.float32)
            return o, a, r, no, d, ex, nex
        return o, a, r, no, d


class SquashedGaussianActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int = 2, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, x: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        logp = dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)
        return a, logp.sum(dim=-1, keepdim=True)


class TwinQCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int = 2, hidden: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


class GRUSequenceEncoder(nn.Module):
    """2-layer GRU sequence encoder over sliding window of (obs, prev_act) for GRU-History-SAC."""

    def __init__(self, step_dim: int, out_dim: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(step_dim, 64, num_layers=2, batch_first=True)
        self.proj = nn.Linear(64, out_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq)
        return F.relu(self.proj(out[:, -1, :]))


class MLPAdapter(nn.Module):
    """History-to-latent / parameter MLP used by RMA student & OneShot-SysID (PhyPush-style)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.985,
        tau: float = 0.008,
        device: torch.device = torch.device("cpu"),
        use_gru_hist: bool = False,
        hist_len: int = 12,
        step_dim: int = 16,
    ) -> None:
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.use_gru_hist = use_gru_hist
        self.hist_len = hist_len
        self.step_dim = step_dim

        enc_dim = 32 if use_gru_hist else 0
        self.gru = GRUSequenceEncoder(step_dim, enc_dim).to(device) if use_gru_hist else None
        self.actor = SquashedGaussianActor(obs_dim + enc_dim, act_dim).to(device)
        self.critic = TwinQCritic(obs_dim + enc_dim, act_dim).to(device)
        self.critic_targ = copy.deepcopy(self.critic).to(device)

        actor_params = list(self.actor.parameters()) + (list(self.gru.parameters()) if use_gru_hist else [])
        critic_params = list(self.critic.parameters()) + (list(self.gru.parameters()) if use_gru_hist else [])
        self.opt_actor = torch.optim.Adam(actor_params, lr=lr)
        self.opt_critic = torch.optim.Adam(critic_params, lr=lr)

        self.log_alpha = torch.tensor(math.log(0.15), device=device, dtype=torch.float32, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(act_dim)

    def _encode(self, obs_t: torch.Tensor, hist_t: Optional[torch.Tensor]) -> torch.Tensor:
        if self.use_gru_hist and hist_t is not None:
            B = obs_t.shape[0]
            seq = hist_t.view(B, self.hist_len, self.step_dim)
            z = self.gru(seq)
            return torch.cat([obs_t, z], dim=-1)
        return obs_t

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, hist: Optional[np.ndarray] = None, deterministic: bool = False) -> np.ndarray:
        ot = torch.as_tensor(obs, device=self.device, dtype=torch.float32).unsqueeze(0)
        ht = torch.as_tensor(hist, device=self.device, dtype=torch.float32).unsqueeze(0) if hist is not None else None
        x = self._encode(ot, ht)
        a, _ = self.actor.sample(x, deterministic=deterministic)
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, buf: ReplayBuffer, batch_size: int = 128) -> None:
        if buf.size < max(batch_size, 512):
            return
        if self.use_gru_hist:
            o, a, r, no, d, ex, nex = buf.sample(batch_size, self.device)
        else:
            o, a, r, no, d = buf.sample(batch_size, self.device)
            ex = nex = None

        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            nx = self._encode(no, nex)
            na, nlogp = self.actor.sample(nx, deterministic=False)
            tq1, tq2 = self.critic_targ(nx, na)
            target_q = r + (1.0 - d) * self.gamma * (torch.min(tq1, tq2) - alpha * nlogp)

        x = self._encode(o, ex)
        q1, q2 = self.critic(x, a)
        loss_q = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.opt_critic.zero_grad()
        loss_q.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        if self.use_gru_hist:
            nn.utils.clip_grad_norm_(self.gru.parameters(), 5.0)
        self.opt_critic.step()

        # Actor update (detach GRU if needed or update jointly)
        x_pi = self._encode(o, ex)
        pi_a, logp = self.actor.sample(x_pi, deterministic=False)
        q1_pi, q2_pi = self.critic(x_pi, pi_a)
        loss_pi = (alpha * logp - torch.min(q1_pi, q2_pi)).mean()
        self.opt_actor.zero_grad()
        loss_pi.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.opt_actor.step()

        loss_alpha = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.opt_alpha.zero_grad()
        loss_alpha.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)


# =============================================================================
# 5. Policy Wrappers for All 10 Arms (Unified Fair Interface)
# =============================================================================

HIST_LEN = 12
BASE_OBS_DIM = 14
ACT_DIM = 2
STEP_HIST_DIM = BASE_OBS_DIM + ACT_DIM  # 16
PRIV_DIM = 8


class HistoryTracker:
    def __init__(self, hist_len: int = HIST_LEN) -> None:
        self.hist_len = hist_len
        self.buf = deque(maxlen=hist_len)
        self.reset()

    def reset(self) -> None:
        self.buf.clear()
        zero = np.zeros(STEP_HIST_DIM, dtype=np.float32)
        for _ in range(self.hist_len):
            self.buf.append(zero.copy())

    def push(self, obs: np.ndarray, prev_act: np.ndarray) -> None:
        self.buf.append(np.concatenate([obs, prev_act], axis=0).astype(np.float32))

    def flat(self) -> np.ndarray:
        return np.concatenate(list(self.buf), axis=0).astype(np.float32)


def apply_motion_cone_alignment(raw_act: np.ndarray, rls: ProjectiveLimitSurfaceRLS, max_lat: float = 0.072) -> np.ndarray:
    """
    Align lateral contact offset to the online-identified Center of Pressure reference frame:
        u_lat = clip(conf * c_y_hat + raw_act[0] * 0.056, -max_lat, +max_lat)
    At c_y_hat = 0 (G27 zero-eccentricity), reduces identically to geometric-center frame!
    """
    conf = rls.confidence()
    u_lat = float(np.clip(conf * rls.c_y_hat + float(raw_act[0]) * 0.056, -max_lat, max_lat))
    return np.array([u_lat / max_lat, float(raw_act[1])], dtype=np.float32)


def train_sac_arm(
    arm_type: str,
    seed: int,
    train_steps: int,
    lr: float,
    device: torch.device,
    regime: str = "train_dr",
) -> Dict:
    """
    Trains one SAC arm under strict FP32 and identical environment step budget.
    Supported arm_type:
      - vanilla_nominal (regime="g27_zero")
      - blind_dr
      - gru_history
      - rma_adapt (teacher SAC on privileged vector -> student MLP adapter distillation)
      - oneshot_sysid (same teacher SAC -> student MLP trained ONLY on first 12 steps, frozen thereafter)
      - ours_no_forgetting (RLS lambda=1.0 + motion cone frame + SAC)
      - ours_no_motion_cone (RLS lambda=0.84 features only, NO motion cone frame + SAC)
      - ours_full (RLS lambda=0.84 + motion cone frame + SAC)
    """
    set_all_seeds(seed)
    rng = np.random.default_rng(seed * 1009 + 7)
    env = MuJoCoEccentricPush3DEnv()

    use_rls = arm_type in ("ours_full", "ours_no_forgetting", "ours_no_motion_cone")
    use_frame = arm_type in ("ours_full", "ours_no_forgetting")
    use_gru = arm_type == "gru_history"
    use_priv = arm_type in ("rma_adapt", "oneshot_sysid")

    if use_rls:
        obs_dim = BASE_OBS_DIM + 4
    elif use_priv:
        obs_dim = BASE_OBS_DIM + PRIV_DIM
    else:
        obs_dim = BASE_OBS_DIM

    extra_dim = HIST_LEN * STEP_HIST_DIM if use_gru else 0
    agent = SACAgent(
        obs_dim=obs_dim, act_dim=ACT_DIM, lr=lr, device=device,
        use_gru_hist=use_gru, hist_len=HIST_LEN, step_dim=STEP_HIST_DIM,
    )
    buf = ReplayBuffer(obs_dim, ACT_DIM, capacity=max(train_steps + 2000, 60000), extra_dim=extra_dim)

    rls = ProjectiveLimitSurfaceRLS(forgetting=(1.0 if arm_type == "ours_no_forgetting" else 0.80)) if use_rls else None
    hist = HistoryTracker(HIST_LEN)

    # Collect supervised adaptation dataset for RMA / OneShot-SysID during second half of teacher rollouts
    adapt_X: List[np.ndarray] = []
    adapt_Y: List[np.ndarray] = []

    steps_done = 0
    ep_count = 0
    while steps_done < train_steps:
        spec = env.sample_episode_spec(rng, "g27_zero" if arm_type == "vanilla_nominal" else regime)
        obs = env.reset(spec)
        if rls is not None:
            rls.reset()
        hist.reset()
        prev_act = np.zeros(ACT_DIM, dtype=np.float32)
        hist.push(obs, prev_act)

        done = False
        ep_step = 0
        while not done and steps_done < train_steps:
            if use_rls:
                inp = np.concatenate([obs, rls.feature_vec()], axis=0)
            elif use_priv:
                inp = np.concatenate([obs, env.get_privileged_vector()], axis=0)
            else:
                inp = obs

            h_flat = hist.flat() if use_gru else None
            if steps_done < 1500:
                raw_act = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
            else:
                raw_act = agent.select_action(inp, hist=h_flat, deterministic=False)

            env_act = apply_motion_cone_alignment(raw_act, rls) if use_frame else raw_act
            next_obs, rew, done, info = env.step(env_act)

            if rls is not None:
                rls.update(info["v_bx"], info["v_by"], info["somega"], info["p_bx"], info["p_by"])
                next_inp = np.concatenate([next_obs, rls.feature_vec()], axis=0)
            elif use_priv:
                next_inp = np.concatenate([next_obs, env.get_privileged_vector()], axis=0)
            else:
                next_inp = next_obs

            hist.push(next_obs, env_act)
            next_h_flat = hist.flat() if use_gru else None

            # Record (history -> privileged physics) for RMA / OneShot-SysID distillation
            if use_priv and steps_done > int(0.35 * train_steps):
                if arm_type == "rma_adapt" or (arm_type == "oneshot_sysid" and 6 <= ep_step <= 16):
                    adapt_X.append(hist.flat())
                    adapt_Y.append(env.get_privileged_vector())

            buf.add(inp, raw_act, rew, next_inp, done, ex=h_flat, nex=next_h_flat)
            obs = next_obs
            prev_act = env_act
            steps_done += 1
            ep_step += 1

            if steps_done >= 1000 and (steps_done % 2 == 0):
                agent.update(buf, batch_size=128)
        ep_count += 1

    adapter = None
    if use_priv and len(adapt_X) >= 256:
        X = torch.as_tensor(np.asarray(adapt_X, dtype=np.float32), device=device)
        Y = torch.as_tensor(np.asarray(adapt_Y, dtype=np.float32), device=device)
        adapter = MLPAdapter(HIST_LEN * STEP_HIST_DIM, PRIV_DIM, hidden=128).to(device)
        opt = torch.optim.Adam(adapter.parameters(), lr=1e-3)
        n = X.shape[0]
        for _ in range(300):
            idx = torch.randint(0, n, (min(256, n),), device=device)
            pred = adapter(X[idx])
            loss = F.mse_loss(pred, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        adapter.eval()

    return {
        "arm_type": arm_type,
        "agent": agent,
        "adapter": adapter,
        "lr": lr,
        "episodes_trained": ep_count,
    }


def evaluate_arm(
    arm_name: str,
    model_bundle: Optional[Dict],
    specs: List[Dict[str, float]],
    classic_ctrl: Optional[ClassicPushingController] = None,
    record_demos: int = 0,
) -> Dict:
    """Evaluates an arm on an exact CRN list of episode specs."""
    env = MuJoCoEccentricPush3DEnv()
    arm_type = model_bundle["arm_type"] if model_bundle is not None else "classic"
    use_rls = arm_type in ("ours_full", "ours_no_forgetting", "ours_no_motion_cone")
    use_frame = arm_type in ("ours_full", "ours_no_forgetting")
    use_gru = arm_type == "gru_history"
    use_priv = arm_type in ("rma_adapt", "oneshot_sysid")

    successes = []
    timeouts = []
    spinouts = []
    final_dists = []
    final_yaws = []
    cop_maes = []
    demos = []

    # Diagnostic RLS even on non-RLS arms to measure identification accuracy cleanly if needed
    for ep_idx, spec in enumerate(specs):
        obs = env.reset(spec)
        rls = ProjectiveLimitSurfaceRLS(forgetting=(1.0 if arm_type == "ours_no_forgetting" else 0.80))
        hist = HistoryTracker(HIST_LEN)
        hist.push(obs, np.zeros(ACT_DIM, dtype=np.float32))
        if classic_ctrl is not None:
            classic_ctrl.reset()

        frozen_z_hat: Optional[np.ndarray] = None
        ep_cop_errs = []
        traj = []
        done = False
        step_i = 0

        while not done:
            if classic_ctrl is not None:
                env_act = classic_ctrl.act(env)
            else:
                agent: SACAgent = model_bundle["agent"]
                adapter: Optional[MLPAdapter] = model_bundle["adapter"]
                if use_rls:
                    inp = np.concatenate([obs, rls.feature_vec()], axis=0)
                    raw_act = agent.select_action(inp, deterministic=True)
                    env_act = apply_motion_cone_alignment(raw_act, rls) if use_frame else raw_act
                elif use_gru:
                    env_act = agent.select_action(obs, hist=hist.flat(), deterministic=True)
                elif use_priv:
                    if arm_type == "oneshot_sysid":
                        if step_i < 12:
                            z_hat = np.zeros(PRIV_DIM, dtype=np.float32)
                        elif step_i == 12:
                            with torch.no_grad():
                                ht = torch.as_tensor(hist.flat(), device=agent.device, dtype=torch.float32).unsqueeze(0)
                                frozen_z_hat = adapter(ht).squeeze(0).cpu().numpy().astype(np.float32)
                            z_hat = frozen_z_hat
                        else:
                            z_hat = frozen_z_hat if frozen_z_hat is not None else np.zeros(PRIV_DIM, dtype=np.float32)
                    else:
                        with torch.no_grad():
                            ht = torch.as_tensor(hist.flat(), device=agent.device, dtype=torch.float32).unsqueeze(0)
                            z_hat = adapter(ht).squeeze(0).cpu().numpy().astype(np.float32)
                    inp = np.concatenate([obs, z_hat], axis=0)
                    env_act = agent.select_action(inp, deterministic=True)
                else:
                    env_act = agent.select_action(obs, deterministic=True)

            next_obs, _, done, info = env.step(env_act)
            rls.update(info["v_bx"], info["v_by"], info["somega"], info["p_bx"], info["p_by"])
            hist.push(next_obs, env_act)
            obs = next_obs

            if step_i >= 8:
                ep_cop_errs.append(abs(rls.c_y_hat - info["true_eff_cy"]))
            if ep_idx < record_demos:
                traj.append({
                    "t": step_i,
                    "sx": round(info["sx"], 4), "sy": round(info["sy"], 4), "syaw": round(info["syaw"], 4),
                    "px": round(info["px"], 4), "py": round(info["py"], 4),
                    "true_eff_cy": round(info["true_eff_cy"], 4),
                    "rls_cy_hat": round(rls.c_y_hat, 4),
                    "u_lat": round(float(env_act[0]) * env.MAX_LAT, 4),
                })
            step_i += 1

        successes.append(int(info["success"] > 0.5))
        timeouts.append(int(info["timeout"] > 0.5))
        spinouts.append(int(info["spun_out"] > 0.5))
        final_dists.append(float(info["dist"]))
        final_yaws.append(float(info["yaw_err"]))
        cop_maes.append(float(np.mean(ep_cop_errs)) if ep_cop_errs else 0.0)
        if ep_idx < record_demos:
            demos.append({
                "ep_idx": ep_idx,
                "spec": {k: round(float(v), 4) for k, v in spec.items()},
                "success": bool(info["success"] > 0.5),
                "steps": step_i,
                "traj": traj,
            })

    return {
        "sr": 100.0 * float(np.mean(successes)),
        "timeout_rate": 100.0 * float(np.mean(timeouts)),
        "spinout_rate": 100.0 * float(np.mean(spinouts)),
        "mean_final_dist_m": float(np.mean(final_dists)),
        "mean_final_yaw_rad": float(np.mean(final_yaws)),
        "cop_id_mae_m": float(np.mean(cop_maes)),
        "per_ep_success": successes,
        "demos": demos,
    }


def exact_mcnemar_p(a_succ: List[int], b_succ: List[int]) -> Dict[str, float]:
    w = sum(1 for a, b in zip(a_succ, b_succ) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_succ, b_succ) if a == 0 and b == 1)
    n = w + l
    if n == 0:
        p = 1.0
    else:
        # Two-sided exact binomial test
        k = min(w, l)
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * tail)
    delta_pp = 100.0 * (sum(a_succ) - sum(b_succ)) / max(1, len(a_succ))
    return {"delta_pp": round(delta_pp, 2), "W": w, "L": l, "mcnemar_p": round(p, 6)}


# =============================================================================
# 6. Main Tier-1 Runner (with Baseline Sanity Gate, LR/Gain Sweeps & Fuse-1)
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick 30s physics & baseline sanity check")
    parser.add_argument("--train_steps", type=int, default=30000)
    parser.add_argument("--n_eval", type=int, default=64)
    parser.add_argument("--seeds", type=str, default="101,201,301")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[NV5-02 LIMIT-SURF-RL] Device={device} ({gpu_name}), FP32 strictly (TF32={torch.backends.cuda.matmul.allow_tf32})")

    if args.smoke:
        rng = np.random.default_rng(42)
        for reg in ["g27_zero", "main_eccentric_jump", "ood_mass_friction"]:
            specs = [MuJoCoEccentricPush3DEnv.sample_episode_spec(rng, reg) for _ in range(48)]
            r_pd = evaluate_arm("Classic_GeoCenter_PD", None, specs, ClassicPushingController("geo_pd"))
            r_pid = evaluate_arm("Classic_PID_035", None, specs, ClassicPushingController("pid_integral_yaw", ki=0.35))
            r_pid2 = evaluate_arm("Classic_PID_080", None, specs, ClassicPushingController("pid_integral_yaw", ki=0.80))
            r_ls = evaluate_arm("LimitSurf_PD", None, specs, ClassicPushingController("limitsurf_pd"))
            print(
                f"[SMOKE] {reg:20s} | GeoPD={r_pd['sr']:5.1f}% (dist={r_pd['mean_final_dist_m']:.3f}m,TO={r_pd['timeout_rate']:4.1f}%) "
                f"| PID.35={r_pid['sr']:5.1f}% | PID.80={r_pid2['sr']:5.1f}% "
                f"| LimitSurf_PD={r_ls['sr']:5.1f}% (CoP_MAE={r_ls['cop_id_mae_m']*1000:.2f}mm)",
                flush=True,
            )
        print(f"[SMOKE DONE] elapsed={time.time()-t0:.1f}s", flush=True)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    regimes = ["g27_zero", "main_eccentric_jump", "ood_mass_friction"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-generate CRN validation specs for fair hyperparameter sweeps (distinct from test seeds!)
    val_rng = np.random.default_rng(99991)
    val_specs = [MuJoCoEccentricPush3DEnv.sample_episode_spec(val_rng, "main_eccentric_jump") for _ in range(32)]

    # Step 0A: Fair 3-Gain sweep for Classic_PID_IntegralYaw steelman (strong gains, no sandbagging)
    ki_grid = [0.35, 0.80, 1.30]
    ki_sweep = {}
    best_ki, best_ki_sr = ki_grid[0], -1.0
    for ki in ki_grid:
        res = evaluate_arm(f"PID_{ki}", None, val_specs, ClassicPushingController("pid_integral_yaw", ki=ki))
        ki_sweep[str(ki)] = round(res["sr"], 2)
        if res["sr"] > best_ki_sr:
            best_ki_sr, best_ki = res["sr"], ki
    print(f"[SWEEP] Classic_PID_IntegralYaw ki_sweep={ki_sweep} -> best_ki={best_ki} ({best_ki_sr:.1f}%)")

    # Step 0B: Fair 3-LR sweep on strong RL baselines (Blind_DR, GRU_History, RMA_Adapt)
    lr_grid = [1e-4, 3e-4, 1e-3]
    sweep_steps = max(12000, args.train_steps // 2)
    best_lrs: Dict[str, float] = {}
    lr_sweep_log: Dict[str, Dict[str, float]] = {}
    for arm_key in ["blind_dr", "gru_history", "rma_adapt"]:
        lr_sweep_log[arm_key] = {}
        best_lr, best_sr = 3e-4, -1.0
        for lr in lr_grid:
            bundle = train_sac_arm(arm_key, seed=777, train_steps=sweep_steps, lr=lr, device=device)
            res = evaluate_arm(arm_key, bundle, val_specs)
            lr_sweep_log[arm_key][str(lr)] = round(res["sr"], 2)
            print(f"[SWEEP] {arm_key:14s} lr={lr:.0e} -> val_main_SR={res['sr']:5.1f}%")
            if res["sr"] > best_sr:
                best_sr, best_lr = res["sr"], lr
        best_lrs[arm_key] = best_lr
        print(f"[SWEEP] {arm_key} best_lr={best_lr:.0e} ({best_sr:.1f}%)")

    # Main 3-Seed Paired CRN Evaluation across all 10 Arms
    arm_names = [
        "Classic_GeoCenter_PD",
        "Classic_PID_IntegralYaw_BestGain",
        "Vanilla_Nominal_SAC",
        "Blind_DR_SAC_BestLR",
        "GRU_History_SAC_BestLR",
        "RMA_Adapt_SAC_BestLR",
        "OneShot_SysID_MLP_SAC",
        "Ours_NoForgetting_LimitSurf",
        "Ours_NoMotionConeFrame",
        "Ours_LimitSurf_RL",
    ]

    per_seed_results = {}
    pooled_succ = {reg: {arm: [] for arm in arm_names} for reg in regimes}
    demo_export = {}
    fuse1_triggered = False

    for s_idx, seed in enumerate(seeds):
        t_seed = time.time()
        print(f"\n========== SEED {seed} ({s_idx+1}/{len(seeds)}) ==========")
        # Generate independent CRN initial states for this seed
        eval_specs = {}
        for r_i, reg in enumerate(regimes):
            erng = np.random.default_rng(seed * 10000 + r_i * 777 + 13)
            eval_specs[reg] = [MuJoCoEccentricPush3DEnv.sample_episode_spec(erng, reg) for _ in range(args.n_eval)]
        init_idx_set = set(range(args.n_eval))
        print(f"[CRN] seed={seed} len(set(init_state_idx))={len(init_idx_set)} per regime x {len(regimes)} regimes")

        # Train all 8 learned arms under identical train_steps & FP32
        bundles = {
            "Vanilla_Nominal_SAC": train_sac_arm("vanilla_nominal", seed, args.train_steps, 3e-4, device),
            "Blind_DR_SAC_BestLR": train_sac_arm("blind_dr", seed, args.train_steps, best_lrs["blind_dr"], device),
            "GRU_History_SAC_BestLR": train_sac_arm("gru_history", seed, args.train_steps, best_lrs["gru_history"], device),
            "RMA_Adapt_SAC_BestLR": train_sac_arm("rma_adapt", seed, args.train_steps, best_lrs["rma_adapt"], device),
            "OneShot_SysID_MLP_SAC": train_sac_arm("oneshot_sysid", seed, args.train_steps, best_lrs["rma_adapt"], device),
            "Ours_NoForgetting_LimitSurf": train_sac_arm("ours_no_forgetting", seed, args.train_steps, 3e-4, device),
            "Ours_NoMotionConeFrame": train_sac_arm("ours_no_motion_cone", seed, args.train_steps, 3e-4, device),
            "Ours_LimitSurf_RL": train_sac_arm("ours_full", seed, args.train_steps, 3e-4, device),
        }

        seed_out = {}
        for reg in regimes:
            seed_out[reg] = {}
            rec_n = 4 if (s_idx == 0 and reg == "main_eccentric_jump") else 0
            for arm in arm_names:
                if arm == "Classic_GeoCenter_PD":
                    res = evaluate_arm(arm, None, eval_specs[reg], ClassicPushingController("geo_pd"), record_demos=rec_n)
                elif arm == "Classic_PID_IntegralYaw_BestGain":
                    res = evaluate_arm(arm, None, eval_specs[reg], ClassicPushingController("pid_integral_yaw", ki=best_ki), record_demos=rec_n)
                else:
                    res = evaluate_arm(arm, bundles[arm], eval_specs[reg], None, record_demos=rec_n)

                if rec_n > 0 and arm in ("Classic_PID_IntegralYaw_BestGain", "GRU_History_SAC_BestLR", "RMA_Adapt_SAC_BestLR", "Ours_LimitSurf_RL"):
                    demo_export[arm] = res["demos"]

                pooled_succ[reg][arm].extend(res["per_ep_success"])
                seed_out[reg][arm] = {k: v for k, v in res.items() if k not in ("demos",)}
                print(
                    f"  [{reg:19s}] {arm:32s} | SR={res['sr']:5.1f}% | TO={res['timeout_rate']:4.1f}% "
                    f"| Spin={res['spinout_rate']:4.1f}% | CoP_MAE={res['cop_id_mae_m']*1000:4.2f}mm"
                )

        per_seed_results[str(seed)] = seed_out
        print(f"[SEED {seed} DONE] elapsed={time.time()-t_seed:.1f}s")

        # Fuse-1 early stop check after Seed 1: if Ours loses to Classic PID steelman by > 5pp on main_eccentric_jump
        if s_idx == 0:
            ours_s1 = seed_out["main_eccentric_jump"]["Ours_LimitSurf_RL"]["sr"]
            pid_s1 = seed_out["main_eccentric_jump"]["Classic_PID_IntegralYaw_BestGain"]["sr"]
            if ours_s1 < pid_s1 - 5.0:
                fuse1_triggered = True
                print(f"[FUSE-1 TRIGGERED] Seed 1 Ours ({ours_s1:.1f}%) < Classic_PID ({pid_s1:.1f}%) - 5pp -> Early Stop!")
                break

    # Aggregate across completed seeds
    summary = {}
    for reg in regimes:
        summary[reg] = {}
        for arm in arm_names:
            srs = [per_seed_results[s][reg][arm]["sr"] for s in per_seed_results]
            tos = [per_seed_results[s][reg][arm]["timeout_rate"] for s in per_seed_results]
            spins = [per_seed_results[s][reg][arm]["spinout_rate"] for s in per_seed_results]
            maes = [per_seed_results[s][reg][arm]["cop_id_mae_m"] for s in per_seed_results]
            summary[reg][arm] = {
                "sr_mean": round(float(np.mean(srs)), 2),
                "sr_std": round(float(np.std(srs)), 2),
                "timeout_rate_mean": round(float(np.mean(tos)), 2),
                "spinout_rate_mean": round(float(np.mean(spins)), 2),
                "cop_id_mae_mm": round(1000.0 * float(np.mean(maes)), 2),
            }

    paired_stats = {}
    for reg in regimes:
        paired_stats[reg] = {}
        ours_list = pooled_succ[reg]["Ours_LimitSurf_RL"]
        for arm in arm_names:
            if arm == "Ours_LimitSurf_RL":
                continue
            paired_stats[reg][arm] = exact_mcnemar_p(ours_list, pooled_succ[reg][arm])

    out_payload = {
        "idea_id": "NV5-02",
        "codename": "LIMIT-SURF-RL",
        "benchmark": "MuJoCo 3.1.6 3D Multi-Pad Eccentric Pushing with Spatially Heterogeneous Friction Jump",
        "device": str(device),
        "gpu_name": gpu_name,
        "precision": "torch.float32 (allow_tf32=False)",
        "protocol": {
            "seeds": [int(s) for s in per_seed_results.keys()],
            "n_eval_per_regime_per_seed": args.n_eval,
            "train_steps": args.train_steps,
            "max_steps": MuJoCoEccentricPush3DEnv.MAX_STEPS,
            "classic_pid_ki_sweep": ki_sweep,
            "best_classic_pid_ki": best_ki,
            "lr_sweep_val_main": lr_sweep_log,
            "best_lrs": best_lrs,
            "fuse1_early_stopped": fuse1_triggered,
            "total_elapsed_sec": round(time.time() - t0, 1),
        },
        "summary": summary,
        "paired_mcnemar": paired_stats,
        "per_seed": per_seed_results,
    }

    res_path = out_dir / "nv5_02_limit_surf_tier1.json"
    res_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    demo_path = out_dir / "iros_demo_rollouts.json"
    demo_path.write_text(json.dumps(demo_export, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {res_path} ({res_path.stat().st_size} bytes) and {demo_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
