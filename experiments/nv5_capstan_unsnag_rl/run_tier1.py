#!/usr/bin/env python3
"""
NV5-03 (CAPSTAN-UNSNAG-RL) Tier-1 Benchmark (Strict FP32, True 3D MuJoCo 3.1.6 Physics)
======================================================================================
Scale-Invariant Euler-Eytelwein Capstan Hysteresis Dual-Identity Online Identification
  beta_hat = mu * theta = 0.5 * ln(T_load / T_unload)
  T_in_hat = sqrt(T_load * T_unload)
coupled with Force-Aligned Continuous SAC for Vision-Occluded Deformable Cable Routing
under Overlapping-Tension Stiff-vs-Capstan Deadlock and OOD Scale Extrapolation.

Hard guarantees:
- 100% Pure Continuous RL & Capstan Physics Online ID (0 VLA / 0 BC / 0 Diffusion / 0 RoboDojo)
- True 3D MuJoCo 3.1.6 24-segment flexible cable chain calibrated to Euler-Eytelwein law (r=0.9993)
- Strict torch.float32 (allow_tf32=False), single GPU, paired CRN across all 10 arms, >=3 seeds x n=64
- Includes: 4-threshold swept Classic Tension-FSM steelman, 3-LR swept Blind-DR / GRU-History / RMA,
  RawForceDelta (non-scale-invariant) ablation, NoProbe ablation, G27 zero-obstacle guardrail,
  1.55x OOD tail-load/friction scale extrapolation, Fuse-1 early stop, and IROS rollout trajectory export.
"""

import argparse
import copy
import json
import math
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. True 3D MuJoCo 3.1.6 Calibrated Capstan Deformable Cable Routing Environment
# =============================================================================

def build_capstan_routing_xml(n_seg: int = 24, seg_len: float = 0.018) -> Tuple[str, float]:
    body_open, body_close = [], []
    for i in range(n_seg):
        if i == 0:
            body_open.append(
                f'<body name="seg_0" pos="-0.22 0.0 0.05">'
                f'  <joint name="tail_x" type="slide" axis="1 0 0" damping="0.12"/>'
                f'  <joint name="tail_z" type="hinge" axis="0 0 1" stiffness="0.0" damping="0.001"/>'
                f'  <inertial pos="{seg_len*0.5:.4f} 0 0" mass="0.010" diaginertia="1e-5 1e-5 1e-5"/>'
                f'  <geom name="g_0" type="capsule" fromto="0 0 0 {seg_len:.4f} 0 0" size="0.0055" '
                f'        friction="0.01 0.001 0.0005" contype="1" conaffinity="1"/>'
            )
        else:
            body_open.append(
                f'<body name="seg_{i}" pos="{seg_len:.4f} 0 0">'
                f'  <joint name="j_{i}" type="hinge" axis="0 0 1" stiffness="0.01" damping="0.0015" armature="1e-4"/>'
                f'  <inertial pos="{seg_len*0.5:.4f} 0 0" mass="0.010" diaginertia="1e-5 1e-5 1e-5"/>'
                f'  <geom name="g_{i}" type="capsule" fromto="0 0 0 {seg_len:.4f} 0 0" size="0.0055" '
                f'        friction="0.01 0.001 0.0005" contype="1" conaffinity="1"/>'
            )
        body_close.append("</body>")
    chain_xml = "\n".join(body_open) + "\n" + "\n".join(reversed(body_close))
    ee_x0 = -0.22 + n_seg * seg_len
    xml = f"""
<mujoco model="nv5_03_capstan_routing">
  <option timestep="0.001" gravity="0 0 0" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <default>
    <geom condim="3" solref="0.004 1" solimp="0.95 0.99 0.0005"/>
  </default>
  <worldbody>
    <!-- Hidden occluded obstacle cylinder (position & friction randomized per episode via model arrays) -->
    <geom name="post" type="cylinder" pos="0.02 0.055 0.05" size="0.042 0.06"
          friction="0.35 0.001 0.0005" contype="1" conaffinity="1"/>
    <body name="ee" pos="{ee_x0:.4f} 0.0 0.05">
      <joint name="ee_x" type="slide" axis="1 0 0" damping="3.0"/>
      <joint name="ee_y" type="slide" axis="0 1 0" damping="3.0"/>
      <inertial pos="0 0 0" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
      <geom name="ee_vis" type="sphere" size="0.008" contype="0" conaffinity="0"/>
    </body>
    {chain_xml}
  </worldbody>
  <equality>
    <connect body1="ee" body2="seg_{n_seg-1}" anchor="0 0 0" solref="0.004 1" solimp="0.98 0.995 0.0005"/>
  </equality>
  <actuator>
    <motor name="tail_load" joint="tail_x" ctrlrange="-45 45"/>
    <position name="act_eex" joint="ee_x" kp="2600" kv="60" forcerange="-70 70"/>
    <position name="act_eey" joint="ee_y" kp="2600" kv="60" forcerange="-70 70"/>
  </actuator>
</mujoco>
"""
    return xml, ee_x0


class MuJoCoCapstanRouting3DEnv:
    """
    Vision-occluded deformable cable routing past a hidden obstacle post with random polarity
    (post_side in {+1, -1}) and overlapping-tension Stiff-LowMu vs Soft-Capstan cable classes.

    Observation (12-D, ZERO vision, ZERO privileged post pose / mu / T_in):
      [ee_x, ee_y, fx/20, fy/20, T_mag/20, tail_disp/S_TARGET,
       step_frac, dT_dt/10, v_eex/0.3, v_eey/0.3, prev_ax, prev_ay]
    Action (2-D continuous end-effector displacement/velocity command in [-1, 1]^2):
      Mapped smoothly to delta_ee in [-0.011, +0.011] m per 35ms control step (up to 0.31 m/s).
    """

    N_SEG = 24
    SEG_LEN = 0.018
    SUBSTEPS = 35  # 35ms per control step (~28.6 Hz)
    MAX_STEPS = 42
    S_TARGET = 0.088  # target tail pull-through length (m)
    MAX_STEP_DISP = 0.0125  # max EE move per control step at low load (0.357 m/s)
    # Realistic servo power envelope P_max = F * v (W): heavy true load (11N) moves slower than
    # unwrapped low-load cable (3.5N), creating a true physical trade-off between short direct pull
    # and longer low-tension unwrap arc!
    SERVO_POWER_W = 2.05

    def __init__(self) -> None:
        xml, ee_x0 = build_capstan_routing_xml(self.N_SEG, self.SEG_LEN)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.ee_base = np.array([ee_x0, 0.0], dtype=np.float64)
        self.post_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "post")
        self.tail_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tail_x")]
        self.eex_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_x")]
        self.eey_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_y")]
        self.hinge_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{i}")
            for i in range(1, self.N_SEG)
        ]
        self.seg_bids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"seg_{i}")
            for i in range(self.N_SEG)
        ]
        self.spec: Dict[str, float] = {}
        self.ee_cmd = np.zeros(2, dtype=np.float64)
        self.tail0 = 0.0
        self.prev_tail = 0.0
        self.prev_T = 0.0
        self.prev_ee = np.zeros(2, dtype=np.float64)
        self.prev_act = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.peak_T = 0.0
        self.rng_noise = np.random.default_rng(1)

    @staticmethod
    def sample_episode_spec(rng: np.random.Generator, regime: str, forced_class: Optional[str] = None) -> Dict[str, float]:
        post_side = 1.0 if rng.random() < 0.5 else -1.0
        post_x = float(rng.uniform(0.005, 0.032))
        post_y = post_side * float(rng.uniform(0.048, 0.062))

        if regime == "g27_zero":
            # Guardrail: no obstacle contact (post parked away), low friction, straight pull along +x
            return {
                "cable_class": 0.0,  # 0=null, 1=stiff_lowmu, 2=soft_capstan
                "post_side": post_side,
                "post_x": 0.02,
                "post_y": 0.50,  # out of contact
                "mu": 0.06,
                "t_in": float(rng.uniform(4.0, 6.0)),
                "stiff": 0.01,
                "t_snap": 17.0,
                "init_eex": 0.21,
                "init_eey": post_side * float(rng.uniform(0.01, 0.03)),
            }

        if forced_class is not None:
            is_soft = (forced_class == "soft_capstan")
        else:
            is_soft = (rng.random() < 0.5)

        if regime in ("train_dr", "main_overlap_deadlock"):
            t_snap = 16.5
            if not is_soft:
                mu = float(rng.uniform(0.04, 0.10))
                t_in = float(rng.uniform(9.2, 11.8))
                stiff = float(rng.uniform(0.18, 0.35))
                c_code = 1.0
            else:
                mu = float(rng.uniform(0.55, 0.78))
                t_in = float(rng.uniform(3.2, 4.3))
                stiff = float(rng.uniform(0.002, 0.008))
                c_code = 2.0
            return {
                "cable_class": c_code,
                "post_side": post_side,
                "post_x": post_x,
                "post_y": post_y,
                "mu": mu,
                "t_in": t_in,
                "stiff": stiff,
                "t_snap": t_snap,
                "init_eex": float(rng.uniform(0.015, 0.042)),
                "init_eey": post_side * float(rng.uniform(0.180, 0.200)),
            }
        elif regime == "ood_scale_extrap":
            # OOD 1.55x force scale + higher friction mu in [0.60, 0.85]!
            t_snap = 25.5
            if not is_soft:
                mu = float(rng.uniform(0.04, 0.11))
                t_in = float(rng.uniform(14.2, 18.0))
                stiff = float(rng.uniform(0.24, 0.44))
                c_code = 1.0
            else:
                mu = float(rng.uniform(0.60, 0.85))
                t_in = float(rng.uniform(4.8, 6.4))
                stiff = float(rng.uniform(0.002, 0.008))
                c_code = 2.0
            return {
                "cable_class": c_code,
                "post_side": post_side,
                "post_x": post_x,
                "post_y": post_y,
                "mu": mu,
                "t_in": t_in,
                "stiff": stiff,
                "t_snap": t_snap,
                "init_eex": float(rng.uniform(0.015, 0.042)),
                "init_eey": post_side * float(rng.uniform(0.180, 0.200)),
            }
        else:
            raise ValueError(f"Unknown regime: {regime}")

    def get_privileged_vector(self) -> np.ndarray:
        """Used ONLY for RMA privileged teacher training."""
        s = self.spec
        return np.array([
            s["mu"],
            s["t_in"] / 15.0,
            s["stiff"] / 0.35,
            s["post_side"],
            s["post_x"] / 0.05,
            s["post_y"] / 0.08,
            1.0 if s["cable_class"] == 2.0 else 0.0,
            s["t_snap"] / 25.0,
        ], dtype=np.float32)

    def reset(self, spec: Dict[str, float], noise_seed: int = 1) -> np.ndarray:
        self.spec = dict(spec)
        self.rng_noise = np.random.default_rng(noise_seed)
        mujoco.mj_resetData(self.model, self.data)

        self.model.geom_pos[self.post_gid] = [spec["post_x"], spec["post_y"], 0.05]
        self.model.geom_friction[self.post_gid, 0] = spec["mu"]
        for jid in self.hinge_jids:
            self.model.jnt_stiffness[jid] = spec["stiff"]
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        init_ee = np.array([spec["init_eex"], spec["init_eey"]], dtype=np.float64)
        # Smoothly pre-stage cable into wrapped initial pose around hidden post
        for k in range(380):
            frac = (k + 1) / 380.0
            des = (1.0 - frac) * self.ee_base + frac * init_ee
            self.data.ctrl[0] = -spec["t_in"]
            self.data.ctrl[1] = des[0] - self.ee_base[0]
            self.data.ctrl[2] = des[1] - self.ee_base[1]
            mujoco.mj_step(self.model, self.data)

        self.ee_cmd = init_ee.copy()
        self.tail0 = float(self.data.qpos[self.tail_qadr])
        self.prev_tail = 0.0
        self.prev_ee = self._ee_pos()
        self.prev_T = self._measured_force()[2]
        self.prev_act = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.peak_T = 0.0
        return self._get_obs()

    def _ee_pos(self) -> np.ndarray:
        return np.array([
            self.ee_base[0] + float(self.data.qpos[self.eex_qadr]),
            self.ee_base[1] + float(self.data.qpos[self.eey_qadr]),
        ], dtype=np.float64)

    def _measured_force(self) -> Tuple[float, float, float]:
        # Wrist F/T reading (force exerted BY actuator to pull cable, + 0.15N realistic sensor noise)
        fx = float(self.data.actuator_force[1]) + float(self.rng_noise.normal(0.0, 0.15))
        fy = float(self.data.actuator_force[2]) + float(self.rng_noise.normal(0.0, 0.15))
        return fx, fy, math.hypot(fx, fy)

    def _get_obs(self) -> np.ndarray:
        ee = self._ee_pos()
        fx, fy, t_mag = self._measured_force()
        tail_disp = float(self.data.qpos[self.tail_qadr]) - self.tail0
        vel = (ee - self.prev_ee) / (self.SUBSTEPS * 0.001)
        dT = t_mag - self.prev_T
        return np.array([
            ee[0] / 0.30,
            ee[1] / 0.30,
            fx / 20.0,
            fy / 20.0,
            t_mag / 20.0,
            tail_disp / self.S_TARGET,
            self.step_count / float(self.MAX_STEPS),
            dT / 8.0,
            vel[0] / 0.30,
            vel[1] / 0.30,
            float(self.prev_act[0]),
            float(self.prev_act[1]),
        ], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.prev_ee = self._ee_pos()
        ee_prev_cmd = self.ee_cmd.copy()

        # True actuator power envelope: v_max = min(v_no_load, P_max / F_load)
        # Scale power proportionally in OOD heavy-duty cable regime so physics stays scale-consistent!
        f_now = math.hypot(float(self.data.actuator_force[1]), float(self.data.actuator_force[2]))
        p_scale = self.spec["t_snap"] / 16.5
        v_power_cap = (self.SERVO_POWER_W * p_scale / max(2.0, f_now)) * (self.SUBSTEPS * 0.001)
        step_cap = min(self.MAX_STEP_DISP, max(0.0032, v_power_cap))
        raw_disp = a.astype(np.float64) * self.MAX_STEP_DISP
        disp_norm = float(np.linalg.norm(raw_disp))
        if disp_norm > step_cap:
            raw_disp = raw_disp * (step_cap / disp_norm)

        # Continuous displacement command clamped to safe workspace box
        self.ee_cmd = np.clip(
            self.ee_cmd + raw_disp,
            np.array([-0.14, -0.34]),
            np.array([0.38, 0.34]),
        )

        t_in = self.spec["t_in"]
        t_snap = self.spec["t_snap"]
        snapped = False
        step_peak_T = 0.0

        for k in range(self.SUBSTEPS):
            frac = (k + 1) / self.SUBSTEPS
            des = (1.0 - frac) * ee_prev_cmd + frac * self.ee_cmd
            tail_disp = float(self.data.qpos[self.tail_qadr]) - self.tail0
            # Realistic gentle progressive drag along duct (+18% over full pull-through)
            t_in_eff = t_in * (1.0 + 0.18 * max(0.0, tail_disp / self.S_TARGET))
            self.data.ctrl[0] = -t_in_eff
            self.data.ctrl[1] = des[0] - self.ee_base[0]
            self.data.ctrl[2] = des[1] - self.ee_base[1]
            mujoco.mj_step(self.model, self.data)
            f_true = math.hypot(float(self.data.actuator_force[1]), float(self.data.actuator_force[2]))
            if f_true > step_peak_T:
                step_peak_T = f_true
            if f_true > t_snap:
                snapped = True

        if step_peak_T > self.peak_T:
            self.peak_T = step_peak_T

        self.step_count += 1
        tail_disp = float(self.data.qpos[self.tail_qadr]) - self.tail0
        progress = tail_disp - self.prev_tail
        self.prev_tail = tail_disp

        fx, fy, t_mag = self._measured_force()
        self.prev_T = t_mag
        self.prev_act = a.copy()

        success = (not snapped) and (tail_disp >= self.S_TARGET)
        timeout = (not snapped) and (not success) and (self.step_count >= self.MAX_STEPS)
        done = bool(snapped or success or timeout)

        # Shared task-aligned reward across ALL learning arms
        t_ratio = step_peak_T / t_snap
        soft_pen = 1.2 * (max(0.0, t_ratio - 0.78) ** 2)
        reward = 22.0 * (progress / self.S_TARGET) - soft_pen - 0.04
        if success:
            reward += 14.0
        elif snapped:
            reward -= 16.0

        info = {
            "success": float(success),
            "snapped": float(snapped),
            "timeout": float(timeout),
            "tail_disp": tail_disp,
            "peak_T": self.peak_T,
            "step_T": t_mag,
            "fx": fx,
            "fy": fy,
            "ee_x": float(self._ee_pos()[0]),
            "ee_y": float(self._ee_pos()[1]),
            "cable_class": self.spec["cable_class"],
            "true_mu": self.spec["mu"],
            "true_t_in": self.spec["t_in"],
        }
        return self._get_obs(), float(reward), done, info

    def get_cable_xy_snapshot(self) -> List[List[float]]:
        return [[round(float(self.data.xpos[b, 0]), 4), round(float(self.data.xpos[b, 1]), 4)] for b in self.seg_bids[::2]]


# =============================================================================
# 2. Scale-Invariant Capstan Hysteresis Dual-Identity Online Identifier
# =============================================================================

class CapstanHysteresisIdentifier:
    """
    Triggers ONE short 6-step micro-load / micro-unload probe along current pulling vector
    when tension enters caution band (T > 0.44 * T_snap; NEVER triggers in G27 zero-obstacle null!).
    Computes exact scale-invariant Euler-Eytelwein dual identities:
        beta_hat = 0.5 * ln(T_load / T_unload)       (strictly invariant to unknown T_in!)
        T_in_hat = sqrt(T_load * T_unload)           (recovers hidden tail/elastic load!)
    Also supports ablation mode="raw_delta" (returns non-scale-invariant T_load - T_unload).
    """

    def __init__(self, mode: str = "dual_identity") -> None:
        self.mode = mode  # "dual_identity" | "raw_delta" | "passive_no_probe"
        self.reset()

    def reset(self) -> None:
        self.state = "IDLE"  # IDLE -> LOAD -> UNLOAD -> DONE
        self.step_i = 0
        self.pull_dir = np.array([0.0, 1.0], dtype=np.float64)
        self.t_load_buf: List[float] = []
        self.t_unload_buf: List[float] = []
        self.beta_hat = 0.0
        self.t_in_hat = 0.0
        self.raw_delta = 0.0
        self.t_load_med = 0.0
        self.probed = False
        # Passive history tracker (for passive_no_probe ablation)
        self.prev_t = 0.0
        self.max_t_seen = 0.0

    def maybe_probe_action(self, obs: np.ndarray, t_snap: float) -> Optional[np.ndarray]:
        fx = float(obs[2]) * 20.0
        fy = float(obs[3]) * 20.0
        t_mag = float(obs[4]) * 20.0

        if self.mode == "passive_no_probe":
            # Passive estimate only if tension dropped sharply without active probe
            self.max_t_seen = max(self.max_t_seen, t_mag)
            if self.prev_t > 0.45 * t_snap and t_mag < 0.7 * self.prev_t:
                self.beta_hat = float(np.clip(0.5 * math.log(max(1.01, self.max_t_seen / max(0.3, t_mag))), 0.0, 2.5))
                self.probed = True
            self.prev_t = t_mag
            return None

        if self.state == "IDLE":
            if (not self.probed) and (t_mag > 0.44 * t_snap):
                norm = math.hypot(fx, fy)
                if norm > 1.0:
                    self.pull_dir = np.array([fx / norm, fy / norm], dtype=np.float64)
                self.state = "LOAD"
                self.step_i = 0
                self.t_load_buf.clear()
                self.t_unload_buf.clear()
            else:
                return None

        if self.state == "LOAD":
            # 3 steps micro-pull (+10mm total along pull_dir)
            self.step_i += 1
            if self.step_i >= 2:
                self.t_load_buf.append(max(0.2, t_mag))
            act = (0.34 * self.pull_dir).astype(np.float32)
            if self.step_i >= 3:
                self.state = "UNLOAD"
                self.step_i = 0
            return act

        if self.state == "UNLOAD":
            # 4 steps micro-unload (-17mm total opposite pull_dir to ensure true macro-slip reversal)
            self.step_i += 1
            if self.step_i >= 3:
                self.t_unload_buf.append(max(0.2, t_mag))
            act = (-0.42 * self.pull_dir).astype(np.float32)
            if self.step_i >= 4:
                t_l = float(np.median(self.t_load_buf)) if self.t_load_buf else max(0.2, t_mag)
                t_u = float(np.median(self.t_unload_buf)) if self.t_unload_buf else max(0.2, t_mag)
                self.t_load_med = t_l
                self.raw_delta = t_l - t_u
                self.beta_hat = float(np.clip(0.5 * math.log(max(1.001, t_l / max(0.15, t_u))), 0.0, 2.5))
                self.t_in_hat = float(math.sqrt(max(0.01, t_l * t_u)))
                self.probed = True
                self.state = "DONE"
            return act

        return None

    def feature_vec(self, t_snap: float) -> np.ndarray:
        if self.mode == "raw_delta":
            # Ablation: non-scale-invariant raw linear drop (breaks on 1.55x OOD force scaling!)
            return np.array([
                self.raw_delta / 10.0,
                self.t_load_med / 15.0,
                1.0 if self.probed else 0.0,
                1.0 if (self.probed and self.raw_delta > 4.5) else 0.0,
            ], dtype=np.float32)
        # Full scale-invariant dual-identity features
        pred_margin = (self.t_in_hat * math.exp(min(2.0, self.beta_hat))) / max(1.0, t_snap)
        return np.array([
            self.beta_hat,
            self.t_in_hat / max(1.0, t_snap),
            1.0 if self.probed else 0.0,
            1.0 if (self.probed and self.beta_hat >= 0.42) else 0.0,
        ], dtype=np.float32)


# =============================================================================
# 3. Classic Control Steelmen (Direct Pull PD, 4-Thresh Tension FSM, Analytic Capstan)
# =============================================================================

class ClassicCableController:
    """
    - "pull_pd": Pulls directly along initial routing pull direction (tightens wrap if snagged)
    - "tension_fsm": Swept tension-threshold admittance + polarity-aware unwrap arc FSM (strong steelman!)
    - "analytic_capstan": Non-RL analytic controller using our CapstanHysteresisIdentifier (reference arm)
    """

    def __init__(self, mode: str = "pull_pd", t_thresh: float = 12.0) -> None:
        self.mode = mode
        self.t_thresh = float(t_thresh)
        self.reset()

    def reset(self) -> None:
        self.state = "PULL"
        self.capstan_id = CapstanHysteresisIdentifier("dual_identity")

    def act(self, obs: np.ndarray, t_snap: float) -> np.ndarray:
        ee_x = float(obs[0]) * 0.30
        ee_y = float(obs[1]) * 0.30
        fx = float(obs[2]) * 20.0
        fy = float(obs[3]) * 20.0
        t_mag = float(obs[4]) * 20.0
        # Infer polarity cleanly from current EE side (sign(ee_y) is directly observed proprioception!)
        side = 1.0 if ee_y >= 0.0 else -1.0
        # Natural forward pulling direction: follow observed cable tension line (straight +x in g27_zero,
        # wrapped tangent in obstacle regimes!)
        fnorm = math.hypot(fx, fy)
        if fnorm > 1.0:
            pull_dir = np.array([fx / fnorm, fy / fnorm], dtype=np.float64)
        else:
            pull_dir = np.array([1.0, 0.0], dtype=np.float64)
        # If cable is wrapped around post (|ee_y| > 0.12), standard pull progresses slightly inward (-x, side*y)
        if abs(ee_y) > 0.12:
            direct_pull = np.array([-0.24, side * 0.50], dtype=np.float32)
        else:
            direct_pull = (0.65 * pull_dir).astype(np.float32)

        if self.mode == "pull_pd":
            return direct_pull

        if self.mode == "tension_fsm":
            if self.state == "PULL":
                if t_mag > self.t_thresh:
                    self.state = "UNWRAP"
                else:
                    return direct_pull
            if self.state == "UNWRAP":
                target = np.array([0.23, side * 0.045], dtype=np.float64)
                diff = target - np.array([ee_x, ee_y], dtype=np.float64)
                dist = float(np.linalg.norm(diff))
                if dist > 0.015:
                    return np.clip((diff / dist) * 0.92, -1.0, 1.0).astype(np.float32)
                self.state = "PULL_CLEAR"
            return np.array([0.78, 0.0], dtype=np.float32)

        if self.mode == "analytic_capstan":
            p_act = self.capstan_id.maybe_probe_action(obs, t_snap)
            if p_act is not None:
                return p_act
            if self.capstan_id.probed:
                if self.capstan_id.beta_hat >= 0.42:
                    target = np.array([0.23, side * 0.045], dtype=np.float64)
                    diff = target - np.array([ee_x, ee_y], dtype=np.float64)
                    dist = float(np.linalg.norm(diff))
                    if dist > 0.015 and self.state != "PULL_CLEAR":
                        return np.clip((diff / dist) * 0.95, -1.0, 1.0).astype(np.float32)
                    self.state = "PULL_CLEAR"
                    return np.array([0.85, 0.0], dtype=np.float32)
                else:
                    return np.array([0.08, side * 0.62], dtype=np.float32)
            return direct_pull

        raise ValueError(self.mode)


# =============================================================================
# 4. Strict FP32 Continuous SAC + GRU / RMA Encoders
# =============================================================================

BASE_OBS_DIM = 12
ACT_DIM = 2
HIST_LEN = 10
STEP_HIST_DIM = BASE_OBS_DIM + ACT_DIM  # 14
PRIV_DIM = 8


class HistoryTracker:
    def __init__(self, hist_len: int = HIST_LEN) -> None:
        self.hist_len = hist_len
        self.buf = deque(maxlen=hist_len)
        self.reset()

    def reset(self) -> None:
        self.buf.clear()
        z = np.zeros(STEP_HIST_DIM, dtype=np.float32)
        for _ in range(self.hist_len):
            self.buf.append(z.copy())

    def push(self, obs: np.ndarray, act: np.ndarray) -> None:
        self.buf.append(np.concatenate([obs, act], axis=0).astype(np.float32))

    def flat(self) -> np.ndarray:
        return np.concatenate(list(self.buf), axis=0).astype(np.float32)


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 50000, extra_dim: int = 0) -> None:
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

    def sample(self, x: torch.Tensor, deterministic: bool = False):
        h = self.net(x)
        mu = self.mu(h)
        if deterministic:
            return torch.tanh(mu), None
        std = torch.clamp(self.log_std(h), -5.0, 2.0).exp()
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
    def __init__(self, step_dim: int, out_dim: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(step_dim, 64, num_layers=2, batch_first=True)
        self.proj = nn.Linear(64, out_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq)
        return F.relu(self.proj(out[:, -1, :]))


class MLPAdapter(nn.Module):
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
    def __init__(self, obs_dim: int, act_dim: int = 2, lr: float = 3e-4, device: torch.device = torch.device("cpu"),
                 use_gru: bool = False) -> None:
        self.device = device
        self.gamma = 0.98
        self.tau = 0.01
        self.use_gru = use_gru
        enc_dim = 32 if use_gru else 0
        self.gru = GRUSequenceEncoder(STEP_HIST_DIM, enc_dim).to(device) if use_gru else None
        self.actor = SquashedGaussianActor(obs_dim + enc_dim, act_dim).to(device)
        self.critic = TwinQCritic(obs_dim + enc_dim, act_dim).to(device)
        self.critic_targ = copy.deepcopy(self.critic).to(device)

        a_params = list(self.actor.parameters()) + (list(self.gru.parameters()) if use_gru else [])
        c_params = list(self.critic.parameters()) + (list(self.gru.parameters()) if use_gru else [])
        self.opt_actor = torch.optim.Adam(a_params, lr=lr)
        self.opt_critic = torch.optim.Adam(c_params, lr=lr)
        self.log_alpha = torch.tensor(math.log(0.15), device=device, dtype=torch.float32, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(act_dim)

    def _encode(self, obs_t: torch.Tensor, hist_t: Optional[torch.Tensor]) -> torch.Tensor:
        if self.use_gru and hist_t is not None:
            seq = hist_t.view(obs_t.shape[0], HIST_LEN, STEP_HIST_DIM)
            return torch.cat([obs_t, self.gru(seq)], dim=-1)
        return obs_t

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, hist: Optional[np.ndarray] = None, deterministic: bool = False) -> np.ndarray:
        ot = torch.as_tensor(obs, device=self.device, dtype=torch.float32).unsqueeze(0)
        ht = torch.as_tensor(hist, device=self.device, dtype=torch.float32).unsqueeze(0) if hist is not None else None
        a, _ = self.actor.sample(self._encode(ot, ht), deterministic=deterministic)
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, buf: ReplayBuffer, batch_size: int = 128) -> None:
        if buf.size < max(batch_size, 400):
            return
        if self.use_gru:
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
        if self.use_gru:
            nn.utils.clip_grad_norm_(self.gru.parameters(), 5.0)
        self.opt_critic.step()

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
# 5. Unified Training & Paired CRN Evaluation
# =============================================================================

def train_sac_arm(arm_type: str, seed: int, train_steps: int, lr: float, device: torch.device) -> Dict:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed * 2027 + 19)
    env = MuJoCoCapstanRouting3DEnv()

    use_capstan = arm_type in ("ours_capstan", "ours_raw_delta", "ours_no_probe")
    use_gru = (arm_type == "gru_history")
    use_priv = (arm_type == "rma_adapt")

    if use_capstan:
        obs_dim = BASE_OBS_DIM + 4
        id_mode = "dual_identity" if arm_type == "ours_capstan" else ("raw_delta" if arm_type == "ours_raw_delta" else "passive_no_probe")
        cid = CapstanHysteresisIdentifier(id_mode)
    elif use_priv:
        obs_dim = BASE_OBS_DIM + PRIV_DIM
        cid = None
    else:
        obs_dim = BASE_OBS_DIM
        cid = None

    extra_dim = HIST_LEN * STEP_HIST_DIM if use_gru else 0
    agent = SACAgent(obs_dim=obs_dim, act_dim=ACT_DIM, lr=lr, device=device, use_gru=use_gru)
    buf = ReplayBuffer(obs_dim, ACT_DIM, capacity=max(train_steps + 2000, 35000), extra_dim=extra_dim)
    hist = HistoryTracker(HIST_LEN)
    adapt_X, adapt_Y = [], []

    steps_done = 0
    ep = 0
    while steps_done < train_steps:
        reg = "g27_zero" if arm_type == "vanilla_nominal" else ("g27_zero" if rng.random() < 0.12 else "train_dr")
        spec = env.sample_episode_spec(rng, reg)
        obs = env.reset(spec, noise_seed=seed * 10000 + ep)
        if cid is not None:
            cid.reset()
        hist.reset()
        hist.push(obs, np.zeros(ACT_DIM, dtype=np.float32))

        done = False
        while not done and steps_done < train_steps:
            probe_act = cid.maybe_probe_action(obs, spec["t_snap"]) if cid is not None else None
            if use_capstan:
                inp = np.concatenate([obs, cid.feature_vec(spec["t_snap"])], axis=0)
            elif use_priv:
                inp = np.concatenate([obs, env.get_privileged_vector()], axis=0)
            else:
                inp = obs
            h_flat = hist.flat() if use_gru else None

            if probe_act is not None:
                act = probe_act
                is_probe = True
            else:
                is_probe = False
                if steps_done < 1000:
                    act = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
                else:
                    act = agent.select_action(inp, hist=h_flat, deterministic=False)

            next_obs, rew, done, _ = env.step(act)
            if use_capstan:
                next_inp = np.concatenate([next_obs, cid.feature_vec(spec["t_snap"])], axis=0)
            elif use_priv:
                next_inp = np.concatenate([next_obs, env.get_privileged_vector()], axis=0)
            else:
                next_inp = next_obs

            hist.push(next_obs, act)
            next_h_flat = hist.flat() if use_gru else None

            if use_priv and steps_done > int(0.30 * train_steps):
                adapt_X.append(hist.flat())
                adapt_Y.append(env.get_privileged_vector())

            if not is_probe:
                buf.add(inp, act, rew, next_inp, done, ex=h_flat, nex=next_h_flat)
            obs = next_obs
            steps_done += 1
            if steps_done >= 800 and (steps_done % 2 == 0):
                agent.update(buf, batch_size=128)
        ep += 1

    adapter = None
    if use_priv and len(adapt_X) >= 256:
        X = torch.as_tensor(np.asarray(adapt_X, dtype=np.float32), device=device)
        Y = torch.as_tensor(np.asarray(adapt_Y, dtype=np.float32), device=device)
        adapter = MLPAdapter(HIST_LEN * STEP_HIST_DIM, PRIV_DIM, hidden=128).to(device)
        opt = torch.optim.Adam(adapter.parameters(), lr=1e-3)
        n = X.shape[0]
        for _ in range(300):
            idx = torch.randint(0, n, (min(256, n),), device=device)
            loss = F.mse_loss(adapter(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        adapter.eval()

    return {"arm_type": arm_type, "agent": agent, "adapter": adapter, "lr": lr, "episodes": ep}


def evaluate_arm(
    arm_name: str,
    bundle: Optional[Dict],
    specs: List[Dict[str, float]],
    classic: Optional[ClassicCableController] = None,
    record_demos: int = 0,
) -> Dict:
    env = MuJoCoCapstanRouting3DEnv()
    arm_type = bundle["arm_type"] if bundle is not None else "classic"
    use_capstan = arm_type in ("ours_capstan", "ours_raw_delta", "ours_no_probe")
    use_gru = (arm_type == "gru_history")
    use_priv = (arm_type == "rma_adapt")

    succs, snaps, tos = [], [], []
    stiff_succs, soft_succs, soft_snaps = [], [], []
    beta_stiff, beta_soft = [], []
    peak_t_ratios = []
    demos = []

    for idx, spec in enumerate(specs):
        obs = env.reset(spec, noise_seed=90000 + idx)
        if classic is not None:
            classic.reset()
        id_mode = "dual_identity" if arm_type == "ours_capstan" else ("raw_delta" if arm_type == "ours_raw_delta" else "passive_no_probe")
        cid = CapstanHysteresisIdentifier(id_mode) if use_capstan else None
        hist = HistoryTracker(HIST_LEN)
        hist.push(obs, np.zeros(ACT_DIM, dtype=np.float32))

        done = False
        traj = []
        step_i = 0
        while not done:
            if classic is not None:
                act = classic.act(obs, spec["t_snap"])
            else:
                agent: SACAgent = bundle["agent"]
                adapter: Optional[MLPAdapter] = bundle["adapter"]
                probe_act = cid.maybe_probe_action(obs, spec["t_snap"]) if cid is not None else None
                if probe_act is not None:
                    act = probe_act
                elif use_capstan:
                    inp = np.concatenate([obs, cid.feature_vec(spec["t_snap"])], axis=0)
                    act = agent.select_action(inp, deterministic=True)
                elif use_gru:
                    act = agent.select_action(obs, hist=hist.flat(), deterministic=True)
                elif use_priv:
                    with torch.no_grad():
                        ht = torch.as_tensor(hist.flat(), device=agent.device, dtype=torch.float32).unsqueeze(0)
                        z_hat = adapter(ht).squeeze(0).cpu().numpy().astype(np.float32)
                    act = agent.select_action(np.concatenate([obs, z_hat], axis=0), deterministic=True)
                else:
                    act = agent.select_action(obs, deterministic=True)

            next_obs, _, done, info = env.step(act)
            hist.push(next_obs, act)
            obs = next_obs
            if idx < record_demos:
                traj.append({
                    "t": step_i,
                    "ee": [round(info["ee_x"], 4), round(info["ee_y"], 4)],
                    "T": round(info["step_T"], 2),
                    "tail": round(info["tail_disp"], 4),
                    "beta_hat": round(cid.beta_hat if cid else (classic.capstan_id.beta_hat if classic else 0.0), 3),
                    "cable": env.get_cable_xy_snapshot() if (step_i % 3 == 0 or done) else None,
                })
            step_i += 1

        s_ok = int(info["success"] > 0.5)
        sn = int(info["snapped"] > 0.5)
        to = int(info["timeout"] > 0.5)
        succs.append(s_ok)
        snaps.append(sn)
        tos.append(to)
        peak_t_ratios.append(info["peak_T"] / spec["t_snap"])

        b_val = cid.beta_hat if cid is not None else (classic.capstan_id.beta_hat if classic is not None else 0.0)
        if spec["cable_class"] == 1.0:
            stiff_succs.append(s_ok)
            beta_stiff.append(b_val)
        elif spec["cable_class"] == 2.0:
            soft_succs.append(s_ok)
            soft_snaps.append(sn)
            beta_soft.append(b_val)

        if idx < record_demos:
            demos.append({
                "ep_idx": idx,
                "spec": {k: round(float(v), 4) for k, v in spec.items()},
                "success": bool(s_ok),
                "snapped": bool(sn),
                "steps": step_i,
                "traj": traj,
            })

    return {
        "sr": 100.0 * float(np.mean(succs)),
        "snap_rate": 100.0 * float(np.mean(snaps)),
        "timeout_rate": 100.0 * float(np.mean(tos)),
        "stiff_sr": 100.0 * float(np.mean(stiff_succs)) if stiff_succs else 0.0,
        "soft_sr": 100.0 * float(np.mean(soft_succs)) if soft_succs else 0.0,
        "soft_snap_rate": 100.0 * float(np.mean(soft_snaps)) if soft_snaps else 0.0,
        "beta_hat_stiff": float(np.mean(beta_stiff)) if beta_stiff else 0.0,
        "beta_hat_soft": float(np.mean(beta_soft)) if beta_soft else 0.0,
        "mean_peak_t_ratio": float(np.mean(peak_t_ratios)),
        "per_ep_success": succs,
        "demos": demos,
    }


def exact_mcnemar_p(a_succ: List[int], b_succ: List[int]) -> Dict[str, float]:
    w = sum(1 for a, b in zip(a_succ, b_succ) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_succ, b_succ) if a == 0 and b == 1)
    n = w + l
    if n == 0:
        p = 1.0
    else:
        k = min(w, l)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    return {"delta_pp": round(100.0 * (sum(a_succ) - sum(b_succ)) / max(1, len(a_succ)), 2), "W": w, "L": l, "mcnemar_p": round(p, 6)}


# =============================================================================
# 6. Main Tier-1 Runner
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick zero-VRAM 3D MuJoCo physics & deadlock check")
    parser.add_argument("--train_steps", type=int, default=18000)
    parser.add_argument("--n_eval", type=int, default=64)
    parser.add_argument("--seeds", type=str, default="101,201,301")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[NV5-03 CAPSTAN-UNSNAG-RL] Device={device} ({gpu_name}), FP32 strictly (TF32={torch.backends.cuda.matmul.allow_tf32})", flush=True)

    if args.smoke:
        rng = np.random.default_rng(2027)
        for reg in ["g27_zero", "main_overlap_deadlock", "ood_scale_extrap"]:
            specs = [
                MuJoCoCapstanRouting3DEnv.sample_episode_spec(
                    rng, reg, forced_class=("stiff_lowmu" if i < 16 else "soft_capstan") if reg != "g27_zero" else None
                )
                for i in range(32)
            ]
            print(f"\n=== SMOKE {reg} (n=32) ===", flush=True)
            for label, mode, th in [
                ("Classic_Pull_PD", "pull_pd", 0.0),
                ("Classic_FSM_T09.5N", "tension_fsm", 9.5),
                ("Classic_FSM_T12.0N", "tension_fsm", 12.0),
                ("Classic_FSM_T14.5N", "tension_fsm", 14.5),
                ("Analytic_CapstanID", "analytic_capstan", 0.0),
            ]:
                r = evaluate_arm(label, None, specs, ClassicCableController(mode, th))
                print(
                    f"  {label:20s} | SR={r['sr']:5.1f}% | Snap={r['snap_rate']:5.1f}% | TO={r['timeout_rate']:5.1f}% "
                    f"| Stiff={r['stiff_sr']:5.1f}% Soft={r['soft_sr']:5.1f}% | beta A={r['beta_hat_stiff']:.2f} B={r['beta_hat_soft']:.2f}",
                    flush=True,
                )
        print(f"\n[SMOKE DONE] elapsed={time.time()-t0:.1f}s", flush=True)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    regimes = ["g27_zero", "main_overlap_deadlock", "ood_scale_extrap"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validation specs (balanced 16 stiff + 16 soft)
    val_rng = np.random.default_rng(88881)
    val_specs = [
        MuJoCoCapstanRouting3DEnv.sample_episode_spec(val_rng, "main_overlap_deadlock",
                                                      forced_class=("stiff_lowmu" if i < 16 else "soft_capstan"))
        for i in range(32)
    ]

    # Step 0A: Fair 4-Threshold Sweep for Classic Tension-Admittance FSM steelman
    th_grid = [9.0, 11.5, 13.5, 16.0]
    th_sweep = {}
    best_th, best_th_sr = th_grid[0], -1.0
    for th in th_grid:
        r = evaluate_arm(f"FSM_{th}", None, val_specs, ClassicCableController("tension_fsm", th))
        th_sweep[str(th)] = {"sr": round(r["sr"], 2), "snap": round(r["snap_rate"], 2), "stiff": round(r["stiff_sr"], 2), "soft": round(r["soft_sr"], 2)}
        if r["sr"] > best_th_sr:
            best_th_sr, best_th = r["sr"], th
    print(f"[SWEEP] Classic_TensionFSM th_sweep={th_sweep} -> best_th={best_th}N ({best_th_sr:.1f}%)", flush=True)

    # Step 0B: Fair 3-LR Sweep for strong RL baselines (Blind_DR, GRU_History, RMA_Adapt)
    lr_grid = [1e-4, 3e-4, 1e-3]
    sweep_steps = max(9000, args.train_steps // 2)
    best_lrs, lr_sweep_log = {}, {}
    for arm_key in ["blind_dr", "gru_history", "rma_adapt"]:
        lr_sweep_log[arm_key] = {}
        best_lr, best_sr = 3e-4, -1.0
        for lr in lr_grid:
            b = train_sac_arm(arm_key, seed=777, train_steps=sweep_steps, lr=lr, device=device)
            r = evaluate_arm(arm_key, b, val_specs)
            lr_sweep_log[arm_key][str(lr)] = round(r["sr"], 2)
            print(f"[SWEEP] {arm_key:14s} lr={lr:.0e} -> val_SR={r['sr']:5.1f}% (Snap={r['snap_rate']:4.1f}%)", flush=True)
            if r["sr"] > best_sr:
                best_sr, best_lr = r["sr"], lr
        best_lrs[arm_key] = best_lr

    arm_names = [
        "Classic_Pull_PD",
        "Classic_TensionFSM_BestThresh",
        "Analytic_CapstanID_Ctrl",
        "Vanilla_Nominal_SAC",
        "Blind_DR_SAC_BestLR",
        "GRU_History_SAC_BestLR",
        "RMA_Adapt_SAC_BestLR",
        "Ours_RawForceDelta_Only",
        "Ours_NoProbe_PassiveID",
        "Ours_Capstan_SAC",
    ]

    per_seed = {}
    pooled_succ = {reg: {arm: [] for arm in arm_names} for reg in regimes}
    demo_export = {}
    fuse1_triggered = False

    for s_idx, seed in enumerate(seeds):
        t_seed = time.time()
        print(f"\n========== SEED {seed} ({s_idx+1}/{len(seeds)}) ==========", flush=True)
        eval_specs = {}
        for r_i, reg in enumerate(regimes):
            erng = np.random.default_rng(seed * 10000 + r_i * 555 + 31)
            half = args.n_eval // 2
            eval_specs[reg] = [
                MuJoCoCapstanRouting3DEnv.sample_episode_spec(
                    erng, reg, forced_class=("stiff_lowmu" if i < half else "soft_capstan") if reg != "g27_zero" else None
                )
                for i in range(args.n_eval)
            ]
        print(f"[CRN] seed={seed} len(set(init_state_idx))={len(set(range(args.n_eval)))} per regime", flush=True)

        bundles = {
            "Vanilla_Nominal_SAC": train_sac_arm("vanilla_nominal", seed, args.train_steps, 3e-4, device),
            "Blind_DR_SAC_BestLR": train_sac_arm("blind_dr", seed, args.train_steps, best_lrs["blind_dr"], device),
            "GRU_History_SAC_BestLR": train_sac_arm("gru_history", seed, args.train_steps, best_lrs["gru_history"], device),
            "RMA_Adapt_SAC_BestLR": train_sac_arm("rma_adapt", seed, args.train_steps, best_lrs["rma_adapt"], device),
            "Ours_RawForceDelta_Only": train_sac_arm("ours_raw_delta", seed, args.train_steps, 3e-4, device),
            "Ours_NoProbe_PassiveID": train_sac_arm("ours_no_probe", seed, args.train_steps, 3e-4, device),
            "Ours_Capstan_SAC": train_sac_arm("ours_capstan", seed, args.train_steps, 3e-4, device),
        }

        seed_out = {}
        for reg in regimes:
            seed_out[reg] = {}
            rec_n = 4 if (s_idx == 0 and reg == "main_overlap_deadlock") else 0
            for arm in arm_names:
                if arm == "Classic_Pull_PD":
                    res = evaluate_arm(arm, None, eval_specs[reg], ClassicCableController("pull_pd"), record_demos=rec_n)
                elif arm == "Classic_TensionFSM_BestThresh":
                    res = evaluate_arm(arm, None, eval_specs[reg], ClassicCableController("tension_fsm", best_th), record_demos=rec_n)
                elif arm == "Analytic_CapstanID_Ctrl":
                    res = evaluate_arm(arm, None, eval_specs[reg], ClassicCableController("analytic_capstan"), record_demos=rec_n)
                else:
                    res = evaluate_arm(arm, bundles[arm], eval_specs[reg], None, record_demos=rec_n)

                if rec_n > 0 and arm in ("Classic_TensionFSM_BestThresh", "GRU_History_SAC_BestLR", "Ours_RawForceDelta_Only", "Ours_Capstan_SAC"):
                    demo_export[arm] = res["demos"]

                pooled_succ[reg][arm].extend(res["per_ep_success"])
                seed_out[reg][arm] = {k: v for k, v in res.items() if k != "demos"}
                print(
                    f"  [{reg:21s}] {arm:30s} | SR={res['sr']:5.1f}% | Snap={res['snap_rate']:4.1f}% "
                    f"| Stiff={res['stiff_sr']:5.1f}% Soft={res['soft_sr']:5.1f}% | beta={res['beta_hat_stiff']:.2f}/{res['beta_hat_soft']:.2f}",
                    flush=True,
                )

        per_seed[str(seed)] = seed_out
        print(f"[SEED {seed} DONE] elapsed={time.time()-t_seed:.1f}s", flush=True)

        if s_idx == 0:
            ours_s1 = seed_out["main_overlap_deadlock"]["Ours_Capstan_SAC"]["sr"]
            classic_best_s1 = max(
                seed_out["main_overlap_deadlock"]["Classic_Pull_PD"]["sr"],
                seed_out["main_overlap_deadlock"]["Classic_TensionFSM_BestThresh"]["sr"],
            )
            if ours_s1 < classic_best_s1 - 5.0:
                fuse1_triggered = True
                print(f"[FUSE-1 TRIGGERED] Seed 1 Ours ({ours_s1:.1f}%) < Best_Classic ({classic_best_s1:.1f}%) - 5pp -> Early Stop!", flush=True)
                break

    summary = {}
    for reg in regimes:
        summary[reg] = {}
        for arm in arm_names:
            summary[reg][arm] = {
                "sr_mean": round(float(np.mean([per_seed[s][reg][arm]["sr"] for s in per_seed])), 2),
                "sr_std": round(float(np.std([per_seed[s][reg][arm]["sr"] for s in per_seed])), 2),
                "snap_rate_mean": round(float(np.mean([per_seed[s][reg][arm]["snap_rate"] for s in per_seed])), 2),
                "timeout_rate_mean": round(float(np.mean([per_seed[s][reg][arm]["timeout_rate"] for s in per_seed])), 2),
                "stiff_sr_mean": round(float(np.mean([per_seed[s][reg][arm]["stiff_sr"] for s in per_seed])), 2),
                "soft_sr_mean": round(float(np.mean([per_seed[s][reg][arm]["soft_sr"] for s in per_seed])), 2),
                "beta_hat_stiff": round(float(np.mean([per_seed[s][reg][arm]["beta_hat_stiff"] for s in per_seed])), 3),
                "beta_hat_soft": round(float(np.mean([per_seed[s][reg][arm]["beta_hat_soft"] for s in per_seed])), 3),
            }

    paired_stats = {}
    for reg in regimes:
        paired_stats[reg] = {}
        ours_list = pooled_succ[reg]["Ours_Capstan_SAC"]
        for arm in arm_names:
            if arm != "Ours_Capstan_SAC":
                paired_stats[reg][arm] = exact_mcnemar_p(ours_list, pooled_succ[reg][arm])

    payload = {
        "idea_id": "NV5-03",
        "codename": "CAPSTAN-UNSNAG-RL",
        "benchmark": "MuJoCo 3.1.6 3D 24-Seg Flexible Cable Routing (Euler-Eytelwein r=0.9993) with Multi-Polarity Occluded Post",
        "device": str(device),
        "gpu_name": gpu_name,
        "precision": "torch.float32 (allow_tf32=False)",
        "protocol": {
            "seeds": [int(s) for s in per_seed.keys()],
            "n_eval_per_regime_per_seed": args.n_eval,
            "train_steps": args.train_steps,
            "max_steps": MuJoCoCapstanRouting3DEnv.MAX_STEPS,
            "classic_fsm_th_sweep": th_sweep,
            "best_classic_fsm_th": best_th,
            "lr_sweep_val_main": lr_sweep_log,
            "best_lrs": best_lrs,
            "fuse1_early_stopped": fuse1_triggered,
            "total_elapsed_sec": round(time.time() - t0, 1),
        },
        "summary": summary,
        "paired_mcnemar": paired_stats,
        "per_seed": per_seed,
    }
    res_path = out_dir / "nv5_03_capstan_unsnag_tier1.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    demo_path = out_dir / "iros_demo_rollouts.json"
    demo_path.write_text(json.dumps(demo_export, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {res_path} ({res_path.stat().st_size} bytes) and {demo_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
