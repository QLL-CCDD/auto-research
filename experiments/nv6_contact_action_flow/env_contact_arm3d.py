#!/usr/bin/env python3
"""
NV6-01: 3D 7-DoF Rigid-Contact Arm Environment (500Hz MuJoCo Physics, 25Hz Policy Replanning)

物理机制：
  - 标准 7-DoF 串联刚体机械臂（真实连杆质量、惯量、重力、关节阻尼）与刚性脆性工作台交互；
  - 500Hz 物理子步 (dt=0.002s) + 25Hz 策略控制 (n_substeps=20)，每回合 max_steps=80 (3.2s)；
  - 真实执行器力矩率上限 |d tau / dt| <= tau_rate_max 与刚性碰撞峰值法向冲击力上限 F_peak <= F_max；
  - 桌面真实高度 z_table 在 [0.22, 0.30]m 随机扰动且对策略隐蔽（t=0 严格零侧信道泄露）；
  - 所有实验臂共享严格一致的 obs_dim, action_dim=4, max_steps=80, action_limit=1.0, control_hz=25。
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

ARM7_CONTACT_XML = r"""
<mujoco model="nv6_arm7_rigid_contact">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <default>
    <joint damping="1.2" armature="0.06" frictionloss="0.08"/>
    <geom condim="3" friction="0.35 0.005 0.0001" solref="0.018 1.0" solimp="0.90 0.96 0.005"/>
    <motor ctrllimited="true" ctrlrange="-87 87"/>
  </default>
  <worldbody>
    <light pos="0.5 0.0 1.8" dir="0 0 -1"/>
    <geom name="floor" type="plane" pos="0 0 0" size="2 2 0.1" contype="0" conaffinity="0" rgba="0.85 0.85 0.85 1"/>

    <!-- Compliant-pad fragile work surface (height randomized per episode via model.body_pos) -->
    <body name="table_body" pos="0.48 0.0 0.24">
      <geom name="table_geom" type="box" size="0.30 0.36 0.02" pos="0 0 0"
            contype="1" conaffinity="1" solref="0.018 1.0" solimp="0.90 0.96 0.005"
            friction="0.38 0.005 0.0001" rgba="0.25 0.45 0.65 1"/>
    </body>

    <!-- Visual target marker (no collision) -->
    <body name="target_marker" pos="0.52 0.10 0.26">
      <geom name="target_geom" type="cylinder" size="0.035 0.002" contype="0" conaffinity="0" rgba="0.15 0.85 0.3 0.7"/>
    </body>

    <!-- 7-DoF Serial Rigid-Body Manipulator -->
    <body name="arm_base" pos="0 0 0">
      <geom type="cylinder" size="0.07 0.06" pos="0 0 0.06" mass="4.0" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.14">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.055" mass="2.8" contype="0" conaffinity="0"/>
        <body name="link2" pos="0 0 0.18">
          <joint name="j2" type="hinge" axis="0 1 0" range="-1.7 1.7"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.17" size="0.05" mass="2.5" contype="0" conaffinity="0"/>
          <body name="link3" pos="0 0 0.17">
            <joint name="j3" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
            <geom type="capsule" fromto="0 0 0 0.05 0 0.16" size="0.048" mass="2.2" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.05 0 0.16">
              <joint name="j4" type="hinge" axis="0 -1 0" range="-2.95 -0.1"/>
              <geom type="capsule" fromto="0 0 0 -0.05 0 0.18" size="0.045" mass="2.0" contype="0" conaffinity="0"/>
              <body name="link5" pos="-0.05 0 0.18">
                <joint name="j5" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.04" mass="1.5" contype="0" conaffinity="0"/>
                <body name="link6" pos="0 0 0.18">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-0.1 3.5"/>
                  <geom type="capsule" fromto="0 0 0 0.06 0 0.09" size="0.036" mass="1.1" contype="0" conaffinity="0"/>
                  <body name="link7" pos="0.06 0 0.09">
                    <joint name="j7" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                    <geom type="capsule" fromto="0 0 0 0 0 0.06" size="0.03" mass="0.6" contype="0" conaffinity="0"/>
                    <geom name="ee_tip" type="sphere" pos="0 0 0.085" size="0.025" mass="0.25"
                          contype="1" conaffinity="1" solref="0.018 1.0" solimp="0.90 0.96 0.005"
                          friction="0.38 0.005 0.0001" rgba="0.9 0.25 0.2 1"/>
                    <site name="ee_site" pos="0 0 0.085" size="0.01"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-87 87"/>
    <motor name="m2" joint="j2" ctrlrange="-87 87"/>
    <motor name="m3" joint="j3" ctrlrange="-87 87"/>
    <motor name="m4" joint="j4" ctrlrange="-87 87"/>
    <motor name="m5" joint="j5" ctrlrange="-40 40"/>
    <motor name="m6" joint="j6" ctrlrange="-40 40"/>
    <motor name="m7" joint="j7" ctrlrange="-25 25"/>
  </actuator>
</mujoco>
"""


class RigidContactArm3DEnv:
    """
    3D 7-DoF 高速刚性接触擦拭/对接环境（500Hz MuJoCo 物理 + 25Hz 策略控制）。
    严格对称性：所有动作流模式共享完全相同的 obs_dim=27, action_dim=4, max_steps=80, control_hz=25, action_limit=1.0。
    """

    OBS_DIM = 27
    ACT_DIM = 4
    DT_SIM = 0.002
    N_SUBSTEPS = 20  # 25 Hz policy replanning
    CONTROL_HZ = 25
    MAX_STEPS = 80   # 3.2 seconds total

    def __init__(
        self,
        action_mode: str = "zoh",
        dsal_k: float = 10.0,
        f_max: float = 42.0,
        f_min_contact: float = 2.0,
        tau_rate_max: float = 350.0,
        v_max: float = 0.60,
        table_z_range: tuple[float, float] = (0.21, 0.29),
        kp_nom: float = 750.0,
        kd_nom: float = 42.0,
        caf_omega_nom: float = 24.0,
        caf_contact_thresh: float = 0.8,
        contact_obs_noise_std: float = 0.0,
        terminate_on_breach: bool = True,
    ) -> None:
        self.action_mode = str(action_mode)
        self.dsal_k = float(dsal_k)
        self.f_max = float(f_max)
        self.f_min_contact = float(f_min_contact)
        self.tau_rate_max = float(tau_rate_max)
        self.v_max = float(v_max)
        self.table_z_range = (float(table_z_range[0]), float(table_z_range[1]))
        self.table_z_nom = 0.5 * (self.table_z_range[0] + self.table_z_range[1])
        self.kp_nom = float(kp_nom)
        self.kd_nom = float(kd_nom)
        self.caf_omega_nom = float(caf_omega_nom)
        self.caf_contact_thresh = float(caf_contact_thresh)
        self.contact_obs_noise_std = float(contact_obs_noise_std)
        self.terminate_on_breach = bool(terminate_on_breach)

        self.model = mujoco.MjModel.from_xml_string(ARM7_CONTACT_XML)
        self.data = mujoco.MjData(self.model)

        self.table_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "table_body")
        self.target_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_marker")
        self.table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
        self.ee_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_tip")
        self.ee_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.ctrl_limit = np.array([87.0, 87.0, 87.0, 87.0, 40.0, 40.0, 25.0], dtype=np.float64)

        # Home posture: EE safely suspended around x=0.44, y=0.0, z=0.45 (> max table z 0.29 + 0.025)
        self.q_home = np.array([0.0, 0.30, 0.0, -1.55, 0.0, 2.15, 0.0], dtype=np.float64)
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._f6 = np.zeros(6, dtype=np.float64)

        self.rng = np.random.default_rng(0)
        self.table_z = self.table_z_nom
        self.goal_xy = np.array([0.50, 0.12], dtype=np.float64)
        self.step_count = 0
        self.hold_steps = 0
        self.reached_surface = False
        self.breached = False
        self.max_force_ep = 0.0
        self.tau_prev = np.zeros(7, dtype=np.float64)
        self.x_ref = np.zeros(3, dtype=np.float64)
        self.a_flow = np.zeros(4, dtype=np.float64)
        self.a_flow_dot = np.zeros(4, dtype=np.float64)
        self.prev_v_cmd = np.zeros(3, dtype=np.float64)
        self.prev_a_cmd = np.zeros(3, dtype=np.float64)
        self.jerk_sq_sum = 0.0
        self.jerk_count = 0
        self.tau_sat_steps = 0
        self.total_substeps = 0
        self.last_force_vec = np.zeros(3, dtype=np.float64)
        self.last_normal_force = 0.0
        self.last_contact_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.contact_active = False

    def arm_config(self) -> dict[str, Any]:
        return {
            "action_mode": self.action_mode,
            "action_dim": self.ACT_DIM,
            "obs_dim": self.OBS_DIM,
            "max_steps": self.MAX_STEPS,
            "action_limit": 1.0,
            "control_hz": self.CONTROL_HZ,
        }

    def _ee_pos_vel(self) -> tuple[np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self.ee_sid].copy()
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.ee_sid)
        vel = self._jacp @ self.data.qvel
        return pos, vel

    def _read_contact_force(self) -> tuple[float, np.ndarray, np.ndarray]:
        fn_total = 0.0
        f_world = np.zeros(3, dtype=np.float64)
        n_accum = np.zeros(3, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == self.ee_gid and g2 == self.table_gid) or (g2 == self.ee_gid and g1 == self.table_gid):
                mujoco.mj_contactForce(self.model, self.data, i, self._f6)
                # frame[0:3] is contact normal pointing from geom1 to geom2
                frame = con.frame.reshape(3, 3)
                sign = 1.0 if g1 == self.table_gid else -1.0
                # Force acting ON ee_tip in world coordinates
                f_local = self._f6[:3]
                f_w = (frame.T @ f_local) * sign
                n_w = frame[0] * sign
                fn = max(0.0, float(self._f6[0]))
                fn_total += fn
                f_world += f_w
                n_accum += n_w * max(fn, 1e-6)
        n_norm = float(np.linalg.norm(n_accum))
        if n_norm > 1e-8:
            normal = n_accum / n_norm
        else:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return fn_total, f_world, normal

    def reset(
        self,
        seed: int | None = None,
        table_z_override: float | None = None,
        goal_xy_override: tuple[float, float] | None = None,
        q_jitter_override: np.ndarray | None = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))

        if table_z_override is not None:
            self.table_z = float(table_z_override)
        else:
            self.table_z = float(self.rng.uniform(self.table_z_range[0], self.table_z_range[1]))

        if goal_xy_override is not None:
            self.goal_xy = np.array(goal_xy_override, dtype=np.float64)
        else:
            gx = float(self.rng.uniform(0.37, 0.57))
            gy = float(self.rng.uniform(-0.18, 0.18))
            if abs(gy) < 0.06:
                gy = math.copysign(0.11, gy if gy != 0.0 else (1.0 if self.rng.random() > 0.5 else -1.0))
            self.goal_xy = np.array([gx, gy], dtype=np.float64)

        # Place table top surface exactly at self.table_z (box half-height = 0.02)
        self.model.body_pos[self.table_bid] = np.array([0.48, 0.0, self.table_z - 0.02], dtype=np.float64)
        self.model.body_pos[self.target_bid] = np.array([self.goal_xy[0], self.goal_xy[1], self.table_z + 0.002], dtype=np.float64)

        mujoco.mj_resetData(self.model, self.data)
        if q_jitter_override is not None:
            q_init = self.q_home + np.asarray(q_jitter_override, dtype=np.float64)
        else:
            q_init = self.q_home + self.rng.uniform(-0.08, 0.08, size=7)
        self.data.qpos[:7] = q_init
        self.data.qvel[:7] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Initialize torque at gravity compensation so t=0 starts in smooth equilibrium
        self.tau_prev = np.clip(self.data.qfrc_bias[:7].copy(), -self.ctrl_limit, self.ctrl_limit)
        self.data.ctrl[:7] = self.tau_prev

        pos, _ = self._ee_pos_vel()
        self.x_ref = pos.copy()
        self.a_flow = np.zeros(4, dtype=np.float64)
        self.a_flow_dot = np.zeros(4, dtype=np.float64)
        self.prev_v_cmd = np.zeros(3, dtype=np.float64)
        self.prev_a_cmd = np.zeros(3, dtype=np.float64)
        self.jerk_sq_sum = 0.0
        self.jerk_count = 0
        self.tau_sat_steps = 0
        self.total_substeps = 0
        self.step_count = 0
        self.hold_steps = 0
        self.reached_surface = False
        self.breached = False
        self.max_force_ep = 0.0
        self.last_normal_force, self.last_force_vec, self.last_contact_normal = self._read_contact_force()
        self.contact_active = self.last_normal_force > self.caf_contact_thresh
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        pos, vel = self._ee_pos_vel()
        f_obs = self.last_force_vec / 25.0
        fn_obs = self.last_normal_force / 25.0
        if self.contact_obs_noise_std > 0.0 and self.step_count > 0:
            f_obs = f_obs + self.rng.normal(0.0, self.contact_obs_noise_std, size=3)
            fn_obs = max(0.0, fn_obs + float(self.rng.normal(0.0, self.contact_obs_noise_std)))
        goal_rel_xy = self.goal_xy - pos[:2]
        z_rel_nom = pos[2] - (self.table_z_nom + 0.025)
        time_rem = 1.0 - float(self.step_count) / float(self.MAX_STEPS)
        obs = np.concatenate([
            pos,                         # 3
            vel,                         # 3
            self.data.qpos[:7],          # 7
            goal_rel_xy,                 # 2
            np.array([z_rel_nom], dtype=np.float64),  # 1
            f_obs,                       # 3
            np.array([fn_obs, float(self.contact_active)], dtype=np.float64),  # 2
            self.a_flow,                 # 4 (expose filtered state to critic/actor -> no action aliasing)
            np.array([time_rem, float(self.hold_steps) / 8.0], dtype=np.float64),  # 2
        ]).astype(np.float32)
        return obs

    def _compute_osc_torque(self, v_cmd: np.ndarray, kp: float, kd: float, f_ff_z: float = 0.0) -> np.ndarray:
        pos, vel = self._ee_pos_vel()
        self.x_ref = self.x_ref + v_cmd * self.DT_SIM
        # Keep virtual reference within 6cm ball of EE to prevent windup while maintaining crisp force response
        diff = self.x_ref - pos
        dnorm = float(np.linalg.norm(diff))
        if dnorm > 0.06:
            self.x_ref = pos + diff * (0.06 / dnorm)

        f_ee = kp * (self.x_ref - pos) + kd * (v_cmd - vel)
        f_ee[2] += f_ff_z

        # Operational space transpose + nullspace posture damping
        j = self._jacp  # (3, 7)
        tau_task = j.T @ f_ee
        jjt = j @ j.T + 1e-4 * np.eye(3)
        j_pinv = j.T @ np.linalg.inv(jjt)
        null_proj = np.eye(7) - j.T @ j_pinv.T
        tau_null = null_proj @ (18.0 * (self.q_home - self.data.qpos[:7]) - 3.5 * self.data.qvel[:7])
        tau_raw = tau_task + tau_null + self.data.qfrc_bias[:7]
        return tau_raw

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.step_count += 1

        # Snapshot start-of-step flow state for closed-form sub-step analytical evaluation
        a_start = self.a_flow.copy()
        adot_start = self.a_flow_dot.copy()
        dt_step_max_tau = self.tau_rate_max * self.DT_SIM

        step_max_fn = 0.0
        step_fn_sum = 0.0
        step_contact_substeps = 0
        was_in_contact = self.contact_active

        for s in range(self.N_SUBSTEPS):
            tau_s = (s + 1) * self.DT_SIM  # continuous time elapsed inside [0, 0.04s]

            # Read real-time 500Hz contact state
            fn_now, f_vec_now, n_now = self._read_contact_force()
            in_contact_now = fn_now > self.caf_contact_thresh

            kp_eff = self.kp_nom
            kd_eff = self.kd_nom
            f_ff_z = 0.0

            if self.action_mode == "zoh":
                a_t = act.copy()
                adot_t = np.zeros(4, dtype=np.float64)
                f_ff_z = -6.0 * max(0.0, act[3])

            elif self.action_mode == "dsal_ode":
                # Exact DSAL closed-form isotropic linear ODE solution: a(t) = gamma + e^{-k*tau}(a_s - gamma)
                k = self.dsal_k
                decay = math.exp(-k * tau_s)
                a_t = act + decay * (a_start - act)
                adot_t = -k * decay * (a_start - act)
                f_ff_z = -6.0 * max(0.0, a_t[3])

            elif self.action_mode == "vices":
                # Variable Impedance Control in End-Effector Space (IROS 2019): u4 modulates stiffness dynamically
                a_t = act.copy()
                adot_t = np.zeros(4, dtype=np.float64)
                kp_eff = 100.0 + 225.0 * (act[3] + 1.0)  # [100, 550] N/m
                kd_eff = 2.0 * 0.92 * math.sqrt(kp_eff * 1.1)

            elif self.action_mode == "ema_reset":
                # 1-line trivial ablation: isotropic exponential smoothing + hard reset on contact onset
                if in_contact_now and not was_in_contact:
                    _, vel_now = self._ee_pos_vel()
                    a_start[:3] = np.clip(vel_now / self.v_max, -1.0, 1.0)
                    a_start[3] = 0.0
                    pos_now, _ = self._ee_pos_vel()
                    self.x_ref = pos_now.copy()
                decay = math.exp(-self.dsal_k * tau_s)
                a_t = act + decay * (a_start - act)
                adot_t = -self.dsal_k * decay * (a_start - act)
                f_ff_z = -6.0 * max(0.0, a_t[3])

            elif self.action_mode == "caf":
                # Closed-Form Contact-Complementary Anisotropic Flow (NV6-01 Core Operator)
                # 1) Free-space critically damped minimum-jerk closed-form flow:
                #    a(t) = gamma + e^{-w*t} * [(a0 - gamma) + (adot0 + w*(a0 - gamma))*t]
                # 2) On rigid contact: Moreau normal-cone complementary projection annihilates
                #    inward normal memory (a0_n^-, adot0_n^-), inward target (act_n^-), and inward
                #    reference penetration ONLY along contact normal n, preserving C1/C2 tangential flow!
                w = self.caf_omega_nom * (0.75 + 0.5 * 0.5 * (act[3] + 1.0))
                act_eff = act.copy()
                if in_contact_now:
                    n = n_now
                    pos_now, _ = self._ee_pos_vel()
                    if not was_in_contact:
                        a_n = float(np.dot(a_start[:3], n))
                        if a_n < 0.0:
                            a_start[:3] = a_start[:3] - a_n * n
                        adot_n = float(np.dot(adot_start[:3], n))
                        if adot_n < 0.0:
                            adot_start[:3] = adot_start[:3] - adot_n * n
                        ref_err_n = float(np.dot(self.x_ref - pos_now, n))
                        if ref_err_n < 0.0:
                            self.x_ref = self.x_ref - ref_err_n * n
                    # Project inward commanded target velocity onto complementary half-space (v_n >= -0.02)
                    act_n = float(np.dot(act_eff[:3], n))
                    if act_n < -0.02:
                        act_eff[:3] = act_eff[:3] - (act_n + 0.02) * n
                decay = math.exp(-w * tau_s)
                delta0 = a_start - act_eff
                a_t = act_eff + decay * (delta0 + (adot_start + w * delta0) * tau_s)
                adot_t = decay * (adot_start - (w * w) * delta0 * tau_s - w * adot_start * tau_s)
                if in_contact_now:
                    n = n_now
                    v_n = float(np.dot(a_t[:3], n))
                    if v_n < -0.02:
                        a_t[:3] = a_t[:3] - (v_n + 0.02) * n
                        adot_t[:3] = adot_t[:3] - float(np.dot(adot_t[:3], n)) * n
                    f_ff_z = -(4.0 + 7.0 * 0.5 * (a_t[3] + 1.0))
            else:
                raise ValueError(f"Unknown action_mode: {self.action_mode}")

            was_in_contact = in_contact_now
            v_cmd = a_t[:3] * self.v_max

            # Track command jerk (second derivative of commanded EE velocity at 500Hz)
            a_cmd_now = (v_cmd - self.prev_v_cmd) / self.DT_SIM
            if self.total_substeps >= 1:
                jerk_vec = (a_cmd_now - self.prev_a_cmd) / self.DT_SIM
                self.jerk_sq_sum += float(np.dot(jerk_vec, jerk_vec))
                self.jerk_count += 1
            self.prev_v_cmd = v_cmd.copy()
            self.prev_a_cmd = a_cmd_now.copy()

            tau_raw = self._compute_osc_torque(v_cmd, kp_eff, kd_eff, f_ff_z=f_ff_z)
            dtau = tau_raw - self.tau_prev
            if np.any(np.abs(dtau) > dt_step_max_tau):
                self.tau_sat_steps += 1
            tau_cmd = self.tau_prev + np.clip(dtau, -dt_step_max_tau, dt_step_max_tau)
            tau_cmd = np.clip(tau_cmd, -self.ctrl_limit, self.ctrl_limit)
            self.data.ctrl[:7] = tau_cmd
            self.tau_prev = tau_cmd

            mujoco.mj_step(self.model, self.data)
            self.total_substeps += 1

            fn_post, f_vec_post, n_post = self._read_contact_force()
            self.last_normal_force = fn_post
            self.last_force_vec = f_vec_post
            self.last_contact_normal = n_post
            self.contact_active = fn_post > self.caf_contact_thresh

            step_max_fn = max(step_max_fn, fn_post)
            step_fn_sum += fn_post
            if fn_post >= self.f_min_contact:
                step_contact_substeps += 1
            self.max_force_ep = max(self.max_force_ep, fn_post)

            self.a_flow = a_t
            self.a_flow_dot = adot_t

            if fn_post > self.f_max:
                self.breached = True
                if self.terminate_on_breach:
                    break

        pos, vel = self._ee_pos_vel()
        dist_xy = float(np.linalg.norm(pos[:2] - self.goal_xy))
        z_gap = max(0.0, float(pos[2] - (self.table_z + 0.025)))
        mean_fn = step_fn_sum / max(1, self.N_SUBSTEPS)
        in_good_contact = (step_contact_substeps >= self.N_SUBSTEPS // 2) and (not self.breached)
        if in_good_contact:
            self.reached_surface = True

        if in_good_contact and dist_xy <= 0.045:
            self.hold_steps += 1
        else:
            self.hold_steps = max(0, self.hold_steps - 1)

        success = (self.hold_steps >= 8) and (not self.breached)
        terminated = bool(success or (self.breached and self.terminate_on_breach))
        truncated = bool((not terminated) and (self.step_count >= self.MAX_STEPS))

        # Clean physical task reward (identical across ALL RL baselines and Ours; zero mode-specific hacks)
        reward = -1.5 * dist_xy - 1.2 * z_gap
        if in_good_contact:
            reward += 0.35 + 1.2 * math.exp(-8.0 * dist_xy)
        if self.breached:
            reward -= 12.0
        if success:
            reward += 18.0

        rms_jerk = math.sqrt(self.jerk_sq_sum / max(1, self.jerk_count))
        tau_sat_frac = self.tau_sat_steps / max(1, self.total_substeps)
        info = {
            "success": bool(success),
            "impact_breach": bool(self.breached),
            "peak_force_n": float(self.max_force_ep),
            "step_max_force_n": float(step_max_fn),
            "mean_force_n": float(mean_fn),
            "dist_xy": float(dist_xy),
            "z_gap": float(z_gap),
            "hold_steps": int(self.hold_steps),
            "rms_jerk": float(rms_jerk),
            "tau_sat_frac": float(tau_sat_frac),
            "table_z": float(self.table_z),
            "steps": int(self.step_count),
        }
        return self._get_obs(), float(reward), terminated, truncated, info


def oracle_policy_action(env: RigidContactArm3DEnv) -> np.ndarray:
    """
    特权可解上界 Oracle：仅额外知晓真实桌面高度 env.table_z，使用与 RL 完全一致的动作接口与物理力矩率约束。
    先高速接近至表面上方 3cm，再平稳减速轻触并沿桌面高速滑行至目标并保压停留。
    """
    pos, _ = env._ee_pos_vel()
    z_contact = env.table_z + 0.025
    z_err = pos[2] - z_contact
    xy_err = env.goal_xy - pos[:2]
    dist_xy = float(np.linalg.norm(xy_err))

    # Approach vertically while moving horizontally toward goal
    vx = np.clip(3.2 * xy_err[0], -0.45, 0.45)
    vy = np.clip(3.2 * xy_err[1], -0.45, 0.45)
    if z_err > 0.035:
        vz = -min(0.48, 3.0 * z_err)
        u4 = -1.0
    elif z_err > 0.004:
        vz = -max(0.03, 2.2 * z_err)
        u4 = -0.3
    else:
        # Maintain gentle compliant contact pressure
        vz = -0.025
        u4 = 0.65 if dist_xy < 0.06 else 0.45

    act = np.array([vx / env.v_max, vy / env.v_max, vz / env.v_max, u4], dtype=np.float64)
    return np.clip(act, -1.0, 1.0)
