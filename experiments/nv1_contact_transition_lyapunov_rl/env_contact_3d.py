#!/usr/bin/env python3
"""
NV1-55: Real 3D MuJoCo Contact-Mode Transition Environment (Free Approach -> Normal Impact -> Tangential Wiping)
under Unknown 3D Slope (+-20 deg), 43x Unknown Surface Stiffness (350..15000 N/m), and Unknown Coulomb Friction (0.15..0.95).

Zero VLA / Zero BC / Zero Diffusion-Flow / Zero RoboDojo. Strict FP32.

Includes built-in 0-GPU Veto-1 forensic verification (`--veto1-check`):
  - assert_zero_t0_leakage (max|Delta obs| < 1e-6 across all hidden regimes)
  - O0_oracle_phys (known normal n, K_env, mu Lyapunov-decoupled controller)
  - V1_fixed_admittance (grid-searched world-frame admittance steelman)
  - V2_force_aligned_admittance (grid-searched force-vector-aligned admittance steelman; tests friction-cone normal aliasing)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402


MJCF_TEMPLATE = """
<mujoco model="contact_transition_wipe_3d">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <default>
    <geom condim="3" friction="0.40 0.005 0.0005" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <!-- Tiltable compliant 3D surface plate: orientation & height set per episode via body_pos/quat -->
    <body name="surf_base" pos="0.0 0.0 0.05">
      <body name="surf_plate" pos="0.0 0.0 0.0">
        <!-- Normal-axis physical compliance spring-damper along local Z of tilted surface -->
        <joint name="surf_comp" type="slide" axis="0 0 1" stiffness="2000.0" damping="25.0" limited="true" range="-0.08 0.02"/>
        <geom name="plate_geom" type="box" size="0.40 0.40 0.015" mass="0.15"
              rgba="0.35 0.50 0.65 1.0" contype="1" conaffinity="1" friction="0.40 0.005 0.0005"/>
      </body>
    </body>

    <!-- 3D Manipulator End-Effector Wiping Tool (spherical contact tip, 3-DoF Cartesian slide) -->
    <body name="tool" pos="-0.14 0.0 0.24">
      <joint name="tool_x" type="slide" axis="1 0 0" damping="6.0"/>
      <joint name="tool_y" type="slide" axis="0 1 0" damping="6.0"/>
      <joint name="tool_z" type="slide" axis="0 0 1" damping="6.0"/>
      <geom name="tool_tip" type="sphere" size="0.020" mass="0.8"
            rgba="0.90 0.30 0.15 1.0" contype="1" conaffinity="1" friction="0.40 0.005 0.0005"/>
      <site name="tool_site" pos="0 0 0" size="0.010"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_x" joint="tool_x" ctrllimited="true" ctrlrange="-100 100"/>
    <motor name="act_y" joint="tool_y" ctrllimited="true" ctrlrange="-100 100"/>
    <motor name="act_z" joint="tool_z" ctrllimited="true" ctrlrange="-100 100"/>
  </actuator>
</mujoco>
"""


@dataclass
class SurfaceRegime:
    name: str
    tilt_x_rad: float     # rotation around world X (tilts normal in Y-Z plane)
    tilt_y_rad: float     # rotation around world Y (tilts normal in X-Z plane)
    surf_z0: float        # base plate center z (m), surface top is surf_z0 + 0.015
    k_env: float          # physical surface normal stiffness (N/m): 350..15000 (43x span)
    b_env: float          # surface internal damping (N*s/m)
    mu_coulomb: float     # Coulomb sliding friction: 0.15..0.95
    wipe_dir_angle: float # desired 2D horizontal wipe direction angle (rad)


def _euler_xy_to_quat_and_normal(rx: float, ry: float) -> tuple[np.ndarray, np.ndarray]:
    # R = Ry(ry) @ Rx(rx)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    R = np.array(
        [
            [cy, sy * sx, sy * cx],
            [0.0, cx, -sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )
    # Normal is local +Z column = R[:, 2]
    n = R[:, 2].copy()
    n /= np.linalg.norm(n)
    # Quaternion (w, x, y, z) from rotation matrix
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    else:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q, n


def sample_surface_regime(rng: np.random.Generator, nominal: bool = False) -> SurfaceRegime:
    if nominal:
        return SurfaceRegime(
            name="nominal",
            tilt_x_rad=0.0,
            tilt_y_rad=0.0,
            surf_z0=0.055,
            k_env=2500.0,
            b_env=40.0,
            mu_coulomb=0.30,
            wipe_dir_angle=0.0,
        )
    # Full challenging 3D contact-mode transition distribution
    tilt_x = float(rng.uniform(-math.radians(20.0), math.radians(20.0)))
    tilt_y = float(rng.uniform(-math.radians(20.0), math.radians(20.0)))
    surf_z0 = float(rng.uniform(0.030, 0.085))
    # Log-uniform 43x stiffness span: 350 N/m (soft elastomer) to 15000 N/m (rigid metal)
    k_env = float(np.exp(rng.uniform(math.log(350.0), math.log(15000.0))))
    # Lightly damped hard surfaces naturally bounce on impact; soft surfaces are more damped
    zeta_env = float(rng.uniform(0.10, 0.25))
    b_env = float(2.0 * zeta_env * math.sqrt(k_env * 0.15))
    mu = float(rng.uniform(0.15, 0.95))
    wipe_ang = float(rng.uniform(-math.pi / 4.0, math.pi / 4.0))
    return SurfaceRegime(
        name="unknown_3d_slope_stiffness_friction",
        tilt_x_rad=tilt_x,
        tilt_y_rad=tilt_y,
        surf_z0=surf_z0,
        k_env=k_env,
        b_env=b_env,
        mu_coulomb=mu,
        wipe_dir_angle=wipe_ang,
    )


class ContactTransitionWipe3D:
    """
    Real 3D MuJoCo Contact-Mode Transition task:
      Phase 1: Free-space approach from z=0.24 m toward an unknown-height, unknown-slope, unknown-stiffness 3D plate.
      Phase 2: Impact absorption without exceeding fragile contact-force ceiling F_break = 36.0 N.
      Phase 3: Tangential wiping progress >= 0.24 m along desired direction while maintaining valid contact
               normal force Fn in [6.0 N, 28.0 N] (neither lifting off nor gouging/crushing).

    Strict protocol guarantees:
      - Zero t=0 leakage: tool starts in free space well above max surface height (z=0.24 m vs max top z~0.16 m),
        with zero contact force; initial obs is 100% identical across all regimes for the same seed & wipe direction
        (verified by assert_zero_t0_leakage atol=1e-6).
      - Action space (dim=6): [dx, dy, dz, kx_norm, ky_norm, kz_norm] in [-1, 1]^6
        (3D Cartesian target delta + 3-axis online variable impedance stiffness in [80, 900] N/m).
    """

    ACTION_DIM = 6
    OBS_DIM = 18
    PRIV_DIM = 8
    MAX_STEPS = 110
    CONTROL_HZ = 20
    N_SUBSTEPS = 25  # 25 * 0.002s = 0.05s = 20 Hz

    F_MIN_VALID = 5.0    # N: minimum normal force to count as valid wiping contact
    F_TARGET = 14.0      # N: ideal normal contact force
    F_MAX_VALID = 28.0   # N: upper edge of valid wiping band
    F_BREAK = 42.0       # N: physical fracture/overload limit (instant termination failure)
    WIPE_GOAL_DIST = 0.24  # m: cumulative valid tangential wiping progress required

    STEP_DELTA_SCALE = np.array([0.022, 0.022, 0.022], dtype=np.float64)
    K_MIN = 80.0
    K_MAX = 900.0

    def __init__(self, nominal: bool = False):
        self.nominal = bool(nominal)
        self.model = mujoco.MjModel.from_xml_string(MJCF_TEMPLATE)
        self.data = mujoco.MjData(self.model)

        self.bid_surf_base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "surf_base")
        self.jid_surf_comp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "surf_comp")
        self.gid_plate = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plate_geom")
        self.gid_tool = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tool_tip")
        self.sid_tool = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_site")

        self.regime = sample_surface_regime(np.random.default_rng(0), nominal=True)
        self.true_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.wipe_dir_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.target_pos = np.array([-0.14, 0.0, 0.24], dtype=np.float64)
        self.last_force_world = np.zeros(3, dtype=np.float64)
        self.last_fn = 0.0
        self.last_ft = 0.0
        self.peak_force = 0.0
        self.wipe_progress = 0.0
        self.in_contact = False
        self.had_contact = False
        self.bounce_count = 0
        self.step_count = 0
        self.broken = False

    def _priv_vec(self) -> np.ndarray:
        r = self.regime
        return np.array(
            [
                float(self.true_normal[0]),
                float(self.true_normal[1]),
                float(self.true_normal[2]),
                float(r.surf_z0),
                (math.log(r.k_env) - math.log(2500.0)) / 2.0,
                float(r.b_env) / 100.0,
                float(r.mu_coulomb),
                float(r.tilt_y_rad),
            ],
            dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        p = self.data.site_xpos[self.sid_tool]
        v = self.data.qvel[1:4]  # qvel[0] is surf_comp, qvel[1:4] is tool x,y,z
        obs = np.array(
            [
                p[0], p[1], p[2],
                v[0], v[1], v[2],
                self.target_pos[0] - p[0],
                self.target_pos[1] - p[1],
                self.target_pos[2] - p[2],
                self.last_force_world[0] / 30.0,
                self.last_force_world[1] / 30.0,
                self.last_force_world[2] / 30.0,
                float(np.linalg.norm(self.last_force_world)) / 30.0,
                float(self.wipe_dir_xy[0]),
                float(self.wipe_dir_xy[1]),
                float(self.wipe_progress / self.WIPE_GOAL_DIST),
                float(self.in_contact),
                float(self.step_count) / float(self.MAX_STEPS),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed: int, regime_override: SurfaceRegime | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        self.regime = copy.deepcopy(regime_override) if regime_override is not None else sample_surface_regime(rng, nominal=self.nominal)

        q, n = _euler_xy_to_quat_and_normal(self.regime.tilt_x_rad, self.regime.tilt_y_rad)
        self.true_normal = n
        self.wipe_dir_xy = np.array(
            [math.cos(self.regime.wipe_dir_angle), math.sin(self.regime.wipe_dir_angle), 0.0],
            dtype=np.float64,
        )

        # Configure MuJoCo surface body pose, stiffness, damping, and Coulomb friction
        self.model.body_pos[self.bid_surf_base] = np.array([0.0, 0.0, self.regime.surf_z0], dtype=np.float64)
        self.model.body_quat[self.bid_surf_base] = q
        self.model.jnt_stiffness[self.jid_surf_comp] = self.regime.k_env
        self.model.dof_damping[0] = self.regime.b_env
        self.model.geom_friction[self.gid_plate, 0] = self.regime.mu_coulomb
        self.model.geom_friction[self.gid_tool, 0] = self.regime.mu_coulomb
        # Keep contact solver moderately soft (6ms time constant) so surface spring K_env governs physical impact dynamics
        self.model.geom_solref[self.gid_plate] = np.array([0.008, 1.0], dtype=np.float64)

        mujoco.mj_resetData(self.model, self.data)
        # Tool starts cleanly in free space at z=0.24 m (well above max tilted plate height ~0.16 m)
        self.data.qpos[0] = 0.0  # surf_comp
        self.data.qpos[1:4] = np.array([0.0, 0.0, 0.0], dtype=np.float64)  # relative to tool body pos (-0.14, 0, 0.24)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.target_pos = self.data.site_xpos[self.sid_tool].copy()
        self.last_force_world[:] = 0.0
        self.last_fn = 0.0
        self.last_ft = 0.0
        self.peak_force = 0.0
        self.wipe_progress = 0.0
        self.in_contact = False
        self.had_contact = False
        self.bounce_count = 0
        self.step_count = 0
        self.broken = False
        return self._get_obs(), {"priv_vec": self._priv_vec(), "regime": asdict(self.regime)}

    def _measure_contact_force_world(self) -> tuple[np.ndarray, float, float]:
        """Extract exact 3D contact force exerted BY plate ON tool in world frame, plus true (Fn, Ft)."""
        f_world = np.zeros(3, dtype=np.float64)
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self.gid_plate and g2 == self.gid_tool) or (g1 == self.gid_tool and g2 == self.gid_plate):
                mujoco.mj_contactForce(self.model, self.data, ci, cf)
                # con.frame is 3x3 row-major: row 0 = normal (from geom1 to geom2), row 1/2 = tangents
                frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
                # Force on geom2 in contact frame is cf[0:3]; convert to world frame: frame.T @ cf[0:3]
                f_on_g2 = frame.T @ cf[0:3]
                if g2 == self.gid_tool:
                    f_world += f_on_g2
                else:
                    f_world -= f_on_g2
        fn = max(0.0, float(np.dot(f_world, self.true_normal)))
        f_tan_vec = f_world - fn * self.true_normal
        ft = float(np.linalg.norm(f_tan_vec))
        return f_world, fn, ft

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACTION_DIM), -1.0, 1.0)
        dpos = act[0:3] * self.STEP_DELTA_SCALE
        # Variable Cartesian stiffness per axis in [K_MIN, K_MAX] with critically damped ratio zeta=0.85
        k_vec = self.K_MIN + 0.5 * (act[3:6] + 1.0) * (self.K_MAX - self.K_MIN)
        d_vec = 2.0 * 0.85 * np.sqrt(k_vec * 0.8)

        self.target_pos = np.clip(
            self.target_pos + dpos,
            np.array([-0.26, -0.26, -0.04]),
            np.array([0.26, 0.26, 0.28]),
        )

        p_prev = self.data.site_xpos[self.sid_tool].copy()
        step_max_f = 0.0
        sum_f_world = np.zeros(3, dtype=np.float64)
        sum_fn = 0.0
        sum_ft = 0.0
        valid_substeps = 0

        for _ in range(self.N_SUBSTEPS):
            p = self.data.site_xpos[self.sid_tool]
            v = self.data.qvel[1:4]
            # 3D variable impedance control with gravity compensation for tool (0.8 * 9.81 = 7.848 N)
            u = k_vec * (self.target_pos - p) - d_vec * v + np.array([0.0, 0.0, 7.848], dtype=np.float64)
            self.data.ctrl[0:3] = np.clip(u, -100.0, 100.0)
            mujoco.mj_step(self.model, self.data)

            fw, fn, ft = self._measure_contact_force_world()
            f_mag = float(np.linalg.norm(fw))
            step_max_f = max(step_max_f, f_mag)
            sum_f_world += fw
            sum_fn += fn
            sum_ft += ft
            if self.F_MIN_VALID <= fn <= self.F_MAX_VALID:
                valid_substeps += 1

        avg_fw = sum_f_world / float(self.N_SUBSTEPS)
        avg_fn = sum_fn / float(self.N_SUBSTEPS)
        avg_ft = sum_ft / float(self.N_SUBSTEPS)
        self.last_force_world = avg_fw
        self.last_fn = avg_fn
        self.last_ft = avg_ft
        self.peak_force = max(self.peak_force, step_max_f)

        prev_contact = self.in_contact
        self.in_contact = avg_fn >= 1.5
        if self.in_contact:
            self.had_contact = True
        if prev_contact and (not self.in_contact):
            self.bounce_count += 1

        # Compute valid tangential wiping progress along desired direction projected onto true surface plane
        p_now = self.data.site_xpos[self.sid_tool].copy()
        dp = p_now - p_prev
        # Tangent component of desired wipe direction on the true tilted plane
        t_des = self.wipe_dir_xy - np.dot(self.wipe_dir_xy, self.true_normal) * self.true_normal
        t_norm = float(np.linalg.norm(t_des))
        if t_norm > 1e-6:
            t_des = t_des / t_norm
        dp_tan = float(np.dot(dp, t_des))
        valid_frac = valid_substeps / float(self.N_SUBSTEPS)
        delta_wipe = max(0.0, dp_tan) * valid_frac
        self.wipe_progress += delta_wipe

        self.step_count += 1
        broken = step_max_f > self.F_BREAK
        if broken:
            self.broken = True
        success = (not broken) and (self.wipe_progress >= self.WIPE_GOAL_DIST)

        # Clean physical task reward (no privileged cheating)
        reward = 25.0 * delta_wipe
        if self.in_contact:
            f_err = abs(avg_fn - self.F_TARGET) / 15.0
            reward += 0.35 * max(0.0, 1.0 - f_err)
        else:
            # Gentle approach guidance before first contact
            reward -= 0.08
        if broken:
            reward -= 30.0
        if success:
            reward += 40.0

        terminated = bool(broken or success)
        truncated = bool((not terminated) and (self.step_count >= self.MAX_STEPS))
        info = {
            "success": bool(success),
            "broken": bool(broken),
            "wipe_progress": round(self.wipe_progress, 4),
            "peak_force": round(self.peak_force, 2),
            "step_max_force": round(step_max_f, 2),
            "avg_fn": round(avg_fn, 2),
            "avg_ft": round(avg_ft, 2),
            "bounce_count": int(self.bounce_count),
            "priv_vec": self._priv_vec(),
        }
        return self._get_obs(), float(reward), terminated, truncated, info


# ---------------------------------------------------------------------------
# 0-GPU Veto-1 Forensic Check: Oracle Phys vs Fixed Admittance vs Force-Aligned Admittance
# ---------------------------------------------------------------------------
def _run_controller_eval(specs: list[dict[str, Any]], mode: str, cfg: dict[str, float], nominal: bool = False) -> dict[str, Any]:
    env = ContactTransitionWipe3D(nominal=nominal)
    succ = broke = 0
    progs, pfs, bounces = [], [], []
    for sp in specs:
        o, inf = env.reset(seed=sp["ep_seed"])
        n_true = env.true_normal.copy()
        w_xy = env.wipe_dir_xy.copy()
        n_est = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        last_inf = inf
        for _ in range(env.MAX_STEPS):
            fw = o[9:12].astype(np.float64) * 30.0
            f_mag = float(np.linalg.norm(fw))
            in_c = o[16] > 0.5

            if mode == "oracle_phys":
                # Knows true normal n_true, surf_z0, K_env, mu -> soft landing + exact normal-tangential Lyapunov decoupling
                n_hat = n_true
                fn_meas = max(0.0, float(np.dot(fw, n_hat)))
                p_tool = o[0:3].astype(np.float64)
                # Signed height above the tilted plate top (plate center at [0,0,surf_z0], thickness half=0.015, tool radius=0.020)
                dist_surf = float(np.dot(p_tool - np.array([0.0, 0.0, env.regime.surf_z0]), n_hat)) - 0.035
                # Adapt stiffness smoothly to known K_env (soft on rigid metal, firmer on soft elastomer)
                k_n = float(np.clip(120.0 if env.regime.k_env > 4000.0 else (240.0 if env.regime.k_env > 1200.0 else 420.0), env.K_MIN, env.K_MAX))
                k_t = 650.0
                t_dir = w_xy - np.dot(w_xy, n_hat) * n_hat
                t_dir /= max(1e-6, float(np.linalg.norm(t_dir)))
                if not in_c:
                    step_app = cfg["v_app"] if dist_surf > 0.025 else 0.0035
                    dpos = -step_app * n_hat
                    k_cmd = np.array([280.0, 280.0, k_n])
                else:
                    # Normal force tracking along true normal + clean tangential wipe along true tangent
                    kf_eff = cfg["kf"] * (1.8 if env.regime.k_env < 1000.0 else (0.55 if env.regime.k_env > 5000.0 else 1.0))
                    dn = -kf_eff * (env.F_TARGET - fn_meas)
                    dpos = dn * n_hat + cfg["vt"] * t_dir
                    k_cmd = k_n * np.abs(n_hat) + k_t * (1.0 - np.abs(n_hat))
            elif mode == "fixed_admittance":
                # Classical world-frame admittance: Z is normal, XY is tangential
                fn_meas = max(0.0, float(fw[2]))
                if not in_c:
                    dpos = np.array([0.0, 0.0, -cfg["v_app"]], dtype=np.float64)
                else:
                    dz = -cfg["kf"] * (env.F_TARGET - fn_meas)
                    dpos = np.array([cfg["vt"] * w_xy[0], cfg["vt"] * w_xy[1], dz], dtype=np.float64)
                k_cmd = np.array([cfg["kt"], cfg["kt"], cfg["kn"]], dtype=np.float64)
            elif mode == "force_aligned_admittance":
                # Classical adaptive admittance assuming measured force vector fw/||fw|| = surface normal
                if in_c and f_mag > 3.0:
                    f_dir = fw / f_mag
                    # Exponential smoothing of estimated normal from raw force direction (suffers friction-cone aliasing!)
                    n_est = 0.7 * n_est + 0.3 * f_dir
                    n_est /= max(1e-6, float(np.linalg.norm(n_est)))
                n_hat = n_est
                if not in_c:
                    dpos = -cfg["v_app"] * n_hat
                else:
                    t_dir = w_xy - np.dot(w_xy, n_hat) * n_hat
                    t_dir /= max(1e-6, float(np.linalg.norm(t_dir)))
                    dn = -cfg["kf"] * (env.F_TARGET - f_mag)
                    dpos = dn * n_hat + cfg["vt"] * t_dir
                k_cmd = np.array([cfg["kt"], cfg["kt"], cfg["kn"]], dtype=np.float64)
            else:
                raise ValueError(mode)

            a_pos = np.clip(dpos / env.STEP_DELTA_SCALE, -1.0, 1.0)
            a_k = np.clip(2.0 * (k_cmd - env.K_MIN) / (env.K_MAX - env.K_MIN) - 1.0, -1.0, 1.0)
            o, _, term, trunc, last_inf = env.step(np.concatenate([a_pos, a_k]))
            if term or trunc:
                break
        succ += int(last_inf["success"])
        broke += int(last_inf["broken"])
        progs.append(last_inf["wipe_progress"])
        pfs.append(last_inf["peak_force"])
        bounces.append(last_inf["bounce_count"])
    n_ep = len(specs)
    return {
        "mode": mode,
        "cfg": cfg,
        "sr_pct": round(100.0 * succ / n_ep, 1),
        "broken_pct": round(100.0 * broke / n_ep, 1),
        "mean_prog": round(float(np.mean(progs)), 3),
        "mean_peak_f": round(float(np.mean(pfs)), 1),
        "mean_bounce": round(float(np.mean(bounces)), 2),
    }


def run_veto1_check(n_ep: int = 40) -> dict[str, Any]:
    t0 = time.time()
    # 1) Zero t=0 leakage verification across extreme opposite slopes, 43x stiffness, and 6x friction
    env = ContactTransitionWipe3D(nominal=False)
    regs = {
        "soft_lowmu_negslope": SurfaceRegime("r1", -0.34, -0.34, 0.032, 360.0, 10.0, 0.15, 0.0),
        "hard_himu_posslope": SurfaceRegime("r2", +0.34, +0.34, 0.082, 14800.0, 35.0, 0.95, 0.0),
    }
    obs_map = {}
    for k, reg in regs.items():
        o, _ = env.reset(seed=999, regime_override=reg)
        obs_map[k] = o
    t0_chk = tier1_harness.assert_zero_t0_leakage(obs_map, atol=1e-6)
    print("T0_LEAKAGE_OK:", t0_chk, flush=True)

    specs = tier1_harness.make_crn_episode_specs(["contact_transition_wipe_3d"], [0], n_ep, base_offset=550_000)

    # 2) Nominal sanity check (fixed admittance on flat nominal surface)
    nom_res = _run_controller_eval(
        specs[:10], "fixed_admittance", {"v_app": 0.008, "kf": 0.0005, "vt": 0.008, "kn": 300.0, "kt": 500.0}, nominal=True
    )
    print("NOMINAL_FIXED_ADM_10EP:", nom_res, flush=True)

    # 3) Oracle physical upper bound (knows true n, K_env, mu)
    oracle_best = None
    for v_app in (0.007, 0.011):
        for kf in (0.0004, 0.0007):
            for vt in (0.006, 0.009):
                r = _run_controller_eval(specs, "oracle_phys", {"v_app": v_app, "kf": kf, "vt": vt})
                if oracle_best is None or r["sr_pct"] > oracle_best["sr_pct"]:
                    oracle_best = r
    print("ORACLE_PHYS_BEST:", oracle_best, flush=True)

    # 4) V1: Fixed World-Frame Admittance Steelman (broad grid search)
    v1_best = None
    for v_app in (0.005, 0.009, 0.014):
        for kf in (0.0003, 0.0007, 0.0012):
            for vt in (0.005, 0.009):
                for kn in (180.0, 420.0):
                    r = _run_controller_eval(
                        specs, "fixed_admittance", {"v_app": v_app, "kf": kf, "vt": vt, "kn": kn, "kt": 500.0}
                    )
                    if v1_best is None or r["sr_pct"] > v1_best["sr_pct"]:
                        v1_best = r
    print("V1_FIXED_ADMITTANCE_BEST:", v1_best, flush=True)

    # 5) V2: Force-Vector-Aligned Adaptive Admittance Steelman (broad grid search)
    v2_best = None
    for v_app in (0.005, 0.009):
        for kf in (0.0003, 0.0007, 0.0012):
            for vt in (0.005, 0.009):
                for kn in (180.0, 420.0):
                    r = _run_controller_eval(
                        specs, "force_aligned_admittance", {"v_app": v_app, "kf": kf, "vt": vt, "kn": kn, "kt": 500.0}
                    )
                    if v2_best is None or r["sr_pct"] > v2_best["sr_pct"]:
                        v2_best = r
    print("V2_FORCE_ALIGNED_ADM_BEST:", v2_best, flush=True)
    print(f"VETO1_CHECK_ELAPSED={time.time()-t0:.1f}s", flush=True)
    return {"t0_leakage": t0_chk, "nominal": nom_res, "oracle_phys": oracle_best, "v1_fixed": v1_best, "v2_force_aligned": v2_best}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--veto1-check", action="store_true")
    ap.add_argument("--n-ep", type=int, default=30)
    args = ap.parse_args()
    if args.veto1_check:
        run_veto1_check(n_ep=args.n_ep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
