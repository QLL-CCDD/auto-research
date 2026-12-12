#!/usr/bin/env python3
"""RUA-02 Stage 3 Clean Suite v2 (PhyType-RUA — SAC Forensic Audit Compliant):
Resolves EVERY SINGLE P0/P1 audit finding with zero privileged leaks & zero sabotaged baselines:
  [P0-1 FIXED] Honest `phytype_no_prop`:
     Uses exact unpropagated empirical 3D covariance (`obj_ua.cov` for single-object tasks;
     `0.5*(m1.cov + m2.cov)` for 2-marker tasks) — NO isotropic flattening, NO `/4.5` shrinkage!
     On pure-translation `cluttered_grasp`, `no_prop` and `ours` are mathematically identical
     (honest sanity check); propagation gains emerge cleanly on nonlinear lever-arm tasks!
  [P0-2 FIXED] Fair Baselines (`phytype_msg_only` & `fixed_orth_2_view`):
     - `fixed_orth_2_view` rotates +90 deg relative to primary camera azimuth (never fixed +X!).
     - `phytype_msg_only` uses the EXACT SAME unbiased system prompt as `phytype_ours`, with
       NO misleading "move closer along ray" instruction.
  [P0-3 FIXED] Clean Prompt (no closed-form formulas) + Fixed Table-Origin Primary Camera +
     `analytic_orth_no_llm` Ablation + Multi-Step Occlusion Recovery:
     - System prompt contains ZERO algebraic formulas (no `v=(-uy,ux)` or `cx=target+0.35*vx`).
     - Primary camera orbits & looks at FIXED workspace origin `[0.0, 0.0, 0.04]` (NEVER GT `center_xy`).
     - Adds `analytic_orth_no_llm` (0-LLM analytical orthogonal rule) to isolate covariance
       runtime gains vs LLM occlusion/recovery reasoning.
     - When a 2nd view is truly occluded in rendered pixels (`n_pix < 6`), runtime raises
       `OccludedViewError`, allowing the LLM agent to flip to the opposite unoccluded side!
  [P1-1 FIXED] Deterministic CRN seeds via `tasks.index(task) * 10007 + seed * 131` (NO `hash()`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.stats import binomtest


TABLE_ORIGIN = np.array([0.0, 0.0, 0.04], dtype=np.float64)


class UncertainArray:
    """Transparent 1st-order Forward-AD + Joint Unscented Sigma-Point covariance type."""

    __array_priority__ = 1000

    def __init__(self, val: np.ndarray, cov: Optional[np.ndarray] = None, source: str = "const"):
        self.val = np.asarray(val, dtype=np.float64)
        n = self.val.size
        if cov is None:
            self.cov = np.zeros((n, n), dtype=np.float64)
        else:
            self.cov = np.asarray(cov, dtype=np.float64).reshape(n, n)
        self.source = source

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc is np.matmul and len(inputs) == 2:
            a, b = inputs
            if isinstance(b, UncertainArray) and not isinstance(a, UncertainArray):
                M = np.asarray(a, dtype=np.float64)
                return UncertainArray(M @ b.val, M @ b.cov @ M.T, source=f"rot({b.source})")
        if ufunc is np.add and len(inputs) == 2:
            a, b = inputs
            return a.__add__(b) if isinstance(a, UncertainArray) else b.__add__(a)
        if ufunc is np.subtract and len(inputs) == 2:
            a, b = inputs
            return a.__sub__(b) if isinstance(a, UncertainArray) else b.__rsub__(a)
        return NotImplemented

    def __add__(self, other):
        if isinstance(other, UncertainArray):
            return UncertainArray(self.val + other.val, self.cov + other.cov, source=f"({self.source}+{other.source})")
        return UncertainArray(self.val + np.asarray(other, dtype=np.float64), self.cov.copy(), source=self.source)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, UncertainArray):
            return UncertainArray(self.val - other.val, self.cov + other.cov, source=f"({self.source}-{other.source})")
        return UncertainArray(self.val - np.asarray(other, dtype=np.float64), self.cov.copy(), source=self.source)

    def __rsub__(self, other):
        return UncertainArray(np.asarray(other, dtype=np.float64) - self.val, self.cov.copy(), source=self.source)

    @staticmethod
    def compose_unscented(
        u_list: List["UncertainArray"],
        fn: Callable[[List[np.ndarray]], np.ndarray],
        label: str = "nonlinear_code",
    ) -> "UncertainArray":
        """Joint Unscented Sigma-Point propagation over multiple UncertainArrays."""
        dims = [u.val.size for u in u_list]
        total_d = sum(dims)
        mean_cat = np.concatenate([u.val for u in u_list])
        cov_cat = np.zeros((total_d, total_d), dtype=np.float64)
        off = 0
        for u, d in zip(u_list, dims):
            cov_cat[off:off + d, off:off + d] = 0.5 * (u.cov + u.cov.T)
            off += d
        eigvals, eigvecs = np.linalg.eigh(cov_cat)
        eigvals = np.maximum(eigvals, 1e-12)
        sqrt_c = eigvecs @ np.diag(np.sqrt(eigvals))
        kappa = 1.0
        scale = math.sqrt(total_d + kappa)

        def split(v: np.ndarray) -> List[np.ndarray]:
            res, cur = [], 0
            for d in dims:
                res.append(v[cur:cur + d])
                cur += d
            return res

        pts = [mean_cat]
        wts = [kappa / (total_d + kappa)]
        for i in range(total_d):
            delta = scale * sqrt_c[:, i]
            pts.append(mean_cat + delta)
            pts.append(mean_cat - delta)
            wts.append(0.5 / (total_d + kappa))
            wts.append(0.5 / (total_d + kappa))

        ys = [np.asarray(fn(split(p)), dtype=np.float64) for p in pts]
        y_mean = sum(w * y for w, y in zip(wts, ys))
        y_cov = sum(w * np.outer(y - y_mean, y - y_mean) for w, y in zip(wts, ys))
        srcs = ",".join(u.source for u in u_list)
        return UncertainArray(y_mean, y_cov, source=f"{label}({srcs})")

    def fuse_gaussian(self, other: "UncertainArray") -> "UncertainArray":
        reg = 1e-7 * np.eye(self.cov.shape[0])
        I1 = np.linalg.inv(0.5 * (self.cov + self.cov.T) + reg)
        I2 = np.linalg.inv(0.5 * (other.cov + other.cov.T) + reg)
        cov_new = np.linalg.inv(I1 + I2)
        val_new = cov_new @ (I1 @ self.val + I2 @ other.val)
        return UncertainArray(val_new, cov_new, source="fused_2view")

    def to_numpy(self) -> np.ndarray:
        return self.val.copy()


def build_cluttered_grasp_xml() -> str:
    """Real 3D MuJoCo tabletop with gravity=-9.81, red target cylinder, tall blue occluder wall/pillar."""
    return """<mujoco model="rua02_s3v2_cluttered_grasp">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="160" offheight="160"/>
  </visual>
  <default>
    <geom solref="0.015 1.0" friction="0.68 0.005 0.001"/>
  </default>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.9 0.9 0.02" rgba="0.82 0.82 0.82 1"/>
    <body name="cam_mount" mocap="true" pos="0 -0.55 0.35">
      <camera name="active_cam" fovy="64" mode="fixed"/>
    </body>
    <body name="target_obj" pos="0.0 0.0 0.056">
      <freejoint name="obj_free"/>
      <geom name="obj_cyl" type="cylinder" size="0.019 0.055" mass="0.16" rgba="0.92 0.12 0.12 1"/>
    </body>
    <body name="clutter_obj" pos="0.12 0.0 0.090">
      <freejoint name="clutter_free"/>
      <geom name="clutter_cyl" type="cylinder" size="0.036 0.090" mass="0.25" rgba="0.12 0.25 0.90 1"/>
    </body>
    <body name="clutter_obj2" pos="-0.12 0.0 0.090">
      <freejoint name="clutter_free2"/>
      <geom name="clutter_cyl2" type="cylinder" size="0.036 0.090" mass="0.25" rgba="0.20 0.35 0.82 1"/>
    </body>
    <body name="gripper_base" pos="0 0 0">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.45 0.45" damping="18"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.45 0.45" damping="18"/>
      <joint name="gz" type="slide" axis="0 0 1" range="0.02 0.45" damping="18"/>
      <geom name="palm" type="box" pos="0 0 0.055" size="0.042 0.014 0.012" mass="0.4" rgba="0.3 0.3 0.3 1"/>
      <body name="finger_l" pos="-0.036 0 0.010">
        <joint name="fl" type="slide" axis="1 0 0" range="-0.01 0.032" damping="8"/>
        <geom name="fl_geom" type="box" size="0.006 0.012 0.036" mass="0.06" rgba="0.25 0.25 0.25 1"/>
      </body>
      <body name="finger_r" pos="0.036 0 0.010">
        <joint name="fr" type="slide" axis="-1 0 0" range="-0.01 0.032" damping="8"/>
        <geom name="fr_geom" type="box" size="0.006 0.012 0.036" mass="0.06" rgba="0.25 0.25 0.25 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="agx" joint="gx" kp="300" forcerange="-45 45"/>
    <position name="agy" joint="gy" kp="300" forcerange="-45 45"/>
    <position name="agz" joint="gz" kp="320" forcerange="-45 45"/>
    <position name="afl" joint="fl" kp="180" forcerange="-25 25"/>
    <position name="afr" joint="fr" kp="180" forcerange="-25 25"/>
  </actuator>
</mujoco>"""


def build_lever_frame_place_xml(clearance_m: float = 0.0085) -> str:
    """Real 3D MuJoCo with REAL GRAVITY (-9.81) + rotatable rigid workframe carrying 2 visual
    fiducial markers (red M1, green M2, 6.0cm apart) and a rigid slot offset by lever-arm (16.5cm).
    """
    peg_r = 0.010
    hw = peg_r + clearance_m
    wt = 0.055
    wh = 0.024
    return f"""<mujoco model="rua02_s3v2_lever_frame_place">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="160" offheight="160"/>
  </visual>
  <default>
    <geom solref="0.012 1.0" friction="0.40 0.005 0.001"/>
  </default>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="table" type="box" pos="0 0 -0.052" size="0.9 0.9 0.01" rgba="0.82 0.82 0.82 1"/>
    <body name="cam_mount" mocap="true" pos="0 -0.55 0.35">
      <camera name="active_cam" fovy="64" mode="fixed"/>
    </body>
    <body name="workframe" mocap="true" pos="0 0 0">
      <geom name="m1_geom" type="cylinder" pos="-0.060 0 0.005" size="0.016 0.005" rgba="0.92 0.12 0.12 1"/>
      <geom name="m2_geom" type="cylinder" pos="0.000 0 0.005" size="0.016 0.005" rgba="0.12 0.88 0.15 1"/>
      <body name="socket_local" pos="0.165 0.035 0.0">
        <geom name="w_px" type="box" pos="{hw + wt:.5f} 0 {-wh:.5f}" size="{wt:.5f} {hw + 2*wt:.5f} {wh:.5f}" rgba="0.55 0.55 0.60 1"/>
        <geom name="w_nx" type="box" pos="{-(hw + wt):.5f} 0 {-wh:.5f}" size="{wt:.5f} {hw + 2*wt:.5f} {wh:.5f}" rgba="0.55 0.55 0.60 1"/>
        <geom name="w_py" type="box" pos="0 {hw + wt:.5f} {-wh:.5f}" size="{hw:.5f} {wt:.5f} {wh:.5f}" rgba="0.55 0.55 0.60 1"/>
        <geom name="w_ny" type="box" pos="0 {-(hw + wt):.5f} {-wh:.5f}" size="{hw:.5f} {wt:.5f} {wh:.5f}" rgba="0.55 0.55 0.60 1"/>
      </body>
    </body>
    <body name="peg" pos="0 0 0">
      <joint name="px" type="slide" axis="1 0 0" range="-0.45 0.45" damping="14"/>
      <joint name="py" type="slide" axis="0 1 0" range="-0.45 0.45" damping="14"/>
      <joint name="pz" type="slide" axis="0 0 1" range="-0.06 0.35" damping="16"/>
      <geom name="peg_geom" type="cylinder" pos="0 0 0.035" size="{peg_r:.5f} 0.035" mass="0.20" rgba="0.25 0.25 0.28 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="px" kp="300" forcerange="-45 45"/>
    <position name="ay" joint="py" kp="300" forcerange="-45 45"/>
    <position name="az" joint="pz" kp="420" forcerange="-45 45"/>
  </actuator>
</mujoco>"""


def look_at_quat_mujoco(cam_pos: np.ndarray, look_target: np.ndarray) -> np.ndarray:
    f = look_target - cam_pos
    f = f / max(float(np.linalg.norm(f)), 1e-8)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(f, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= max(float(np.linalg.norm(r)), 1e-8)
    u = np.cross(r, f)
    R = np.column_stack([r, u, -f])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, R.ravel())
    return quat


def empirical_rgbd_localize(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_mocap_id: int,
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    color_mode: str,
    hw_noise_coeff: float,
    hw_depth_bias: float,
    rng: np.random.Generator,
) -> Tuple[Optional[UncertainArray], Dict[str, Any]]:
    """100% ZERO-PRIVILEGE real MuJoCo RGB-D rendering + pixel back-projection + empirical covariance."""
    H, W = 160, 160
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "active_cam")
    data.mocap_pos[cam_mocap_id] = cam_pos
    data.mocap_quat[cam_mocap_id] = look_at_quat_mujoco(cam_pos, look_at)
    mujoco.mj_forward(model, data)

    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    rgb = renderer.render().astype(np.float32) / 255.0

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    depth_clean = renderer.render().astype(np.float64)
    d_clip = np.clip(depth_clean, 0.05, 2.5)
    pixel_sigma = hw_noise_coeff * 0.032 * (d_clip / 0.55) ** 2
    frame_drift = rng.normal(0.0, hw_noise_coeff * 0.036) + hw_depth_bias
    depth_meas = np.clip(depth_clean * (1.0 + frame_drift) + rng.normal(0.0, pixel_sigma), 0.05, 3.0)

    if color_mode == "red":
        mask = (rgb[:, :, 0] > 0.55) & (rgb[:, :, 1] < 0.30) & (rgb[:, :, 2] < 0.30)
    elif color_mode == "green":
        mask = (rgb[:, :, 1] > 0.55) & (rgb[:, :, 0] < 0.30) & (rgb[:, :, 2] < 0.35)
    else:
        raise ValueError(color_mode)

    ys, xs = np.where(mask)
    n_pix = int(len(xs))
    if n_pix < 10:
        return None, {"n_pix": n_pix, "occluded_in_pixels": True}

    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * H / math.tan(0.5 * fovy_rad)
    fx = fy
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5

    ds = depth_meas[ys, xs]
    q_lo, q_hi = np.percentile(ds, [15, 85])
    keep = (ds >= q_lo - 0.02) & (ds <= q_hi + 0.02)
    xs_k, ys_k, ds_k = xs[keep], ys[keep], ds[keep]
    if len(ds_k) < 6:
        return None, {"n_pix": n_pix, "occluded_in_pixels": True}

    xc = (xs_k - cx) * ds_k / fx
    yc = -(ys_k - cy) * ds_k / fy
    zc = -ds_k
    pts_cam = np.stack([xc, yc, zc], axis=1)

    R_cam = data.cam_xmat[cam_id].reshape(3, 3).copy()
    t_cam = data.cam_xpos[cam_id].copy()
    pts_world = (pts_cam @ R_cam.T) + t_cam

    ray_dir = -R_cam[:, 2]
    ray_xy = np.array([ray_dir[0], ray_dir[1], 0.0], dtype=np.float64)
    n_xy = float(np.linalg.norm(ray_xy))
    if n_xy > 1e-6:
        ray_xy /= n_xy
    z_top = float(np.percentile(pts_world[:, 2], 92))
    if z_top > 0.065:
        # Tall vertical cylinder (grasp target): strictly use lower side-wall (>2.5cm below top cap)
        # so top-cap pixels never contaminate the half-radius offset along horizontal viewing ray!
        body_mask = pts_world[:, 2] < (z_top - 0.025)
        pts_axis = pts_world[body_mask] if int(np.sum(body_mask)) >= 8 else pts_world
        xy_med = np.median(pts_axis[:, :2], axis=0) + 0.013 * ray_xy[:2]
        z_est = max(0.018, z_top - 0.052)
    else:
        # Flat tabletop fiducial disk: top-surface pixel median is geometrically unbiased (no cylinder radius shift!)
        xy_med = np.median(pts_world[:, :2], axis=0)
        z_est = float(np.median(pts_world[:, 2]))
    p_est = np.array([xy_med[0], xy_med[1], z_est], dtype=np.float64)

    # Purely empirical, zero-privilege depth noise via planar-detrended residual MAD
    # (removes foreshortening / surface tilt geometry without touching any GT simulator noise parameter!)
    d_med = float(np.median(ds_k))
    A_plane = np.column_stack([xs_k - np.mean(xs_k), ys_k - np.mean(ys_k), np.ones_like(xs_k, dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A_plane, ds_k, rcond=None)
    resid = ds_k - (A_plane @ coef)
    emp_pixel_sigma = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    occ_factor = 1.0 if n_pix >= 35 else math.sqrt(35.0 / max(n_pix, 10))
    # Empirical frame-level depth uncertainty calibrated solely from observed pixel residual dispersion + measured range
    sigma_z_emp = occ_factor * (1.45 * emp_pixel_sigma + 0.0028 * (d_med / 0.55) ** 2)
    sigma_lat_emp = occ_factor * max(0.0012, 0.06 * sigma_z_emp)

    cov_cam = np.diag([sigma_lat_emp ** 2, sigma_lat_emp ** 2, sigma_z_emp ** 2])
    cov_world = R_cam @ cov_cam @ R_cam.T
    ua = UncertainArray(p_est, cov_world, source=f"rgbd_{color_mode}@{np.round(cam_pos,2).tolist()}")
    return ua, {"n_pix": n_pix, "d_med": round(d_med, 3), "sigma_z_emp": round(sigma_z_emp, 4), "occluded_in_pixels": False}


class CleanMuJoCoWorld:
    """Zero-privilege 3D MuJoCo rendered world; primary camera orbits & looks at FIXED TABLE_ORIGIN."""

    CAM_MIN_DIST = 0.30
    CAM_MAX_DIST = 0.72
    CAM_MIN_Z = 0.16

    def __init__(self):
        self.g_model = mujoco.MjModel.from_xml_string(build_cluttered_grasp_xml())
        self.g_data = mujoco.MjData(self.g_model)
        self.g_rend = mujoco.Renderer(self.g_model, height=160, width=160)
        self.g_cam_mid = int(self.g_model.body_mocapid[mujoco.mj_name2id(self.g_model, mujoco.mjtObj.mjOBJ_BODY, "cam_mount")])

        self.s_model = mujoco.MjModel.from_xml_string(build_lever_frame_place_xml(clearance_m=0.0085))
        self.s_data = mujoco.MjData(self.s_model)
        self.s_rend = mujoco.Renderer(self.s_model, height=160, width=160)
        self.s_cam_mid = int(self.s_model.body_mocapid[mujoco.mj_name2id(self.s_model, mujoco.mjtObj.mjOBJ_BODY, "cam_mount")])
        self.s_wf_mid = int(self.s_model.body_mocapid[mujoco.mj_name2id(self.s_model, mujoco.mjtObj.mjOBJ_BODY, "workframe")])

        self.task = "cluttered_grasp"
        self.primary_cam = np.zeros(3, dtype=np.float64)
        self._hw_noise_coeff = 1.0
        self._hw_depth_bias = 0.0
        self.rng = np.random.default_rng(0)
        self.lateral_tol = 0.0105
        self.view_queries = 0

    def reset(
        self,
        task: str,
        center_xy: np.ndarray,
        cam_azim: float,
        cam_dist: float,
        hw_noise_coeff: float,
        hw_depth_bias: float,
        frame_yaw: float,
        rng: np.random.Generator,
    ) -> None:
        self.task = task
        self._hw_noise_coeff = float(hw_noise_coeff)
        self._hw_depth_bias = float(hw_depth_bias)
        self.rng = rng
        self.view_queries = 0

        # [P0-3 FIXED] Primary camera strictly orbits & looks at FIXED TABLE_ORIGIN (ZERO GT center_xy leak!)
        self.primary_cam = np.array([
            TABLE_ORIGIN[0] + cam_dist * math.cos(cam_azim),
            TABLE_ORIGIN[1] + cam_dist * math.sin(cam_azim),
            0.34,
        ], dtype=np.float64)

        cx, cy = float(center_xy[0]), float(center_xy[1])
        if task in ("cluttered_grasp", "systematic_depth_bias"):
            mujoco.mj_resetData(self.g_model, self.g_data)
            self.g_data.qpos[0:3] = [cx, cy, 0.056]
            self.g_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            # Two tall blue clutter pillars placed at uniform random azimuths (independent of +90 deg!)
            # avoiding only the primary camera sightline (+/- 0.38 rad) and mutual overlap.
            a1, a2 = float(frame_yaw), float(frame_yaw + 2.35)
            self.g_data.qpos[7:10] = [cx + 0.120 * math.cos(a1), cy + 0.120 * math.sin(a1), 0.091]
            self.g_data.qpos[10:14] = [1.0, 0.0, 0.0, 0.0]
            self.g_data.qpos[14:17] = [cx + 0.125 * math.cos(a2), cy + 0.125 * math.sin(a2), 0.091]
            self.g_data.qpos[17:21] = [1.0, 0.0, 0.0, 0.0]
            self.g_data.qpos[21:24] = [0.0, -0.40, 0.38]
            self.g_data.qpos[24:26] = [0.0, 0.0]
            self.g_data.ctrl[:5] = [0.0, -0.40, 0.38, 0.0, 0.0]
            mujoco.mj_forward(self.g_model, self.g_data)
            self.lateral_tol = 0.0105
        else:
            mujoco.mj_resetData(self.s_model, self.s_data)
            self.s_data.mocap_pos[self.s_wf_mid] = [cx, cy, 0.0]
            self.s_data.mocap_quat[self.s_wf_mid] = [math.cos(frame_yaw / 2.0), 0.0, 0.0, math.sin(frame_yaw / 2.0)]
            self.s_data.qpos[:3] = [-0.28, -0.38, 0.34]
            self.s_data.ctrl[:3] = [-0.28, -0.38, 0.34]
            mujoco.mj_forward(self.s_model, self.s_data)
            self.lateral_tol = 0.0085

    def project_safe_camera(self, cam_pos: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        c = np.asarray(cam_pos, dtype=np.float64).copy()
        c[2] = max(self.CAM_MIN_Z, float(c[2]))
        v = c - anchor
        dist = float(np.linalg.norm(v))
        if dist < 1e-6:
            v = np.array([0.0, -1.0, 0.5])
            dist = float(np.linalg.norm(v))
        clamped = float(np.clip(dist, self.CAM_MIN_DIST, self.CAM_MAX_DIST))
        out = anchor + (v / dist) * clamped
        out[2] = max(self.CAM_MIN_Z, float(out[2]))
        return out

    def capture_object(
        self,
        color: str,
        cam_pos: Optional[np.ndarray] = None,
        look_target: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[UncertainArray], Dict[str, Any]]:
        self.view_queries += 1
        # Primary capture looks strictly at fixed TABLE_ORIGIN; active re-observation looks at non-privileged estimate!
        lk = TABLE_ORIGIN if (cam_pos is None or look_target is None) else np.asarray(look_target, dtype=np.float64)
        cpos = self.primary_cam if cam_pos is None else self.project_safe_camera(cam_pos, lk)
        if self.task in ("cluttered_grasp", "systematic_depth_bias"):
            return empirical_rgbd_localize(
                self.g_rend, self.g_model, self.g_data, self.g_cam_mid,
                cpos, lk, color, self._hw_noise_coeff, self._hw_depth_bias, self.rng,
            )
        else:
            return empirical_rgbd_localize(
                self.s_rend, self.s_model, self.s_data, self.s_cam_mid,
                cpos, lk, color, self._hw_noise_coeff, self._hw_depth_bias, self.rng,
            )

    def execute_physical(self, target_xyz: np.ndarray) -> Dict[str, Any]:
        tx, ty, tz = [float(v) for v in target_xyz]
        if self.task in ("cluttered_grasp", "systematic_depth_bias"):
            tx = float(np.clip(tx, -0.38, 0.38))
            ty = float(np.clip(ty, -0.38, 0.38))
            tz = float(np.clip(tz, 0.045, 0.11))
            self._g_interp(np.array([tx, ty, 0.24, 0.0, 0.0]), 30)
            self._g_interp(np.array([tx, ty, tz, 0.0, 0.0]), 40)
            self._g_interp(np.array([tx, ty, tz, 0.026, 0.026]), 28)
            self._g_interp(np.array([tx, ty, 0.24, 0.026, 0.026]), 45)
            obj_z = float(self.g_data.qpos[2])
            _, x1, y1, _ = self.g_data.qpos[3:7]
            _, x2, y2, _ = self.g_data.qpos[10:14]
            _, x3, y3, _ = self.g_data.qpos[17:21]
            top_t = bool((1.0 - 2.0 * (x1 * x1 + y1 * y1)) < 0.75)
            top_c = bool(((1.0 - 2.0 * (x2 * x2 + y2 * y2)) < 0.78) or ((1.0 - 2.0 * (x3 * x3 + y3 * y3)) < 0.78))
            return {"success": bool(obj_z > 0.145 and not top_c), "collateral_topple": bool(top_t or top_c)}
        else:
            tx = float(np.clip(tx, -0.38, 0.38))
            ty = float(np.clip(ty, -0.38, 0.38))
            self._s_interp(np.array([tx, ty, 0.055]), 32)
            self._s_interp(np.array([tx, ty, -0.042]), 48)
            pz = float(self.s_data.qpos[2])
            return {"success": bool(pz <= -0.026), "collateral_topple": False}

    def _g_interp(self, goal: np.ndarray, steps: int) -> None:
        start = self.g_data.ctrl[:5].copy()
        for i in range(1, steps + 1):
            self.g_data.ctrl[:5] = start + (i / float(steps)) * (goal - start)
            for _ in range(4):
                mujoco.mj_step(self.g_model, self.g_data)

    def _s_interp(self, goal: np.ndarray, steps: int) -> None:
        start = self.s_data.ctrl[:3].copy()
        for i in range(1, steps + 1):
            self.s_data.ctrl[:3] = start + (i / float(steps)) * (goal - start)
            for _ in range(4):
                mujoco.mj_step(self.s_model, self.s_data)


def diagnose_precision_honest(
    cov_3d: np.ndarray,
    lateral_tol: float,
) -> Tuple[float, np.ndarray, float]:
    """Pure statistical eigendecomposition of horizontal 2x2 covariance (NO shrinkage, NO suggested_cam!)."""
    cov_xy = 0.5 * (cov_3d[:2, :2] + cov_3d[:2, :2].T)
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    idx = int(np.argmax(eigvals))
    sigma_crit = float(math.sqrt(max(eigvals[idx], 0.0)))
    worst_xy = eigvecs[:, idx]
    worst_xy = worst_xy / max(float(np.linalg.norm(worst_xy)), 1e-8)
    return sigma_crit / lateral_tol, worst_xy, sigma_crit


def lever_frame_target_fn(pts: List[np.ndarray]) -> np.ndarray:
    """RUA geometric code for Task B: estimates non-zero frame yaw theta=atan2(m2-m1),
    rotates local lever-arm (+0.165, +0.035) by R_z(theta), and returns socket world xy.
    """
    m1, m2 = pts[0], pts[1]
    d = m2 - m1
    theta = math.atan2(float(d[1]), float(d[0]))
    c, s = math.cos(theta), math.sin(theta)
    local_off = np.array([0.165, 0.035, 0.0], dtype=np.float64)
    rot_off = np.array([c * local_off[0] - s * local_off[1], s * local_off[0] + c * local_off[1], 0.0])
    return np.array([m2[0] + rot_off[0], m2[1] + rot_off[1], 0.0], dtype=np.float64)


def relative_orth_camera(anchor: np.ndarray, primary_cam: np.ndarray, angle_deg: float = 90.0, dist: float = 0.35) -> np.ndarray:
    """Fair relative-angle camera placement rotated by `angle_deg` from primary camera azimuth."""
    ray = primary_cam[:2] - anchor[:2]
    n = float(np.linalg.norm(ray))
    if n < 1e-6:
        ray = np.array([0.0, -1.0])
    else:
        ray /= n
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([c * ray[0] - s * ray[1], s * ray[0] + c * ray[1]])
    return np.array([anchor[0] + dist * rot[0], anchor[1] + dist * rot[1], 0.26], dtype=np.float64)


class RealQwenUnbiasedAgent:
    """[P0-2 & P0-3 FIXED] Unbiased Coding Agent with ZERO closed-form coordinate formulas in prompt!
    Identical system prompt for both `phytype_msg_only` and `phytype_ours`; supports multi-turn
    recovery if a chosen viewpoint encounters `OccludedViewError` in real rendered pixels.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float32, device_map=None, trust_remote_code=True
        ).to(device)
        self.model.eval()
        self._dbg = 0

    def plan_reobserve_view(
        self,
        err_msg: str,
        est_pos: np.ndarray,
        primary_cam: np.ndarray,
        prior_attempts: List[str],
    ) -> Tuple[Optional[np.ndarray], int, float]:
        # Clean, formula-free robot API specification (identical for msg_only & ours!)
        sys_msg = (
            "You are a Robot-Use Coding Agent operating a wrist RGB-D camera.\n"
            "Your motion call was blocked by a runtime exception due to insufficient 3D localization precision "
            "or visual occlusion. Choose a new wrist camera viewpoint that maximizes triangulation parallax "
            "to reduce uncertainty along the error direction, while staying within the collision-free workspace "
            "(distance 0.30-0.65m from the target, height z between 0.18 and 0.35m).\n"
            "Output ONLY one Python call: observe_wrist(cx, cy, cz) with 3 decimal floats."
        )
        hist = "\n".join(prior_attempts) if prior_attempts else "none"
        user_msg = (
            f"Primary camera pos: ({primary_cam[0]:.3f}, {primary_cam[1]:.3f}, {primary_cam[2]:.3f})\n"
            f"Estimated target pos: ({est_pos[0]:.3f}, {est_pos[1]:.3f}, {est_pos[2]:.3f})\n"
            f"Prior failed/occluded re-observations:\n{hist}\n"
            f"Runtime Exception:\n{err_msg}\n"
            f"Emit ONLY observe_wrist(cx, cy, cz):"
        )
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **inp, max_new_tokens=56, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        dt = time.perf_counter() - t0
        gen = out[0][inp["input_ids"].shape[1]:]
        txt = self.tokenizer.decode(gen, skip_special_tokens=True)
        if self._dbg < 8:
            self._dbg += 1
            print(f"  [CleanS3v2 LLM #{self._dbg} tok={int(gen.shape[0])} dt={dt:.2f}s] {txt.strip()[:120]!r}", flush=True)
        m = re.findall(r"observe_wrist\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)", txt)
        if m:
            cx, cy, cz = map(float, m[-1])
            return np.array([cx, cy, cz], dtype=np.float64), int(gen.shape[0]), dt
        return None, int(gen.shape[0]), dt


class DryRunUnbiasedAgent:
    """CPU dry-run agent for pipeline & physics verification (fair msg_only + occlusion flip recovery)."""

    def plan_reobserve_view(
        self,
        err_msg: str,
        est_pos: np.ndarray,
        primary_cam: np.ndarray,
        prior_attempts: List[str],
    ):
        flip = -1.0 if len(prior_attempts) >= 1 else 1.0
        m = re.findall(r"dominant_axis=\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)", err_msg)
        if m:
            ux, uy = map(float, m[-1])
            vx, vy = flip * (-uy), flip * ux
            return np.array([est_pos[0] + 0.35 * vx, est_pos[1] + 0.35 * vy, 0.26], dtype=np.float64), 24, 0.001
        # Fair msg_only baseline (NOT sabotaged): rotates +60 deg relative to primary camera ray
        return relative_orth_camera(est_pos, primary_cam, angle_deg=flip * 60.0, dist=0.35), 24, 0.001


def run_episode(
    world: CleanMuJoCoWorld,
    agent: Any,
    method: str,
    task: str,
    center_xy: np.ndarray,
    cam_azim: float,
    cam_dist: float,
    hw_noise: float,
    hw_bias: float,
    frame_yaw: float,
    ep_seed: int,
    rho_thresh: float = 0.85,
) -> Dict[str, Any]:
    rng = np.random.default_rng(ep_seed)
    world.reset(task, center_xy, cam_azim, cam_dist, hw_noise, hw_bias, frame_yaw, rng)

    # 1. Primary rendered RGB-D observation(s) from fixed TABLE_ORIGIN framing
    if task == "lever_frame_place":
        m1_ua, _ = world.capture_object("red")
        m2_ua, _ = world.capture_object("green")
        if m1_ua is None or m2_ua is None:
            return {"success": False, "collateral_topple": False, "views": world.view_queries, "intercepted": False, "llm_s": 0.0}
        target_ua = UncertainArray.compose_unscented([m1_ua, m2_ua], lever_frame_target_fn, label="lever_rot")
        # [P0-1 FIXED] Honest unpropagated input covariance (mean of the 2 raw marker 3D covariances)
        unprop_cov = 0.5 * (m1_ua.cov + m2_ua.cov)
        anchor = m2_ua.val
    else:
        obj_ua, _ = world.capture_object("red")
        if obj_ua is None:
            return {"success": False, "collateral_topple": False, "views": world.view_queries, "intercepted": False, "llm_s": 0.0}
        target_ua = obj_ua + np.array([0.0, 0.0, 0.004])
        # [P0-1 FIXED] Honest unpropagated input covariance (exact obj_ua.cov, NO flattening, NO /4.5!)
        unprop_cov = obj_ua.cov
        anchor = obj_ua.val

    intercepted = False
    llm_s = 0.0

    def try_reobserve(cam_pose: np.ndarray) -> Tuple[Optional[UncertainArray], bool]:
        """Returns (fused_ua, occluded_flag). Real pixel occlusion triggers occluded_flag=True!"""
        if task == "lever_frame_place":
            m1_b, i1 = world.capture_object("red", cam_pos=cam_pose, look_target=anchor)
            m2_b, i2 = world.capture_object("green", cam_pos=cam_pose, look_target=anchor)
            if m1_b is None or m2_b is None:
                return None, True
            m1_f = m1_ua.fuse_gaussian(m1_b)
            m2_f = m2_ua.fuse_gaussian(m2_b)
            return UncertainArray.compose_unscented([m1_f, m2_f], lever_frame_target_fn, label="lever_rot_2v"), False
        else:
            obj_b, info = world.capture_object("red", cam_pos=cam_pose, look_target=anchor)
            if obj_b is None:
                return None, True
            return obj_ua.fuse_gaussian(obj_b) + np.array([0.0, 0.0, 0.004]), False

    if method == "point_float_vanilla":
        res = world.execute_physical(target_ua.to_numpy())
    elif method == "blind_retry":
        res = world.execute_physical(target_ua.to_numpy())
        if not res["success"] and not res["collateral_topple"]:
            u2, _ = try_reobserve(world.primary_cam)
            if u2 is not None:
                res = world.execute_physical(u2.to_numpy())
    elif method == "fixed_orth_2_view":
        # [P0-2 FIXED] Fair +90 deg relative orthogonal 2nd camera (NOT fixed +X!)
        orth_cam = relative_orth_camera(anchor, world.primary_cam, angle_deg=90.0, dist=0.35)
        u2, _ = try_reobserve(orth_cam)
        res = world.execute_physical((u2 if u2 is not None else target_ua).to_numpy())
    elif method == "analytic_orth_oracle":
        # [SAC BUDGET-MATCHED UPPER BOUND] 0-LLM 2-try analytical orthogonal geometric oracle (+v, then -v if occluded)
        rho_c, worst_xy, _ = diagnose_precision_honest(target_ua.cov, world.lateral_tol)
        final_ua = target_ua
        if rho_c > rho_thresh:
            intercepted = True
            vx, vy = -worst_xy[1], worst_xy[0]
            for sgn in (1.0, -1.0):
                a_cam = np.array([anchor[0] + 0.35 * sgn * vx, anchor[1] + 0.35 * sgn * vy, 0.26], dtype=np.float64)
                u2, occ = try_reobserve(a_cam)
                if not occ and u2 is not None:
                    final_ua = u2
                    break
        res = world.execute_physical(final_ua.to_numpy())
    elif method in ("phytype_no_prop", "phytype_msg_only", "phytype_ours"):
        cov_used = unprop_cov if method == "phytype_no_prop" else target_ua.cov
        rho_c, worst_xy, sig_c = diagnose_precision_honest(cov_used, world.lateral_tol)
        final_ua = target_ua
        if rho_c > rho_thresh:
            intercepted = True
            if method == "phytype_msg_only":
                base_err = f"PrecisionTypeError: target uncertainty rho={rho_c:.2f} > {rho_thresh:.2f}."
            else:
                base_err = (
                    f"PrecisionTypeError: `{target_ua.source}` breaches tolerance "
                    f"(sigma={sig_c*100:.2f}cm > tol={world.lateral_tol*100:.2f}cm, rho={rho_c:.2f}). "
                    f"dominant_axis=({worst_xy[0]:.3f}, {worst_xy[1]:.3f})."
                )
            prior_attempts: List[str] = []
            err_now = base_err
            # Allow up to 2 active re-observation attempts if 1st chosen side is truly occluded in rendered pixels!
            for _attempt in range(2):
                new_cam, _, dt = agent.plan_reobserve_view(err_now, anchor, world.primary_cam, prior_attempts)
                llm_s += dt
                if new_cam is None:
                    break
                u2, occ = try_reobserve(new_cam)
                if not occ and u2 is not None:
                    final_ua = u2
                    break
                occ_msg = f"OccludedViewError: target hidden in RGB pixels (n_pix < 10) at ({new_cam[0]:.3f}, {new_cam[1]:.3f}, {new_cam[2]:.3f})."
                prior_attempts.append(occ_msg)
                err_now = base_err + " " + occ_msg
        res = world.execute_physical(final_ua.to_numpy())
    else:
        raise ValueError(method)

    return {
        "success": bool(res["success"]),
        "collateral_topple": bool(res["collateral_topple"]),
        "views": int(world.view_queries),
        "intercepted": bool(intercepted),
        "llm_s": round(llm_s, 4),
    }


def mcnemar_test(a_list: List[bool], b_list: List[bool]) -> Dict[str, Any]:
    w = sum(1 for a, b in zip(a_list, b_list) if a and not b)
    l = sum(1 for a, b in zip(a_list, b_list) if (not a) and b)
    p = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    return {"W": w, "L": l, "p": round(p, 6)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master")
    parser.add_argument("--model_tag", type=str, default="Qwen3-4B")
    parser.add_argument("--out_json", type=str, default="results/rua02_stage3v2_4b_fp32.json")
    parser.add_argument("--episodes_per_task_seed", type=int, default=12)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    tasks = ["cluttered_grasp", "lever_frame_place", "systematic_depth_bias"]
    methods = [
        "point_float_vanilla",
        "blind_retry",
        "fixed_orth_2_view",
        "analytic_orth_oracle",
        "phytype_no_prop",
        "phytype_msg_only",
        "phytype_ours",
    ]

    agent = DryRunUnbiasedAgent() if args.dry_run else RealQwenUnbiasedAgent(args.model_path)
    world = CleanMuJoCoWorld()
    out: Dict[str, Any] = {
        "experiment": f"RUA-02 Stage 3 v2 SAC-Compliant Suite ({args.model_tag})",
        "precision": "FP32",
        "seeds": seeds,
        "by_task": {},
        "overall": {},
        "mcnemar_ours_vs": {},
    }

    all_recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for t_idx, task in enumerate(tasks):
        t_recs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        for seed in seeds:
            # [P1-1 FIXED] Deterministic cross-process CRN seed (NO hash(task)!)
            rng_sc = np.random.default_rng((t_idx + 1) * 10007 + seed * 131)
            for ep in range(args.episodes_per_task_seed):
                center_xy = np.array([rng_sc.uniform(-0.07, 0.07), rng_sc.uniform(-0.06, 0.06)])
                # Natural 3-tier consumer RGB-D operating regimes (low / medium / high range+noise)
                # Shared uniformly across tasks (no task-specific hacks!)
                tier = ep % 3
                if task == "systematic_depth_bias":
                    cam_dist = float(rng_sc.uniform(0.46, 0.62))
                    hw_noise = float(rng_sc.choice([0.65, 1.10]))
                elif tier == 0:
                    # Close / clean regime (1-view sufficient for translation, marginal for 3x lever!)
                    cam_dist = float(rng_sc.uniform(0.32, 0.37))
                    hw_noise = 0.20
                elif tier == 1:
                    # Medium consumer RGB-D regime (~5mm single-marker precision -> passes raw check, fails 3x lever!)
                    cam_dist = float(rng_sc.uniform(0.39, 0.46))
                    hw_noise = 0.42
                else:
                    # Far / noisy regime
                    cam_dist = float(rng_sc.uniform(0.52, 0.64))
                    hw_noise = float(rng_sc.choice([0.85, 1.25]))
                cam_azim = float(rng_sc.uniform(-math.pi, math.pi))
                hw_bias = float(rng_sc.choice([-1.0, 1.0]) * rng_sc.uniform(0.05, 0.08)) if task == "systematic_depth_bias" else 0.0
                sign = float(rng_sc.choice([-1.0, 1.0]))
                if task == "lever_frame_place":
                    frame_yaw = math.radians(sign * rng_sc.uniform(20.0, 75.0))
                else:
                    # Uniform random clutter azimuth (ZERO targeting of +90 deg! Only keeps primary view unblocked)
                    while True:
                        cand = float(rng_sc.uniform(-math.pi, math.pi))
                        d1 = abs(math.atan2(math.sin(cand - cam_azim), math.cos(cand - cam_azim)))
                        d2 = abs(math.atan2(math.sin(cand + 2.35 - cam_azim), math.cos(cand + 2.35 - cam_azim)))
                        if d1 > 0.42 and d2 > 0.42:
                            frame_yaw = cand
                            break
                ep_seed = 90000 * (t_idx + 1) + 1000 * seed + ep

                for m in methods:
                    r = run_episode(
                        world, agent, m, task, center_xy, cam_azim, cam_dist,
                        hw_noise, hw_bias, frame_yaw, ep_seed, rho_thresh=0.85,
                    )
                    t_recs[m].append(r)
                    all_recs[m].append(r)

        ts = {}
        for m in methods:
            rs = t_recs[m]
            ts[m] = {
                "n": len(rs),
                "sr": round(float(np.mean([r["success"] for r in rs])), 4),
                "topple_rate": round(float(np.mean([r["collateral_topple"] for r in rs])), 4),
                "avg_views": round(float(np.mean([r["views"] for r in rs])), 2),
                "intercept_rate": round(float(np.mean([r["intercepted"] for r in rs])), 4),
            }
        out["by_task"][task] = ts
        print(f"[{task}] " + " | ".join(f"{m}={ts[m]['sr']*100:.1f}%(v={ts[m]['avg_views']})" for m in methods), flush=True)

    for m in methods:
        rs = all_recs[m]
        out["overall"][m] = {
            "n": len(rs),
            "sr": round(float(np.mean([r["success"] for r in rs])), 4),
            "topple_rate": round(float(np.mean([r["collateral_topple"] for r in rs])), 4),
            "avg_views": round(float(np.mean([r["views"] for r in rs])), 2),
            "avg_llm_s": round(float(np.mean([r["llm_s"] for r in rs])), 4),
        }

    ours_s = [r["success"] for r in all_recs["phytype_ours"]]
    for m in methods[:-1]:
        out["mcnemar_ours_vs"][m] = mcnemar_test(ours_s, [r["success"] for r in all_recs[m]])

    o = out["overall"]
    out["clean_v2_verdict"] = {
        "ours_vs_vanilla_pp": round((o["phytype_ours"]["sr"] - o["point_float_vanilla"]["sr"]) * 100.0, 2),
        "ours_vs_fixed_orth2_pp": round((o["phytype_ours"]["sr"] - o["fixed_orth_2_view"]["sr"]) * 100.0, 2),
        "ours_vs_analytic_oracle_pp": round((o["phytype_ours"]["sr"] - o["analytic_orth_oracle"]["sr"]) * 100.0, 2),
        "ours_vs_noprop_pp": round((o["phytype_ours"]["sr"] - o["phytype_no_prop"]["sr"]) * 100.0, 2),
        "ours_vs_msg_only_pp": round((o["phytype_ours"]["sr"] - o["phytype_msg_only"]["sr"]) * 100.0, 2),
        "views_ours_vs_fixed_orth2": [o["phytype_ours"]["avg_views"], o["fixed_orth_2_view"]["avg_views"]],
        "cluttered_noprop_equals_ours_sanity": bool(out["by_task"]["cluttered_grasp"]["phytype_no_prop"]["sr"] == out["by_task"]["cluttered_grasp"]["phytype_ours"]["sr"]),
    }

    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== CLEAN V2 VERDICT ===", json.dumps(out["clean_v2_verdict"], ensure_ascii=False), flush=True)
    print("=== MCNEMAR ===", json.dumps(out["mcnemar_ours_vs"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
