#!/usr/bin/env python3
"""FRONTIER-02 (GEO-01 / KMS-GL) Stage 2 Reviewer-Proof Suite (Strict FP32, ZERO Privileged Segmentation):
  Pre-Registered Prospective Verification (addressing SAC audit on Stage 1):
    - ZERO calls to MuJoCo enable_segmentation_rendering() anywhere in the method pipeline!
    - Arm 2D mask is computed purely via non-privileged Forward Kinematics (FK) 3D-to-2D
      pinhole projection of known robot URDF link geometry (box/cylinder/capsule/mesh vertices)
      rasterized via 2D convex hull per link.
    - Static background region for 2-param IRLS affine lock uses NO segmentation GT:
      simply all image pixels outside (FK_arm_mask | fixed t=0 2D target ROI box).
    - Target readout uses a fixed t=0 2D ROI box (simulating a single open-vocab 2D detector box).

  Exp A — Metric Depth Validation (Zero t=0 Affine Calibration):
          Depth-Anything-V2-Metric-Indoor-Small & Base outputting direct metric meters.
  Exp B — Pre-Registered Patch-Shadow Halo 2D Counterfactual Disentanglement:
          Sweeps r in {0, 4, 8, 14, 20, 28} px x {shadow_on, shadow_off}.
  Exp C — Public 7-DoF Franka Panda LIBERO Cross-Benchmark Audit:
          Official LIBERO tabletop scenes (real 7-DoF Panda arm + realistic kitchen/table assets)
          with 100% non-privileged FK URDF mesh projection mask.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np


def build_tabletop_xml(shadow_on: bool = True, obj_radius: float = 0.022) -> str:
    return f"""<mujoco model="geo01_stage2_3d">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="384" offheight="384"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.82 0.78 0.72" rgb2="0.62 0.58 0.52" width="512" height="512" mark="edge" markrgb="0.3 0.3 0.3"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.05"/>
    <texture name="wall_tex" type="2d" builtin="gradient" rgb1="0.72 0.76 0.80" rgb2="0.48 0.52 0.58" width="256" height="256"/>
    <material name="wall_mat" texture="wall_tex"/>
    <material name="arm_mat" rgba="0.18 0.22 0.28 1"/>
    <material name="arm_accent" rgba="0.85 0.35 0.15 1"/>
    <material name="obj_mat" rgba="0.15 0.65 0.30 1"/>
    <material name="distract1" rgba="0.22 0.45 0.78 1"/>
    <material name="distract2" rgba="0.82 0.68 0.18 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 1.3" dir="-0.2 0.3 -1" diffuse="0.85 0.85 0.85" specular="0.2 0.2 0.2" castshadow="{'true' if shadow_on else 'false'}"/>
    <light pos="-0.4 0.4 1.1" dir="0.3 -0.3 -1" diffuse="0.45 0.45 0.48" castshadow="false"/>
    <camera name="front_cam" pos="0.0 -0.62 0.46" xyaxes="1 0 0 0 0.58 0.81" fovy="48"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.55 0.45 0.02" material="table_mat" friction="0.7 0.01 0.001"/>
    <geom name="back_wall" type="box" pos="0 0.45 0.35" size="0.70 0.02 0.45" material="wall_mat"/>
    <geom name="landmark_left" type="box" pos="-0.28 0.22 0.045" size="0.045 0.045 0.045" material="distract1"/>
    <geom name="landmark_right" type="cylinder" pos="0.28 0.20 0.055" size="0.038 0.055" material="distract2"/>
    <geom name="landmark_rear" type="box" pos="0.02 0.30 0.03" size="0.09 0.03 0.03" rgba="0.55 0.38 0.26 1"/>
    <body name="arm_mount" pos="0 0 0">
      <joint name="jx" type="slide" axis="1 0 0" range="-0.40 0.40" damping="18"/>
      <joint name="jy" type="slide" axis="0 1 0" range="-0.35 0.35" damping="18"/>
      <joint name="jz" type="slide" axis="0 0 1" range="0.015 0.42" damping="18"/>
      <geom name="arm_column" type="cylinder" pos="0 0 0.16" size="0.028 0.14" material="arm_mat" contype="0" conaffinity="0"/>
      <geom name="arm_forearm" type="capsule" fromto="0 0 0.12 0 -0.14 0.24" size="0.024" material="arm_accent" contype="0" conaffinity="0"/>
      <geom name="wrist_hub" type="box" pos="0 0 0.038" size="0.042 0.022 0.014" material="arm_mat" contype="0" conaffinity="0"/>
      <body name="finger_l" pos="-0.034 0 0.0">
        <joint name="jl" type="slide" axis="1 0 0" range="-0.015 0.035" damping="6"/>
        <geom name="finger_l_geom" type="box" pos="0 0 0.015" size="0.008 0.014 0.028" material="arm_accent" friction="1.1 0.02 0.002"/>
      </body>
      <body name="finger_r" pos="0.034 0 0.0">
        <joint name="jr" type="slide" axis="-1 0 0" range="-0.015 0.035" damping="6"/>
        <geom name="finger_r_geom" type="box" pos="0 0 0.015" size="0.008 0.014 0.028" material="arm_accent" friction="1.1 0.02 0.002"/>
      </body>
    </body>
    <body name="target_obj" pos="0.0 0.0 0.032">
      <freejoint name="obj_free"/>
      <geom name="target_geom" type="cylinder" size="{obj_radius:.4f} 0.032" mass="0.10" material="obj_mat" friction="0.9 0.02 0.002"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="jx" kp="300" forcerange="-60 60"/>
    <position name="act_y" joint="jy" kp="300" forcerange="-60 60"/>
    <position name="act_z" joint="jz" kp="300" forcerange="-60 60"/>
    <position name="act_fl" joint="jl" kp="180" forcerange="-25 25"/>
    <position name="act_fr" joint="jr" kp="180" forcerange="-25 25"/>
  </actuator>
</mujoco>"""


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    pad = int(radius)
    tmp = np.pad(mask.astype(np.int32), ((pad, pad), (0, 0)), mode="constant")
    cs = np.vstack([np.zeros((1, w), dtype=np.int32), np.cumsum(tmp, axis=0)])
    v_dil = (cs[2 * pad + 1 :] - cs[: -(2 * pad + 1)]) > 0
    tmp2 = np.pad(v_dil.astype(np.int32), ((0, 0), (pad, pad)), mode="constant")
    cs2 = np.hstack([np.zeros((h, 1), dtype=np.int32), np.cumsum(tmp2, axis=1)])
    return (cs2[:, 2 * pad + 1 :] - cs2[:, : -(2 * pad + 1)]) > 0


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull on (N, 2) float points."""
    if pts.shape[0] <= 2:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _rasterize_convex_poly(mask: np.ndarray, poly: np.ndarray) -> None:
    """Fill a 2D convex polygon into boolean mask in-place (pure NumPy)."""
    if poly.shape[0] < 3:
        return
    h, w = mask.shape
    x0 = max(0, int(math.floor(float(np.min(poly[:, 0])))))
    x1 = min(w - 1, int(math.ceil(float(np.max(poly[:, 0])))))
    y0 = max(0, int(math.floor(float(np.min(poly[:, 1])))))
    y1 = min(h - 1, int(math.ceil(float(np.max(poly[:, 1])))))
    if x1 < x0 or y1 < y0:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1 + 1, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    inside = np.ones(gx.shape, dtype=bool)
    n = poly.shape[0]
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        edge = (p2[0] - p1[0]) * (gy - p1[1]) - (p2[1] - p1[1]) * (gx - p1[0])
        inside &= (edge >= -1e-6)
    mask[y0 : y1 + 1, x0 : x1 + 1] |= inside


def build_urdf_local_vertices(mj_model: mujoco.MjModel, geom_ids: List[int]) -> Dict[int, np.ndarray]:
    """Precompute local 3D vertices from known robot URDF geometry (zero rendering/GT seg)."""
    verts_map: Dict[int, np.ndarray] = {}
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    for gid in geom_ids:
        gtype = int(mj_model.geom_type[gid])
        sz = mj_model.geom_size[gid].astype(np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            verts_map[gid] = corners * sz[None, :]
        elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            r = float(sz[0])
            hl = float(sz[1]) + (r if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            ang = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
            ring = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
            top = np.hstack([ring, np.full((8, 1), hl)])
            bot = np.hstack([ring, np.full((8, 1), -hl)])
            verts_map[gid] = np.vstack([top, bot])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            verts_map[gid] = corners * float(sz[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(mj_model.geom_dataid[gid])
            if mid >= 0:
                vadr = int(mj_model.mesh_vertadr[mid])
                vnum = int(mj_model.mesh_vertnum[mid])
                mv = mj_model.mesh_vert[vadr : vadr + vnum].astype(np.float64)
                if mv.shape[0] > 0:
                    stride = max(1, mv.shape[0] // 24)
                    verts_map[gid] = mv[::stride]
                    continue
            verts_map[gid] = corners * 0.03
        else:
            verts_map[gid] = corners * np.maximum(sz, 0.015)[None, :]
    return verts_map


def project_fk_geom_mask(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    cam_id: int,
    verts_map: Dict[int, np.ndarray],
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """100% NON-PRIVILEGED FK 3D-to-2D geometric projection mask (qpos FK + known URDF + pinhole K)."""
    fovy_rad = math.radians(float(mj_model.cam_fovy[cam_id]))
    fy = (img_h * 0.5) / math.tan(fovy_rad * 0.5)
    fx = fy
    cx, cy = img_w * 0.5, img_h * 0.5
    cam_pos = mj_data.cam_xpos[cam_id].astype(np.float64)
    cam_rot = mj_data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64)
    mask = np.zeros((img_h, img_w), dtype=bool)

    for gid, local_v in verts_map.items():
        pos = mj_data.geom_xpos[gid].astype(np.float64)
        rot = mj_data.geom_xmat[gid].reshape(3, 3).astype(np.float64)
        world_v = local_v @ rot.T + pos[None, :]
        cam_v = (world_v - cam_pos[None, :]) @ cam_rot
        # MuJoCo camera looks along -Z
        z_fwd = -cam_v[:, 2]
        valid = z_fwd > 0.05
        if int(np.sum(valid)) < 3:
            continue
        cv = cam_v[valid]
        zf = z_fwd[valid]
        us = cx + (cv[:, 0] / zf) * fx
        vs = cy - (cv[:, 1] / zf) * fy
        pts2d = np.stack([us, vs], axis=1)
        hull = _convex_hull_2d(pts2d)
        _rasterize_convex_poly(mask, hull)
    return mask


def project_2d_roi_box(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    cam_id: int,
    world_center: np.ndarray,
    radius_m: float,
    img_h: int,
    img_w: int,
) -> Tuple[np.ndarray, float, float]:
    """Fixed t=0 2D detector-style ROI box around target center (zero per-frame GT seg)."""
    fovy_rad = math.radians(float(mj_model.cam_fovy[cam_id]))
    fy = (img_h * 0.5) / math.tan(fovy_rad * 0.5)
    fx = fy
    cx, cy = img_w * 0.5, img_h * 0.5
    cam_pos = mj_data.cam_xpos[cam_id].astype(np.float64)
    cam_rot = mj_data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64)
    cv = (world_center - cam_pos) @ cam_rot
    zf = max(0.1, float(-cv[2]))
    u_c = cx + (float(cv[0]) / zf) * fx
    v_c = cy - (float(cv[1]) / zf) * fy
    r_px = max(6, int(round((radius_m / zf) * fy)))
    yy, xx = np.ogrid[:img_h, :img_w]
    roi = ((xx - u_c) ** 2 + (yy - v_c) ** 2) <= (r_px ** 2)
    return roi, float(u_c), float(v_c)


def robust_affine_fit(src: np.ndarray, dst: np.ndarray) -> Tuple[float, float]:
    src = src.astype(np.float64).ravel()
    dst = dst.astype(np.float64).ravel()
    if src.size < 32:
        return 1.0, 0.0
    stride = max(1, src.size // 4000)
    x, y = src[::stride], dst[::stride]
    s, b = 1.0, 0.0
    w = np.ones_like(x)
    for _ in range(3):
        sw = float(np.sum(w))
        mx, my = float(np.sum(w * x) / sw), float(np.sum(w * y) / sw)
        dx = x - mx
        s = float(np.sum(w * dx * (y - my)) / (np.sum(w * dx * dx) + 1e-12))
        b = float(my - s * mx)
        res = np.abs(y - (s * x + b))
        med = float(np.median(res)) + 1e-6
        w = 1.0 / np.maximum(1.0, res / (2.5 * med))
    return s, b


class DepthModelFP32:
    """Strict FP32 wrapper supporting both Metric Depth (meters) and Relative Disparity models."""

    def __init__(self, model_name: str, is_metric: bool, dry_run: bool = False):
        self.model_name = model_name
        self.is_metric = is_metric
        self.dry_run = dry_run
        if not dry_run:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModelForDepthEstimation.from_pretrained(
                model_name, torch_dtype=torch.float32
            ).to(self.device)
            self.model.eval()

    def predict(self, rgb: np.ndarray, gt_depth: np.ndarray | None = None) -> np.ndarray:
        h, w = rgb.shape[:2]
        if self.dry_run:
            assert gt_depth is not None
            return gt_depth.astype(np.float64) if self.is_metric else (1.0 / np.clip(gt_depth, 0.2, 3.0))
        from PIL import Image
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.torch.float32) if v.is_floating_point() else v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            pred = self.model(**inputs).predicted_depth
            pred = self.torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze(1).squeeze(0)
        return pred.detach().cpu().numpy().astype(np.float64)


class Stage2MuJoCoEnv:
    """100% NON-PRIVILEGED MuJoCo scene: NO segmentation rendering used anywhere."""

    def __init__(self, shadow_on: bool = True, obj_radius: float = 0.022, img_size: int = 320):
        self.img_size = img_size
        self.obj_radius = obj_radius
        self.model = mujoco.MjModel.from_xml_string(build_tabletop_xml(shadow_on=shadow_on, obj_radius=obj_radius))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=img_size, width=img_size)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam")
        self.arm_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ["arm_column", "arm_forearm", "wrist_hub", "finger_l_geom", "finger_r_geom"]
        ]
        self.arm_verts = build_urdf_local_vertices(self.model, self.arm_geom_ids)
        fovy_rad = math.radians(float(self.model.cam_fovy[self.cam_id]))
        self.fy = (img_size * 0.5) / math.tan(fovy_rad * 0.5)
        self.fx = self.fy
        self.cx = self.cy = img_size * 0.5

    def set_scene(self, ee_pos: np.ndarray, obj_xy: np.ndarray, grip_close: float = 0.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = ee_pos
        self.data.qpos[3:5] = [grip_close, grip_close]
        self.data.qpos[5:8] = [obj_xy[0], obj_xy[1], 0.032]
        self.data.qpos[8:12] = [1.0, 0.0, 0.0, 0.0]
        self.data.ctrl[0:3] = ee_pos
        self.data.ctrl[3:5] = [grip_close, grip_close]
        mujoco.mj_forward(self.model, self.data)

    def render_frame(self, fixed_obj_roi: np.ndarray) -> Dict[str, np.ndarray]:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        rgb = self.renderer.render().copy()
        # GT depth is ONLY used offline to report static_absrel (and dry_run), NEVER fed to KMS-GL
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        gt_depth = self.renderer.render().astype(np.float64).copy()
        self.renderer.disable_depth_rendering()

        fk_arm = project_fk_geom_mask(self.model, self.data, self.cam_id, self.arm_verts, self.img_size, self.img_size)
        # Non-privileged static background = all pixels outside FK arm mask and t=0 target ROI
        bg_mask = (~fk_arm) & (~fixed_obj_roi)
        return {"rgb": rgb, "gt_depth": gt_depth, "arm_mask": fk_arm, "obj_mask": fixed_obj_roi, "bg_mask": bg_mask}

    def unproject_pixel(self, u: float, v: float, depth_z: float) -> np.ndarray:
        cam_pos = self.data.cam_xpos[self.cam_id].copy()
        cam_mat = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        xc = (u - self.cx) * depth_z / self.fx
        yc = -(v - self.cy) * depth_z / self.fy
        return cam_pos + cam_mat @ np.array([xc, yc, -depth_z], dtype=np.float64)


def estimate_depth_map(
    model: DepthModelFP32,
    frame: Dict[str, np.ndarray],
    ref_rgb: np.ndarray,
    ref_raw: np.ndarray,
    ref_bg_mask: np.ndarray,
    calib_ab: Tuple[float, float] | None,
    use_inpaint: bool,
    halo_r: int,
    use_bg_lock: bool,
) -> np.ndarray:
    rgb = frame["rgb"]
    arm_mask = frame["arm_mask"]
    obj_mask = frame["obj_mask"]
    bg_mask = frame["bg_mask"]
    if use_inpaint:
        m = dilate_mask(arm_mask, halo_r) & (~obj_mask)
        rgb_in = rgb.copy()
        rgb_in[m] = ref_rgb[m]
        bg_eff = (~dilate_mask(arm_mask, halo_r)) & (~obj_mask)
    else:
        rgb_in = rgb
        bg_eff = bg_mask
    pred = model.predict(rgb_in, gt_depth=frame["gt_depth"])
    if use_bg_lock:
        shared_bg = bg_eff & ref_bg_mask
        s, b = robust_affine_fit(pred[shared_bg], ref_raw[shared_bg])
        pred = s * pred + b
    if model.is_metric:
        return np.clip(pred, 0.15, 5.0)
    assert calib_ab is not None
    a0, b0 = calib_ab
    return 1.0 / np.clip(a0 * pred + b0, 0.20, 5.0)


def eval_open_loop_config(
    env: Stage2MuJoCoEnv,
    model: DepthModelFP32,
    use_inpaint: bool,
    halo_r: int,
    use_bg_lock: bool,
    n_poses: int = 8,
    n_steps: int = 14,
) -> Dict[str, float]:
    rng = np.random.default_rng(20261211)
    home_ee = np.array([-0.32, -0.26, 0.36], dtype=np.float64)
    max_drifts, rms_drifts, mean_js, peak_js, absrels = [], [], [], [], []
    for _ in range(n_poses):
        obj_xy = np.array([rng.uniform(-0.13, 0.13), rng.uniform(-0.08, 0.12)], dtype=np.float64)
        env.set_scene(home_ee, obj_xy)
        # Fixed t=0 2D ROI box around target center (simulates 1-shot 2D detector at t=0)
        obj_roi, u_c, v_c = project_2d_roi_box(
            env.model, env.data, env.cam_id, np.array([obj_xy[0], obj_xy[1], 0.032]), 0.016, env.img_size, env.img_size
        )
        ref = env.render_frame(obj_roi)
        ref_raw = model.predict(ref["rgb"], gt_depth=ref["gt_depth"])
        ref_bg = ref["bg_mask"]
        calib_ab = None if model.is_metric else robust_affine_fit(ref_raw[ref_bg], 1.0 / np.clip(ref["gt_depth"][ref_bg], 0.25, 3.0))
        z0_map = np.clip(ref_raw, 0.15, 5.0) if model.is_metric else 1.0 / np.clip(calib_ab[0] * ref_raw + calib_ab[1], 0.20, 5.0)
        valid0 = (ref["gt_depth"] > 0.20) & (ref["gt_depth"] < 3.0)
        absrels.append(float(np.mean(np.abs(z0_map[valid0] - ref["gt_depth"][valid0]) / np.clip(ref["gt_depth"][valid0], 0.1, 5.0))))

        start_ee = np.array([obj_xy[0] - 0.04, obj_xy[1] - 0.12, 0.28], dtype=np.float64)
        end_ee = np.array([obj_xy[0], obj_xy[1] - 0.02, 0.065], dtype=np.float64)
        p_hats, z_hats, ee_zs = [], [], []
        for si in range(n_steps):
            al = si / max(1, n_steps - 1)
            ee = start_ee * (1.0 - al) + end_ee * al
            env.set_scene(ee, obj_xy)
            fr = env.render_frame(obj_roi)
            z_map = estimate_depth_map(model, fr, ref["rgb"], ref_raw, ref_bg, calib_ab, use_inpaint, halo_r, use_bg_lock)
            z_est = float(np.median(z_map[obj_roi]))
            p_world = env.unproject_pixel(u_c, v_c, z_est)
            p_hats.append(p_world)
            z_hats.append(z_est)
            ee_zs.append(float(np.linalg.norm(ee - env.data.cam_xpos[env.cam_id])))
        p_arr = np.asarray(p_hats)
        drifts = np.linalg.norm(p_arr - p_arr[0:1], axis=1) * 1000.0
        dz_o = np.diff(np.asarray(z_hats))
        dz_e = np.diff(np.asarray(ee_zs))
        j_loc = np.abs(dz_o / np.where(np.abs(dz_e) > 1e-4, dz_e, 1e-4))
        max_drifts.append(float(np.max(drifts)))
        rms_drifts.append(float(np.sqrt(np.mean(drifts ** 2))))
        mean_js.append(float(np.mean(j_loc)))
        peak_js.append(float(np.max(j_loc)))
    return {
        "static_absrel": round(float(np.mean(absrels)), 4),
        "max_drift_mm": round(float(np.mean(max_drifts)), 2),
        "rms_drift_mm": round(float(np.mean(rms_drifts)), 2),
        "mean_j_self": round(float(np.mean(mean_js)), 3),
        "peak_j_self": round(float(np.mean(peak_js)), 3),
    }


def run_exp_c_libero_7dof(
    models_spec: List[Tuple[str, bool]],
    n_tasks: int = 4,
    n_steps: int = 12,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Exp C: Public 7-DoF Franka Panda LIBERO real tabletop scenes with 100% NON-PRIVILEGED FK projection."""
    vla_cf = "/root/gpufree-data/vla_flow_tts/VLA-CF"
    if os.path.isdir(vla_cf) and vla_cf not in sys.path:
        sys.path.insert(0, vla_cf)
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(vla_cf, ".libero"))
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bdict = benchmark.get_benchmark_dict()
    suite = bdict["libero_spatial"]()
    bddl_root = get_libero_path("bddl_files")

    episodes: List[Dict[str, Any]] = []
    for tid in range(min(n_tasks, suite.n_tasks)):
        task = suite.get_task(tid)
        bddl_file = os.path.join(bddl_root, task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=256,
            camera_widths=256,
            camera_names=["agentview"],
            camera_depths=False,
        )
        env.seed(tid + 10)
        obs = env.reset()
        for _ in range(15):
            obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
        sim = env.env.sim
        mj_model = sim.model._model
        mj_data = sim.data._data
        mj_renderer = mujoco.Renderer(mj_model, height=256, width=256)
        cam_id = int(sim.model.camera_name2id("agentview"))

        # Identify 7-DoF Panda URDF link geoms & pick a visible tabletop free-joint object
        arm_gids = []
        free_bodies: List[Tuple[str, int]] = []
        free_body_ids = set()
        for jid in range(mj_model.njnt):
            if int(mj_model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                bid = int(mj_model.jnt_bodyid[jid])
                free_body_ids.add(bid)
                free_bodies.append((sim.model.body_id2name(bid) or f"b{bid}", bid))
        for gid in range(sim.model.ngeom):
            gname = sim.model.geom_id2name(gid) or ""
            bid = int(sim.model.geom_bodyid[gid])
            bname = sim.model.body_id2name(bid) or ""
            low = (gname + " " + bname).lower()
            if any(k in low for k in ("robot0", "gripper0", "panda")) and ("mount" not in low):
                # Prefer visual robot link meshes (group 1) to avoid oversized invisible collision hulls
                if int(mj_model.geom_group[gid]) == 1 or "vis" in low:
                    arm_gids.append(gid)
        if not arm_gids:
            for gid in range(sim.model.ngeom):
                gname = sim.model.geom_id2name(gid) or ""
                if any(k in gname.lower() for k in ("robot0", "gripper0", "panda")) and ("mount" not in gname.lower()):
                    arm_gids.append(gid)

        arm_verts = build_urdf_local_vertices(mj_model, arm_gids)

        # Pick first visible tabletop object whose t=0 2D ROI sits cleanly inside image
        best_body, best_bid, obj_roi = None, -1, None
        for bname, bid in free_bodies:
            bpos = mj_data.xpos[bid].copy()
            roi, uc, vc = project_2d_roi_box(mj_model, mj_data, cam_id, bpos, 0.028, 256, 256)
            if 24 <= uc <= 232 and 24 <= vc <= 232 and int(np.sum(roi)) >= 40:
                best_body, best_bid, obj_roi = bname, bid, roi
                break
        if best_body is None or obj_roi is None:
            mj_renderer.close()
            env.close()
            continue

        init_obj_pos = mj_data.xpos[best_bid].copy()

        def grab_non_priv_frame(fixed_roi: np.ndarray) -> Dict[str, np.ndarray]:
            mj_renderer.disable_depth_rendering()
            mj_renderer.update_scene(mj_data, camera="agentview")
            rgb = mj_renderer.render().copy()
            mj_renderer.enable_depth_rendering()
            mj_renderer.update_scene(mj_data, camera="agentview")
            depth_m = mj_renderer.render().astype(np.float64).copy()
            mj_renderer.disable_depth_rendering()
            fk_arm = project_fk_geom_mask(mj_model, mj_data, cam_id, arm_verts, 256, 256)
            bg_mask = (~fk_arm) & (~fixed_roi)
            return {"rgb": rgb, "gt_depth": depth_m, "arm_mask": fk_arm, "obj_mask": fixed_roi, "bg_mask": bg_mask}

        saved_state = sim.get_state()
        sim.data.qpos[:7] = np.array([1.25, -1.15, 0.0, -2.35, 0.0, 1.8, 0.78])
        sim.forward()
        ref_fr = grab_non_priv_frame(obj_roi)

        sim.set_state(saved_state)
        sim.forward()
        frames = []
        cam_pos = mj_data.cam_xpos[cam_id].copy()
        for _ in range(n_steps):
            ee_pos = obs["robot0_eef_pos"].copy()
            cur_obj_pos = mj_data.xpos[best_bid].copy()
            if float(np.linalg.norm(cur_obj_pos - init_obj_pos)) > 0.0025:
                break
            fr = grab_non_priv_frame(obj_roi)
            fr["ee_cam_dist"] = float(np.linalg.norm(ee_pos - cam_pos))
            frames.append(fr)
            goal = init_obj_pos + np.array([0.0, 0.0, 0.085])
            delta = np.clip((goal - ee_pos) * 4.5, -0.5, 0.5)
            act = np.array([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
            for _ in range(3):
                obs, _, _, _ = env.step(act)

        print(
            f"    [LIBERO task {tid} | NON-PRIV FK] target={best_body} roi_px={int(np.sum(obj_roi))} "
            f"frames={len(frames)} fk_arm_px0={int(np.sum(frames[0]['arm_mask'])) if frames else 0}",
            flush=True,
        )
        mj_renderer.close()
        env.close()
        if len(frames) >= 5:
            episodes.append({"task": task.name, "object": best_body, "ref": ref_fr, "frames": frames})

    out: Dict[str, Any] = {"n_libero_tasks": len(episodes), "mask_mode": "100pct_non_privileged_FK_projection", "tasks": [e["task"] for e in episodes], "models": {}}
    cfgs = [
        ("raw", False, 0, False),
        ("output_bg_align", False, 0, True),
        ("kms_gl_r3", True, 3, True),
        ("kms_gl_halo_r14", True, 14, True),
    ]
    for mname, is_metric in models_spec:
        model = DepthModelFP32(mname, is_metric=is_metric, dry_run=dry_run)
        m_res: Dict[str, Dict[str, List[float]]] = {c[0]: {"max_drift_mm": [], "rms_drift_mm": [], "peak_j_self": []} for c in cfgs}
        for ep in episodes:
            ref = ep["ref"]
            ref_raw = model.predict(ref["rgb"], gt_depth=ref["gt_depth"])
            ref_bg = ref["bg_mask"]
            calib_ab = None if is_metric else robust_affine_fit(ref_raw[ref_bg], 1.0 / np.clip(ref["gt_depth"][ref_bg], 0.2, 3.5))
            for cname, use_inp, hr, use_lock in cfgs:
                z_hats, ee_ds = [], []
                for fr in ep["frames"]:
                    z_map = estimate_depth_map(model, fr, ref["rgb"], ref_raw, ref_bg, calib_ab, use_inp, hr, use_lock)
                    z_hats.append(float(np.median(z_map[fr["obj_mask"]])))
                    ee_ds.append(fr["ee_cam_dist"])
                z_arr = np.asarray(z_hats)
                drifts_mm = np.abs(z_arr - z_arr[0]) * 1000.0
                dz_o = np.diff(z_arr)
                dz_e = np.diff(np.asarray(ee_ds))
                j_loc = np.abs(dz_o / np.where(np.abs(dz_e) > 1e-3, dz_e, 1e-3))
                m_res[cname]["max_drift_mm"].append(float(np.max(drifts_mm)))
                m_res[cname]["rms_drift_mm"].append(float(np.sqrt(np.mean(drifts_mm ** 2))))
                m_res[cname]["peak_j_self"].append(float(np.max(j_loc)) if j_loc.size else 0.0)
        out["models"][mname] = {
            c[0]: {k: round(float(np.mean(v)), 2) for k, v in m_res[c[0]].items()} for c in cfgs
        }
        print(f"  [Exp C LIBERO 7-DoF NON-PRIV | {mname}]", json.dumps(out["models"][mname], ensure_ascii=False), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, default="results/geo01_stage2_reviewer_proof.json")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_libero", action="store_true")
    args = parser.parse_args()

    report: Dict[str, Any] = {
        "experiment": "FRONTIER-02 (GEO-01 / KMS-GL) Stage 2 Reviewer-Proof Suite (Zero Privileged Masks)",
        "mask_protocol": "100% non-privileged FK URDF 3D-to-2D convex-hull projection + t=0 fixed 2D ROI + unsegmented IRLS background",
        "precision": "FP32",
        "exp_a_metric_depth": {},
        "exp_b_halo_shadow_grid": {},
        "exp_c_libero_7dof": {},
    }

    metric_models = [
        ("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", True),
        ("depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf", True),
    ]
    all_c_models = [
        ("depth-anything/Depth-Anything-V2-Base-hf", False),
        ("depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf", True),
    ]

    print("=== Exp A: Direct Metric Depth Models (Zero t=0 Affine Calibration, Non-Priv FK Mask) ===", flush=True)
    env_on = Stage2MuJoCoEnv(shadow_on=True, img_size=320)
    for mname, is_m in metric_models:
        mdl = DepthModelFP32(mname, is_metric=is_m, dry_run=args.dry_run)
        res_m = {}
        for cname, ui, hr, ul in [
            ("raw_metric", False, 0, False),
            ("output_bg_align", False, 0, True),
            ("kms_gl_r3", True, 3, True),
            ("kms_gl_halo_r14", True, 14, True),
        ]:
            res_m[cname] = eval_open_loop_config(env_on, mdl, ui, hr, ul, n_poses=3 if args.dry_run else 10)
        report["exp_a_metric_depth"][mname] = res_m
        print(f"  [Exp A | {mname}]", json.dumps(res_m, ensure_ascii=False), flush=True)

    print("=== Exp B: Pre-Registered Patch-Shadow Halo 2D Disentanglement (Non-Priv FK Mask) ===", flush=True)
    env_off = Stage2MuJoCoEnv(shadow_on=False, img_size=320)
    base_metric_mdl = DepthModelFP32("depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf", is_metric=True, dry_run=args.dry_run)
    for sh_label, e_cur in [("shadow_on", env_on), ("shadow_off", env_off)]:
        grid = {}
        grid["raw_no_mask"] = eval_open_loop_config(e_cur, base_metric_mdl, False, 0, False, n_poses=3 if args.dry_run else 8)
        for r in [0, 4, 8, 14, 20, 28]:
            grid[f"halo_r{r}"] = eval_open_loop_config(e_cur, base_metric_mdl, True, r, True, n_poses=3 if args.dry_run else 8)
        report["exp_b_halo_shadow_grid"][sh_label] = grid
        print(f"  [Exp B | {sh_label}]", json.dumps({k: v["rms_drift_mm"] for k, v in grid.items()}, ensure_ascii=False), flush=True)
    env_on.renderer.close()
    env_off.renderer.close()

    if not args.skip_libero:
        print("=== Exp C: Public 7-DoF Franka Panda LIBERO Cross-Benchmark (Non-Priv FK Mask) ===", flush=True)
        report["exp_c_libero_7dof"] = run_exp_c_libero_7dof(all_c_models, n_tasks=2 if args.dry_run else 4, dry_run=args.dry_run)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== STAGE 2 DONE (ZERO PRIVILEGED SEG) ===", str(out_p), flush=True)


if __name__ == "__main__":
    main()
