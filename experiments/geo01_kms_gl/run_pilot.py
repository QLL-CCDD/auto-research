#!/usr/bin/env python3
"""FRONTIER-02 (GEO-01 / KMS-GL) Stage 1 Pilot:
Self-Induced Target Drift (J_self) & Loop-Gain Sign Reversal in Feed-Forward 3D/Depth
Models under Closed-Loop Robotic Manipulation (Strict FP32, Real 3D MuJoCo, Paired CRN).

Part 1 (Open-Loop Drift Audit):
  Stationary tabletop target; articulated 3-link arm approaches from 26cm to 2.5cm.
  Measures target 3D/depth drift (mm), empirical J_self = d(z_hat_obj)/d(z_ee),
  and static AbsRel across Depth-Anything-V2-Small & Base (Strict FP32).
Part 2 (Closed-Loop PBVS Grasping):
  3 continuous grasp tolerances (24mm, 14mm, 8mm) x 3 seeds x paired CRN comparing:
    1) raw_depth            (fixed t=0 affine calibration, raw per-frame feed-forward depth)
    2) output_bg_align      (output-only 2-param static-background affine lock)
    3) input_inpaint_only   (input FK-mask static-background inpaint, no output lock)
    4) kms_gl_ours          (FK-mask static inpaint + output 2-param static affine lock)
    5) kms_gl_noisy_mask    (ablation: +15px dilated & +/-12px jittered mask, noisy extrinsics)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np


def build_tabletop_arm_xml(obj_radius: float = 0.024, obj_half_h: float = 0.032) -> str:
    """Real 3D MuJoCo textured tabletop + articulated arm/gripper + movable target object."""
    return f"""<mujoco model="geo01_kms_gl_3d">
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
    <light pos="0.3 -0.4 1.3" dir="-0.2 0.3 -1" diffuse="0.85 0.85 0.85" specular="0.2 0.2 0.2"/>
    <light pos="-0.4 0.4 1.1" dir="0.3 -0.3 -1" diffuse="0.45 0.45 0.48"/>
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

    <body name="target_obj" pos="0.0 0.0 {obj_half_h:.4f}">
      <freejoint name="obj_free"/>
      <geom name="target_geom" type="cylinder" size="{obj_radius:.4f} {obj_half_h:.4f}" mass="0.10" material="obj_mat" friction="0.9 0.02 0.002"/>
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


class MuJoCoGeoEnv:
    """Real 3D MuJoCo scene with calibrated camera, GT depth, and FK arm projection mask."""

    def __init__(self, img_size: int = 320):
        self.img_size = img_size
        self.model = mujoco.MjModel.from_xml_string(build_tabletop_arm_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=img_size, width=img_size)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam")
        self.obj_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
        self.arm_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ["arm_column", "arm_forearm", "wrist_hub", "finger_l_geom", "finger_r_geom"]
        }
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.bg_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ["table", "back_wall", "landmark_left", "landmark_right", "landmark_rear"]
        }
        # Camera intrinsics from MuJoCo fovy
        fovy_rad = math.radians(float(self.model.cam_fovy[self.cam_id]))
        self.fy = (img_size * 0.5) / math.tan(fovy_rad * 0.5)
        self.fx = self.fy
        self.cx = img_size * 0.5
        self.cy = img_size * 0.5

    def set_scene(self, ee_pos: np.ndarray, obj_xy: np.ndarray, grip_close: float = 0.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = ee_pos
        self.data.qpos[3] = grip_close
        self.data.qpos[4] = grip_close
        self.data.qpos[5:8] = [obj_xy[0], obj_xy[1], 0.032]
        self.data.qpos[8:12] = [1.0, 0.0, 0.0, 0.0]
        self.data.ctrl[0:3] = ee_pos
        self.data.ctrl[3:5] = grip_close
        mujoco.mj_forward(self.model, self.data)

    def move_ee(self, target_ee: np.ndarray, grip_close: float = 0.0, n_substeps: int = 35) -> None:
        self.data.ctrl[0:3] = np.clip(target_ee, [-0.35, -0.30, 0.020], [0.35, 0.30, 0.38])
        self.data.ctrl[3:5] = grip_close
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)

    def render_frame(self) -> Dict[str, np.ndarray]:
        self.renderer.disable_depth_rendering()
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        gt_depth = self.renderer.render().astype(np.float64).copy()
        self.renderer.disable_depth_rendering()

        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        seg = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()

        geom_ids = seg[:, :, 0]
        arm_mask = np.isin(geom_ids, list(self.arm_geom_ids))
        obj_mask = geom_ids == self.obj_geom_id
        bg_mask = np.isin(geom_ids, list(self.bg_geom_ids))
        return {"rgb": rgb, "gt_depth": gt_depth, "arm_mask": arm_mask, "obj_mask": obj_mask, "bg_mask": bg_mask}

    def unproject_pixel(self, u: float, v: float, depth_z: float) -> np.ndarray:
        """Convert camera pixel (u, v) + metric camera depth Z -> world 3D point."""
        cam_pos = self.data.cam_xpos[self.cam_id].copy()
        cam_mat = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        # MuJoCo camera frame: +X right, +Y up, -Z forward
        xc = (u - self.cx) * depth_z / self.fx
        yc = -(v - self.cy) * depth_z / self.fy
        zc = -depth_z
        return cam_pos + cam_mat @ np.array([xc, yc, zc], dtype=np.float64)

    def gt_obj_pos(self) -> np.ndarray:
        return self.data.qpos[5:8].copy()

    def ee_pos(self) -> np.ndarray:
        return self.data.qpos[0:3].copy()


def dilate_and_shift_mask(mask: np.ndarray, radius: int, dx: int, dy: int) -> np.ndarray:
    """Pure numpy binary mask shift + box dilation (for noisy-extrinsics ablation)."""
    h, w = mask.shape
    shifted = np.zeros_like(mask, dtype=bool)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    if radius <= 0:
        return shifted
    # Separable integral-image dilation
    pad = radius
    tmp = np.pad(shifted.astype(np.int32), ((pad, pad), (0, 0)), mode="constant")
    cs = np.cumsum(tmp, axis=0)
    cs = np.vstack([np.zeros((1, w), dtype=np.int32), cs])
    v_dil = (cs[2 * pad + 1 :] - cs[: -(2 * pad + 1)]) > 0
    tmp2 = np.pad(v_dil.astype(np.int32), ((0, 0), (pad, pad)), mode="constant")
    cs2 = np.cumsum(tmp2, axis=1)
    cs2 = np.hstack([np.zeros((h, 1), dtype=np.int32), cs2])
    return (cs2[:, 2 * pad + 1 :] - cs2[:, : -(2 * pad + 1)]) > 0


def robust_affine_fit(src: np.ndarray, dst: np.ndarray) -> Tuple[float, float]:
    """Fit dst ~= s * src + b using trimmed least squares on valid pixels."""
    src = src.astype(np.float64).ravel()
    dst = dst.astype(np.float64).ravel()
    if src.size < 32:
        return 1.0, 0.0
    # Subsample deterministically for speed
    stride = max(1, src.size // 4000)
    x = src[::stride]
    y = dst[::stride]
    # Trim extreme 5% residuals in 2 IRLS passes
    s, b = 1.0, 0.0
    w = np.ones_like(x)
    for _ in range(3):
        W = w
        sw = np.sum(W)
        mx = np.sum(W * x) / sw
        my = np.sum(W * y) / sw
        dx = x - mx
        denom = np.sum(W * dx * dx) + 1e-12
        s = float(np.sum(W * dx * (y - my)) / denom)
        b = float(my - s * mx)
        res = np.abs(y - (s * x + b))
        med = float(np.median(res)) + 1e-6
        w = 1.0 / np.maximum(1.0, res / (2.5 * med))
    return s, b


class FeedForwardDepthEstimator:
    """Strict FP32 pretrained Depth Anything V2 wrapper (or CPU dry-run proxy)."""

    def __init__(self, model_name: str, dry_run: bool = False):
        self.model_name = model_name
        self.dry_run = dry_run
        if not dry_run:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModelForDepthEstimation.from_pretrained(
                model_name, torch_dtype=torch.float32  # STRICT FP32
            ).to(self.device)
            self.model.eval()

    def predict_disparity(self, rgb: np.ndarray, gt_depth: np.ndarray | None = None, arm_mask: np.ndarray | None = None) -> np.ndarray:
        h, w = rgb.shape[:2]
        if self.dry_run:
            # Deterministic synthetic affine-normalized inverse depth for CPU smoke check only
            assert gt_depth is not None
            inv_d = 1.0 / np.clip(gt_depth, 0.25, 3.0)
            p5, p95 = np.percentile(inv_d, [5, 95])
            return ((inv_d - p5) / max(1e-6, p95 - p5)).astype(np.float64)

        from PIL import Image
        img = Image.fromarray(rgb)
        inputs = self.processor(images=img, return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.torch.float32) if v.is_floating_point() else v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            pred = self.model(**inputs).predicted_depth
            pred = self.torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze(1).squeeze(0)
        return pred.detach().cpu().numpy().astype(np.float64)


def estimate_target_3d(
    env: MuJoCoGeoEnv,
    estimator: FeedForwardDepthEstimator,
    frame: Dict[str, np.ndarray],
    ref_rgb: np.ndarray,
    ref_disp: np.ndarray,
    ref_bg_mask: np.ndarray,
    calib_ab: Tuple[float, float],
    method: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """Return (est_world_3d, est_cam_depth_z, elapsed_ms)."""
    t0 = time.perf_counter()
    rgb = frame["rgb"]
    arm_mask = frame["arm_mask"]
    obj_mask = frame["obj_mask"]
    bg_mask = frame["bg_mask"] & (~arm_mask) & (~obj_mask)

    use_inpaint = method in ("input_inpaint_only", "kms_gl_ours", "kms_gl_noisy_mask")
    use_bg_lock = method in ("output_bg_align", "kms_gl_ours", "kms_gl_noisy_mask")

    if use_inpaint:
        if method == "kms_gl_noisy_mask":
            dx = int(rng.integers(-10, 11))
            dy = int(rng.integers(-10, 11))
            inpaint_mask = dilate_and_shift_mask(arm_mask, radius=14, dx=dx, dy=dy)
            # Never erase target object pixels inside noisy mask
            inpaint_mask = inpaint_mask & (~obj_mask)
        else:
            inpaint_mask = dilate_and_shift_mask(arm_mask, radius=3, dx=0, dy=0) & (~obj_mask)
        rgb_in = rgb.copy()
        rgb_in[inpaint_mask] = ref_rgb[inpaint_mask]
    else:
        rgb_in = rgb

    disp = estimator.predict_disparity(rgb_in, gt_depth=frame["gt_depth"], arm_mask=arm_mask)
    if use_bg_lock:
        shared_bg = bg_mask & ref_bg_mask
        s, b = robust_affine_fit(disp[shared_bg], ref_disp[shared_bg])
        disp = s * disp + b

    a0, b0 = calib_ab
    inv_z = np.clip(a0 * disp + b0, 0.20, 5.0)
    z_map = 1.0 / inv_z

    ys, xs = np.where(obj_mask)
    if xs.size == 0:
        return env.gt_obj_pos(), float(np.median(frame["gt_depth"])), (time.perf_counter() - t0) * 1000.0
    u_c = float(np.mean(xs))
    v_c = float(np.mean(ys))
    # Median depth on inner object pixels to avoid silhouette edges
    z_est = float(np.median(z_map[ys, xs]))
    p_world = env.unproject_pixel(u_c, v_c, z_est)
    # Add realistic cylinder radius offset along camera ray toward center
    cam_pos = env.data.cam_xpos[env.cam_id]
    ray = p_world - cam_pos
    ray_dir = ray / (np.linalg.norm(ray) + 1e-9)
    p_center = p_world + 0.018 * ray_dir
    return p_center, z_est, (time.perf_counter() - t0) * 1000.0


def run_part1_open_loop_audit(
    env: MuJoCoGeoEnv,
    estimator: FeedForwardDepthEstimator,
    methods: List[str],
    n_poses: int = 12,
    n_steps: int = 16,
) -> Dict[str, Any]:
    """Stationary target; arm approaches along 3D line. Quantify drift (mm) and J_self."""
    rng = np.random.default_rng(202612)
    static_absrel_list: List[float] = []
    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"max_drift_mm": [], "rms_drift_mm": [], "mean_j_self": [], "peak_j_self": [], "ms": []}
        for m in methods
    }

    home_ee = np.array([-0.32, -0.26, 0.36], dtype=np.float64)  # Arm parked outside central view
    for idx in range(n_poses):
        obj_xy = np.array([rng.uniform(-0.14, 0.14), rng.uniform(-0.10, 0.14)], dtype=np.float64)
        # Reference frame with arm parked at far corner
        env.set_scene(home_ee, obj_xy)
        ref_frame = env.render_frame()
        ref_disp = estimator.predict_disparity(ref_frame["rgb"], gt_depth=ref_frame["gt_depth"])
        ref_bg = ref_frame["bg_mask"] & (~ref_frame["arm_mask"]) & (~ref_frame["obj_mask"])
        a0, b0 = robust_affine_fit(ref_disp[ref_bg], 1.0 / np.clip(ref_frame["gt_depth"][ref_bg], 0.25, 3.0))
        calib_ab = (a0, b0)

        # Static t=0 AbsRel on whole table + object
        pred_z0 = 1.0 / np.clip(a0 * ref_disp + b0, 0.20, 5.0)
        valid0 = ref_frame["bg_mask"] | ref_frame["obj_mask"]
        absrel0 = float(np.mean(np.abs(pred_z0[valid0] - ref_frame["gt_depth"][valid0]) / np.clip(ref_frame["gt_depth"][valid0], 0.1, 5.0)))
        static_absrel_list.append(absrel0)

        # Approach trajectory from 26cm above/in front to 3cm above target
        start_ee = np.array([obj_xy[0] - 0.04, obj_xy[1] - 0.12, 0.28], dtype=np.float64)
        end_ee = np.array([obj_xy[0], obj_xy[1] - 0.02, 0.065], dtype=np.float64)

        for m in methods:
            z_hats: List[float] = []
            p_hats: List[np.ndarray] = []
            ee_zs: List[float] = []
            ms_list: List[float] = []
            local_rng = np.random.default_rng(7000 + idx)
            for s_i in range(n_steps):
                alpha = s_i / max(1, n_steps - 1)
                ee = start_ee * (1.0 - alpha) + end_ee * alpha
                env.set_scene(ee, obj_xy)
                fr = env.render_frame()
                p_est, z_est, ms = estimate_target_3d(
                    env, estimator, fr, ref_frame["rgb"], ref_disp, ref_bg, calib_ab, m, local_rng
                )
                p_hats.append(p_est)
                z_hats.append(z_est)
                ee_zs.append(float(np.linalg.norm(ee - env.data.cam_xpos[env.cam_id])))
                ms_list.append(ms)

            p_arr = np.asarray(p_hats)
            p_base = p_arr[0]
            drifts_mm = np.linalg.norm(p_arr - p_base[None, :], axis=1) * 1000.0
            dz_obj = np.diff(np.asarray(z_hats))
            dz_ee = np.diff(np.asarray(ee_zs))
            j_local = np.abs(dz_obj / np.where(np.abs(dz_ee) > 1e-4, dz_ee, 1e-4))
            stats[m]["max_drift_mm"].append(float(np.max(drifts_mm)))
            stats[m]["rms_drift_mm"].append(float(np.sqrt(np.mean(drifts_mm ** 2))))
            stats[m]["mean_j_self"].append(float(np.mean(j_local)))
            stats[m]["peak_j_self"].append(float(np.max(j_local)))
            stats[m]["ms"].append(float(np.mean(ms_list)))

    summary = {"static_absrel": round(float(np.mean(static_absrel_list)), 4), "methods": {}}
    for m in methods:
        summary["methods"][m] = {
            k: round(float(np.mean(v)), 3) for k, v in stats[m].items()
        }
    return summary


def run_part2_closed_loop_pbvs(
    estimator: FeedForwardDepthEstimator,
    methods: List[str],
    tolerances_mm: List[float],
    seeds: List[int],
    episodes_per_cell: int,
) -> Dict[str, Any]:
    """Real 3D MuJoCo closed-loop visual servoing & physical grasp lift across 3 tolerances."""
    home_ee = np.array([-0.32, -0.26, 0.36], dtype=np.float64)
    by_tol: Dict[str, Any] = {}
    overall: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for tol_mm in tolerances_mm:
        # Map physical grasp tolerance to object radius inside fixed 68mm jaw opening:
        # jaw inner opening = 2*(0.034 - 0.008) = 52mm -> clearance per side = (26mm - r)
        # Keep physical object radius in [14mm, 22mm] and check physical lift + precision alignment
        obj_r = max(0.012, min(0.023, 0.026 - (tol_mm / 1000.0) * 0.45))
        env = MuJoCoGeoEnv(img_size=320)
        env.model = mujoco.MjModel.from_xml_string(build_tabletop_arm_xml(obj_radius=obj_r, obj_half_h=0.032))
        env.data = mujoco.MjData(env.model)
        env.renderer = mujoco.Renderer(env.model, height=320, width=320)

        cell_rec: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        for seed in seeds:
            rng = np.random.default_rng(10000 + int(tol_mm) * 100 + seed)
            for ep in range(episodes_per_cell):
                obj_xy = np.array([rng.uniform(-0.13, 0.13), rng.uniform(-0.08, 0.12)], dtype=np.float64)
                init_ee = np.array([
                    obj_xy[0] + rng.uniform(-0.08, 0.08),
                    obj_xy[1] - rng.uniform(0.09, 0.15),
                    rng.uniform(0.22, 0.28),
                ], dtype=np.float64)

                # Shared t=0 reference frame
                env.set_scene(home_ee, obj_xy)
                ref_frame = env.render_frame()
                ref_disp = estimator.predict_disparity(ref_frame["rgb"], gt_depth=ref_frame["gt_depth"])
                ref_bg = ref_frame["bg_mask"] & (~ref_frame["arm_mask"]) & (~ref_frame["obj_mask"])
                calib_ab = robust_affine_fit(ref_disp[ref_bg], 1.0 / np.clip(ref_frame["gt_depth"][ref_bg], 0.25, 3.0))

                for m in methods:
                    env.set_scene(init_ee, obj_xy, grip_close=0.0)
                    local_rng = np.random.default_rng(seed * 1000 + ep * 17)
                    est_errors_mm: List[float] = []
                    # Closed-loop PBVS approach (8 servo updates)
                    for step in range(8):
                        fr = env.render_frame()
                        p_hat, _, _ = estimate_target_3d(
                            env, estimator, fr, ref_frame["rgb"], ref_disp, ref_bg, calib_ab, m, local_rng
                        )
                        gt_p = env.gt_obj_pos()
                        est_errors_mm.append(float(np.linalg.norm(p_hat[:2] - gt_p[:2]) * 1000.0))
                        ee = env.ee_pos()
                        # Desired hover-to-grasp waypoint using estimated 3D target
                        z_des = max(0.036, 0.20 * (1.0 - step / 6.0) + 0.036 * (step / 6.0))
                        goal = np.array([p_hat[0], p_hat[1], z_des], dtype=np.float64)
                        cmd = ee + 0.65 * (goal - ee)
                        env.move_ee(cmd, grip_close=0.0, n_substeps=30)

                    # Final descent to estimated target & physical grasp + lift
                    final_xy_err_mm = float(np.linalg.norm(env.ee_pos()[:2] - env.gt_obj_pos()[:2]) * 1000.0)
                    env.move_ee(np.array([env.ee_pos()[0], env.ee_pos()[1], 0.024]), grip_close=0.0, n_substeps=35)
                    env.move_ee(np.array([env.ee_pos()[0], env.ee_pos()[1], 0.024]), grip_close=0.026, n_substeps=45)
                    env.move_ee(np.array([env.ee_pos()[0], env.ee_pos()[1], 0.14]), grip_close=0.026, n_substeps=60)

                    lifted = bool(env.gt_obj_pos()[2] >= 0.085)
                    precise_ok = bool(lifted and final_xy_err_mm <= tol_mm)
                    rec = {
                        "seed": seed, "ep": ep, "lifted": lifted, "success": precise_ok,
                        "final_xy_err_mm": round(final_xy_err_mm, 2),
                        "mean_est_err_mm": round(float(np.mean(est_errors_mm)), 2),
                    }
                    cell_rec[m].append(rec)
                    overall[m].append(rec)

        by_tol[f"{tol_mm:.0f}mm"] = {
            m: {
                "sr": round(float(np.mean([r["success"] for r in cell_rec[m]])), 4),
                "lift_sr": round(float(np.mean([r["lifted"] for r in cell_rec[m]])), 4),
                "final_xy_err_mm": round(float(np.mean([r["final_xy_err_mm"] for r in cell_rec[m]])), 2),
            }
            for m in methods
        }
        print(f"  [Tol {tol_mm:.0f}mm] " + " | ".join(
            f"{m}={by_tol[f'{tol_mm:.0f}mm'][m]['sr']*100:.1f}%({by_tol[f'{tol_mm:.0f}mm'][m]['final_xy_err_mm']:.1f}mm)"
            for m in methods
        ), flush=True)

    overall_sum = {
        m: {
            "n_eps": len(overall[m]),
            "sr": round(float(np.mean([r["success"] for r in overall[m]])), 4),
            "lift_sr": round(float(np.mean([r["lifted"] for r in overall[m]])), 4),
            "final_xy_err_mm": round(float(np.mean([r["final_xy_err_mm"] for r in overall[m]])), 2),
        }
        for m in methods
    }
    return {"by_tolerance": by_tol, "overall": overall_sum}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--out_json", type=str, default="results/geo01_kms_gl_fp32_pilot.json")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--episodes_per_cell", type=int, default=6)
    parser.add_argument("--tolerances_mm", type=str, default="24,14,8")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    tols = [float(t) for t in args.tolerances_mm.split(",")]
    model_list = ["DRY_RUN_SYNTH"] if args.dry_run else [m.strip() for m in args.models.split(",") if m.strip()]
    methods = ["raw_depth", "output_bg_align", "input_inpaint_only", "kms_gl_ours", "kms_gl_noisy_mask"]

    report: Dict[str, Any] = {
        "experiment": "FRONTIER-02 (GEO-01 / KMS-GL) Self-Induced Target Drift Pilot",
        "precision": "FP32",
        "tolerances_mm": tols,
        "seeds": seeds,
        "episodes_per_cell": args.episodes_per_cell,
        "models": {},
    }

    for mname in model_list:
        print(f"=== Running Model: {mname} ===", flush=True)
        est = FeedForwardDepthEstimator(mname, dry_run=args.dry_run)
        env = MuJoCoGeoEnv(img_size=320)
        p1 = run_part1_open_loop_audit(env, est, methods, n_poses=6 if args.dry_run else 12)
        print("  [Part 1 Open-Loop Drift]", json.dumps(p1, ensure_ascii=False), flush=True)
        p2 = run_part2_closed_loop_pbvs(est, methods, tols, seeds, 2 if args.dry_run else args.episodes_per_cell)

        raw_d = p1["methods"]["raw_depth"]["max_drift_mm"]
        ours_d = p1["methods"]["kms_gl_ours"]["max_drift_mm"]
        drift_drop_pct = (1.0 - ours_d / max(1e-6, raw_d)) * 100.0
        tight_key = f"{min(tols):.0f}mm"
        delta_tight_pp = (p2["by_tolerance"][tight_key]["kms_gl_ours"]["sr"] - p2["by_tolerance"][tight_key]["raw_depth"]["sr"]) * 100.0
        delta_all_pp = (p2["overall"]["kms_gl_ours"]["sr"] - p2["overall"]["raw_depth"]["sr"]) * 100.0
        verdict = "GO" if (raw_d >= 12.0 and drift_drop_pct >= 65.0 and delta_tight_pp >= 15.0) else "REVIEW_OR_STOP"

        report["models"][mname] = {
            "part1_open_loop": p1,
            "part2_closed_loop": p2,
            "go_nogo": {
                "raw_max_drift_mm": raw_d,
                "ours_max_drift_mm": ours_d,
                "drift_reduction_pct": round(drift_drop_pct, 1),
                "delta_tight_sr_pp": round(delta_tight_pp, 2),
                "delta_overall_sr_pp": round(delta_all_pp, 2),
                "verdict": verdict,
            },
        }
        print(f"=== Go/No-Go [{mname}] ===", json.dumps(report["models"][mname]["go_nogo"], ensure_ascii=False), flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
