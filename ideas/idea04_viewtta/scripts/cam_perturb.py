"""Controlled MuJoCo camera extrinsic perturbation utilities for LIBERO-Plus style viewpoint shift."""

from __future__ import annotations

import dataclasses
import math
from typing import Dict

import numpy as np


def rotmat_to_mujoco_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to MuJoCo quaternion [w, x, y, z]."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(1e-12, float(np.linalg.norm(q)))
    if q[0] < 0.0:
        q = -q
    return q


def look_at_quat(cam_pos: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """Compute MuJoCo camera quaternion [w, x, y, z] looking from cam_pos toward target."""
    forward = target - cam_pos
    forward = forward / max(1e-9, float(np.linalg.norm(forward)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        right = right / rn
    up = np.cross(right, forward)
    up = up / max(1e-9, float(np.linalg.norm(up)))

    if abs(roll_deg) > 1e-6:
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        right_r = c * right + s * up
        up_r = -s * right + c * up
        right, up = right_r, up_r

    z_cam = -forward
    R = np.column_stack([right, up, z_cam])
    return rotmat_to_mujoco_quat(R)


@dataclasses.dataclass(frozen=True)
class CameraShiftSpec:
    name: str
    yaw_deg: float = 0.0       # Orbit azimuth around workspace pivot (deg)
    pitch_deg: float = 0.0     # Orbit elevation change (deg, + = higher/steeper)
    roll_deg: float = 0.0      # In-plane camera roll (deg)
    radial_m: float = 0.0      # Distance change from pivot (m, + = farther)
    dx_m: float = 0.0          # Additional world X translation (m)
    dy_m: float = 0.0          # Additional world Y translation (m)
    dz_m: float = 0.0          # Additional world Z translation (m)
    aim_shift_xy: tuple[float, float] = (0.0, 0.0)  # Optional shift of look-at point (m)


PRESETS: Dict[str, CameraShiftSpec] = {
    "clean": CameraShiftSpec("clean", yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, radial_m=0.0),
    # Mild: +/-10 deg yaw, +4 deg pitch, ~5cm shift
    "mild": CameraShiftSpec("mild", yaw_deg=10.0, pitch_deg=4.0, roll_deg=0.0, radial_m=0.04, dy_m=0.03),
    "mild_neg": CameraShiftSpec("mild_neg", yaw_deg=-10.0, pitch_deg=-4.0, roll_deg=0.0, radial_m=-0.04, dy_m=-0.03),
    # Moderate: +/-20 deg yaw, +7 deg pitch, ~10cm shift
    "moderate": CameraShiftSpec("moderate", yaw_deg=20.0, pitch_deg=7.0, roll_deg=3.0, radial_m=0.08, dy_m=0.06),
    "moderate_neg": CameraShiftSpec("moderate_neg", yaw_deg=-20.0, pitch_deg=-6.0, roll_deg=-3.0, radial_m=-0.08, dy_m=-0.06),
    # Severe: +/-30 deg yaw, +10 deg pitch, ~15cm shift (LIBERO-Plus collapse regime)
    "severe": CameraShiftSpec("severe", yaw_deg=30.0, pitch_deg=10.0, roll_deg=5.0, radial_m=0.12, dy_m=0.09),
    "severe_neg": CameraShiftSpec("severe_neg", yaw_deg=-30.0, pitch_deg=-8.0, roll_deg=-5.0, radial_m=-0.10, dy_m=-0.09),
    # Pure extreme yaw/orbit without roll for clean ablation
    "yaw20": CameraShiftSpec("yaw20", yaw_deg=20.0, pitch_deg=0.0, roll_deg=0.0, radial_m=0.0),
    "yaw30": CameraShiftSpec("yaw30", yaw_deg=30.0, pitch_deg=0.0, roll_deg=0.0, radial_m=0.0),
    "yaw40": CameraShiftSpec("yaw40", yaw_deg=40.0, pitch_deg=5.0, roll_deg=0.0, radial_m=0.05),
    # Pure translation (camera mounted 15cm off)
    "shift15": CameraShiftSpec("shift15", yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, dx_m=0.0, dy_m=0.15, dz_m=0.05),
}


def apply_camera_shift(
    env,
    spec: CameraShiftSpec,
    cam_name: str = "agentview",
    orig_pos: np.ndarray | None = None,
    orig_quat: np.ndarray | None = None,
    orig_look_dir: np.ndarray | None = None,
    pivot_z: float = 0.92,
) -> tuple[np.ndarray, np.ndarray]:
    """Modify MuJoCo model.cam_pos and model.cam_quat for `cam_name` relative to its original pose."""
    sim = env.sim
    model = sim.model
    cid = model.camera_name2id(cam_name)

    if orig_pos is None:
        orig_pos = model.cam_pos[cid].copy()
    if orig_quat is None:
        orig_quat = model.cam_quat[cid].copy()
    if orig_look_dir is None:
        xmat = sim.data.cam_xmat[cid].reshape(3, 3)
        orig_look_dir = (-xmat[:, 2]).copy()

    if spec.name == "clean" or (
        abs(spec.yaw_deg) < 1e-6
        and abs(spec.pitch_deg) < 1e-6
        and abs(spec.roll_deg) < 1e-6
        and abs(spec.radial_m) < 1e-6
        and abs(spec.dx_m) < 1e-6
        and abs(spec.dy_m) < 1e-6
        and abs(spec.dz_m) < 1e-6
        and abs(spec.aim_shift_xy[0]) < 1e-6
        and abs(spec.aim_shift_xy[1]) < 1e-6
    ):
        model.cam_pos[cid] = orig_pos
        model.cam_quat[cid] = orig_quat
        sim.forward()
        return orig_pos.copy(), orig_quat.copy()

    # Compute workspace pivot along original camera optical axis at height pivot_z.
    # For floor-level scenes (e.g. libero_object where orig_pos[2] ~ 0.65m < 0.92m),
    # fall back to the actual workspace height (~0.65m below camera, clamped >= 0.02m)
    # so t_hit stays strictly positive while tabletop scenes (orig_pos[2] ~ 1.61m) keep exact 0.92m.
    eff_pivot_z = float(pivot_z)
    if float(orig_pos[2]) <= eff_pivot_z + 0.15:
        eff_pivot_z = max(0.02, float(orig_pos[2]) - 0.63)
    t_hit = (eff_pivot_z - float(orig_pos[2])) / min(-1e-3, float(orig_look_dir[2]))
    pivot = orig_pos + t_hit * orig_look_dir

    # Spherical coordinates of orig_pos around pivot
    v = orig_pos - pivot
    r0 = float(np.linalg.norm(v))
    horiz0 = math.hypot(float(v[0]), float(v[1]))
    az0 = math.atan2(float(v[1]), float(v[0]))
    el0 = math.atan2(float(v[2]), max(1e-9, horiz0))

    r1 = max(0.45, r0 + spec.radial_m)
    az1 = az0 + math.radians(spec.yaw_deg)
    el1 = max(math.radians(12.0), min(math.radians(78.0), el0 + math.radians(spec.pitch_deg)))

    horiz1 = r1 * math.cos(el1)
    new_pos = pivot + np.array(
        [
            horiz1 * math.cos(az1) + spec.dx_m,
            horiz1 * math.sin(az1) + spec.dy_m,
            r1 * math.sin(el1) + spec.dz_m,
        ],
        dtype=np.float64,
    )

    look_target = pivot + np.array([spec.aim_shift_xy[0], spec.aim_shift_xy[1], 0.0], dtype=np.float64)
    new_quat = look_at_quat(new_pos, look_target, roll_deg=spec.roll_deg)

    model.cam_pos[cid] = new_pos
    model.cam_quat[cid] = new_quat
    sim.forward()
    return new_pos, new_quat
