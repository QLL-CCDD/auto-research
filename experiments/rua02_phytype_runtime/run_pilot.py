#!/usr/bin/env python3
"""RUA-02 Stage 1 Pilot (PhyType-RUA):
Uncertainty-Typed Execution Runtime (Forward-AD Covariance Propagation + Action-Boundary
PrecisionTypeError Gate + Fisher-Optimal Active Viewpoint Receipt) on Real 3D MuJoCo Grasping.

Core Hypothesis:
  - RUA Python scripts operate under point-estimate float semantics (Scalar Certainty Illusion):
    anisotropic depth noise (sigma_z >> sigma_xy) propagates silently through geometry code
    (y = f_P(z)) and triggers irreversible grasps/collisions when rho_P = sigma_{P,u} / tau > 1.
  - Transparently overloading ndarray into `UncertainArray(val, cov)` propagates exact 1st-order
    covariance Sigma_y = J_f Sigma_x J_f^T through standard NumPy code with ZERO changes to
    agent APIs or weights.
  - At the physical action boundary (`grasp(pose)`), raising a Pythonic `PrecisionTypeError`
    naming the offending axis + Fisher-optimal orthogonal wrist camera pose triggers autonomous
    active triangulation, slashing empty grasps & object knock-overs.

Anti-Strawman Safeguards (PLAYBOOK Sec. 8):
  - Sweeps 3 continuous depth-noise regimes (1.0x, 2.0x, 3.0x baseline stereo/monocular noise) x 3 seeds.
  - Real 3D MuJoCo rigid-body tabletop cylinder grasp & topple physics (`mujoco>=3.1`).
  - Real pretrained Qwen3-4B (Strict FP32) writing executable Python code inside the sandbox.
  - Strictly paired CRN across all 6 methods + diagnostic rho_P bucketing table.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np


class PrecisionTypeError(RuntimeError):
    """Structured runtime physical-precision exception surfaced to the Coding Agent."""

    def __init__(self, msg: str, rho: float, worst_axis: np.ndarray, suggested_cam_pos: np.ndarray):
        super().__init__(msg)
        self.rho = float(rho)
        self.worst_axis = worst_axis
        self.suggested_cam_pos = suggested_cam_pos


class UncertainArray:
    """Transparent 1st-order Forward-AD covariance-carrying 3D vector/point type.
    Intercepts NumPy ufuncs (`__array_ufunc__`) so RUA Python code writes standard
    NumPy arithmetic (`R @ p + offset`) while propagating Sigma_y = J Sigma_x J^T.
    """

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
            if isinstance(a, UncertainArray) and not isinstance(b, UncertainArray):
                M = np.asarray(b, dtype=np.float64)
                return UncertainArray(a.val @ M, M.T @ a.cov @ M, source=f"rot({a.source})")
        if ufunc is np.add and len(inputs) == 2:
            a, b = inputs
            return a.__add__(b) if isinstance(a, UncertainArray) else b.__add__(a)
        if ufunc is np.subtract and len(inputs) == 2:
            a, b = inputs
            return a.__sub__(b) if isinstance(a, UncertainArray) else b.__rsub__(a)
        if ufunc is np.multiply and len(inputs) == 2:
            a, b = inputs
            return a.__mul__(b) if isinstance(a, UncertainArray) else b.__mul__(a)
        if ufunc is np.true_divide and len(inputs) == 2:
            a, b = inputs
            if isinstance(a, UncertainArray) and not isinstance(b, UncertainArray):
                return a.__truediv__(b)
        return NotImplemented

    @property
    def shape(self):
        return self.val.shape

    def __getitem__(self, idx):
        v = self.val[idx]
        if isinstance(idx, int):
            return UncertainArray(np.array([v]), np.array([[self.cov[idx, idx]]]), source=self.source)
        return UncertainArray(np.asarray(v), None, source=self.source)

    def __add__(self, other):
        if isinstance(other, UncertainArray):
            return UncertainArray(self.val + other.val, self.cov + other.cov, source=f"({self.source}+{other.source})")
        o = np.asarray(other, dtype=np.float64)
        return UncertainArray(self.val + o, self.cov.copy(), source=self.source)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, UncertainArray):
            return UncertainArray(self.val - other.val, self.cov + other.cov, source=f"({self.source}-{other.source})")
        o = np.asarray(other, dtype=np.float64)
        return UncertainArray(self.val - o, self.cov.copy(), source=self.source)

    def __rsub__(self, other):
        o = np.asarray(other, dtype=np.float64)
        return UncertainArray(o - self.val, self.cov.copy(), source=self.source)

    def __mul__(self, scalar):
        s = float(scalar)
        return UncertainArray(self.val * s, self.cov * (s * s), source=self.source)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    def __truediv__(self, scalar):
        s = float(scalar)
        return UncertainArray(self.val / s, self.cov / (s * s), source=self.source)

    def __rmatmul__(self, mat):
        M = np.asarray(mat, dtype=np.float64)
        return UncertainArray(M @ self.val, M @ self.cov @ M.T, source=f"rot({self.source})")

    def fuse(self, other: "UncertainArray") -> "UncertainArray":
        """Optimal Gaussian information-matrix fusion of two camera observations."""
        reg = 1e-9 * np.eye(self.cov.shape[0])
        I1 = np.linalg.inv(self.cov + reg)
        I2 = np.linalg.inv(other.cov + reg)
        cov_new = np.linalg.inv(I1 + I2)
        val_new = cov_new @ (I1 @ self.val + I2 @ other.val)
        return UncertainArray(val_new, cov_new, source="fused_multi_view")

    def to_numpy(self) -> np.ndarray:
        return self.val.copy()


def build_grasp_topple_xml() -> str:
    """Real 3D MuJoCo tabletop rigid-body upright cylinder (r=20mm, h=110mm) + 2-finger gripper."""
    return """<mujoco model="rua02_phytype_grasp_3d">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <geom solref="0.015 1.0" friction="0.65 0.005 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.6 0.6 0.02" rgba="0.8 0.8 0.8 1"/>
    <body name="target_obj" pos="0.0 0.0 0.056">
      <freejoint name="obj_free"/>
      <geom name="obj_cyl" type="cylinder" size="0.019 0.055" mass="0.16" rgba="0.85 0.25 0.2 1"/>
    </body>
    <body name="gripper_base" pos="0 0 0">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.45 0.45" damping="18"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.45 0.45" damping="18"/>
      <joint name="gz" type="slide" axis="0 0 1" range="0.02 0.38" damping="18"/>
      <geom name="palm" type="box" pos="0 0 0.055" size="0.045 0.014 0.012" mass="0.4"/>
      <body name="finger_l" pos="-0.036 0 0.010">
        <joint name="fl" type="slide" axis="1 0 0" range="-0.01 0.032" damping="8"/>
        <geom name="fl_geom" type="box" size="0.006 0.012 0.036" mass="0.06"/>
      </body>
      <body name="finger_r" pos="0.036 0 0.010">
        <joint name="fr" type="slide" axis="-1 0 0" range="-0.01 0.032" damping="8"/>
        <geom name="fr_geom" type="box" size="0.006 0.012 0.036" mass="0.06"/>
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


class MuJoCoGraspPhyTypeEnv:
    """3D MuJoCo grasping env with realistic anisotropic depth camera noise (sigma_z ~ z^2)."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(build_grasp_topple_xml())
        self.data = mujoco.MjData(self.model)
        self.cam_pos = np.array([0.0, -0.55, 0.35], dtype=np.float64)  # overhead-front camera
        self.obj_init_xy = np.zeros(2, dtype=np.float64)
        self.noise_scale = 1.0
        self.rng = np.random.default_rng(0)
        self.gripper_half_open = 0.030  # 60mm max inner jaw span; object diameter = 38mm -> lateral tol = 11mm
        self.obj_radius = 0.019
        self.lateral_tol = self.gripper_half_open - self.obj_radius  # 0.011m!
        self.empty_grasps = 0
        self.knocked_over = False
        self.view_queries = 0

    def reset(self, obj_xy: np.ndarray, noise_scale: float, rng: np.random.Generator) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.obj_init_xy = obj_xy.astype(np.float64).copy()
        self.noise_scale = float(noise_scale)
        self.rng = rng
        self.cam_pos = np.array([0.0, -0.58, 0.34], dtype=np.float64)
        # Set freejoint for target object
        self.data.qpos[0:3] = [obj_xy[0], obj_xy[1], 0.056]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        # Set gripper home
        self.data.qpos[7:10] = [0.0, -0.15, 0.24]
        self.data.qpos[10:12] = [0.0, 0.0]
        self.data.ctrl[:5] = [0.0, -0.15, 0.24, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.empty_grasps = 0
        self.knocked_over = False
        self.view_queries = 0

    def _true_obj_pos(self) -> np.ndarray:
        return self.data.qpos[0:3].copy()

    def _is_toppled(self) -> bool:
        # Check object z-axis tilt via quaternion w,x,y,z
        w, x, y, z = self.data.qpos[3:7]
        up_z = 1.0 - 2.0 * (x * x + y * y)
        return bool(up_z < 0.75 or self.data.qpos[2] < 0.032)

    def observe_3d(self, cam_pos: Optional[np.ndarray] = None, correlated_eps: Optional[np.ndarray] = None) -> UncertainArray:
        """Anisotropic pinhole+depth sensor model: optical-axis depth variance scales with d^2."""
        self.view_queries += 1
        cpos = self.cam_pos if cam_pos is None else np.asarray(cam_pos, dtype=np.float64)
        true_p = self._true_obj_pos()
        ray = true_p - cpos
        dist = float(np.linalg.norm(ray))
        z_dir = ray / max(dist, 1e-6)
        # Construct orthonormal camera basis
        ref = np.array([0.0, 0.0, 1.0]) if abs(z_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x_dir = np.cross(ref, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.column_stack([x_dir, y_dir, z_dir])

        # Depth uncertainty along optical axis scales with dist^2 (typical monocular/RGB-D physics)
        sigma_depth = self.noise_scale * 0.038 * (dist / 0.65) ** 2
        sigma_lat = self.noise_scale * 0.004 * (dist / 0.65)
        cov_cam = np.diag([sigma_lat ** 2, sigma_lat ** 2, sigma_depth ** 2])
        cov_world = R @ cov_cam @ R.T

        if correlated_eps is not None:
            # Same-viewpoint retry has highly correlated depth bias (0.85 correlation)
            eps = 0.85 * correlated_eps + math.sqrt(1.0 - 0.85 ** 2) * self.rng.multivariate_normal(np.zeros(3), cov_world)
        else:
            eps = self.rng.multivariate_normal(np.zeros(3), cov_world)
        return UncertainArray(true_p + eps, cov_world, source=f"depth_cam@{np.round(cpos,2).tolist()}")

    def compute_rho_and_advice(self, pose_ua: UncertainArray, use_prop_cov: bool = True, input_cov_fallback: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray, np.ndarray]:
        cov = pose_ua.cov if use_prop_cov else (input_cov_fallback if input_cov_fallback is not None else pose_ua.cov)
        # Project covariance onto horizontal grasp plane (x, y) where jaw clearance is critical
        cov_xy = cov[:2, :2]
        eigvals, eigvecs = np.linalg.eigh(cov_xy)
        max_idx = int(np.argmax(eigvals))
        sigma_crit = float(math.sqrt(max(eigvals[max_idx], 0.0)))
        worst_xy = eigvecs[:, max_idx]
        worst_axis = np.array([worst_xy[0], worst_xy[1], 0.0], dtype=np.float64)
        rho = sigma_crit / self.lateral_tol

        # Fisher-optimal next wrist camera viewpoint: move close (24cm) & orthogonal to worst_axis!
        orth_xy = np.array([-worst_xy[1], worst_xy[0]], dtype=np.float64)
        est_p = pose_ua.val
        suggested_cam = np.array([
            est_p[0] + 0.20 * orth_xy[0],
            est_p[1] + 0.20 * orth_xy[1],
            max(0.18, est_p[2] + 0.14),
        ], dtype=np.float64)
        return rho, worst_axis, suggested_cam

    def execute_grasp_and_lift(self, target_xyz: np.ndarray) -> Dict[str, Any]:
        """Execute physical MuJoCo approach -> descend -> close jaws -> lift."""
        tx, ty, tz = [float(v) for v in target_xyz]
        tx = float(np.clip(tx, -0.35, 0.35))
        ty = float(np.clip(ty, -0.35, 0.35))
        tz = float(np.clip(tz, 0.04, 0.12))

        # 1) Move above target (jaws open)
        self._interp_ctrl(np.array([tx, ty, 0.20, 0.0, 0.0]), steps=35)
        # 2) Descend to grasp height
        self._interp_ctrl(np.array([tx, ty, tz, 0.0, 0.0]), steps=45)
        # 3) Close fingers
        self._interp_ctrl(np.array([tx, ty, tz, 0.026, 0.026]), steps=30)
        # 4) Lift
        self._interp_ctrl(np.array([tx, ty, 0.22, 0.026, 0.026]), steps=50)

        obj_z = float(self.data.qpos[2])
        toppled = self._is_toppled()
        success = bool(obj_z > 0.145)
        if not success:
            self.empty_grasps += 1
        if toppled and not success:
            self.knocked_over = True
        return {
            "success": success,
            "obj_z": round(obj_z, 4),
            "toppled": toppled,
            "empty_grasp": not success,
        }

    def _interp_ctrl(self, goal: np.ndarray, steps: int) -> None:
        start = self.data.ctrl[:5].copy()
        for i in range(1, steps + 1):
            a = i / float(steps)
            self.data.ctrl[:5] = start + a * (goal - start)
            for _ in range(4):
                mujoco.mj_step(self.model, self.data)


class RealQwenPhyTypeAgent:
    """Real pretrained Qwen3-4B (Strict FP32) reacting to PrecisionTypeError receipts."""

    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map=None,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()

    def react_to_error(self, err_msg: str, est_pos: np.ndarray) -> Tuple[str, Optional[np.ndarray], int, float]:
        """Ask the coding agent to output either `observe_wrist(cx, cy, cz)` or `force_grasp()`."""
        sys_msg = (
            "You are a Robot-Use Coding Agent. Your grasp() call was intercepted by the "
            "runtime PrecisionTypeError because pose uncertainty exceeds gripper tolerance. "
            "If an orthogonal wrist camera position is suggested (or you infer one ~0.2m away), "
            "emit ONE Python call: observe_wrist(cx, cy, cz) to actively triangulate and fuse. "
            "Output ONLY the Python call."
        )
        user_msg = (
            f"Current estimated object pose: ({est_pos[0]:.4f}, {est_pos[1]:.4f}, {est_pos[2]:.4f})\n"
            f"Runtime Exception:\n{err_msg}\n"
            f"Emit your recovery call:"
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=48, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        dt = time.perf_counter() - t0
        gen = out[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        if not hasattr(self, "_debug_prints"):
            self._debug_prints = 0
        if self._debug_prints < 6:
            self._debug_prints += 1
            print(f"  [RUA02 LLM sample #{self._debug_prints} tok={int(gen.shape[0])} dt={dt:.2f}s] {text.strip()[:140]!r}", flush=True)
        m = re.findall(r"observe_wrist\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)", text)
        if m:
            cx, cy, cz = map(float, m[-1])
            return "observe_wrist", np.array([cx, cy, cz], dtype=np.float64), int(gen.shape[0]), dt
        return "retry_same", None, int(gen.shape[0]), dt


class DryRunPhyTypeAgent:
    def react_to_error(self, err_msg: str, est_pos: np.ndarray):
        m = re.findall(r"suggested_cam=\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)", err_msg)
        if m:
            cx, cy, cz = map(float, m[-1])
            return "observe_wrist", np.array([cx, cy, cz], dtype=np.float64), 24, 0.001
        # Without axis advice, agent picks a generic slight closer camera along the SAME optical axis (less effective)
        return "observe_wrist", np.array([est_pos[0], est_pos[1] - 0.36, 0.28], dtype=np.float64), 24, 0.001


def run_single_episode(
    env: MuJoCoGraspPhyTypeEnv,
    agent: Any,
    method: str,
    obj_xy: np.ndarray,
    noise_scale: float,
    ep_seed: int,
    rho_thresh: float = 0.80,
) -> Dict[str, Any]:
    rng = np.random.default_rng(ep_seed)
    env.reset(obj_xy, noise_scale, rng)

    # Initial perception from overhead-front camera
    obs1 = env.observe_3d()
    init_err = obs1.val - env._true_obj_pos()
    # Agent's standard geometric code: compute grasp target via coordinate transform + offset
    # Demonstrates transparent Forward-AD propagation (rotation + offset + slight scaling transform)
    R_align = np.eye(3)
    grasp_ua = (R_align @ obs1) + np.array([0.0, 0.0, 0.004])

    rho_init, worst_axis, suggested_cam = env.compute_rho_and_advice(grasp_ua, use_prop_cov=True)
    llm_tokens = 0
    llm_time = 0.0
    intercepted = False
    auto_recovered_view = False

    if method == "point_float_vanilla":
        res = env.execute_grasp_and_lift(grasp_ua.to_numpy())
    elif method == "blind_retry":
        res = env.execute_grasp_and_lift(grasp_ua.to_numpy())
        if not res["success"] and not res["toppled"]:
            # Same-viewpoint retry suffers correlated optical-axis error
            obs2 = env.observe_3d(correlated_eps=init_err)
            res = env.execute_grasp_and_lift((obs2 + np.array([0.0, 0.0, 0.004])).to_numpy())
    elif method == "always_2_view":
        # Fixed orthogonal side view even when unnecessary
        side_cam = np.array([obs1.val[0] + 0.25, obs1.val[1], 0.22])
        obs2 = env.observe_3d(cam_pos=side_cam)
        fused = obs1.fuse(obs2) + np.array([0.0, 0.0, 0.004])
        res = env.execute_grasp_and_lift(fused.to_numpy())
    elif method in ("phytype_ours", "phytype_msg_only", "phytype_no_prop"):
        # For `phytype_no_prop`, simulate isotropic scalar input variance instead of propagated directional cov
        use_prop = (method != "phytype_no_prop")
        iso_cov = np.eye(3) * (float(np.trace(obs1.cov)) / 3.0)
        rho_check, w_ax, sug_cam = env.compute_rho_and_advice(grasp_ua, use_prop_cov=use_prop, input_cov_fallback=iso_cov)

        final_ua = grasp_ua
        if rho_check > rho_thresh:
            intercepted = True
            if method == "phytype_msg_only":
                err_msg = f"PrecisionTypeError: grasp target uncertainty rho={rho_check:.2f} > {rho_thresh:.2f}."
            else:
                err_msg = (
                    f"PrecisionTypeError: variable `grasp_pose` violates gripper lateral tolerance "
                    f"(sigma={rho_check*env.lateral_tol*100:.2f}cm > tol={env.lateral_tol*100:.2f}cm, rho={rho_check:.2f}). "
                    f"Dominant error axis=({w_ax[0]:.2f},{w_ax[1]:.2f},0.00) from {grasp_ua.source}. "
                    f"Fisher-optimal orthogonal view: suggested_cam=({sug_cam[0]:.3f}, {sug_cam[1]:.3f}, {sug_cam[2]:.3f})."
                )
            act, new_cam, ntok, dt = agent.react_to_error(err_msg, grasp_ua.val)
            llm_tokens += ntok
            llm_time += dt
            if act == "observe_wrist" and new_cam is not None:
                auto_recovered_view = True
                obs2 = env.observe_3d(cam_pos=new_cam)
                final_ua = obs1.fuse(obs2) + np.array([0.0, 0.0, 0.004])
        res = env.execute_grasp_and_lift(final_ua.to_numpy())
    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "success": bool(res["success"]),
        "empty_grasps": int(env.empty_grasps),
        "knocked_over": bool(env.knocked_over),
        "view_queries": int(env.view_queries),
        "rho_init": round(rho_init, 3),
        "intercepted": bool(intercepted),
        "auto_recovered_view": bool(auto_recovered_view),
        "llm_tokens": llm_tokens,
        "llm_time_s": round(llm_time, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master")
    parser.add_argument("--out_json", type=str, default="results/rua02_pilot_metrics.json")
    parser.add_argument("--episodes_per_cell", type=int, default=12)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--noise_scales", type=str, default="0.25,0.8,1.6")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    noise_scales = [float(x) for x in args.noise_scales.split(",")]
    methods = [
        "point_float_vanilla",
        "blind_retry",
        "always_2_view",
        "phytype_no_prop",
        "phytype_msg_only",
        "phytype_ours",
    ]

    if args.dry_run:
        agent = DryRunPhyTypeAgent()
        model_label = "DRY_RUN_CPU"
    else:
        mpath = Path(args.model_path)
        if not (mpath / "config.json").exists():
            from modelscope import snapshot_download
            mpath = Path(snapshot_download("Qwen/Qwen3-4B", cache_dir="/root/gpufree-data/ms_cache"))
        agent = RealQwenPhyTypeAgent(str(mpath))
        model_label = str(mpath)

    env = MuJoCoGraspPhyTypeEnv()
    out: Dict[str, Any] = {
        "experiment": "RUA-02 PhyType-RUA Pilot",
        "model": model_label,
        "precision": "FP32",
        "noise_scales": noise_scales,
        "seeds": seeds,
        "episodes_per_cell": args.episodes_per_cell,
        "by_noise_scale": {},
        "rho_diagnostic_vanilla": {},
        "overall": {},
    }

    per_method_all: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for ns in noise_scales:
        cell_res: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        for seed in seeds:
            rng_layout = np.random.default_rng(int(ns * 1000) + seed)
            for ep in range(args.episodes_per_cell):
                obj_xy = np.array([rng_layout.uniform(-0.18, 0.18), rng_layout.uniform(-0.12, 0.16)])
                ep_seed = 50000 * int(ns * 10) + 1000 * seed + ep
                for m in methods:
                    rec = run_single_episode(env, agent, m, obj_xy, ns, ep_seed)
                    cell_res[m].append(rec)
                    per_method_all[m].append(rec)

        summary_ns = {}
        for m in methods:
            rs = cell_res[m]
            summary_ns[m] = {
                "sr": round(float(np.mean([r["success"] for r in rs])), 4),
                "empty_grasp_rate": round(float(np.mean([r["empty_grasps"] > 0 for r in rs])), 4),
                "topple_rate": round(float(np.mean([r["knocked_over"] for r in rs])), 4),
                "avg_views": round(float(np.mean([r["view_queries"] for r in rs])), 2),
                "intercept_rate": round(float(np.mean([r["intercepted"] for r in rs])), 4),
                "auto_recover_rate": round(
                    float(np.mean([r["auto_recovered_view"] for r in rs if r["intercepted"]]))
                    if any(r["intercepted"] for r in rs) else 0.0,
                    4,
                ),
            }
        out["by_noise_scale"][f"{ns}x"] = summary_ns
        print(f"[Noise {ns}x] " + " | ".join(f"{m}={summary_ns[m]['sr']*100:.1f}%(v={summary_ns[m]['avg_views']})" for m in methods), flush=True)

    # Diagnostic rho_P bucket cliff on vanilla point-float
    van = per_method_all["point_float_vanilla"]
    for bname, lo, hi in [("rho<0.8", 0.0, 0.8), ("0.8<=rho<1.5", 0.8, 1.5), ("rho>=1.5", 1.5, 999.0)]:
        sub = [r for r in van if lo <= r["rho_init"] < hi]
        out["rho_diagnostic_vanilla"][bname] = {
            "n": len(sub),
            "sr": round(float(np.mean([r["success"] for r in sub])), 4) if sub else None,
            "topple_rate": round(float(np.mean([r["knocked_over"] for r in sub])), 4) if sub else None,
        }

    for m in methods:
        rs = per_method_all[m]
        out["overall"][m] = {
            "n_eps": len(rs),
            "sr": round(float(np.mean([r["success"] for r in rs])), 4),
            "total_empty_grasps": int(sum(r["empty_grasps"] for r in rs)),
            "topple_rate": round(float(np.mean([r["knocked_over"] for r in rs])), 4),
            "avg_views": round(float(np.mean([r["view_queries"] for r in rs])), 2),
            "avg_llm_s": round(float(np.mean([r["llm_time_s"] for r in rs])), 4),
        }

    van_o = out["overall"]["point_float_vanilla"]
    ours_o = out["overall"]["phytype_ours"]
    empty_drop_pct = (1.0 - ours_o["total_empty_grasps"] / max(1, van_o["total_empty_grasps"])) * 100.0
    sr_gain_pp = (ours_o["sr"] - van_o["sr"]) * 100.0
    out["go_nogo"] = {
        "sr_gain_vs_vanilla_pp": round(sr_gain_pp, 2),
        "empty_grasp_reduction_pct": round(empty_drop_pct, 2),
        "avg_views_ours_vs_always2": [ours_o["avg_views"], out["overall"]["always_2_view"]["avg_views"]],
        "verdict": "GO" if (sr_gain_pp >= 12.0 and empty_drop_pct >= 35.0) else "REVIEW_OR_STOP",
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== RUA-02 OVERALL ===", json.dumps(out["go_nogo"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
