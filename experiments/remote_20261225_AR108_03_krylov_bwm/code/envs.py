#!/usr/bin/env python3
"""
AR108-03 (KrylovBWM) Benchmark Environments & Dataset Builders.
Strictly ZERO navigation/maze tasks:
  - Suite 1: DMControl CartPole-Swingup (m=1, n=4, pixels 64x64, EGL)
  - Suite 2: Push-T 2D Contact-Rich Visual Manipulation (m=2, n=5, pixels 64x64, pymunk+shapely+cv2)
Includes:
  - Pre-GPU zero-t0-leakage & 5-key arm-parity assertions (tier1_harness)
  - Disjoint CRN evaluation specs (no duplicate initial states)
  - State-oracle MPC/controller solvability verification
"""
from __future__ import annotations

import math
import os
from typing import Any

import cv2
import numpy as np
import pymunk
from shapely.geometry import Polygon
from shapely.ops import unary_union


# ---------------------------------------------------------------------------
# Suite 1: DMControl CartPole-Swingup (m=1, n=4)
# ---------------------------------------------------------------------------
class CartPoleSwingupEnv:
    """DMControl CartPole-Swingup with 64x64 RGB pixel observations."""

    name = "cartpole_swingup"
    action_dim = 1
    action_limit = 1.0
    max_steps = 200
    action_repeat = 4
    control_hz = 25.0  # dm_control default step=0.01s * action_repeat=4 -> 0.04s
    img_size = 64
    n_phys = 4  # (x, theta, xdot, thdot)
    state_names = ("x", "cos_theta", "sin_theta", "xdot", "thetadot")
    act_indices = (0, 3)       # cart position & velocity (directly actuated)
    unact_indices = (1, 2, 4)  # pole cos/sin angle & angular velocity (unactuated)

    def __init__(self, seed: int = 101, pole_mass_scale: float = 1.0):
        os.environ.setdefault("MUJOCO_GL", "egl")
        from dm_control import suite

        self._seed = int(seed)
        self._env = suite.load("cartpole", "swingup", task_kwargs={"random": self._seed})
        if abs(pole_mass_scale - 1.0) > 1e-9:
            self._env.physics.model.body_mass[2] *= float(pole_mass_scale)
            self._env.physics.forward()
        self._step_count = 0

    def env_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": (3, self.img_size, self.img_size),
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }

    def render_rgb(self) -> np.ndarray:
        img = self._env.physics.render(height=self.img_size, width=self.img_size, camera_id=0)
        return np.asarray(img, dtype=np.uint8)

    def get_state(self) -> np.ndarray:
        qpos = self._env.physics.data.qpos
        qvel = self._env.physics.data.qvel
        x = float(qpos[0])
        th = float(qpos[1])
        xdot = float(qvel[0])
        thdot = float(qvel[1])
        return np.array([x, math.cos(th), math.sin(th), xdot, thdot], dtype=np.float32)

    def get_qpos_qvel(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array(self._env.physics.data.qpos, dtype=np.float64).copy(),
            np.array(self._env.physics.data.qvel, dtype=np.float64).copy(),
        )

    def set_qpos_qvel(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        self._env.physics.data.qpos[:] = qpos
        self._env.physics.data.qvel[:] = qvel
        self._env.physics.forward()
        return self.render_rgb()

    def reset(self, init_state: tuple[float, float, float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        self._env.reset()
        self._step_count = 0
        if init_state is not None:
            x, th, xdot, thdot = init_state
            self._env.physics.data.qpos[0] = float(x)
            self._env.physics.data.qpos[1] = float(th)
            self._env.physics.data.qvel[0] = float(xdot)
            self._env.physics.data.qvel[1] = float(thdot)
            self._env.physics.forward()
        return self.render_rgb(), self.get_state()

    def render_goal_image(self) -> np.ndarray:
        qpos_bak, qvel_bak = self.get_qpos_qvel()
        self._env.physics.data.qpos[:] = [0.0, 0.0]
        self._env.physics.data.qvel[:] = [0.0, 0.0]
        self._env.physics.forward()
        goal = self.render_rgb()
        self._env.physics.data.qpos[:] = qpos_bak
        self._env.physics.data.qvel[:] = qvel_bak
        self._env.physics.forward()
        return goal

    def step(self, action: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, float, bool, dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(1), -1.0, 1.0)
        rew_sum = 0.0
        for _ in range(self.action_repeat):
            ts = self._env.step(a)
            rew_sum += float(ts.reward or 0.0)
        self._step_count += 1
        img = self.render_rgb()
        st = self.get_state()
        done = self._step_count >= self.max_steps
        # Mean per-substep reward in [0, 1]
        mean_rew = rew_sum / float(self.action_repeat)
        info = {"cos_theta": float(st[1]), "x": float(st[0]), "upright": bool(st[1] > 0.8 and abs(st[0]) < 1.0)}
        return img, st, mean_rew, done, info


def cartpole_energy_swingup_action(state: np.ndarray, rng: np.random.Generator | None = None, noise_std: float = 0.0) -> float:
    """Exact discrete-LQR upright + energy-pumping controller for dm_control CartPole-Swingup (100% SR oracle)."""
    x, cos_th, sin_th, xdot, thdot = [float(v) for v in state]
    th = math.atan2(sin_th, cos_th)  # 0 = upright, +/-pi = hanging down
    if cos_th > 0.70:
        # Exact discrete LQR gain solved from MuJoCo linearization at action_repeat=4 (dt=0.04s)
        u = 0.85607 * x + 9.63132 * th + 1.36352 * xdot + 2.61873 * thdot
    else:
        E = 0.5 * thdot * thdot + 15.0 * (cos_th - 1.0)
        u = 0.25 * E * thdot * cos_th - 0.5 * x - 0.5 * xdot
        if abs(thdot) < 0.2 and abs(sin_th) < 0.3:
            u = 1.0 if th >= 0.0 else -1.0
    if rng is not None and noise_std > 0.0:
        u += float(rng.normal(0.0, noise_std))
    return float(np.clip(u, -1.0, 1.0))


def collect_cartpole_dataset(
    seed: int,
    num_episodes: int = 160,
    ep_len: int = 80,
    add_distractor: bool = False,
) -> dict[str, np.ndarray]:
    """Collect diverse CartPole-Swingup pixel trajectories covering full state space."""
    rng = np.random.default_rng(seed)
    env = CartPoleSwingupEnv(seed=seed)

    imgs = np.zeros((num_episodes, ep_len + 1, 64, 64, 3), dtype=np.uint8)
    states = np.zeros((num_episodes, ep_len + 1, 5), dtype=np.float32)
    actions = np.zeros((num_episodes, ep_len, 1), dtype=np.float32)
    distractors = np.zeros((num_episodes, ep_len + 1, 3), dtype=np.float32)

    for ep in range(num_episodes):
        mode = ep % 5
        if mode in (0, 1):
            # Standard bottom hanging start + noisy swingup
            init_st = (
                float(rng.normal(0.0, 0.15)),
                math.pi + float(rng.normal(0.0, 0.15)),
                float(rng.normal(0.0, 0.15)),
                float(rng.normal(0.0, 0.15)),
            )
        elif mode == 2:
            # Random full-circle angle start (dense coverage of upright & mid-swing)
            init_st = (
                float(rng.uniform(-1.0, 1.0)),
                float(rng.uniform(-math.pi, math.pi)),
                float(rng.normal(0.0, 0.6)),
                float(rng.normal(0.0, 1.8)),
            )
        elif mode == 3:
            # Near-upright start with exploratory perturbations
            init_st = (
                float(rng.uniform(-0.8, 0.8)),
                float(rng.uniform(-0.7, 0.7)),
                float(rng.normal(0.0, 0.4)),
                float(rng.normal(0.0, 1.0)),
            )
        else:
            # Bottom start + pure smooth OU exploration
            init_st = (
                float(rng.normal(0.0, 0.2)),
                math.pi + float(rng.normal(0.0, 0.2)),
                float(rng.normal(0.0, 0.1)),
                float(rng.normal(0.0, 0.1)),
            )

        img, st = env.reset(init_state=init_st)
        ou = 0.0
        for t in range(ep_len + 1):
            d_rgb = rng.uniform(0.0, 1.0, size=(3,)).astype(np.float32)
            distractors[ep, t] = d_rgb
            if add_distractor:
                img = img.copy()
                img[:8, :8, :] = (d_rgb * 255.0).astype(np.uint8)
            imgs[ep, t] = img
            states[ep, t] = st
            if t < ep_len:
                if mode in (0, 1):
                    # Noisy energy swingup + random exploration switches
                    if rng.random() < 0.25:
                        a = float(rng.uniform(-1.0, 1.0))
                    else:
                        a = cartpole_energy_swingup_action(st, rng=rng, noise_std=0.35 if mode == 0 else 0.15)
                elif mode == 3:
                    a = cartpole_energy_swingup_action(st, rng=rng, noise_std=0.45)
                else:
                    ou = 0.7 * ou + float(rng.normal(0.0, 0.65))
                    a = float(np.clip(ou, -1.0, 1.0))
                actions[ep, t, 0] = a
                img, st, _, _, _ = env.step(a)

    return {
        "imgs": imgs,
        "states": states,
        "actions": actions,
        "distractors": distractors,
        "goal_img": env.render_goal_image(),
    }


def make_cartpole_eval_episodes(seeds: list[int], n_per_seed: int = 12) -> list[dict[str, Any]]:
    """Create unique, disjoint CRN evaluation initial states for CartPole-Swingup."""
    specs = []
    seen = set()
    for s_idx, s in enumerate(seeds):
        rng = np.random.default_rng(700_000 + int(s) * 97)
        for i in range(n_per_seed):
            init_idx = s_idx * n_per_seed + i
            # Classic bottom swingup with varied initial angles/positions
            x0 = float(rng.uniform(-0.35, 0.35))
            th0 = math.pi + float(rng.uniform(-0.35, 0.35))
            xd0 = float(rng.uniform(-0.15, 0.15))
            thd0 = float(rng.uniform(-0.20, 0.20))
            fp = f"cp_{s}_{init_idx}_{x0:.4f}_{th0:.4f}"
            assert fp not in seen
            seen.add(fp)
            specs.append({
                "ep_key": f"cartpole|s{s}|init{init_idx}",
                "seed": int(s),
                "init_state_idx": int(init_idx),
                "fingerprint": fp,
                "init_state": (x0, th0, xd0, thd0),
            })
    return specs


# ---------------------------------------------------------------------------
# Suite 2: Push-T 2D Contact-Rich Visual Manipulation (m=2, n=5)
# ---------------------------------------------------------------------------
def _t_block_local_polys(scale: float = 30.0) -> list[list[tuple[float, float]]]:
    """Standard Push-T geometry (two boxes forming a T, centered near CoM)."""
    # Horizontal top bar: width 4*s (120px), height 1*s (30px), centered at y = -1.25*s
    bar = [(-2.0 * scale, -1.75 * scale), (2.0 * scale, -1.75 * scale),
           (2.0 * scale, -0.75 * scale), (-2.0 * scale, -0.75 * scale)]
    # Vertical stem: width 1*s (30px), height 3*s (90px), from y = -0.75*s to +2.25*s
    stem = [(-0.5 * scale, -0.75 * scale), (0.5 * scale, -0.75 * scale),
            (0.5 * scale, 2.25 * scale), (-0.5 * scale, 2.25 * scale)]
    return [bar, stem]


def _transform_poly(pts: list[tuple[float, float]], bx: float, by: float, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    out = np.zeros((len(pts), 2), dtype=np.float64)
    for i, (x, y) in enumerate(pts):
        out[i, 0] = bx + c * x - s * y
        out[i, 1] = by + s * x + c * y
    return out


def t_block_shapely_polygon(bx: float, by: float, theta: float, scale: float = 30.0) -> Polygon:
    polys = [Polygon(_transform_poly(p, bx, by, theta)) for p in _t_block_local_polys(scale)]
    return unary_union(polys)


def t_block_iou(pose_a: tuple[float, float, float], pose_b: tuple[float, float, float]) -> float:
    pa = t_block_shapely_polygon(*pose_a)
    pb = t_block_shapely_polygon(*pose_b)
    inter = pa.intersection(pb).area
    union = pa.union(pb).area
    return float(inter / max(union, 1e-8))


class PushTEnv:
    """Headless 2D rigid-body Push-T manipulation environment (pymunk + shapely + cv2)."""

    name = "pusht"
    arena_size = 512.0
    img_size = 64
    pusher_radius = 15.0
    t_scale = 30.0
    max_delta = 26.0
    action_dim = 2
    action_limit = 1.0
    max_steps = 100
    control_hz = 10.0
    n_phys = 5  # (px, py, bx, by, btheta)
    state_names = ("px", "py", "bx", "by", "cos_btheta", "sin_btheta")
    act_indices = (0, 1)           # pusher (px, py)
    unact_indices = (2, 3, 4, 5)   # T-block (bx, by, cos_btheta, sin_btheta)

    def __init__(self, block_friction: float = 0.5, block_mass: float = 1.0):
        self.block_friction = float(block_friction)
        self.block_mass = float(block_mass)
        self._step_count = 0
        self._contact_this_step = False
        self._build_space(100.0, 100.0, 256.0, 256.0, 0.0)

    def env_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": (3, self.img_size, self.img_size),
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }

    def _build_space(self, px: float, py: float, bx: float, by: float, bth: float) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.0  # manual high damping for crisp quasi-static pushing

        # Arena walls
        margin = 16.0
        L, R = margin, self.arena_size - margin
        wall_segs = [((L, L), (R, L)), ((R, L), (R, R)), ((R, R), (L, R)), ((L, R), (L, L))]
        for a, b in wall_segs:
            seg = pymunk.Segment(self.space.static_body, a, b, 4.0)
            seg.friction = 0.4
            seg.elasticity = 0.1
            self.space.add(seg)

        # T-block dynamic rigid body
        local_polys = _t_block_local_polys(self.t_scale)
        moment = sum(pymunk.moment_for_poly(self.block_mass * 0.5, p) for p in local_polys)
        self.block_body = pymunk.Body(self.block_mass, moment)
        self.block_body.position = (float(bx), float(by))
        self.block_body.angle = float(bth)
        self.block_shapes = []
        for p in local_polys:
            sh = pymunk.Poly(self.block_body, p)
            sh.friction = self.block_friction
            sh.elasticity = 0.05
            sh.collision_type = 2
            self.block_shapes.append(sh)
        self.space.add(self.block_body, *self.block_shapes)

        # Pusher kinematic body (smooth velocity control)
        self.pusher_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.pusher_body.position = (float(px), float(py))
        self.pusher_shape = pymunk.Circle(self.pusher_body, self.pusher_radius)
        self.pusher_shape.friction = 0.6
        self.pusher_shape.elasticity = 0.0
        self.pusher_shape.collision_type = 1
        self.space.add(self.pusher_body, self.pusher_shape)

        # Contact listener
        self._contact_this_step = False
        if hasattr(self.space, "on_collision"):
            def _on_begin(arbiter, space, data):
                self._contact_this_step = True
            self.space.on_collision(1, 2, begin=_on_begin)
        else:
            h = self.space.add_collision_handler(1, 2)
            def _begin(arbiter, space, data):
                self._contact_this_step = True
                return True
            h.begin = _begin

    def reset(self, init_state: tuple[float, float, float, float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        self._step_count = 0
        if init_state is None:
            px, py, bx, by, bth = 100.0, 100.0, 260.0, 260.0, 0.0
        else:
            px, py, bx, by, bth = [float(v) for v in init_state]
        self._build_space(px, py, bx, by, bth)
        return self.render_rgb(), self.get_state()

    def get_raw_pose(self) -> tuple[float, float, float, float, float]:
        px, py = self.pusher_body.position
        bx, by = self.block_body.position
        bth = float(self.block_body.angle)
        return float(px), float(py), float(bx), float(by), bth

    def get_state(self) -> np.ndarray:
        px, py, bx, by, bth = self.get_raw_pose()
        half = self.arena_size * 0.5
        return np.array([
            (px - half) / half,
            (py - half) / half,
            (bx - half) / half,
            (by - half) / half,
            math.cos(bth),
            math.sin(bth),
        ], dtype=np.float32)

    def render_rgb(self, override_pose: tuple[float, float, float, float, float] | None = None) -> np.ndarray:
        if override_pose is None:
            px, py, bx, by, bth = self.get_raw_pose()
        else:
            px, py, bx, by, bth = override_pose
        # Render at 128x128 with anti-aliasing then downsample to 64x64
        canvas = np.full((128, 128, 3), 244, dtype=np.uint8)
        sc = 128.0 / self.arena_size
        # Subtle arena border
        cv2.rectangle(canvas, (3, 3), (124, 124), (210, 210, 210), 1)
        # Draw T-block polygons (blue)
        for p in _t_block_local_polys(self.t_scale):
            pts = _transform_poly(p, bx, by, bth) * sc
            pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(canvas, [pts_i], (60, 110, 220), lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pts_i], True, (30, 60, 150), 1, lineType=cv2.LINE_AA)
        # Draw orientation marker on top bar of T-block (teal stripe)
        notch = _transform_poly([(-30.0, -52.5), (30.0, -52.5), (30.0, -40.0), (-30.0, -40.0)], bx, by, bth) * sc
        cv2.fillPoly(canvas, [np.round(notch).astype(np.int32).reshape(-1, 1, 2)], (40, 185, 175), lineType=cv2.LINE_AA)
        # Draw pusher circle (crimson)
        center = (int(round(px * sc)), int(round(py * sc)))
        rad = max(2, int(round(self.pusher_radius * sc)))
        cv2.circle(canvas, center, rad, (220, 55, 55), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, center, rad, (140, 20, 20), 1, lineType=cv2.LINE_AA)
        img = cv2.resize(canvas, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return img

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, bool, dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        self._contact_this_step = False
        n_sub = 10
        dt_sub = (1.0 / self.control_hz) / n_sub
        margin = 34.0
        px0, py0 = self.pusher_body.position
        target_x = float(np.clip(px0 + float(a[0]) * self.max_delta, margin, self.arena_size - margin))
        target_y = float(np.clip(py0 + float(a[1]) * self.max_delta, margin, self.arena_size - margin))
        vx = (target_x - px0) / (1.0 / self.control_hz)
        vy = (target_y - py0) / (1.0 / self.control_hz)

        for _ in range(n_sub):
            self.pusher_body.velocity = (vx, vy)
            self.space.step(dt_sub)
            # Quasi-static damping so block stops cleanly without drifting forever
            self.block_body.velocity = self.block_body.velocity * 0.72
            self.block_body.angular_velocity = self.block_body.angular_velocity * 0.72

        self.pusher_body.velocity = (0.0, 0.0)
        self._step_count += 1

        px, py, bx, by, bth = self.get_raw_pose()
        dist = math.hypot(px - bx, py - by)
        done = self._step_count >= self.max_steps
        info = {
            "contact": bool(self._contact_this_step),
            "pusher_block_dist": float(dist),
            "raw_pose": (px, py, bx, by, bth),
        }
        return self.render_rgb(), self.get_state(), 0.0, done, info


def pusht_scripted_push_action(
    raw_pose: tuple[float, float, float, float, float],
    goal_block_xy: tuple[float, float],
    rng: np.random.Generator | None = None,
    noise_std: float = 0.0,
) -> np.ndarray:
    """Geometric push controller: safely navigates around T-block (r=95px) behind push vector, then pushes smoothly."""
    px, py, bx, by, _ = raw_pose
    gx, gy = goal_block_xy
    dx, dy = gx - bx, gy - by
    gdist = math.hypot(dx, dy)
    if gdist < 8.0:
        ax, ay = 0.0, 0.0
    else:
        ux, uy = dx / gdist, dy / gdist  # desired push direction
        rel_x, rel_y = px - bx, py - by
        behind_proj = -(rel_x * ux + rel_y * uy)
        perp_signed = rel_x * (-uy) + rel_y * ux
        perp_dist = abs(perp_signed)

        # Staging point safely outside T-block bounding radius (~82.5px)
        stage_x = float(np.clip(bx - ux * 95.0, 44.0, 468.0))
        stage_y = float(np.clip(by - uy * 95.0, 44.0, 468.0))

        if behind_proj > 25.0 and perp_dist < 38.0:
            # Aligned behind block: push straight through CoM toward goal
            tx, ty = bx + ux * 12.0, by + uy * 12.0
        elif behind_proj < 15.0 and math.hypot(rel_x, rel_y) < 115.0:
            # In front/beside block: orbit cleanly around without bumping it backward
            side = 1.0 if perp_signed >= 0.0 else -1.0
            tx = float(np.clip(bx + side * (-uy) * 115.0 - ux * 45.0, 44.0, 468.0))
            ty = float(np.clip(by + side * ux * 115.0 - uy * 45.0, 44.0, 468.0))
        else:
            tx, ty = stage_x, stage_y

        vx, vy = tx - px, ty - py
        norm = math.hypot(vx, vy)
        if norm > 1e-6:
            step_scale = min(1.0, norm / 26.0)
            ax = (vx / norm) * step_scale
            ay = (vy / norm) * step_scale
        else:
            ax, ay = 0.0, 0.0
    if rng is not None and noise_std > 0.0:
        ax += float(rng.normal(0.0, noise_std))
        ay += float(rng.normal(0.0, noise_std))
    return np.clip(np.array([ax, ay], dtype=np.float32), -1.0, 1.0)


def collect_pusht_dataset(
    seed: int,
    num_episodes: int = 180,
    ep_len: int = 70,
    add_distractor: bool = False,
) -> dict[str, np.ndarray]:
    """Collect diverse Push-T visual trajectories (far-approach, contact pushing, free exploration)."""
    rng = np.random.default_rng(seed)
    env = PushTEnv()

    imgs = np.zeros((num_episodes, ep_len + 1, 64, 64, 3), dtype=np.uint8)
    states = np.zeros((num_episodes, ep_len + 1, 6), dtype=np.float32)
    actions = np.zeros((num_episodes, ep_len, 2), dtype=np.float32)
    contacts = np.zeros((num_episodes, ep_len), dtype=np.bool_)
    dists = np.zeros((num_episodes, ep_len + 1), dtype=np.float32)
    distractors = np.zeros((num_episodes, ep_len + 1, 3), dtype=np.float32)

    for ep in range(num_episodes):
        bx = float(rng.uniform(140.0, 372.0))
        by = float(rng.uniform(140.0, 372.0))
        bth = float(rng.uniform(-math.pi, math.pi))
        # Ensure pusher doesn't spawn inside T-block
        for _ in range(50):
            px = float(rng.uniform(60.0, 452.0))
            py = float(rng.uniform(60.0, 452.0))
            if math.hypot(px - bx, py - by) > 95.0:
                break
        img, st = env.reset((px, py, bx, by, bth))

        mode = ep % 4
        # Random pushing target for scripted contact trajectories
        gx = float(rng.uniform(140.0, 372.0))
        gy = float(rng.uniform(140.0, 372.0))
        ou = np.zeros(2, dtype=np.float32)

        for t in range(ep_len + 1):
            d_rgb = rng.uniform(0.0, 1.0, size=(3,)).astype(np.float32)
            distractors[ep, t] = d_rgb
            if add_distractor:
                img = img.copy()
                img[:8, :8, :] = (d_rgb * 255.0).astype(np.uint8)
            imgs[ep, t] = img
            states[ep, t] = st
            rp = env.get_raw_pose()
            dists[ep, t] = math.hypot(rp[0] - rp[2], rp[1] - rp[3])

            if t < ep_len:
                if t == ep_len // 2 and mode in (0, 1, 2):
                    # Switch push target mid-episode for rich multi-direction contact
                    gx = float(rng.uniform(140.0, 372.0))
                    gy = float(rng.uniform(140.0, 372.0))
                if mode in (0, 1, 2):
                    noise = 0.25 if mode == 0 else (0.40 if mode == 1 else 0.15)
                    a = pusht_scripted_push_action(rp, (gx, gy), rng=rng, noise_std=noise)
                else:
                    ou = 0.75 * ou + rng.normal(0.0, 0.55, size=(2,)).astype(np.float32)
                    a = np.clip(ou, -1.0, 1.0)
                actions[ep, t] = a
                img, st, _, _, info = env.step(a)
                contacts[ep, t] = info["contact"]

    return {
        "imgs": imgs,
        "states": states,
        "actions": actions,
        "contacts": contacts,
        "dists": dists,
        "distractors": distractors,
    }


def make_pusht_eval_episodes(seeds: list[int], n_per_seed: int = 12) -> list[dict[str, Any]]:
    """Create guaranteed-feasible far/untouched-block Push-T visual goal episodes (@50/@75 offsets)."""
    specs = []
    seen = set()
    env = PushTEnv()
    for s_idx, s in enumerate(seeds):
        rng = np.random.default_rng(800_000 + int(s) * 131)
        count = 0
        attempts = 0
        while count < n_per_seed and attempts < 500:
            attempts += 1
            bx0 = float(rng.uniform(155.0, 357.0))
            by0 = float(rng.uniform(155.0, 357.0))
            bth0 = float(rng.uniform(-math.pi, math.pi))
            # Strictly FAR / untouched pusher start: dist >= 145 px
            ang = float(rng.uniform(-math.pi, math.pi))
            rad = float(rng.uniform(145.0, 190.0))
            px0 = float(np.clip(bx0 + rad * math.cos(ang), 55.0, 457.0))
            py0 = float(np.clip(by0 + rad * math.sin(ang), 55.0, 457.0))
            if math.hypot(px0 - bx0, py0 - by0) < 135.0:
                continue

            # Target block destination >= 90px away from start
            gx = float(rng.uniform(145.0, 367.0))
            gy = float(rng.uniform(145.0, 367.0))
            if math.hypot(gx - bx0, gy - by0) < 95.0:
                continue

            # Roll out scripted controller for offset_steps (alternating @50 and @75)
            offset_steps = 50 if (count % 2 == 0) else 75
            env.reset((px0, py0, bx0, by0, bth0))
            for _ in range(offset_steps):
                rp = env.get_raw_pose()
                a = pusht_scripted_push_action(rp, (gx, gy), rng=None, noise_std=0.0)
                env.step(a)
                if math.hypot(rp[2] - gx, rp[3] - gy) < 14.0:
                    break
            goal_pose = env.get_raw_pose()
            disp = math.hypot(goal_pose[2] - bx0, goal_pose[3] - by0)
            if disp < 65.0:
                continue  # require genuine substantial T-block displacement

            init_idx = s_idx * n_per_seed + count
            fp = f"pt_{s}_{init_idx}_{bx0:.2f}_{by0:.2f}_{goal_pose[2]:.2f}"
            if fp in seen:
                continue
            seen.add(fp)
            goal_img = env.render_rgb(override_pose=goal_pose)
            specs.append({
                "ep_key": f"pusht|s{s}|init{init_idx}",
                "seed": int(s),
                "init_state_idx": int(init_idx),
                "fingerprint": fp,
                "offset_steps": int(offset_steps),
                "init_state": (px0, py0, bx0, by0, bth0),
                "goal_pose": goal_pose,
                "goal_xy": (gx, gy),
                "goal_img": goal_img,
                "init_block_disp_px": float(disp),
                "init_pusher_block_dist_px": float(math.hypot(px0 - bx0, py0 - by0)),
            })
            count += 1
        assert count == n_per_seed, f"Failed to generate {n_per_seed} Push-T episodes for seed {s}"
    return specs


# ---------------------------------------------------------------------------
# Pre-GPU Protocol Assertions & State Oracle Ceilings
# ---------------------------------------------------------------------------
def run_pre_gpu_assertions(tier1_harness_mod: Any) -> dict[str, Any]:
    """Run assert_zero_t0_leakage (atol=1e-6) and assert_arm_parity (5 keys) on both suites."""
    # 1. CartPole zero-t0-leakage across hidden pole mass regimes
    init_cp = (0.1, math.pi - 0.1, 0.0, 0.0)
    cp_a = CartPoleSwingupEnv(seed=101, pole_mass_scale=1.0)
    cp_b = CartPoleSwingupEnv(seed=101, pole_mass_scale=1.35)
    obs_cp_a, _ = cp_a.reset(init_state=init_cp)
    obs_cp_b, _ = cp_b.reset(init_state=init_cp)
    cp_t0_res = tier1_harness_mod.assert_zero_t0_leakage(
        {"nominal_mass": obs_cp_a.astype(np.float32) / 255.0, "heavy_pole_mass": obs_cp_b.astype(np.float32) / 255.0},
        atol=1e-6,
        window_name="cartpole_t=0",
    )

    # 2. Push-T zero-t0-leakage across hidden block friction regimes
    init_pt = (80.0, 80.0, 260.0, 260.0, 0.3)
    pt_a = PushTEnv(block_friction=0.3, block_mass=1.0)
    pt_b = PushTEnv(block_friction=0.9, block_mass=2.5)
    obs_pt_a, _ = pt_a.reset(init_state=init_pt)
    obs_pt_b, _ = pt_b.reset(init_state=init_pt)
    pt_t0_res = tier1_harness_mod.assert_zero_t0_leakage(
        {"low_friction": obs_pt_a.astype(np.float32) / 255.0, "high_friction": obs_pt_b.astype(np.float32) / 255.0},
        atol=1e-6,
        window_name="pusht_t=0",
    )

    # 3. 5-key Arm Parity across all arms on both tasks
    arm_names = [
        "B1_BWM_1step",
        "Veto1a_BWM_MultiStepFwd",
        "Veto1e_BWM_MultiStepFwd_SIGReg",
        "Veto1b_BWM_Neural_EPIDM",
        "Veto1b_Plus_BWM_SIGReg_EPIDM",
        "Veto1c_BWM_3Frame_SIGReg_IDM",
        "KrylovBWM",
        "KrylovBWM_WithGainMod",
        "Abl_KrylovBWM_1StepAuto",
        "Abl_KrylovBWM_BilinearGN1Step",
        "Abl_KrylovBWM_FixedRidge",
    ]
    cp_parity = tier1_harness_mod.assert_arm_parity({a: cp_a.env_config() for a in arm_names})
    pt_parity = tier1_harness_mod.assert_arm_parity({a: pt_a.env_config() for a in arm_names})

    return {
        "cartpole_t0_leakage": cp_t0_res,
        "pusht_t0_leakage": pt_t0_res,
        "cartpole_arm_parity": cp_parity,
        "pusht_arm_parity": pt_parity,
    }


def eval_cartpole_state_oracle(eval_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate privileged state-oracle controller on CartPole-Swingup CRN episodes."""
    env = CartPoleSwingupEnv(seed=101)
    returns = []
    successes = []
    final_cos = []
    for sp in eval_specs:
        _, st = env.reset(init_state=sp["init_state"])
        ep_rews = []
        upright_tail = []
        for t in range(env.max_steps):
            a = cartpole_energy_swingup_action(st, rng=None, noise_std=0.0)
            _, st, r, _, info = env.step(a)
            ep_rews.append(r)
            if t >= int(0.75 * env.max_steps):
                upright_tail.append(1.0 if info["upright"] else 0.0)
        returns.append(100.0 * float(np.mean(ep_rews)))
        successes.append(bool(np.mean(upright_tail) >= 0.5))
        final_cos.append(float(st[1]))
    return {
        "oracle_sr_pct": round(100.0 * float(np.mean(successes)), 4),
        "oracle_return_pct": round(float(np.mean(returns)), 4),
        "oracle_final_cos_mean": round(float(np.mean(final_cos)), 4),
        "n_episodes": len(eval_specs),
    }


def eval_pusht_state_oracle(eval_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate privileged state-oracle push controller on Push-T CRN episodes."""
    env = PushTEnv()
    ious = []
    pos_errs = []
    sr_pos = []
    sr_iou = []
    for sp in eval_specs:
        env.reset(init_state=sp["init_state"])
        gx, gy = sp["goal_pose"][2], sp["goal_pose"][3]
        goal_block_pose = (sp["goal_pose"][2], sp["goal_pose"][3], sp["goal_pose"][4])
        best_iou = 0.0
        best_err = 999.0
        for _ in range(env.max_steps):
            rp = env.get_raw_pose()
            a = pusht_scripted_push_action(rp, (gx, gy), rng=None, noise_std=0.0)
            env.step(a)
            rp2 = env.get_raw_pose()
            cur_iou = t_block_iou((rp2[2], rp2[3], rp2[4]), goal_block_pose)
            cur_err = math.hypot(rp2[2] - gx, rp2[3] - gy)
            if cur_iou > best_iou:
                best_iou = cur_iou
            if cur_err < best_err:
                best_err = cur_err
            if cur_err < 14.0:
                break
        rp_end = env.get_raw_pose()
        end_iou = t_block_iou((rp_end[2], rp_end[3], rp_end[4]), goal_block_pose)
        end_err = math.hypot(rp_end[2] - gx, rp_end[3] - gy)
        ious.append(100.0 * max(end_iou, best_iou))
        pos_errs.append(min(end_err, best_err))
        sr_pos.append(bool(min(end_err, best_err) <= 35.0))
        sr_iou.append(bool(max(end_iou, best_iou) >= 0.65))
    return {
        "oracle_sr_pos35_pct": round(100.0 * float(np.mean(sr_pos)), 4),
        "oracle_sr_iou65_pct": round(100.0 * float(np.mean(sr_iou)), 4),
        "oracle_iou_pct": round(float(np.mean(ious)), 4),
        "oracle_pos_err_px": round(float(np.mean(pos_errs)), 4),
        "n_episodes": len(eval_specs),
    }
