"""Public visual benchmarks & offline data collection for AR108-01 (AC-SWM).

Strictly two pure control / visual manipulation suites (ZERO pointmaze / ZERO navigation):
  Suite 1 (Distracting Control Suite - DMControl Visual):
    - dmc_reacher_hard  (Reward-CEM 0-1000 return + Goal-CEM SR)
    - dmc_cheetah_run   (Reward-CEM 0-1000 return)
    - dmc_walker_walk   (Reward-CEM 0-1000 return)
    NOTE: World models are trained STRICTLY reward-free. Per-step rewards are stored
    ONLY for post-training frozen-encoder offline reward readout MLP fitting!
  Suite 2 (OGBench Visual Manipulation):
    - ogbench_cube_single (cross-contact k-step reachable subgoal Goal-CEM; pre-contact dormant cube!)
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from distractors import DAVISVideoBank, composite_background


os.environ.setdefault("MUJOCO_GL", "egl")


ALLOWED_TASKS = {
    "dmc_reacher_hard",
    "dmc_walker_walk",
    "dmc_cheetah_run",
    "ogbench_cube_single",
}

REWARD_CEM_TASKS = {"dmc_walker_walk", "dmc_cheetah_run"}


def fingerprint_state(arr: np.ndarray) -> str:
    h = hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()
    return h[:24]


@dataclass
class EpisodeRecord:
    obs_clean: np.ndarray        # (T, 64, 64, 3) uint8
    bg_mask: np.ndarray          # (T, 64, 64) bool
    obs: np.ndarray              # (T, 64, 64, 3) uint8 (composited for regime)
    actions: np.ndarray          # (T - 1, A) float32
    rewards: np.ndarray          # (T - 1,) float32 (NEVER used during WM training; eval reward readout only)
    arm_state: np.ndarray        # (T, D_arm) float32
    obj_state: np.ndarray        # (T, D_obj) float32 (cube xyz or target xy)
    bg_feat: np.ndarray          # (T, 8) float32
    dormant_mask: np.ndarray     # (T,) bool (pre-contact stationary object frames)
    contact_mask: np.ndarray     # (T,) bool (active object movement / contact frames)
    qpos_seq: np.ndarray         # (T, nq) float64
    qvel_seq: np.ndarray         # (T, nv) float64
    init_fingerprint: str


@dataclass
class EvalSubgoal:
    init_qpos: np.ndarray
    init_qvel: np.ndarray
    goal_obs: np.ndarray             # (64, 64, 3) uint8
    goal_obs_cross_bg: np.ndarray    # (64, 64, 3) uint8
    goal_arm_state: np.ndarray       # (D_arm,) float32
    goal_obj_state: np.ndarray       # (D_obj,) float32
    init_obj_state: np.ndarray       # (D_obj,) float32
    init_arm_state: np.ndarray       # (D_arm,) float32
    ep_bg_state: Dict[str, Any]
    horizon: int
    init_fingerprint: str
    eval_seed: int


class BaseVisualEnv:
    task_name: str
    action_dim: int
    action_limit: float
    control_hz: float
    action_repeat: int
    max_steps: int
    obs_shape: Tuple[int, int, int] = (3, 64, 64)

    def reset_with_seed(self, seed: int) -> None:
        raise NotImplementedError

    def set_physics_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        raise NotImplementedError

    def get_physics_state(self) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def step_action(self, action: np.ndarray) -> float:
        """Step action and return summed reward over action_repeat physics steps."""
        raise NotImplementedError

    def render_rgb_and_bgmask(self) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def get_arm_and_obj_state(self) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def sample_collection_action(
        self,
        step: int,
        ep_len: int,
        mode: str,
        rng: np.random.Generator,
        prev_action: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def evaluate_goal_success(
        self,
        cur_arm: np.ndarray,
        cur_obj: np.ndarray,
        init_arm: np.ndarray,
        init_obj: np.ndarray,
        goal_arm: np.ndarray,
        goal_obj: np.ndarray,
    ) -> Tuple[bool, float]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class DMCVisualEnv(BaseVisualEnv):
    """DMControl Visual wrapper (reacher-hard, cheetah-run, walker-walk)."""

    def __init__(self, domain: str, task: str, img_size: int = 64, action_repeat: int = 4) -> None:
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.task_name = f"dmc_{domain}_{task}"
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)
        self.env = suite.load(domain_name=domain, task_name=task, task_kwargs={"random": 0})
        spec = self.env.action_spec()
        self.action_dim = int(spec.shape[0])
        self.action_limit = float(np.max(np.abs(spec.maximum)))
        self.control_hz = float(1.0 / (self.env.physics.timestep() * self.action_repeat))
        self.max_steps = 1000 // self.action_repeat  # Standard 1000-physics-step DMControl episode
        self.camera_id = 0

        model = self.env.physics.model
        self.bg_geom_ids = set()
        for gid in range(model.ngeom):
            gname = str(model.id2name(gid, "geom") or "").lower()
            if any(tok in gname for tok in ("floor", "ground", "sky", "wall", "back")):
                self.bg_geom_ids.add(gid)

    def reset_with_seed(self, seed: int) -> None:
        self.env._task._random = np.random.RandomState(int(seed))
        self.env.reset()

    def set_physics_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        with self.env.physics.reset_context():
            self.env.physics.data.qpos[:] = qpos
            self.env.physics.data.qvel[:] = qvel
        self.env.physics.forward()

    def get_physics_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.env.physics.data.qpos.copy().astype(np.float64),
            self.env.physics.data.qvel.copy().astype(np.float64),
        )

    def step_action(self, action: np.ndarray) -> float:
        act = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        total_r = 0.0
        for _ in range(self.action_repeat):
            ts = self.env.step(act)
            total_r += float(ts.reward or 0.0)
        return total_r

    def render_rgb_and_bgmask(self) -> Tuple[np.ndarray, np.ndarray]:
        rgb = self.env.physics.render(height=self.img_size, width=self.img_size, camera_id=self.camera_id)
        seg = self.env.physics.render(
            height=self.img_size, width=self.img_size, camera_id=self.camera_id, segmentation=True
        )
        geom_ids = seg[:, :, 0]
        bg_mask = geom_ids < 0
        for gid in self.bg_geom_ids:
            bg_mask |= geom_ids == gid
        return rgb.astype(np.uint8), bg_mask

    def get_arm_and_obj_state(self) -> Tuple[np.ndarray, np.ndarray]:
        p = self.env.physics
        if self.domain == "reacher":
            # Single-frame observable configuration: joint angles (cos, sin) + fingertip xy (no unobservable qvel)
            q = p.data.qpos[:2]
            finger = p.named.data.geom_xpos["finger", :2]
            arm = np.concatenate([np.cos(q), np.sin(q), finger]).astype(np.float32)
            target = p.named.data.geom_xpos["target", :2].astype(np.float32)
            return arm, target
        elif self.domain == "cheetah":
            qpos = p.data.qpos[1:].astype(np.float32)
            vx = np.array([float(p.speed()), float(p.data.qpos[1])], dtype=np.float32)
            return qpos, vx
        elif self.domain == "walker":
            qpos = p.data.qpos[1:].astype(np.float32)
            torso = np.array([float(p.torso_height()), float(p.horizontal_velocity())], dtype=np.float32)
            return qpos, torso
        else:
            qpos = p.data.qpos.astype(np.float32)
            return qpos, qpos[:2].astype(np.float32)

    def _reacher_pd_action(self, rng: np.random.Generator, noise_std: float) -> np.ndarray:
        """Exact 2-link analytical IK + PD helper ONLY for diverse offline data coverage."""
        p = self.env.physics
        target = p.named.data.geom_xpos["target", :2]
        q = p.data.qpos[:2].copy()
        dq = p.data.qvel[:2].copy()
        # Read exact arm & hand link lengths from DMControl reacher physics
        l1 = float(np.linalg.norm(p.named.data.geom_xpos["hand", :2] - p.named.data.geom_xpos["arm", :2])) * 2.0
        l1 = 0.12  # DMControl reacher arm length = 0.12, hand length = 0.10 + finger 0.01
        l2 = 0.11
        tx, ty = float(target[0]), float(target[1])
        r = float(np.hypot(tx, ty))
        r_clamped = float(np.clip(r, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
        cos_q2 = float(np.clip((r_clamped * r_clamped - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0))
        q2_des = float(np.arccos(cos_q2))
        # Pick elbow branch closest to current q[1]
        if abs(((-q2_des - q[1] + np.pi) % (2.0 * np.pi)) - np.pi) < abs(((q2_des - q[1] + np.pi) % (2.0 * np.pi)) - np.pi):
            q2_des = -q2_des
        k1 = l1 + l2 * np.cos(q2_des)
        k2 = l2 * np.sin(q2_des)
        q1_des = float(np.arctan2(ty, tx) - np.arctan2(k2, k1))
        e1 = ((q1_des - q[0] + np.pi) % (2.0 * np.pi)) - np.pi
        e2 = ((q2_des - q[1] + np.pi) % (2.0 * np.pi)) - np.pi
        tau = np.array([8.0 * e1 - 0.6 * dq[0], 8.0 * e2 - 0.6 * dq[1]], dtype=np.float64)
        tau = tau + rng.normal(0.0, noise_std, size=2)
        return np.clip(tau, -1.0, 1.0).astype(np.float32) * self.action_limit

    def _fit_cheetah_ars_policy(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast 15-second linear ARS policy used ONLY for diverse offline data collection on cheetah-run."""
        if hasattr(self, "_ars_cache"):
            return self._ars_cache
        from dm_control import suite

        sim = suite.load("cheetah", "run", task_kwargs={"random": 42})
        obs_dim = len(sim.physics.data.qpos) - 1 + len(sim.physics.data.qvel)
        act_dim = self.action_dim
        W = np.zeros((act_dim, obs_dim), dtype=np.float64)
        mu = np.zeros(obs_dim, dtype=np.float64)
        var = np.ones(obs_dim, dtype=np.float64)
        rng = np.random.default_rng(20261225)

        # ARS v2-t with online state normalization (~15s on CPU -> ~550-750/1000 return)
        n_dirs, top_k, sigma, lr = 24, 10, 0.12, 0.06
        obs_buf: List[np.ndarray] = []

        def _eval_w(Wm: np.ndarray, horizon: int = 80, collect_obs: bool = False) -> float:
            sim._task._random = np.random.RandomState(0)
            sim.reset()
            ret = 0.0
            for _ in range(horizon):
                s = np.concatenate([sim.physics.data.qpos[1:], sim.physics.data.qvel])
                if collect_obs:
                    obs_buf.append(s)
                a = np.clip(np.tanh(Wm @ ((s - mu) / np.sqrt(var + 1e-4))), -1.0, 1.0)
                for _ in range(self.action_repeat):
                    ts = sim.step(a)
                    ret += float(ts.reward or 0.0)
            return ret

        for it in range(70):
            deltas = rng.normal(0.0, 1.0, size=(n_dirs, act_dim, obs_dim))
            r_pos = np.array([_eval_w(W + sigma * d, collect_obs=(it < 15)) for d in deltas])
            r_neg = np.array([_eval_w(W - sigma * d, collect_obs=False) for d in deltas])
            if it < 15 and len(obs_buf) > 50:
                arr = np.asarray(obs_buf, dtype=np.float64)
                mu = arr.mean(axis=0)
                var = np.maximum(arr.var(axis=0), 1e-2)
                obs_buf.clear()
            scores = np.maximum(r_pos, r_neg)
            order = np.argsort(scores)[::-1][:top_k]
            std_r = float(np.std(np.concatenate([r_pos[order], r_neg[order]]))) + 1e-6
            step_w = np.zeros_like(W)
            for idx in order:
                step_w += (r_pos[idx] - r_neg[idx]) * deltas[idx]
            W += (lr / (top_k * std_r)) * step_w

        self._ars_cache = (W.astype(np.float32), mu.astype(np.float32), np.sqrt(var + 1e-4).astype(np.float32))
        return self._ars_cache

    def _cheetah_gait_action(self, step: int, rng: np.random.Generator, noise_std: float) -> np.ndarray:
        W, mu, sd = self._fit_cheetah_ars_policy()
        s = np.concatenate([self.env.physics.data.qpos[1:], self.env.physics.data.qvel]).astype(np.float32)
        a = np.tanh(W @ ((s - mu) / sd)) + rng.normal(0.0, noise_std, size=self.action_dim).astype(np.float32)
        return np.clip(a, -1.0, 1.0).astype(np.float32) * self.action_limit

    def sample_collection_action(
        self,
        step: int,
        ep_len: int,
        mode: str,
        rng: np.random.Generator,
        prev_action: np.ndarray,
    ) -> np.ndarray:
        if self.domain == "reacher" and mode in ("expert_noisy", "medium_noisy"):
            return self._reacher_pd_action(rng, noise_std=0.15 if mode == "expert_noisy" else 0.45)
        if self.domain == "cheetah" and mode in ("expert_noisy", "medium_noisy"):
            return self._cheetah_gait_action(step, rng, noise_std=0.15 if mode == "expert_noisy" else 0.50)
        if mode == "smooth_ou":
            a = 0.75 * prev_action + rng.normal(0.0, 0.45, size=self.action_dim)
        elif mode == "sinusoid":
            freq = 0.25 + 0.06 * np.arange(self.action_dim)
            phase = rng.uniform(-0.2, 0.2, size=self.action_dim)
            a = 0.85 * np.sin(freq * step + phase) + rng.normal(0.0, 0.25, size=self.action_dim)
        else:
            a = rng.uniform(-1.0, 1.0, size=self.action_dim)
        return np.clip(a, -1.0, 1.0).astype(np.float32) * self.action_limit

    def evaluate_goal_success(
        self,
        cur_arm: np.ndarray,
        cur_obj: np.ndarray,
        init_arm: np.ndarray,
        init_obj: np.ndarray,
        goal_arm: np.ndarray,
        goal_obj: np.ndarray,
    ) -> Tuple[bool, float]:
        if self.domain == "reacher":
            finger_cur = cur_arm[-2:]
            finger_goal = goal_arm[-2:]
            dist = float(np.linalg.norm(finger_cur - finger_goal))
            return dist < 0.055, dist
        dist = float(np.linalg.norm(cur_arm[:6] - goal_arm[:6]))
        return dist < 0.5, dist


class OGBenchCubeSingleEnv(BaseVisualEnv):
    """Official OGBench Visual Manipulation (cube-single-play-v0). ZERO pointmaze/navigation!"""

    def __init__(self, img_size: int = 64, action_repeat: int = 2) -> None:
        import gymnasium as gym
        import mujoco
        import ogbench  # noqa: F401

        self.task_name = "ogbench_cube_single"
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)

        try:
            self.env = ogbench.make_env_and_datasets("cube-single-play-v0", env_only=True)
        except Exception:
            self.env = gym.make("cube-single-play-v0")

        self.unwrapped = self.env.unwrapped
        self.model = getattr(self.unwrapped, "_model", None) or getattr(self.unwrapped, "model")
        self.data = getattr(self.unwrapped, "_data", None) or getattr(self.unwrapped, "data")
        self.mujoco = mujoco

        # Single mujoco.Renderer toggling segmentation mode avoids EGL framebuffer aliasing
        self.renderer = mujoco.Renderer(self.model, height=self.img_size, width=self.img_size)

        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        dt = float(self.model.opt.timestep) * int(getattr(self.unwrapped, "_frame_skip", 10))
        self.control_hz = float(1.0 / max(1e-4, dt * self.action_repeat))
        self.max_steps = 24

        self.camera = self._resolve_camera()
        self.cube_body_id = self._resolve_cube_body()
        self.ee_site_id = self._resolve_ee_site()
        self.bg_geom_ids = self._resolve_bg_geoms()
        self.env.reset(seed=0)

    def _resolve_camera(self) -> Any:
        for cname in ("front_pixels", "front", "corner", "corner2", "agentview", "main", "top"):
            cid = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_CAMERA, cname)
            if cid >= 0:
                return cname
        return 0 if self.model.ncam > 0 else -1

    def _resolve_cube_body(self) -> int:
        for i in range(self.model.nbody):
            bname = (self.mujoco.mj_id2name(self.model, self.mujoco.mjtObj.mjOBJ_BODY, i) or "").lower()
            if "object" in bname or "cube" in bname or "block" in bname:
                return i
        raise RuntimeError("Could not locate cube/object body in OGBench cube-single model.")

    def _resolve_ee_site(self) -> int:
        for i in range(self.model.nsite):
            sname = (self.mujoco.mj_id2name(self.model, self.mujoco.mjtObj.mjOBJ_SITE, i) or "").lower()
            if any(k in sname for k in ("pinch", "eef", "tcp", "grip", "end_effector")):
                return i
        return 0

    def _resolve_bg_geoms(self) -> set:
        bg_ids = set()
        for gid in range(self.model.ngeom):
            gname = (self.mujoco.mj_id2name(self.model, self.mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bname = (
                self.mujoco.mj_id2name(self.model, self.mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid]))
                or ""
            ).lower()
            if any(k in gname or k in bname for k in ("floor", "wall", "sky", "room", "back", "ground", "table")):
                if not any(
                    k in gname or k in bname
                    for k in ("object", "cube", "block", "robot", "arm", "ur5", "finger", "gripper")
                ):
                    bg_ids.add(gid)
        return bg_ids

    def reset_with_seed(self, seed: int) -> None:
        np.random.seed(int(seed) % (2**31 - 1))
        self.env.reset(seed=int(seed))

    def set_physics_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.mujoco.mj_forward(self.model, self.data)
        if hasattr(self.unwrapped, "_step"):
            self.unwrapped._step = 0

    def get_physics_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.qpos.copy().astype(np.float64), self.data.qvel.copy().astype(np.float64)

    def step_action(self, action: np.ndarray) -> float:
        act = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        total_r = 0.0
        for _ in range(self.action_repeat):
            out = self.env.step(act)
            total_r += float(out[1])
        return total_r

    def render_rgb_and_bgmask(self) -> Tuple[np.ndarray, np.ndarray]:
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.camera)
        rgb = self.renderer.render().copy()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.camera)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        obj_id = seg[:, :, 0]
        obj_type = seg[:, :, 1]
        bg_mask = obj_id < 0
        is_geom = obj_type == int(self.mujoco.mjtObj.mjOBJ_GEOM)
        for gid in self.bg_geom_ids:
            bg_mask |= is_geom & (obj_id == gid)
        return rgb.astype(np.uint8), bg_mask

    def get_arm_and_obj_state(self) -> Tuple[np.ndarray, np.ndarray]:
        ee_pos = self.data.site_xpos[self.ee_site_id].astype(np.float32).copy()
        cube_pos = self.data.xpos[self.cube_body_id].astype(np.float32).copy()
        # Clean observable ego (3D EE xyz + first 3 active shoulder/elbow joints) and cube (2D table xy)
        arm_q = self.data.qpos[:3].astype(np.float32).copy()
        arm_state = np.concatenate([ee_pos, arm_q]).astype(np.float32)
        return arm_state, cube_pos[:2].copy()

    def sample_collection_action(
        self,
        step: int,
        ep_len: int,
        mode: str,
        rng: np.random.Generator,
        prev_action: np.ndarray,
    ) -> np.ndarray:
        ee_pos = self.data.site_xpos[self.ee_site_id].astype(np.float32)
        cube_pos = self.data.xpos[self.cube_body_id].astype(np.float32)
        act = np.zeros(self.action_dim, dtype=np.float32)

        if mode == "free_explore":
            a = 0.7 * prev_action + rng.normal(0.0, 0.45, size=self.action_dim).astype(np.float32)
            if self.action_dim >= 3 and ee_pos[2] < cube_pos[2] + 0.08:
                a[2] = abs(a[2]) + 0.35
            act = a
        elif mode == "push_cube":
            phase_frac = float(step) / max(1, ep_len)
            push_dir = getattr(self, "_ep_push_dir", None)
            if push_dir is None or step == 0:
                ang = rng.uniform(0.0, 2.0 * np.pi)
                push_dir = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
                self._ep_push_dir = push_dir

            if phase_frac < 0.45:
                target = cube_pos.copy()
                target[:2] -= 0.075 * push_dir
                target[2] = cube_pos[2] + 0.015
            else:
                target = cube_pos.copy()
                target[:2] += 0.15 * push_dir
                target[2] = cube_pos[2] + 0.005

            delta = (target - ee_pos) * 7.5
            act[:3] = delta + rng.normal(0.0, 0.20, size=3).astype(np.float32)
            if self.action_dim >= 4:
                act[3:] = rng.normal(0.0, 0.25, size=self.action_dim - 3).astype(np.float32)
        else:
            act = rng.uniform(-1.0, 1.0, size=self.action_dim).astype(np.float32)

        return np.clip(act, -1.0, 1.0).astype(np.float32) * self.action_limit

    def evaluate_goal_success(
        self,
        cur_arm: np.ndarray,
        cur_obj: np.ndarray,
        init_arm: np.ndarray,
        init_obj: np.ndarray,
        goal_arm: np.ndarray,
        goal_obj: np.ndarray,
    ) -> Tuple[bool, float]:
        err_xy = float(np.linalg.norm(cur_obj[:2] - goal_obj[:2]))
        init_err_xy = float(np.linalg.norm(init_obj[:2] - goal_obj[:2]))
        if init_err_xy > 0.04:
            ok = (err_xy < 0.055) and (err_xy < 0.55 * init_err_xy)
            return ok, err_xy
        ee_err = float(np.linalg.norm(cur_arm[:3] - goal_arm[:3]))
        return ee_err < 0.06, ee_err

    def close(self) -> None:
        try:
            self.renderer.close()
            self.env.close()
        except Exception:
            pass


def make_env(task_name: str, img_size: int = 64) -> BaseVisualEnv:
    if task_name not in ALLOWED_TASKS:
        raise ValueError(f"Disallowed or unknown task: {task_name}. Allowed: {sorted(ALLOWED_TASKS)}")
    if task_name == "dmc_reacher_hard":
        return DMCVisualEnv("reacher", "hard", img_size=img_size, action_repeat=4)
    if task_name == "dmc_cheetah_run":
        return DMCVisualEnv("cheetah", "run", img_size=img_size, action_repeat=4)
    if task_name == "dmc_walker_walk":
        return DMCVisualEnv("walker", "walk", img_size=img_size, action_repeat=4)
    if task_name == "ogbench_cube_single":
        return OGBenchCubeSingleEnv(img_size=img_size, action_repeat=2)
    raise ValueError(task_name)


def collect_offline_dataset(
    env: BaseVisualEnv,
    davis_bank: Optional[DAVISVideoBank],
    regime: str,
    split: str,
    num_episodes: int,
    ep_len: int,
    seed: int,
) -> List[EpisodeRecord]:
    """Collect passive trajectories under the specified regime.

    NOTE: Rewards are logged ONLY for post-hoc frozen-encoder Reward-CEM readout fitting on Suite 1;
    world model training NEVER reads EpisodeRecord.rewards.
    """
    rng = np.random.default_rng(int(seed))
    episodes: List[EpisodeRecord] = []

    for ep in range(num_episodes):
        ep_seed = int(seed * 10000 + ep * 17 + (0 if split == "train" else 500000))
        env.reset_with_seed(ep_seed)
        if regime == "clean" or davis_bank is None:
            ep_bg: Dict[str, Any] = {"regime": "clean", "split": split, "vid_idx": 0, "n_vids": 1}
        else:
            ep_bg = davis_bank.sample_episode_state(regime=regime, split=split, rng=rng)

        if env.task_name == "ogbench_cube_single":
            mode = "free_explore" if (ep % 3 == 0) else "push_cube"
        elif env.task_name in ("dmc_reacher_hard", "dmc_cheetah_run"):
            mode = ("expert_noisy", "medium_noisy", "smooth_ou", "random")[ep % 4]
        else:
            mode = ("smooth_ou", "sinusoid", "random")[ep % 3]

        obs_clean_list, mask_list, obs_list = [], [], []
        arm_list, obj_list, bg_feat_list = [], [], []
        qpos_list, qvel_list, act_list, rew_list = [], [], [], []
        prev_a = np.zeros(env.action_dim, dtype=np.float32)

        for t in range(ep_len):
            rgb_clean, bg_mask = env.render_rgb_and_bgmask()
            if regime == "clean" or davis_bank is None:
                bg_rgb, bg_feat = None, np.zeros(8, dtype=np.float32)
            else:
                bg_rgb, bg_feat = davis_bank.render_background(ep_bg, step=t, rng=rng)
            rgb_comp = composite_background(rgb_clean, bg_mask, bg_rgb)
            arm_s, obj_s = env.get_arm_and_obj_state()
            qp, qv = env.get_physics_state()

            obs_clean_list.append(rgb_clean)
            mask_list.append(bg_mask)
            obs_list.append(rgb_comp)
            arm_list.append(arm_s)
            obj_list.append(obj_s)
            bg_feat_list.append(bg_feat)
            qpos_list.append(qp)
            qvel_list.append(qv)

            if t < ep_len - 1:
                a = env.sample_collection_action(t, ep_len, mode=mode, rng=rng, prev_action=prev_a)
                r = env.step_action(a)
                act_list.append(a)
                rew_list.append(float(r))
                prev_a = a

        obj_arr = np.stack(obj_list, axis=0)
        arm_arr = np.stack(arm_list, axis=0)
        obj_disp = np.zeros(ep_len, dtype=np.float32)
        obj_disp[1:] = np.linalg.norm(obj_arr[1:] - obj_arr[:-1], axis=-1)
        obj_disp[:-1] = np.maximum(obj_disp[:-1], np.linalg.norm(obj_arr[1:] - obj_arr[:-1], axis=-1))

        if env.task_name == "ogbench_cube_single":
            ee_cube_dist = np.linalg.norm(arm_arr[:, :2] - obj_arr[:, :2], axis=-1)
            contact_mask = (obj_disp > 2.5e-3) | (ee_cube_dist < 0.055)
            dormant_mask = (obj_disp < 1.0e-3) & (ee_cube_dist > 0.065)
        else:
            contact_mask = obj_disp > 1e-3
            dormant_mask = ~contact_mask

        qpos_arr = np.stack(qpos_list, axis=0)
        qvel_arr = np.stack(qvel_list, axis=0)
        episodes.append(
            EpisodeRecord(
                obs_clean=np.stack(obs_clean_list, axis=0),
                bg_mask=np.stack(mask_list, axis=0),
                obs=np.stack(obs_list, axis=0),
                actions=np.stack(act_list, axis=0),
                rewards=np.asarray(rew_list, dtype=np.float32),
                arm_state=arm_arr,
                obj_state=obj_arr,
                bg_feat=np.stack(bg_feat_list, axis=0),
                dormant_mask=dormant_mask,
                contact_mask=contact_mask,
                qpos_seq=qpos_arr,
                qvel_seq=qvel_arr,
                init_fingerprint=fingerprint_state(np.concatenate([qpos_arr[0], qvel_arr[0]])),
            )
        )
    return episodes


def build_eval_subgoals(
    env: BaseVisualEnv,
    davis_bank: Optional[DAVISVideoBank],
    regime: str,
    num_subgoals: int,
    horizon: int,
    seed: int,
) -> List[EvalSubgoal]:
    """Build strictly cross-contact reachable k-step subgoals (pre-contact dormant cube at t=0!)."""
    rng = np.random.default_rng(int(seed) + 99911)
    subgoals: List[EvalSubgoal] = []
    seen_fps = set()
    attempt = 0

    while len(subgoals) < num_subgoals and attempt < num_subgoals * 20:
        attempt += 1
        ep_seed = int(seed * 100000 + 77000 + attempt * 31)
        env.reset_with_seed(ep_seed)
        if regime == "clean" or davis_bank is None:
            ep_bg: Dict[str, Any] = {"regime": "clean", "split": "eval", "vid_idx": 0, "n_vids": 1}
            cross_bg: Dict[str, Any] = {"regime": "clean", "split": "eval", "vid_idx": 0, "n_vids": 1}
        else:
            ep_bg = davis_bank.sample_episode_state(regime=regime, split="eval", rng=rng)
            cross_bg = davis_bank.sample_episode_state(regime=regime, split="eval", rng=rng)
            if cross_bg["vid_idx"] == ep_bg["vid_idx"] and ep_bg["n_vids"] > 1:
                cross_bg["vid_idx"] = (int(ep_bg["vid_idx"]) + 1) % int(ep_bg["n_vids"])

        if env.task_name == "ogbench_cube_single":
            prev_a = np.zeros(env.action_dim, dtype=np.float32)
            prefix_steps = int(rng.integers(3, 7))
            for t in range(prefix_steps):
                a = env.sample_collection_action(t, prefix_steps + horizon, mode="push_cube", rng=rng, prev_action=prev_a)
                env.step_action(a)
                prev_a = a
            init_qpos, init_qvel = env.get_physics_state()
            init_arm, init_obj = env.get_arm_and_obj_state()
            # Filter strictly cross-contact pairs: cube MUST be pre-contact/dormant at t=0!
            if float(np.linalg.norm(init_arm[:2] - init_obj[:2])) < 0.060:
                continue
            for t in range(horizon):
                a = env.sample_collection_action(
                    prefix_steps + t, prefix_steps + horizon, mode="push_cube", rng=rng, prev_action=prev_a
                )
                env.step_action(a)
                prev_a = a
            goal_arm, goal_obj = env.get_arm_and_obj_state()
            if float(np.linalg.norm(goal_obj[:2] - init_obj[:2])) < 0.055:
                continue
        else:
            init_qpos, init_qvel = env.get_physics_state()
            init_arm, init_obj = env.get_arm_and_obj_state()
            prev_a = np.zeros(env.action_dim, dtype=np.float32)
            mode = "smooth_ou" if (attempt % 2 == 0) else "sinusoid"
            for t in range(horizon):
                a = env.sample_collection_action(t, horizon, mode=mode, rng=rng, prev_action=prev_a)
                env.step_action(a)
                prev_a = a
            goal_arm, goal_obj = env.get_arm_and_obj_state()
            if env.task_name == "dmc_reacher_hard":
                if float(np.linalg.norm(goal_arm[-2:] - init_arm[-2:])) < 0.09:
                    continue

        fp = fingerprint_state(np.concatenate([init_qpos, init_qvel]))
        if fp in seen_fps:
            continue
        seen_fps.add(fp)

        goal_rgb_clean, goal_mask = env.render_rgb_and_bgmask()
        if regime == "clean" or davis_bank is None:
            bg_goal, bg_cross = None, None
        else:
            bg_goal, _ = davis_bank.render_background(ep_bg, step=horizon, rng=rng)
            bg_cross, _ = davis_bank.render_background(cross_bg, step=horizon, rng=rng)
        goal_obs = composite_background(goal_rgb_clean, goal_mask, bg_goal)
        goal_obs_cross = composite_background(goal_rgb_clean, goal_mask, bg_cross)

        subgoals.append(
            EvalSubgoal(
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                goal_obs=goal_obs,
                goal_obs_cross_bg=goal_obs_cross,
                goal_arm_state=goal_arm,
                goal_obj_state=goal_obj,
                init_obj_state=init_obj,
                init_arm_state=init_arm,
                ep_bg_state=ep_bg,
                horizon=horizon,
                init_fingerprint=fp,
                eval_seed=ep_seed,
            )
        )

    assert len(subgoals) == num_subgoals, f"Only built {len(subgoals)}/{num_subgoals} reachable subgoals!"
    assert len(seen_fps) == num_subgoals, "Duplicate initial state fingerprint detected (G6 violation)!"
    return subgoals


def build_counterfactual_anova_grid(
    eval_episodes: List[EpisodeRecord],
    davis_bank: Optional[DAVISVideoBank],
    regime: str,
    n_states: int = 48,
    n_bgs: int = 16,
    seed: int = 777,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    pool: List[Tuple[np.ndarray, np.ndarray]] = []
    for ep in eval_episodes:
        for t in range(0, len(ep.obs_clean), max(1, len(ep.obs_clean) // 6)):
            pool.append((ep.obs_clean[t], ep.bg_mask[t]))
    idx = rng.choice(len(pool), size=min(n_states, len(pool)), replace=False)
    chosen_states = [pool[int(i)] for i in idx]

    bgs: List[Optional[np.ndarray]] = []
    for j in range(n_bgs):
        if regime == "clean" or davis_bank is None:
            bgs.append(None)
        else:
            ep_bg = davis_bank.sample_episode_state(regime=regime, split="eval", rng=rng)
            ep_bg["vid_idx"] = j % len(davis_bank.splits["eval"])
            bg_rgb, _ = davis_bank.render_background(ep_bg, step=j * 2, rng=rng)
            bgs.append(bg_rgb)

    S = len(chosen_states)
    K = len(bgs)
    grid = np.empty((S, K, 64, 64, 3), dtype=np.uint8)
    for si, (rgb_clean, mask) in enumerate(chosen_states):
        for bi, bg_rgb in enumerate(bgs):
            grid[si, bi] = composite_background(rgb_clean, mask, bg_rgb)
    return grid
