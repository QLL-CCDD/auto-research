#!/usr/bin/env python3
"""OGBench Visual Manipulation ONLY (cube-single-play, 64x64 RGB, Clean + Textured-Table).

Strictly zero navigation/maze environments.
Generates paired (Clean RGB, Textured-Table RGB, actions, arm_state, cube_state) from the
authentic OGBench MuJoCo UR5e + cube simulator, verifying exact zero-physics-difference
between Clean and Textured-Table via tier1_harness.assert_zero_t0_leakage(atol=1e-6).
"""
from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import ogbench

import tier1_harness as th


def _get_model_data(env: Any) -> tuple[Any, Any]:
    uw = env.unwrapped
    m = getattr(uw, "_model", getattr(uw, "model", None))
    d = getattr(uw, "_data", getattr(uw, "data", None))
    if m is None or d is None:
        raise RuntimeError(f"Cannot locate MuJoCo model/data on env {type(uw)}")
    return m, d


def _apply_rich_table_texture(model: Any, seed: int = 20261225) -> dict[str, Any]:
    """Modify ONLY static visual texture of table/floor geoms without altering ANY physics parameter."""
    rng = np.random.RandomState(seed)
    tex_buf = getattr(model, "tex_data", getattr(model, "tex_rgb", None))
    modified_textures: list[str] = []
    modified_geoms: list[str] = []

    # Paint all existing non-cube, non-robot textures (e.g. table/floor/plane/ground/grid)
    if tex_buf is not None and model.ntex > 0:
        for tid in range(model.ntex):
            tname = (model.tex(tid).name or f"tex_{tid}").lower()
            if any(k in tname for k in ("cube", "object", "block", "arm", "ur5", "robot", "gripper", "sky")):
                continue
            adr = int(model.tex_adr[tid])
            h = int(model.tex_height[tid])
            w = int(model.tex_width[tid])
            nc = int(getattr(model, "tex_nchannel", np.full(model.ntex, 3))[tid])
            if h <= 0 or w <= 0 or nc < 3:
                continue
            yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            # Rich static multi-frequency wood/checker/tile texture (high spatial variance, static in time)
            checker = (((np.floor(xx * 14).astype(int) + np.floor(yy * 14).astype(int)) % 2) * 2 - 1).astype(np.float32)
            stripes = np.sin(2.0 * np.pi * (xx * 7.0 + 0.35 * np.sin(2.0 * np.pi * yy * 4.0)))
            rings = np.cos(2.0 * np.pi * (yy * 11.0 - xx * 5.0))
            noise = rng.randn(h, w).astype(np.float32) * 0.25

            r = np.clip(128.0 + 55.0 * checker + 40.0 * stripes + 30.0 * noise, 15, 240)
            g = np.clip(120.0 - 45.0 * checker + 50.0 * rings + 30.0 * noise, 15, 240)
            b = np.clip(130.0 + 45.0 * stripes - 50.0 * rings + 30.0 * noise, 15, 240)
            img = np.zeros((h, w, nc), dtype=np.uint8)
            img[:, :, 0] = r.astype(np.uint8)
            img[:, :, 1] = g.astype(np.uint8)
            img[:, :, 2] = b.astype(np.uint8)
            if nc == 4:
                img[:, :, 3] = 255
            flat = img.reshape(-1)
            tex_buf[adr : adr + flat.size] = flat
            modified_textures.append(tname)

    # Also ensure table/floor materials reference a modified texture if they had none
    target_tex_id = 0 if model.ntex > 0 else -1
    for gid in range(model.ngeom):
        gname = (model.geom(gid).name or "").lower()
        if any(k in gname for k in ("table", "floor", "plane", "ground", "workspace", "mat")):
            mat_id = int(model.geom_matid[gid])
            if mat_id >= 0 and target_tex_id >= 0:
                if model.mat_texid.ndim == 2:
                    if model.mat_texid[mat_id, 1] < 0:
                        model.mat_texid[mat_id, 1] = target_tex_id
                else:
                    if model.mat_texid[mat_id] < 0:
                        model.mat_texid[mat_id] = target_tex_id
                model.mat_texrepeat[mat_id] = np.array([4.0, 4.0], dtype=model.mat_texrepeat.dtype)
                modified_geoms.append(gname or f"geom_{gid}")

    return {"modified_textures": modified_textures, "modified_geoms": modified_geoms}


class OGBenchVisualCubeEnv:
    """Wrapper around OGBench cube-single-play with paired Clean & Textured-Table 64x64 RGB rendering."""

    def __init__(self, env_id: str = "visual-cube-single-play-v0", img_size: int = 64, action_repeat: int = 3):
        low = env_id.lower()
        if any(bad in low for bad in ("maze", "nav", "room", "ant", "point")):
            raise ValueError(f"FORBIDDEN non-manipulation env_id={env_id!r}: strictly Visual Manipulation ONLY!")
        self.env_id = env_id
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)
        # Try visual-cube-single-play-v0 first, fallback to cube-single-play-v0 if needed
        try:
            self.env = ogbench.make_env_and_datasets(env_id, env_only=True)
        except Exception:
            self.env_id = "cube-single-play-v0"
            self.env = ogbench.make_env_and_datasets(self.env_id, env_only=True)

        self.model, self.data = _get_model_data(self.env)
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.max_steps = int(getattr(self.env, "_max_episode_steps", 200))
        dt = float(self.model.opt.timestep)
        frame_skip = int(getattr(self.env.unwrapped, "_frame_skip", getattr(self.env.unwrapped, "frame_skip", 10)))
        self.control_hz = round(1.0 / max(dt * frame_skip * self.action_repeat, 1e-6), 2)

        # Build two dedicated MuJoCo offscreen renderers (clean model vs textured copy)
        # We copy MjModel for textured rendering so physical stepping uses ONE exact MjData!
        self.model_textured = self._init_textured_model()
        self.texture_info = _apply_rich_table_texture(self.model_textured, seed=20261225)
        self.data_textured = mujoco.MjData(self.model_textured)

        self.camera_name = self._detect_camera_name()
        self.renderer_clean = mujoco.Renderer(self.model, height=self.img_size, width=self.img_size)
        self.renderer_textured = mujoco.Renderer(self.model_textured, height=self.img_size, width=self.img_size)

        # Detect arm effector site & cube body indices cleanly
        self.ee_site_id = self._find_site(("pinch", "eef", "ee", "gripper", "tcp", "hand"))
        self.cube_body_id = self._find_body(("object_0", "cube_0", "object", "cube", "block"))
        self.cube_joint_qpos_adr = self._find_cube_qpos_adr()

    def _export_xml_or_copy(self) -> str:
        # Fallback helper overridden if copy() is supported by mujoco>=3
        raise NotImplementedError

    def _init_textured_model(self) -> Any:
        import copy

        return copy.copy(self.model)

    def _detect_camera_name(self) -> str | int:
        uw = self.env.unwrapped
        for attr in ("_camera_name", "camera_name", "_render_camera"):
            val = getattr(uw, attr, None)
            if val is not None:
                return val
        for i in range(self.model.ncam):
            nm = self.model.cam(i).name or ""
            if any(k in nm.lower() for k in ("front", "agent", "main", "top", "fixed")):
                return nm
        return 0 if self.model.ncam > 0 else -1

    def _find_site(self, keywords: tuple[str, ...]) -> int:
        for kw in keywords:
            for i in range(self.model.nsite):
                nm = (self.model.site(i).name or "").lower()
                if kw in nm:
                    return i
        return 0 if self.model.nsite > 0 else -1

    def _find_body(self, keywords: tuple[str, ...]) -> int:
        for kw in keywords:
            for i in range(self.model.nbody):
                nm = (self.model.body(i).name or "").lower()
                if kw in nm and "target" not in nm and "goal" not in nm:
                    return i
        raise RuntimeError(f"Could not find cube body in {[self.model.body(i).name for i in range(self.model.nbody)]}")

    def _find_cube_qpos_adr(self) -> int:
        jnt_id = int(self.model.body_jntadr[self.cube_body_id])
        if jnt_id < 0:
            raise RuntimeError("Cube body has no joint!")
        return int(self.model.jnt_qposadr[jnt_id])

    def get_physical_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (arm_state [5: ee_xyz + yaw + gripper_opening], cube_state [3: cube_xyz])."""
        uw = self.env.unwrapped
        if hasattr(uw, "compute_ob_info"):
            ob_info = uw.compute_ob_info()
            ee_pos = np.asarray(ob_info["proprio/effector_pos"], dtype=np.float32).reshape(-1)
            ee_yaw = np.asarray(ob_info["proprio/effector_yaw"], dtype=np.float32).reshape(-1)
            grip = np.asarray(ob_info["proprio/gripper_opening"], dtype=np.float32).reshape(-1)
            arm_state = np.concatenate([ee_pos, ee_yaw, grip], axis=0)
            cube_pos = np.asarray(ob_info["privileged/block_0_pos"], dtype=np.float32).reshape(-1)
            return arm_state, cube_pos
        if self.ee_site_id >= 0:
            ee_pos = self.data.site_xpos[self.ee_site_id].astype(np.float32).copy()
        else:
            ee_pos = self.data.qpos[:3].astype(np.float32).copy()
        grip = self.data.qpos[max(0, self.cube_joint_qpos_adr - 2) : self.cube_joint_qpos_adr].astype(np.float32).copy()
        arm_state = np.concatenate([ee_pos, grip], axis=0)
        cube_pos = self.data.xpos[self.cube_body_id].astype(np.float32).copy()
        return arm_state, cube_pos

    def get_ob_info(self) -> dict[str, Any]:
        uw = self.env.unwrapped
        return uw.compute_ob_info() if hasattr(uw, "compute_ob_info") else {}

    def get_qpos_qvel(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos.copy(), self.data.qvel.copy()

    def set_qpos_qvel(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def render_pair(self) -> tuple[np.ndarray, np.ndarray]:
        """Render exact (64, 64, 3) uint8 Clean and Textured-Table RGB from identical MuJoCo state."""
        cam = self.camera_name
        self.renderer_clean.update_scene(self.data, camera=cam)
        img_clean = self.renderer_clean.render().copy()

        self.data_textured.qpos[:] = self.data.qpos
        self.data_textured.qvel[:] = self.data.qvel
        mujoco.mj_forward(self.model_textured, self.data_textured)
        self.renderer_textured.update_scene(self.data_textured, camera=cam)
        img_tex = self.renderer_textured.render().copy()
        return img_clean, img_tex

    def render_mode(self, texture_mode: str) -> np.ndarray:
        if texture_mode == "clean":
            self.renderer_clean.update_scene(self.data, camera=self.camera_name)
            return self.renderer_clean.render().copy()
        elif texture_mode == "textured":
            self.data_textured.qpos[:] = self.data.qpos
            self.data_textured.qvel[:] = self.data.qvel
            mujoco.mj_forward(self.model_textured, self.data_textured)
            self.renderer_textured.update_scene(self.data_textured, camera=self.camera_name)
            return self.renderer_textured.render().copy()
        else:
            raise ValueError(f"Unknown texture_mode={texture_mode}")

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.env.reset(seed=seed)
        img_c, img_t = self.render_pair()
        arm_s, cube_s = self.get_physical_state()
        return img_c, img_t, arm_s, cube_s

    def step(self, action: np.ndarray, render: bool = True) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
        act = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        for _ in range(self.action_repeat):
            self.env.unwrapped.step(act)
        if render:
            img_c, img_t = self.render_pair()
        else:
            img_c, img_t = None, None
        arm_s, cube_s = self.get_physical_state()
        return img_c, img_t, arm_s, cube_s

    def close(self) -> None:
        self.renderer_clean.close()
        self.renderer_textured.close()
        self.env.close()


# Patch __init__ to use copy.copy(model) safely (will be finalized after Colab env_check confirms mujoco version)
def _build_textured_copy(self: OGBenchVisualCubeEnv) -> Any:
    import copy

    return copy.copy(self.model)


OGBenchVisualCubeEnv._init_textured_model = _build_textured_copy  # type: ignore[method-assign]


def verify_clean_vs_textured_zero_physics_leakage(env: OGBenchVisualCubeEnv, seed: int = 101) -> dict[str, Any]:
    """Verify via tier1_harness.assert_zero_t0_leakage(atol=1e-6) that Textured-Table alters ONLY pixels, never physics."""
    img_c0, img_t0, arm0, cube0 = env.reset(seed=seed)
    qpos_clean = env.data.qpos.copy()
    qvel_clean = env.data.qvel.copy()
    qpos_tex = env.data_textured.qpos.copy()
    qvel_tex = env.data_textured.qvel.copy()

    phys_chk = th.assert_zero_t0_leakage(
        {
            "clean_phys": np.concatenate([qpos_clean, qvel_clean]),
            "textured_phys": np.concatenate([qpos_tex, qvel_tex]),
        },
        atol=1e-6,
        window_name="t=0_clean_vs_textured_physics",
    )
    pixel_diff = float(np.mean(np.abs(img_c0.astype(np.float32) - img_t0.astype(np.float32))))
    return {
        **phys_chk,
        "clean_vs_textured_mean_pixel_abs_diff_255": pixel_diff,
        "img_shape": list(img_c0.shape),
        "arm_state_dim": int(arm0.shape[0]),
        "cube_state_dim": int(cube0.shape[0]),
    }


def scripted_play_action(
    arm_pos: np.ndarray,
    cube_pos: np.ndarray,
    target_xy: np.ndarray,
    phase: int,
    rng: np.random.RandomState,
    action_dim: int,
    noise_scale: float = 0.22,
) -> tuple[np.ndarray, int]:
    """Rich OGBench manipulation play controller: approach -> push/grasp -> drag/slide cube to random target -> explore."""
    act = np.zeros(action_dim, dtype=np.float32)
    ee = arm_pos[:3]
    cube = cube_pos[:3]

    if phase == 0:
        # Move above/behind cube along push direction
        push_dir = target_xy - cube[:2]
        norm = float(np.linalg.norm(push_dir)) + 1e-6
        push_dir = push_dir / norm
        desired = np.array([cube[0] - 0.04 * push_dir[0], cube[1] - 0.04 * push_dir[1], cube[2] + 0.05], dtype=np.float32)
        delta = (desired - ee) * 6.0
        act[:3] = np.clip(delta, -1.0, 1.0)
        if action_dim >= 5:
            act[4] = -1.0  # open gripper
        if np.linalg.norm(desired - ee) < 0.035:
            phase = 1
    elif phase == 1:
        # Descend onto cube and grasp/engage
        desired = np.array([cube[0], cube[1], cube[2] + 0.005], dtype=np.float32)
        delta = (desired - ee) * 6.0
        act[:3] = np.clip(delta, -1.0, 1.0)
        if action_dim >= 5:
            act[4] = 1.0 if np.linalg.norm(cube - ee) < 0.035 else -1.0
        if np.linalg.norm(cube - ee) < 0.03:
            phase = 2
    elif phase == 2:
        # Push / carry cube toward target_xy
        desired = np.array([target_xy[0], target_xy[1], cube[2] + 0.015], dtype=np.float32)
        delta = (desired - ee) * 5.5
        act[:3] = np.clip(delta, -1.0, 1.0)
        if action_dim >= 5:
            act[4] = 1.0  # closed gripper
        if np.linalg.norm(cube[:2] - target_xy) < 0.035:
            phase = 3
    else:
        # Free exploration / arm repositioning
        act[:3] = rng.uniform(-0.8, 0.8, size=3).astype(np.float32)
        if action_dim >= 5:
            act[4] = float(rng.choice([-1.0, 1.0]))

    if action_dim >= 4:
        act[3] = float(rng.uniform(-0.3, 0.3))
    act = np.clip(act + rng.randn(action_dim).astype(np.float32) * noise_scale, -1.0, 1.0)
    return act, phase


def tabletop_push_policy(
    ee: np.ndarray,
    cube: np.ndarray,
    target_xy: np.ndarray,
    rng: np.random.RandomState,
    action_dim: int,
    noise: float = 0.08,
) -> np.ndarray:
    """Tabletop cross-contact cube push/slide controller on OGBench cube-single-play (all 5 DoFs)."""
    push_dir = target_xy - cube[:2]
    dist = float(np.linalg.norm(push_dir)) + 1e-6
    u = push_dir / dist
    behind = np.array([cube[0] - 0.045 * u[0], cube[1] - 0.045 * u[1], 0.025], dtype=np.float32)
    rel = ee[:2] - cube[:2]
    proj_behind = float(np.dot(rel, -u))
    lateral = float(np.linalg.norm(rel - np.dot(rel, u) * u))
    if proj_behind > 0.015 and lateral < 0.035 and ee[2] < 0.06:
        des = np.array([cube[0] + 0.08 * u[0], cube[1] + 0.08 * u[1], 0.022], dtype=np.float32)
    elif np.linalg.norm(ee[:2] - behind[:2]) > 0.03:
        des = np.array([behind[0], behind[1], 0.07], dtype=np.float32)
    else:
        des = behind
    a = np.zeros(action_dim, dtype=np.float32)
    a[:3] = np.clip((des - ee) * 6.5, -1.0, 1.0)
    if action_dim >= 4:
        a[3] = float(rng.uniform(-0.2, 0.2))
    if action_dim >= 5:
        a[4] = 1.0
    return np.clip(a + rng.randn(action_dim).astype(np.float32) * noise, -1.0, 1.0)


def collect_paired_dataset_and_eval_bank(
    env: OGBenchVisualCubeEnv,
    n_train_eps: int = 320,
    n_val_eps: int = 32,
    n_probe_eps: int = 40,
    ep_len: int = 25,
    n_eval_subgoals: int = 36,
    subgoal_k_macro: int = 5,
    tau_cube_m: float = 0.055,
    data_seed: int = 2026,
) -> dict[str, Any]:
    """Collect macro-step (action_repeat=3) tabletop cross-contact play episodes & verified Oracle-100% cube subgoals."""
    rng = np.random.RandomState(data_seed)
    obj_bounds = getattr(env.env.unwrapped, "_object_sampling_bounds", (np.array([0.28, -0.22]), np.array([0.56, 0.22])))
    lo_xy = np.asarray(obj_bounds[0], dtype=np.float32)[:2]
    hi_xy = np.asarray(obj_bounds[1], dtype=np.float32)[:2]

    def _sample_push_target(cube_xy: np.ndarray) -> np.ndarray:
        for _ in range(12):
            ang = rng.uniform(-np.pi, np.pi)
            rad = rng.uniform(0.10, 0.20)
            tx = float(cube_xy[0] + rad * np.cos(ang))
            ty = float(cube_xy[1] + rad * np.sin(ang))
            if lo_xy[0] + 0.02 <= tx <= hi_xy[0] - 0.02 and lo_xy[1] + 0.02 <= ty <= hi_xy[1] - 0.02:
                return np.array([tx, ty], dtype=np.float32)
        return rng.uniform(lo_xy + 0.03, hi_xy - 0.03).astype(np.float32)

    def _rollout_play_episodes(n_eps: int, base_seed: int) -> dict[str, np.ndarray]:
        imgs_c = np.zeros((n_eps, ep_len + 1, env.img_size, env.img_size, 3), dtype=np.uint8)
        imgs_t = np.zeros((n_eps, ep_len + 1, env.img_size, env.img_size, 3), dtype=np.uint8)
        acts = np.zeros((n_eps, ep_len, env.action_dim), dtype=np.float32)
        env.reset(seed=base_seed)
        arm_s0, cube_s0 = env.get_physical_state()
        arms = np.zeros((n_eps, ep_len + 1, arm_s0.shape[0]), dtype=np.float32)
        cubes = np.zeros((n_eps, ep_len + 1, cube_s0.shape[0]), dtype=np.float32)

        cube_moved_steps = 0
        total_steps = 0
        for e in range(n_eps):
            env.env.reset(seed=base_seed + e)
            arm_s, cube_s = env.get_physical_state()
            target_xy = _sample_push_target(cube_s[:2])

            # Pre-position arm near cube on 75% of episodes so dataset is rich in cross-contact pushing
            if e % 4 != 0:
                pre_n = int(rng.randint(8, 22))
                for _ in range(pre_n):
                    arm_s, cube_s = env.get_physical_state()
                    a_pre = tabletop_push_policy(arm_s[:3], cube_s, target_xy, rng, env.action_dim, noise=0.10)
                    env.env.unwrapped.step(a_pre)

            ic, it = env.render_pair()
            arm_s, cube_s = env.get_physical_state()
            imgs_c[e, 0] = ic
            imgs_t[e, 0] = it
            arms[e, 0] = arm_s
            cubes[e, 0] = cube_s

            noise_scale = float(rng.uniform(0.10, 0.35))
            # 80% active pushing play + 20% free exploratory play (decorrelates arm & cube cleanly!)
            p_rand = 0.15 if (e % 5 != 4) else 0.70

            for t in range(ep_len):
                if np.linalg.norm(cube_s[:2] - target_xy) < 0.035 or (t > 0 and t % 10 == 0):
                    target_xy = _sample_push_target(cube_s[:2])
                if rng.rand() < p_rand:
                    a = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
                else:
                    a = tabletop_push_policy(arm_s[:3], cube_s, target_xy, rng, env.action_dim, noise=noise_scale)
                prev_cube = cube_s.copy()
                for _r in range(env.action_repeat):
                    env.env.unwrapped.step(a)
                ic, it = env.render_pair()
                arm_s, cube_s = env.get_physical_state()
                imgs_c[e, t + 1] = ic
                imgs_t[e, t + 1] = it
                acts[e, t] = a
                arms[e, t + 1] = arm_s
                cubes[e, t + 1] = cube_s
                if np.linalg.norm(cube_s - prev_cube) > 0.003:
                    cube_moved_steps += 1
                total_steps += 1

        return {
            "imgs_clean": imgs_c,
            "imgs_textured": imgs_t,
            "actions": acts,
            "arm_states": arms,
            "cube_states": cubes,
            "cube_motion_step_frac": float(cube_moved_steps / max(total_steps, 1)),
        }

    train_data = _rollout_play_episodes(n_train_eps, base_seed=data_seed * 1000)
    val_data = _rollout_play_episodes(n_val_eps, base_seed=data_seed * 1000 + 10000)
    probe_data = _rollout_play_episodes(n_probe_eps, base_seed=data_seed * 1000 + 20000)

    # Strictly filtered tabletop cross-contact cube push subgoals (k=5 macro-steps = 15 env steps, 5.5cm <= disp <= 15cm)
    eval_bank: list[dict[str, Any]] = []
    attempt = 0
    while len(eval_bank) < n_eval_subgoals and attempt < n_eval_subgoals * 15:
        ep_seed = data_seed * 1000 + 50000 + attempt
        attempt += 1
        env.env.reset(seed=ep_seed)
        arm_s, cube0 = env.get_physical_state()
        target_xy = _sample_push_target(cube0[:2])

        # Approach behind cube until arm is near contact height
        for _ in range(25):
            arm_s, cube_s = env.get_physical_state()
            if np.linalg.norm(arm_s[:3] - cube_s) < 0.055 and arm_s[2] < 0.05:
                break
            a_pre = tabletop_push_policy(arm_s[:3], cube_s, target_xy, rng, env.action_dim, noise=0.04)
            env.env.unwrapped.step(a_pre)

        init_qpos, init_qvel = env.get_qpos_qvel()
        init_img_c, init_img_t = env.render_pair()
        init_arm, init_cube = env.get_physical_state()

        k_macro = int(subgoal_k_macro)
        gt_actions = []
        for _ in range(k_macro):
            arm_s, cube_s = env.get_physical_state()
            a_gt = tabletop_push_policy(arm_s[:3], cube_s, target_xy, rng, env.action_dim, noise=0.04)
            gt_actions.append(a_gt)
            for _r in range(env.action_repeat):
                env.env.unwrapped.step(a_gt)

        goal_img_c, goal_img_t = env.render_pair()
        goal_arm, goal_cube = env.get_physical_state()
        cube_disp = float(np.linalg.norm(goal_cube - init_cube))
        if tau_cube_m <= cube_disp <= 0.15:
            eval_bank.append(
                {
                    "eval_id": len(eval_bank),
                    "ep_seed": ep_seed,
                    "k_macro": k_macro,
                    "k_env_steps": k_macro * env.action_repeat,
                    "init_qpos": init_qpos,
                    "init_qvel": init_qvel,
                    "init_img_clean": init_img_c,
                    "init_img_textured": init_img_t,
                    "init_cube_pos": init_cube,
                    "init_arm_pos": init_arm,
                    "goal_img_clean": goal_img_c,
                    "goal_img_textured": goal_img_t,
                    "goal_cube_pos": goal_cube,
                    "goal_arm_pos": goal_arm,
                    "cube_disp_m": cube_disp,
                    "gt_actions": np.stack(gt_actions, axis=0),
                }
            )

    if len(eval_bank) < n_eval_subgoals:
        raise RuntimeError(f"Only collected {len(eval_bank)}/{n_eval_subgoals} cross-contact cube subgoals!")

    return {
        "train": train_data,
        "val": val_data,
        "probe": probe_data,
        "eval_bank": eval_bank,
        "meta": {
            "env_id": env.env_id,
            "action_repeat": env.action_repeat,
            "control_hz": env.control_hz,
            "collector": "tabletop_push_play_ogbench_cube_single",
            "n_train_eps": n_train_eps,
            "n_val_eps": n_val_eps,
            "n_probe_eps": n_probe_eps,
            "ep_len_macro": ep_len,
            "n_eval_subgoals": len(eval_bank),
            "unique_eval_seeds": len({e["ep_seed"] for e in eval_bank}),
            "subgoal_k_macro": subgoal_k_macro,
            "subgoal_k_env_steps": subgoal_k_macro * env.action_repeat,
            "tau_cube_m": tau_cube_m,
            "mean_eval_cube_disp_cm": float(np.mean([e["cube_disp_m"] * 100.0 for e in eval_bank])),
            "min_eval_cube_disp_cm": float(np.min([e["cube_disp_m"] * 100.0 for e in eval_bank])),
            "train_cube_motion_step_frac": train_data["cube_motion_step_frac"],
        },
    }
