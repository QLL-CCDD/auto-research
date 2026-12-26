#!/usr/bin/env python3
"""Shifted MuJoCo environments with exact state snapshot/restore for AR104-13 Part 0A.

Supports:
  1. DMControl `walker-walk`: nominal, `right_knee_0.0x` (dead), `right_knee_0.15x` (crippled)
  2. DMControl `cheetah-run`: nominal, `rear_thigh_0.15x_mass_2.5x`, `rear_thigh_0.0x_mass_2.5x`
  3. Meta-World-v3 (`metaworld 3.1.2`) `push-v3`: nominal, `obj_mass_3.0x_fric_0.25x`

All environments enforce exact action_repeat=2 matching official TD-MPC2, exact
zero t=0 leakage between nominal and shifted regimes, and bit-exact MuJoCo state
save/restore for Oracle shifted-dynamics planning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class TaskShiftSpec:
    task_id: str
    suite: str  # "dmcontrol" or "metaworld"
    env_name: str
    shift_name: str
    shift_params: dict[str, Any]
    episode_length: int
    action_repeat: int
    control_hz: float
    ckpt_filename: str


PART0A_SPECS: dict[str, TaskShiftSpec] = {
    "walker_nominal": TaskShiftSpec(
        task_id="walker-walk",
        suite="dmcontrol",
        env_name="walker-walk",
        shift_name="nominal",
        shift_params={},
        episode_length=500,
        action_repeat=2,
        control_hz=20.0,
        ckpt_filename="walker-walk-1.pt",
    ),
    "walker_rknee_0.0x": TaskShiftSpec(
        task_id="walker-walk",
        suite="dmcontrol",
        env_name="walker-walk",
        shift_name="right_knee_0.0x",
        shift_params={"actuator_scales": {"right_knee": 0.0}},
        episode_length=500,
        action_repeat=2,
        control_hz=20.0,
        ckpt_filename="walker-walk-1.pt",
    ),
    "walker_rknee_0.15x": TaskShiftSpec(
        task_id="walker-walk",
        suite="dmcontrol",
        env_name="walker-walk",
        shift_name="right_knee_0.15x",
        shift_params={"actuator_scales": {"right_knee": 0.15}},
        episode_length=500,
        action_repeat=2,
        control_hz=20.0,
        ckpt_filename="walker-walk-1.pt",
    ),
    "walker_rknee_0.0x_mass2.0x": TaskShiftSpec(
        task_id="walker-walk",
        suite="dmcontrol",
        env_name="walker-walk",
        shift_name="right_knee_0.0x_mass_2.0x",
        shift_params={"actuator_scales": {"right_knee": 0.0}, "body_mass_scale": 2.0},
        episode_length=500,
        action_repeat=2,
        control_hz=20.0,
        ckpt_filename="walker-walk-1.pt",
    ),
    "quadruped_nominal": TaskShiftSpec(
        task_id="quadruped-walk",
        suite="dmcontrol",
        env_name="quadruped-walk",
        shift_name="nominal",
        shift_params={},
        episode_length=500,
        action_repeat=2,
        control_hz=25.0,
        ckpt_filename="quadruped-walk-1.pt",
    ),
    "quadruped_frleg_0.0x": TaskShiftSpec(
        task_id="quadruped-walk",
        suite="dmcontrol",
        env_name="quadruped-walk",
        shift_name="front_right_leg_0.0x",
        shift_params={
            "actuator_scales": {
                "yaw_front_right": 0.0,
                "lift_front_right": 0.0,
                "extend_front_right": 0.0,
            }
        },
        episode_length=500,
        action_repeat=2,
        control_hz=25.0,
        ckpt_filename="quadruped-walk-1.pt",
    ),
    "quadruped_frleg_0.0x_mass2.5x": TaskShiftSpec(
        task_id="quadruped-walk",
        suite="dmcontrol",
        env_name="quadruped-walk",
        shift_name="front_right_leg_0.0x_mass_2.5x",
        shift_params={
            "actuator_scales": {
                "yaw_front_right": 0.0,
                "lift_front_right": 0.0,
                "extend_front_right": 0.0,
            },
            "body_mass_scale": 2.5,
        },
        episode_length=500,
        action_repeat=2,
        control_hz=25.0,
        ckpt_filename="quadruped-walk-1.pt",
    ),
    "cheetah_nominal": TaskShiftSpec(
        task_id="cheetah-run",
        suite="dmcontrol",
        env_name="cheetah-run",
        shift_name="nominal",
        shift_params={},
        episode_length=500,
        action_repeat=2,
        control_hz=50.0,
        ckpt_filename="cheetah-run-1.pt",
    ),
    "cheetah_bthigh_0.15x_mass2.5x": TaskShiftSpec(
        task_id="cheetah-run",
        suite="dmcontrol",
        env_name="cheetah-run",
        shift_name="rear_thigh_0.15x_mass_2.5x",
        shift_params={"actuator_scales": {"bthigh": 0.15}, "body_mass_scale": 2.5},
        episode_length=500,
        action_repeat=2,
        control_hz=50.0,
        ckpt_filename="cheetah-run-1.pt",
    ),
    "cheetah_bthigh_0.0x_mass2.5x": TaskShiftSpec(
        task_id="cheetah-run",
        suite="dmcontrol",
        env_name="cheetah-run",
        shift_name="rear_thigh_0.0x_mass_2.5x",
        shift_params={"actuator_scales": {"bthigh": 0.0}, "body_mass_scale": 2.5},
        episode_length=500,
        action_repeat=2,
        control_hz=50.0,
        ckpt_filename="cheetah-run-1.pt",
    ),
    "push_v3_nominal": TaskShiftSpec(
        task_id="push-v3",
        suite="metaworld",
        env_name="push-v3",
        shift_name="nominal",
        shift_params={},
        episode_length=100,
        action_repeat=2,
        control_hz=40.0,
        ckpt_filename="mw-push-1.pt",
    ),
    "push_v3_mass3.0x_fric0.25x": TaskShiftSpec(
        task_id="push-v3",
        suite="metaworld",
        env_name="push-v3",
        shift_name="obj_mass_3.0x_fric_0.25x",
        shift_params={"obj_mass_scale": 3.0, "obj_friction_scale": 0.25},
        episode_length=100,
        action_repeat=2,
        control_hz=40.0,
        ckpt_filename="mw-push-1.pt",
    ),
}


class ShiftedDMCEnv:
    def __init__(self, spec: TaskShiftSpec, seed: int = 1):
        from dm_control import suite
        from dm_control.suite.wrappers import action_scale

        self.spec = spec
        self.seed = int(seed)
        domain, task = spec.env_name.split("-", 1)
        base_env = suite.load(domain, task, task_kwargs={"random": self.seed}, visualize_reward=False)
        self._base_env = base_env
        self._env = action_scale.Wrapper(base_env, minimum=-1.0, maximum=1.0)
        # Snapshot nominal model parameters so reset() settles under identical nominal physics (zero t=0 leakage)
        m = base_env.physics.model
        self._nom_actuator_gear = m.actuator_gear.copy()
        self._nom_body_mass = m.body_mass.copy()
        self._nom_body_inertia = m.body_inertia.copy()
        self._apply_shift()
        self.action_spec_dtype = self._env.action_spec().dtype
        self.action_dim = int(self._env.action_spec().shape[0])
        self.obs_dim = int(sum(int(np.prod(v.shape)) if v.shape else 1 for v in self._env.observation_spec().values()))
        self.max_steps = int(spec.episode_length)
        self._step_count = 0

    def _restore_nominal(self) -> None:
        m = self._base_env.physics.model
        m.actuator_gear[:] = self._nom_actuator_gear
        m.body_mass[:] = self._nom_body_mass
        m.body_inertia[:] = self._nom_body_inertia
        mujoco.mj_setConst(m.ptr, self._base_env.physics.data.ptr)

    def _apply_shift(self) -> None:
        params = self.spec.shift_params
        if not params:
            return
        m = self._base_env.physics.model
        for act_name, scale in params.get("actuator_scales", {}).items():
            idx = m.name2id(act_name, "actuator")
            m.actuator_gear[idx, :] = self._nom_actuator_gear[idx, :] * float(scale)
        if "body_mass_scale" in params:
            sc = float(params["body_mass_scale"])
            m.body_mass[1:] = self._nom_body_mass[1:] * sc
            m.body_inertia[1:] = self._nom_body_inertia[1:] * sc
            mujoco.mj_setConst(m.ptr, self._base_env.physics.data.ptr)

    def _obs_to_array(self, obs_dict: dict[str, Any]) -> np.ndarray:
        return np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in obs_dict.values()], dtype=np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._base_env.task._random = np.random.RandomState(int(seed))
        self._step_count = 0
        # Settle episode under nominal physics -> exact 0.0 t=0 leakage, then apply abrupt shift at t=0+
        self._restore_nominal()
        ts = self._env.reset()
        obs0 = self._obs_to_array(ts.observation)
        self._apply_shift()
        return obs0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=self.action_spec_dtype), -1.0, 1.0)
        total_r = 0.0
        for _ in range(self.spec.action_repeat):
            ts = self._env.step(act)
            total_r += float(ts.reward or 0.0)
        self._step_count += 1
        done = self._step_count >= self.max_steps
        return self._obs_to_array(ts.observation), total_r, done, {"success": 0.0}

    def get_sim_state(self) -> dict[str, Any]:
        p = self._base_env.physics
        return {
            "state": p.get_state().copy(),
            "time": float(p.data.time),
            "ctrl": p.data.ctrl.copy(),
            "step_count": int(self._step_count),
        }

    def set_sim_state(self, snap: dict[str, Any]) -> None:
        p = self._base_env.physics
        with p.reset_context():
            p.set_state(snap["state"])
            p.data.time = float(snap["time"])
            p.data.ctrl[:] = snap["ctrl"]
        self._step_count = int(snap["step_count"])

    def parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": 1.0,
            "control_hz": self.spec.control_hz,
        }


class ShiftedMetaWorldV3Env:
    """Meta-World-v3 (metaworld 3.1.2) wrapper matching TD-MPC2 action_repeat=2 & zero t=0 leakage."""

    def __init__(self, spec: TaskShiftSpec, seed: int = 1, init_zero_step: bool = False):
        import metaworld

        self.spec = spec
        self.seed = int(seed)
        self.init_zero_step = bool(init_zero_step)
        mt1 = metaworld.MT1(spec.env_name, seed=self.seed)
        self._tasks = list(mt1.train_tasks)
        self._env = mt1.train_classes[spec.env_name]()
        self._env.set_task(self._tasks[0])
        m = self._env.unwrapped.model
        self._nom_body_mass = m.body_mass.copy()
        self._nom_body_inertia = m.body_inertia.copy()
        self._nom_geom_friction = m.geom_friction.copy()
        self._nom_geom_priority = m.geom_priority.copy()
        self._apply_shift()
        self.action_dim = int(self._env.action_space.shape[0])
        self.obs_dim = int(self._env.observation_space.shape[0])
        self.max_steps = int(spec.episode_length)
        self._step_count = 0
        self._task_idx = 0

    def _restore_nominal(self) -> None:
        u = self._env.unwrapped
        m, d = u.model, u.data
        m.body_mass[:] = self._nom_body_mass
        m.body_inertia[:] = self._nom_body_inertia
        m.geom_friction[:] = self._nom_geom_friction
        m.geom_priority[:] = self._nom_geom_priority
        mujoco.mj_setConst(m, d)

    def _apply_shift(self) -> None:
        params = self.spec.shift_params
        if not params:
            return
        u = self._env.unwrapped
        m, d = u.model, u.data
        if "obj_mass_scale" in params:
            sc = float(params["obj_mass_scale"])
            obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
            assert obj_bid >= 0, "Body 'obj' not found in Meta-World push-v3"
            m.body_mass[obj_bid] = self._nom_body_mass[obj_bid] * sc
            m.body_inertia[obj_bid] = self._nom_body_inertia[obj_bid] * sc
            mujoco.mj_setConst(m, d)
        if "obj_friction_scale" in params:
            fsc = float(params["obj_friction_scale"])
            obj_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "objGeom")
            assert obj_gid >= 0, "Geom 'objGeom' not found in Meta-World push-v3"
            m.geom_friction[obj_gid] = self._nom_geom_friction[obj_gid] * fsc
            # Set priority=1 so MuJoCo uses objGeom's reduced friction rather than max(table=1.0, obj=0.25)
            m.geom_priority[obj_gid] = 1

    def reset(self, seed: int | None = None, task_idx: int | None = None) -> np.ndarray:
        if task_idx is not None:
            self._task_idx = int(task_idx) % len(self._tasks)
        elif seed is not None:
            self._task_idx = int(seed) % len(self._tasks)
        self._restore_nominal()
        self._env.set_task(self._tasks[self._task_idx])
        obs, _ = self._env.reset(seed=int(seed) if seed is not None else self.seed)
        if self.init_zero_step:
            self._env.step(np.zeros(self.action_dim, dtype=np.float32))
        self._apply_shift()
        self._step_count = 0
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        total_r = 0.0
        ep_success = 0.0
        last_info: dict[str, Any] = {}
        for _ in range(self.spec.action_repeat):
            obs, r, _term, _trunc, info = self._env.step(act.copy())
            total_r += float(r)
            ep_success = max(ep_success, float(info.get("success", 0.0)))
            last_info = dict(info)
        self._step_count += 1
        done = self._step_count >= self.max_steps
        last_info["success"] = ep_success
        return np.asarray(obs, dtype=np.float32), total_r, done, last_info

    def get_sim_state(self) -> dict[str, Any]:
        u = self._env.unwrapped
        d = u.data
        return {
            "task_idx": int(self._task_idx),
            "qpos": d.qpos.copy(),
            "qvel": d.qvel.copy(),
            "qacc_warmstart": d.qacc_warmstart.copy(),
            "act": d.act.copy() if d.act.size > 0 else np.empty(0, dtype=np.float64),
            "ctrl": d.ctrl.copy(),
            "mocap_pos": d.mocap_pos.copy(),
            "mocap_quat": d.mocap_quat.copy(),
            "time": float(d.time),
            "curr_path_length": int(u.curr_path_length),
            "prev_obs": u._prev_obs.copy() if hasattr(u, "_prev_obs") and u._prev_obs is not None else None,
            "tcp_center": u.tcp_center.copy() if hasattr(u, "tcp_center") else None,
            "step_count": int(self._step_count),
        }

    def set_sim_state(self, snap: dict[str, Any]) -> None:
        if snap["task_idx"] != self._task_idx:
            self._task_idx = int(snap["task_idx"])
            self._env.set_task(self._tasks[self._task_idx])
            self._env.reset(seed=self.seed)
        u = self._env.unwrapped
        d = u.data
        d.qpos[:] = snap["qpos"]
        d.qvel[:] = snap["qvel"]
        d.qacc_warmstart[:] = snap["qacc_warmstart"]
        if snap["act"].size > 0:
            d.act[:] = snap["act"]
        d.ctrl[:] = snap["ctrl"]
        d.mocap_pos[:] = snap["mocap_pos"]
        d.mocap_quat[:] = snap["mocap_quat"]
        d.time = float(snap["time"])
        u.curr_path_length = int(snap["curr_path_length"])
        if snap["prev_obs"] is not None:
            u._prev_obs = snap["prev_obs"].copy()
        mujoco.mj_forward(u.model, d)
        self._step_count = int(snap["step_count"])

    def parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": 1.0,
            "control_hz": self.spec.control_hz,
        }


def make_env(spec: TaskShiftSpec, seed: int = 1, init_zero_step: bool = False):
    if spec.suite == "dmcontrol":
        return ShiftedDMCEnv(spec, seed=seed)
    if spec.suite == "metaworld":
        return ShiftedMetaWorldV3Env(spec, seed=seed, init_zero_step=init_zero_step)
    raise ValueError(f"Unknown suite: {spec.suite}")
