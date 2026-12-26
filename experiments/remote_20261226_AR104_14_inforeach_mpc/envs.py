#!/usr/bin/env python3
"""Real DMControl and Meta-World 3.1.2 environment wrappers with exact MuJoCo state restore.

Strictly online RL environments (zero offline datasets, zero demonstrations).
Transparently logs native reward structure and binary sparse reward definition.
"""
from __future__ import annotations

import copy
import importlib.metadata
from typing import Any

import mujoco
import numpy as np


def get_env_versions() -> dict[str, str]:
    versions: dict[str, str] = {"mujoco": getattr(mujoco, "__version__", "unknown")}
    for pkg in ("dm-control", "metaworld", "gymnasium", "torch"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "unavailable"
    return versions


class DMCWrapper:
    """Wrapper for real DeepMind Control Suite tasks with exact physics state snapshot/restore."""

    def __init__(
        self,
        domain: str,
        task: str,
        seed: int = 101,
        action_repeat: int = 2,
        max_steps: int = 500,
    ) -> None:
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.name = f"{domain}-{task.replace('_', '-')}"
        self.seed = int(seed)
        self.action_repeat = int(action_repeat)
        self.max_steps = int(max_steps)
        self.env = suite.load(domain, task, task_kwargs={"random": self.seed})
        ts = self.env.reset()
        self._obs_keys = sorted(ts.observation.keys())
        obs0 = self._flatten_obs(ts.observation)
        self.obs_dim = int(obs0.shape[0])
        spec = self.env.action_spec()
        self.action_dim = int(spec.shape[0])
        self.action_low = np.asarray(spec.minimum, dtype=np.float32)
        self.action_high = np.asarray(spec.maximum, dtype=np.float32)
        self.action_limit = float(np.max(np.abs(self.action_high)))
        self.control_hz = float(1.0 / (self.env.control_timestep() * self.action_repeat))
        self.step_count = 0
        self._last_ts = ts

    def _flatten_obs(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        parts = [np.asarray(obs_dict[k], dtype=np.float32).ravel() for k in self._obs_keys]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
            if hasattr(self.env, "_task") and hasattr(self.env._task, "_random"):
                self.env._task._random = np.random.RandomState(self.seed)
        ts = self.env.reset()
        self._last_ts = ts
        self.step_count = 0
        return self._flatten_obs(ts.observation), self.get_physics_metrics()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), self.action_low, self.action_high)
        total_reward = 0.0
        ts = self._last_ts
        for _ in range(self.action_repeat):
            ts = self.env.step(act)
            total_reward += float(ts.reward or 0.0)
            if ts.last():
                break
        self._last_ts = ts
        self.step_count += 1
        terminated = False
        truncated = bool(ts.last() or self.step_count >= self.max_steps)
        info = self.get_physics_metrics()
        info["native_reward"] = float(total_reward)
        info["success"] = float(total_reward > 0.0) if "sparse" in self.task else 0.0
        return self._flatten_obs(ts.observation), float(total_reward), terminated, truncated, info

    def get_physics_metrics(self) -> dict[str, float]:
        phys = self.env.physics
        metrics: dict[str, float] = {
            "qpos_norm": float(np.linalg.norm(phys.data.qpos)),
            "qvel_norm": float(np.linalg.norm(phys.data.qvel)),
        }
        if self.domain == "dog":
            tph = np.asarray(phys.torso_pelvis_height(), dtype=np.float64).ravel()
            upright_arr = np.asarray(phys.upright(), dtype=np.float64).ravel()
            upright = float(upright_arr.mean())
            torso_h = float(tph[0])
            pelvis_h = float(tph[1]) if tph.size > 1 else torso_h
            fallen = float((torso_h < 0.25) or (upright < 0.50))
            metrics.update(
                {
                    "torso_height": torso_h,
                    "pelvis_height": pelvis_h,
                    "upright": upright,
                    "upright_min": float(upright_arr.min()),
                    "fallen": fallen,
                }
            )
        elif self.domain == "cartpole":
            qpos = np.asarray(phys.data.qpos, dtype=np.float64)
            metrics.update(
                {
                    "cart_x": float(qpos[0]),
                    "pole_cos": float(np.cos(qpos[1])),
                    "fallen": 0.0,
                }
            )
        else:
            metrics["fallen"] = 0.0
        return metrics

    def get_state_snapshot(self) -> dict[str, Any]:
        d = self.env.physics.data
        return {
            "state": self.env.physics.get_state().copy(),
            "ctrl": d.ctrl.copy(),
            "act": d.act.copy() if d.act.size else np.empty(0, dtype=np.float64),
            "qacc_warmstart": d.qacc_warmstart.copy(),
            "time": float(d.time),
            "step_count": int(self.step_count),
            "obs": self._flatten_obs(self._last_ts.observation).copy(),
        }

    def restore_state_snapshot(self, snap: dict[str, Any]) -> np.ndarray:
        phys = self.env.physics
        with phys.reset_context():
            phys.set_state(snap["state"].copy())
            phys.data.ctrl[:] = snap["ctrl"]
            if snap["act"].size:
                phys.data.act[:] = snap["act"]
            phys.data.qacc_warmstart[:] = snap["qacc_warmstart"]
            phys.data.time = snap["time"]
        self.step_count = int(snap["step_count"])
        obs = self._flatten_obs(self.env.task.get_observation(phys))
        return obs

    def arm_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": round(self.control_hz, 4),
        }


class MetaWorldWrapper:
    """Wrapper for real Meta-World 3.1.2 MT1 tasks (dense or exact binary sparse)."""

    def __init__(
        self,
        task_name: str = "peg-insert-side-v3",
        sparse: bool = False,
        seed: int = 101,
        action_repeat: int = 2,
        max_steps: int = 250,
    ) -> None:
        import metaworld

        self.base_task_name = task_name
        self.sparse = bool(sparse)
        self.name = f"{task_name}-sparse" if sparse else task_name
        self.seed = int(seed)
        self.action_repeat = int(action_repeat)
        self.max_steps = int(max_steps)

        mt1 = metaworld.MT1(task_name, seed=self.seed)
        self._tasks = mt1.train_tasks
        self.env = mt1.train_classes[task_name]()
        self.env.set_task(self._tasks[0])
        obs0, _ = self.env.reset(seed=self.seed)
        self.obs_dim = int(np.asarray(obs0).shape[0])
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_low = np.asarray(self.env.action_space.low, dtype=np.float32)
        self.action_high = np.asarray(self.env.action_space.high, dtype=np.float32)
        self.action_limit = float(np.max(np.abs(self.action_high)))
        self.control_hz = float(1.0 / (float(self.env.dt) * self.action_repeat))
        self.step_count = 0
        self.native_reward_meta = {
            "metaworld_version": importlib.metadata.version("metaworld"),
            "base_task": task_name,
            "reward_function_version": getattr(self.env, "reward_function_version", "unknown"),
            "native_reward_type": "dense_shaped_v2_range_0_to_10",
            "sparse_enabled": self.sparse,
            "sparse_definition": (
                "r_sparse = 1.0 if float(info.get('success', 0.0)) >= 0.5 else 0.0 "
                "(summed over action_repeat substeps, zero dense shaping)"
                if self.sparse
                else "native_v2_dense_reward"
            ),
        }

    def reset(self, seed: int | None = None, task_idx: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        self.env.set_task(self._tasks[int(task_idx) % len(self._tasks)])
        obs, _ = self.env.reset(seed=self.seed)
        self.step_count = 0
        return np.asarray(obs, dtype=np.float32), self.get_physics_metrics()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        total_reward = 0.0
        total_native = 0.0
        any_success = 0.0
        last_info: dict[str, Any] = {}
        obs = None
        for _ in range(self.action_repeat):
            obs, rew, term, trunc, info = self.env.step(act)
            succ = float(info.get("success", 0.0))
            any_success = max(any_success, succ)
            total_native += float(rew)
            if self.sparse:
                total_reward += 1.0 if succ >= 0.5 else 0.0
            else:
                total_reward += float(rew)
            last_info = info
        self.step_count += 1
        terminated = False
        truncated = bool(self.step_count >= self.max_steps)
        metrics = self.get_physics_metrics()
        metrics["native_reward"] = float(total_native)
        metrics["success"] = float(any_success)
        metrics["obj_to_target"] = float(last_info.get("obj_to_target", 0.0))
        metrics["grasp_success"] = float(last_info.get("grasp_success", 0.0))
        return np.asarray(obs, dtype=np.float32), float(total_reward), terminated, truncated, metrics

    def get_physics_metrics(self) -> dict[str, float]:
        d = self.env.data
        obs = np.asarray(self.env._get_obs(), dtype=np.float64)
        tcp = obs[0:3]
        obj = obs[4:7]
        tcp_to_obj = float(np.linalg.norm(tcp - obj))
        # Physical instability / workspace blowup proxy for contact manipulation:
        # high joint/object velocity spike or peg knocked out of workspace
        vel_norm = float(np.linalg.norm(d.qvel))
        obj_out = float(abs(obj[0]) > 0.5 or abs(obj[1] - 0.6) > 0.5 or obj[2] < -0.05 or obj[2] > 0.6)
        return {
            "qpos_norm": float(np.linalg.norm(d.qpos)),
            "qvel_norm": vel_norm,
            "tcp_to_obj": tcp_to_obj,
            "obj_z": float(obj[2]),
            "fallen": float(obj_out > 0.5 or vel_norm > 25.0),
        }

    def get_state_snapshot(self) -> dict[str, Any]:
        d = self.env.data
        return {
            "env_state": copy.deepcopy(self.env.get_env_state()),
            "qpos": d.qpos.copy(),
            "qvel": d.qvel.copy(),
            "mocap_pos": d.mocap_pos.copy(),
            "mocap_quat": d.mocap_quat.copy(),
            "ctrl": d.ctrl.copy(),
            "act": d.act.copy() if d.act.size else np.empty(0, dtype=np.float64),
            "qacc_warmstart": d.qacc_warmstart.copy(),
            "time": float(d.time),
            "prev_obs": self.env._prev_obs.copy() if getattr(self.env, "_prev_obs", None) is not None else None,
            "last_stable_obs": (
                self.env._last_stable_obs.copy()
                if getattr(self.env, "_last_stable_obs", None) is not None
                else None
            ),
            "curr_path_length": int(getattr(self.env, "curr_path_length", 0)),
            "step_count": int(self.step_count),
            "obs": np.asarray(self.env._get_obs(), dtype=np.float32).copy(),
        }

    def restore_state_snapshot(self, snap: dict[str, Any]) -> np.ndarray:
        self.env.set_env_state(copy.deepcopy(snap["env_state"]))
        d = self.env.data
        d.qpos[:] = snap["qpos"]
        d.qvel[:] = snap["qvel"]
        d.mocap_pos[:] = snap["mocap_pos"]
        d.mocap_quat[:] = snap["mocap_quat"]
        d.ctrl[:] = snap["ctrl"]
        if snap["act"].size:
            d.act[:] = snap["act"]
        d.qacc_warmstart[:] = snap["qacc_warmstart"]
        d.time = snap["time"]
        mujoco.mj_forward(self.env.model, d)
        if snap["prev_obs"] is not None:
            self.env._prev_obs = snap["prev_obs"].copy()
        if snap["last_stable_obs"] is not None:
            self.env._last_stable_obs = snap["last_stable_obs"].copy()
        self.env.curr_path_length = int(snap["curr_path_length"])
        self.step_count = int(snap["step_count"])
        return np.asarray(self.env._get_obs(), dtype=np.float32)

    def arm_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": round(self.control_hz, 4),
        }


def make_env(task_id: str, seed: int = 101) -> DMCWrapper | MetaWorldWrapper:
    if task_id == "cartpole-swingup-sparse":
        return DMCWrapper("cartpole", "swingup_sparse", seed=seed, action_repeat=2, max_steps=500)
    if task_id == "dog-trot":
        return DMCWrapper("dog", "trot", seed=seed, action_repeat=2, max_steps=500)
    if task_id == "cheetah-run":
        return DMCWrapper("cheetah", "run", seed=seed, action_repeat=2, max_steps=500)
    mw_tasks = (
        "peg-insert-side-v3",
        "button-press-v3",
        "drawer-close-v3",
        "window-open-v3",
    )
    for base in mw_tasks:
        if task_id == base:
            return MetaWorldWrapper(base, sparse=False, seed=seed, action_repeat=2, max_steps=250)
        if task_id == f"{base}-sparse":
            return MetaWorldWrapper(base, sparse=True, seed=seed, action_repeat=2, max_steps=250)
    raise ValueError(f"Unknown task_id: {task_id}")
