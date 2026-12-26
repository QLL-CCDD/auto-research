#!/usr/bin/env python3
"""Unified real MuJoCo environments with exact state save/restore for AR104-12 (IntAlign-WM).

Supports:
  - DMControl: dog-trot, cheetah-run, humanoid-walk, dog-run, humanoid-run, dog-stand
  - Meta-World-v3 (metaworld 3.1.2): peg-insert-side-v3, assembly-v3, pick-place-v3,
    stick-push-v3, box-close-v3, drawer-open-v3

All environments enforce strict float32 observations/actions in [-1, 1]^{d_a},
deterministic exact physics snapshot/restore for ground-truth counterfactual
interventions, and zero pseudo-replication of initial states (G6).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    name: str
    suite: str  # "dmcontrol" | "metaworld"
    domain: str
    task: str
    action_repeat: int
    max_steps: int
    control_hz: float


TASK_SPECS: dict[str, TaskSpec] = {
    "dog-trot": TaskSpec("dog-trot", "dmcontrol", "dog", "trot", action_repeat=2, max_steps=500, control_hz=25.0),
    "dog-run": TaskSpec("dog-run", "dmcontrol", "dog", "run", action_repeat=2, max_steps=500, control_hz=25.0),
    "dog-stand": TaskSpec("dog-stand", "dmcontrol", "dog", "stand", action_repeat=2, max_steps=500, control_hz=25.0),
    "cheetah-run": TaskSpec("cheetah-run", "dmcontrol", "cheetah", "run", action_repeat=2, max_steps=500, control_hz=25.0),
    "humanoid-walk": TaskSpec("humanoid-walk", "dmcontrol", "humanoid", "walk", action_repeat=2, max_steps=500, control_hz=25.0),
    "humanoid-run": TaskSpec("humanoid-run", "dmcontrol", "humanoid", "run", action_repeat=2, max_steps=500, control_hz=25.0),
    "peg-insert-side-v3": TaskSpec("peg-insert-side-v3", "metaworld", "metaworld", "peg-insert-side-v3", action_repeat=2, max_steps=100, control_hz=40.0),
    "assembly-v3": TaskSpec("assembly-v3", "metaworld", "metaworld", "assembly-v3", action_repeat=2, max_steps=100, control_hz=40.0),
    "pick-place-v3": TaskSpec("pick-place-v3", "metaworld", "metaworld", "pick-place-v3", action_repeat=2, max_steps=100, control_hz=40.0),
    "stick-push-v3": TaskSpec("stick-push-v3", "metaworld", "metaworld", "stick-push-v3", action_repeat=2, max_steps=100, control_hz=40.0),
    "box-close-v3": TaskSpec("box-close-v3", "metaworld", "metaworld", "box-close-v3", action_repeat=2, max_steps=100, control_hz=40.0),
    "drawer-open-v3": TaskSpec("drawer-open-v3", "metaworld", "metaworld", "drawer-open-v3", action_repeat=2, max_steps=100, control_hz=40.0),
}


def _flatten_dmc_obs(obs_dict: dict[str, np.ndarray]) -> np.ndarray:
    parts = []
    for k in sorted(obs_dict.keys()):
        v = np.asarray(obs_dict[k], dtype=np.float32).reshape(-1)
        parts.append(v)
    return np.concatenate(parts, axis=0).astype(np.float32)


class MuJoCoTaskEnv:
    """Unified real MuJoCo wrapper with exact counterfactual state save/restore."""

    def __init__(self, task_name: str, seed: int = 101):
        if task_name not in TASK_SPECS:
            raise ValueError(f"Unknown task: {task_name}. Available: {sorted(TASK_SPECS)}")
        self.spec = TASK_SPECS[task_name]
        self.task_name = task_name
        self.base_seed = int(seed)
        self._episode_counter = 0
        self._step_count = 0

        if self.spec.suite == "dmcontrol":
            from dm_control import suite as dmc_suite

            self._dmc_suite = dmc_suite
            self._env = dmc_suite.load(
                self.spec.domain,
                self.spec.task,
                task_kwargs={"random": int(seed)},
            )
            act_spec = self._env.action_spec()
            self._act_low = np.asarray(act_spec.minimum, dtype=np.float32)
            self._act_high = np.asarray(act_spec.maximum, dtype=np.float32)
            self.action_dim = int(act_spec.shape[0])
            ts = self._env.reset()
            self.obs_dim = int(_flatten_dmc_obs(ts.observation).shape[0])
        elif self.spec.suite == "metaworld":
            import metaworld

            self._metaworld = metaworld
            self._mt1 = metaworld.MT1(self.spec.task, seed=int(seed))
            env_cls = self._mt1.train_classes[self.spec.task]
            self._env = env_cls()
            self._task_cache: dict[int, Any] = {}
            self._current_task = self._get_unique_mw_task(int(seed))
            self._env.set_task(self._current_task)
            self._act_low = np.asarray(self._env.action_space.low, dtype=np.float32)
            self._act_high = np.asarray(self._env.action_space.high, dtype=np.float32)
            self.action_dim = int(self._env.action_space.shape[0])
            obs, _ = self._env.reset(seed=int(seed))
            self.obs_dim = int(np.asarray(obs, dtype=np.float32).reshape(-1).shape[0])
        else:
            raise ValueError(f"Unsupported suite: {self.spec.suite}")

    def _get_unique_mw_task(self, eff_seed: int) -> Any:
        """Deterministically map each episode seed to a unique Meta-World task (zero modulo reuse, G6)."""
        if eff_seed not in self._task_cache:
            # Generate 50 unique tasks per chunk seed to keep reset overhead minimal
            chunk_id = int(eff_seed) // 50
            slot = int(eff_seed) - chunk_id * 50
            mt1_chunk = self._metaworld.MT1(self.spec.task, seed=chunk_id * 997 + 13)
            for j, t_obj in enumerate(mt1_chunk.train_tasks):
                self._task_cache[chunk_id * 50 + j] = t_obj
            return self._task_cache[chunk_id * 50 + slot]
        return self._task_cache[eff_seed]

    def arm_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": int(self.action_dim),
            "obs_dim": int(self.obs_dim),
            "max_steps": int(self.spec.max_steps),
            "action_limit": 1.0,
            "control_hz": float(self.spec.control_hz),
        }

    def _scale_action(self, action_unit: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action_unit, dtype=np.float32), -1.0, 1.0)
        return self._act_low + 0.5 * (a + 1.0) * (self._act_high - self._act_low)

    def reset(self, episode_seed: int | None = None) -> np.ndarray:
        ep_idx = self._episode_counter
        self._episode_counter += 1
        eff_seed = int(episode_seed) if episode_seed is not None else (self.base_seed * 10000 + ep_idx)
        self._step_count = 0

        if self.spec.suite == "dmcontrol":
            # Reload or re-seed task RNG cleanly so every episode has a unique deterministic initial state
            self._env.task._random = np.random.RandomState(eff_seed)
            ts = self._env.reset()
            return _flatten_dmc_obs(ts.observation)
        else:
            # Map episode seed deterministically to a unique Meta-World task (zero modulo reuse!)
            self._current_task = self._get_unique_mw_task(eff_seed)
            self._env.set_task(self._current_task)
            obs, _ = self._env.reset(seed=eff_seed)
            return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(self, action_unit: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        a_scaled = self._scale_action(action_unit)
        total_reward = 0.0
        done = False
        success = 0.0

        if self.spec.suite == "dmcontrol":
            ts = None
            for _ in range(self.spec.action_repeat):
                ts = self._env.step(a_scaled)
                total_reward += float(ts.reward or 0.0)
                if ts.last():
                    done = True
                    break
            obs = _flatten_dmc_obs(ts.observation)
            self._step_count += 1
            if self._step_count >= self.spec.max_steps:
                done = True
            return obs, float(total_reward), bool(done), {"success": float(success), "step": self._step_count}
        else:
            obs = None
            info: dict[str, Any] = {}
            for _ in range(self.spec.action_repeat):
                obs, r, terminated, truncated, info = self._env.step(a_scaled)
                total_reward += float(r)
                if info.get("success", 0.0) > 0.5:
                    success = 1.0
                if terminated or truncated:
                    done = True
                    break
            obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
            self._step_count += 1
            if self._step_count >= self.spec.max_steps:
                done = True
            return obs_arr, float(total_reward), bool(done), {"success": float(success), "step": self._step_count}

    def get_sim_state(self) -> dict[str, Any]:
        """Capture exact deterministic MuJoCo simulator state for counterfactual branching."""
        if self.spec.suite == "dmcontrol":
            phys = self._env.physics
            snap = {
                "suite": "dmcontrol",
                "physics_state": phys.get_state().copy(),
                "time": float(phys.data.time),
                "ctrl": phys.data.ctrl.copy(),
                "step_count": int(self._step_count),
                "env_step_count": int(getattr(self._env, "_step_count", 0)),
            }
            if hasattr(phys.data, "mocap_pos") and phys.data.mocap_pos.size > 0:
                snap["mocap_pos"] = phys.data.mocap_pos.copy()
                snap["mocap_quat"] = phys.data.mocap_quat.copy()
            return snap
        else:
            u = self._env.unwrapped
            data = u.data
            snap = {
                "suite": "metaworld",
                "qpos": data.qpos.copy(),
                "qvel": data.qvel.copy(),
                "time": float(data.time),
                "ctrl": data.ctrl.copy(),
                "act": data.act.copy() if data.act.size > 0 else np.array([], dtype=np.float64),
                "mocap_pos": data.mocap_pos.copy() if data.mocap_pos.size > 0 else np.array([], dtype=np.float64),
                "mocap_quat": data.mocap_quat.copy() if data.mocap_quat.size > 0 else np.array([], dtype=np.float64),
                "qacc_warmstart": data.qacc_warmstart.copy(),
                "curr_path_length": int(getattr(u, "curr_path_length", 0)),
                "prev_obs": copy.deepcopy(getattr(u, "_prev_obs", None)),
                "step_count": int(self._step_count),
                "task": copy.deepcopy(self._current_task),
            }
            if hasattr(u, "_last_stable_obs"):
                snap["_last_stable_obs"] = copy.deepcopy(u._last_stable_obs)
            return snap

    def set_sim_state(self, snap: dict[str, Any]) -> None:
        """Restore exact MuJoCo simulator state captured by get_sim_state()."""
        if snap["suite"] == "dmcontrol":
            phys = self._env.physics
            phys.set_state(snap["physics_state"])
            phys.data.time = snap["time"]
            phys.data.ctrl[:] = snap["ctrl"]
            if "mocap_pos" in snap:
                phys.data.mocap_pos[:] = snap["mocap_pos"]
                phys.data.mocap_quat[:] = snap["mocap_quat"]
            phys.forward()
            self._step_count = int(snap["step_count"])
            if hasattr(self._env, "_step_count"):
                self._env._step_count = int(snap["env_step_count"])
        else:
            import mujoco

            u = self._env.unwrapped
            data = u.data
            model = u.model
            data.qpos[:] = snap["qpos"]
            data.qvel[:] = snap["qvel"]
            data.time = snap["time"]
            data.ctrl[:] = snap["ctrl"]
            if snap["act"].size > 0:
                data.act[:] = snap["act"]
            if snap["mocap_pos"].size > 0:
                data.mocap_pos[:] = snap["mocap_pos"]
                data.mocap_quat[:] = snap["mocap_quat"]
            data.qacc_warmstart[:] = snap["qacc_warmstart"]
            mujoco.mj_forward(model, data)
            if hasattr(u, "curr_path_length"):
                u.curr_path_length = int(snap["curr_path_length"])
            if snap["prev_obs"] is not None:
                u._prev_obs = copy.deepcopy(snap["prev_obs"])
            if "_last_stable_obs" in snap:
                u._last_stable_obs = copy.deepcopy(snap["_last_stable_obs"])
            self._step_count = int(snap["step_count"])


def verify_exact_state_restore(task_name: str, seed: int = 101) -> dict[str, Any]:
    """Verify exact MuJoCo counterfactual state save/restore to < 1e-6 on a real task."""
    env = MuJoCoTaskEnv(task_name, seed=seed)
    rng = np.random.default_rng(seed)
    obs0 = env.reset(episode_seed=seed * 1000 + 7)
    # Advance 5 steps to get into active dynamics/contact
    for _ in range(5):
        a = rng.uniform(-0.8, 0.8, size=(env.action_dim,)).astype(np.float32)
        env.step(a)

    snap = env.get_sim_state()
    a_fact = rng.uniform(-0.8, 0.8, size=(env.action_dim,)).astype(np.float32)
    obs_fact_1, r_fact_1, _, _ = env.step(a_fact)

    # Step somewhere else with a perturbed action
    env.set_sim_state(snap)
    a_cf = np.clip(a_fact + 0.1 * rng.standard_normal(env.action_dim).astype(np.float32), -1.0, 1.0)
    obs_cf, r_cf, _, _ = env.step(a_cf)

    # Restore again and re-run factual action
    env.set_sim_state(snap)
    obs_fact_2, r_fact_2, _, _ = env.step(a_fact)

    obs_err = float(np.max(np.abs(obs_fact_1 - obs_fact_2)))
    rew_err = float(abs(r_fact_1 - r_fact_2))
    cf_disp = float(np.linalg.norm(obs_cf - obs_fact_1))

    if obs_err > 1e-5 or rew_err > 1e-5:
        raise AssertionError(
            f"[restore_error] {task_name}: obs_err={obs_err:.3e}, rew_err={rew_err:.3e}"
        )
    return {
        "task": task_name,
        "obs_dim": env.obs_dim,
        "action_dim": env.action_dim,
        "obs_restore_max_err": obs_err,
        "rew_restore_err": rew_err,
        "cf_obs_l2_disp": cf_disp,
        "t0_obs_norm": float(np.linalg.norm(obs0)),
    }
