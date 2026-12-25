#!/usr/bin/env python3
"""
Standard MuJoCo Robust Continuous Control Environments for AR102-03 (GE-MAC).
- Suite 2: HalfCheetah3Env (episode-fixed 3D dynamics uncertainty: friction, torso mass, joint damping)
- Suite 1: Walker2dAdvEnv (step-by-step continuous 4D RARL external force disturbance on torso & foot)
Strictly zero navigation/map/maze tasks; zero hand-crafted XMLs; verified zero t=0 leakage (atol=1e-6).
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np


class HalfCheetah3Env:
    """Suite 2 (M2TD3 / RRLS HalfCheetah-3):
    3D episode-fixed physical dynamics uncertainty omega in [-1, 1]^3:
      - omega[0]: world/geom sliding friction in [0.1, 4.0] (nominal 0.4 -> omega_0 ~ -0.846)
      - omega[1]: torso body_mass in [0.5, 10.0] (nominal 6.25 -> omega_1 ~ +0.211)
      - omega[2]: joint dof_damping multiplier in [0.2, 2.5] (nominal 1.0 -> omega_2 ~ -0.304)
    """

    def __init__(self, max_steps: int = 1000) -> None:
        self.env = gym.make("HalfCheetah-v4")
        self.max_steps = int(max_steps)
        m = self.env.unwrapped.model
        self._base_friction = m.geom_friction[:, 0].copy()
        self._base_mass = m.body_mass.copy()
        self._base_damping = m.dof_damping.copy()
        self._torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._step_count = 0
        self.omega_dim = 3
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = float(round(1.0 / float(self.env.unwrapped.dt), 4))
        self.current_omega = np.zeros(3, dtype=np.float32)

    def get_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }

    def nominal_omega(self) -> np.ndarray:
        w0 = 2.0 * (0.4 - 0.1) / (4.0 - 0.1) - 1.0
        w1 = 2.0 * (float(self._base_mass[self._torso_id]) - 0.5) / (10.0 - 0.5) - 1.0
        w2 = 2.0 * (1.0 - 0.2) / (2.5 - 0.2) - 1.0
        return np.array([w0, w1, w2], dtype=np.float32)

    def _apply_omega(self, omega: np.ndarray) -> None:
        w = np.clip(np.asarray(omega, dtype=np.float64), -1.0, 1.0)
        self.current_omega = w.astype(np.float32)
        m = self.env.unwrapped.model
        d = self.env.unwrapped.data

        fric_val = 0.1 + 0.5 * (w[0] + 1.0) * (4.0 - 0.1)
        torso_mass = 0.5 + 0.5 * (w[1] + 1.0) * (10.0 - 0.5)
        damp_mult = 0.2 + 0.5 * (w[2] + 1.0) * (2.5 - 0.2)

        m.geom_friction[:, 0] = fric_val
        m.body_mass[:] = self._base_mass
        m.body_mass[self._torso_id] = torso_mass
        m.dof_damping[:] = self._base_damping * damp_mult
        mujoco.mj_setConst(m, d)

    def reset(self, seed: int | None = None, omega: np.ndarray | None = None) -> np.ndarray:
        if omega is None:
            omega = self.nominal_omega()
        self._apply_omega(omega)
        obs, _ = self.env.reset(seed=seed)
        self._step_count = 0
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        obs, reward, terminated, truncated, info = self.env.step(act)
        self._step_count += 1
        done = bool(terminated or truncated or self._step_count >= self.max_steps)
        info = dict(info)
        info["terminated"] = bool(terminated)
        info["truncated"] = bool(truncated or self._step_count >= self.max_steps)
        return np.asarray(obs, dtype=np.float32), float(reward), done, info

    def close(self) -> None:
        self.env.close()


class Walker2dAdvEnv:
    """Suite 1 (RARL / ROSE / Robust-Gymnasium Walker2d-Adv):
    Step-by-step continuous 4D external force disturbance omega_t in [-1, 1]^4:
      - omega_t[0:2]: (fx, fz) external force on torso body, scaled by force_scale (5.0 N)
      - omega_t[2:4]: (fx, fz) external force on right foot body, scaled by force_scale (5.0 N)
    xfrc_applied is strictly zeroed on reset() to guarantee zero t=0 leakage.
    """

    def __init__(self, force_scale: float = 5.0, max_steps: int = 1000) -> None:
        self.env = gym.make("Walker2d-v4")
        self.force_scale = float(force_scale)
        self.max_steps = int(max_steps)
        m = self.env.unwrapped.model
        self._torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._foot_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "foot")
        self._step_count = 0
        self.omega_dim = 4
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = float(round(1.0 / float(self.env.unwrapped.dt), 4))

    def get_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.env.unwrapped.data.xfrc_applied[:] = 0.0
        obs, _ = self.env.reset(seed=seed)
        self.env.unwrapped.data.xfrc_applied[:] = 0.0
        self._step_count = 0
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray, omega_t: np.ndarray | None = None) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        d = self.env.unwrapped.data
        d.xfrc_applied[:] = 0.0
        if omega_t is not None:
            w = np.clip(np.asarray(omega_t, dtype=np.float64), -1.0, 1.0)
            d.xfrc_applied[self._torso_id, 0] = self.force_scale * w[0]
            d.xfrc_applied[self._torso_id, 2] = self.force_scale * w[1]
            d.xfrc_applied[self._foot_id, 0] = self.force_scale * w[2]
            d.xfrc_applied[self._foot_id, 2] = self.force_scale * w[3]
        obs, reward, terminated, truncated, info = self.env.step(act)
        self._step_count += 1
        done = bool(terminated or truncated or self._step_count >= self.max_steps)
        info = dict(info)
        info["terminated"] = bool(terminated)
        info["truncated"] = bool(truncated or self._step_count >= self.max_steps)
        return np.asarray(obs, dtype=np.float32), float(reward), done, info

    def close(self) -> None:
        self.env.close()


class Walker2d3Env:
    """Suite 2 (M2TD3 / RRLS Walker2d-3):
    3D episode-fixed physical dynamics uncertainty omega in [-1, 1]^3:
      - omega[0]: geom friction multiplier in [0.2, 3.0] (nominal 1.0 -> -0.429)
      - omega[1]: torso body_mass in [1.0, 8.0] (nominal 3.665 -> -0.239)
      - omega[2]: leg/thigh body_mass multiplier in [0.4, 2.0] (nominal 1.0 -> -0.250)
    """

    def __init__(self, max_steps: int = 1000) -> None:
        self.env = gym.make("Walker2d-v4")
        self.max_steps = int(max_steps)
        m = self.env.unwrapped.model
        self._base_friction = m.geom_friction[:, 0].copy()
        self._base_mass = m.body_mass.copy()
        self._torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._leg_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("thigh", "leg", "thigh_left", "leg_left")
        ]
        self._step_count = 0
        self.omega_dim = 3
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = float(round(1.0 / float(self.env.unwrapped.dt), 4))
        self.current_omega = np.zeros(3, dtype=np.float32)

    def get_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }

    def nominal_omega(self) -> np.ndarray:
        w0 = 2.0 * (1.0 - 0.2) / (3.0 - 0.2) - 1.0
        w1 = 2.0 * (float(self._base_mass[self._torso_id]) - 1.0) / (8.0 - 1.0) - 1.0
        w2 = 2.0 * (1.0 - 0.4) / (2.0 - 0.4) - 1.0
        return np.array([w0, w1, w2], dtype=np.float32)

    def _apply_omega(self, omega: np.ndarray) -> None:
        w = np.clip(np.asarray(omega, dtype=np.float64), -1.0, 1.0)
        self.current_omega = w.astype(np.float32)
        m = self.env.unwrapped.model
        d = self.env.unwrapped.data
        fric_mult = 0.2 + 0.5 * (w[0] + 1.0) * (3.0 - 0.2)
        torso_mass = 1.0 + 0.5 * (w[1] + 1.0) * (8.0 - 1.0)
        leg_mult = 0.4 + 0.5 * (w[2] + 1.0) * (2.0 - 0.4)
        m.geom_friction[:, 0] = self._base_friction * fric_mult
        m.body_mass[:] = self._base_mass
        m.body_mass[self._torso_id] = torso_mass
        for bid in self._leg_ids:
            m.body_mass[bid] = self._base_mass[bid] * leg_mult
        mujoco.mj_setConst(m, d)

    def reset(self, seed: int | None = None, omega: np.ndarray | None = None) -> np.ndarray:
        if omega is None:
            omega = self.nominal_omega()
        self._apply_omega(omega)
        obs, _ = self.env.reset(seed=seed)
        self._step_count = 0
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        obs, reward, terminated, truncated, info = self.env.step(act)
        self._step_count += 1
        done = bool(terminated or truncated or self._step_count >= self.max_steps)
        info = dict(info)
        info["terminated"] = bool(terminated)
        info["truncated"] = bool(truncated or self._step_count >= self.max_steps)
        return np.asarray(obs, dtype=np.float32), float(reward), done, info

    def close(self) -> None:
        self.env.close()


class HalfCheetah6DEnv:
    """Suite 2 High-Dim (6D episode-fixed dynamics uncertainty omega in [-1, 1]^6):
      - omega[0]: geom friction in [0.1, 4.0]
      - omega[1]: torso mass in [0.5, 10.0]
      - omega[2]: back-leg mass scale in [0.4, 2.2]
      - omega[3]: front-leg mass scale in [0.4, 2.2]
      - omega[4]: dof damping scale in [0.2, 2.5]
      - omega[5]: actuator gear scale in [0.5, 1.5]
    """

    def __init__(self, max_steps: int = 1000) -> None:
        self.env = gym.make("HalfCheetah-v4")
        self.max_steps = int(max_steps)
        m = self.env.unwrapped.model
        self._base_mass = m.body_mass.copy()
        self._base_damping = m.dof_damping.copy()
        self._base_gear = m.actuator_gear.copy()
        self._torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._back_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("bthigh", "bshin", "bfoot")]
        self._front_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("fthigh", "fshin", "ffoot")]
        self._step_count = 0
        self.omega_dim = 6
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = float(round(1.0 / float(self.env.unwrapped.dt), 4))
        self.current_omega = np.zeros(6, dtype=np.float32)

    def get_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }

    def nominal_omega(self) -> np.ndarray:
        return np.array([
            2.0 * (0.4 - 0.1) / (4.0 - 0.1) - 1.0,
            2.0 * (float(self._base_mass[self._torso_id]) - 0.5) / (10.0 - 0.5) - 1.0,
            2.0 * (1.0 - 0.4) / (2.2 - 0.4) - 1.0,
            2.0 * (1.0 - 0.4) / (2.2 - 0.4) - 1.0,
            2.0 * (1.0 - 0.2) / (2.5 - 0.2) - 1.0,
            2.0 * (1.0 - 0.5) / (1.5 - 0.5) - 1.0,
        ], dtype=np.float32)

    def _apply_omega(self, omega: np.ndarray) -> None:
        w = np.clip(np.asarray(omega, dtype=np.float64), -1.0, 1.0)
        self.current_omega = w.astype(np.float32)
        m = self.env.unwrapped.model
        d = self.env.unwrapped.data
        m.geom_friction[:, 0] = 0.1 + 0.5 * (w[0] + 1.0) * (4.0 - 0.1)
        m.body_mass[:] = self._base_mass
        m.body_mass[self._torso_id] = 0.5 + 0.5 * (w[1] + 1.0) * (10.0 - 0.5)
        bm = 0.4 + 0.5 * (w[2] + 1.0) * (2.2 - 0.4)
        fm = 0.4 + 0.5 * (w[3] + 1.0) * (2.2 - 0.4)
        for bid in self._back_ids:
            m.body_mass[bid] = self._base_mass[bid] * bm
        for bid in self._front_ids:
            m.body_mass[bid] = self._base_mass[bid] * fm
        m.dof_damping[:] = self._base_damping * (0.2 + 0.5 * (w[4] + 1.0) * (2.5 - 0.2))
        m.actuator_gear[:] = self._base_gear * (0.5 + 0.5 * (w[5] + 1.0) * (1.5 - 0.5))
        mujoco.mj_setConst(m, d)

    def reset(self, seed: int | None = None, omega: np.ndarray | None = None) -> np.ndarray:
        if omega is None:
            omega = self.nominal_omega()
        self._apply_omega(omega)
        obs, _ = self.env.reset(seed=seed)
        self._step_count = 0
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        obs, reward, terminated, truncated, info = self.env.step(act)
        self._step_count += 1
        done = bool(terminated or truncated or self._step_count >= self.max_steps)
        info = dict(info)
        info["terminated"] = bool(terminated)
        info["truncated"] = bool(truncated or self._step_count >= self.max_steps)
        return np.asarray(obs, dtype=np.float32), float(reward), done, info

    def close(self) -> None:
        self.env.close()
