#!/usr/bin/env python3
"""Multi-rate DMControl and Standard action_repeat=dt Online Meta-World-v3 (metaworld 3.1.2) wrappers.

Strictly online RL environments (zero offline datasets, zero demonstrations, zero mazes/hands).
Per External Red-Team Audit #90 P0-4:
  - Uses unmodified metaworld 3.1.2 with exact standard `action_repeat = dt` (0.0 mm velocity drift,
    1.00x native contact physics, exact per-substep `any_substep_success` and `terminal_success`).
  - Constant physical episode duration T_phys (in primitive simulator steps) across all control rates dt.
  - Exact exponential-discount primitive reward accumulation R_disc = sum_s exp(-beta * (s + 0.5) / dt_0) * r_s.
  - Causal stochastic inter-decision period jitter (e.g., U{1, 2, 4, 6}) with exact terminal truncation at T_phys.
  - True non-Markov actuation/observation latency tau (primitive steps) with in-flight action tracking.
"""
from __future__ import annotations

import importlib.metadata
import math
from typing import Any

import numpy as np


def get_env_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("mujoco", "dm-control", "metaworld", "gymnasium", "torch", "numpy"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "unavailable"
    return versions


class DMCMultiRateEnv:
    """DeepMind Control Suite wrapper supporting variable control period dt, jitter, and latency."""

    def __init__(
        self,
        domain: str,
        task: str,
        seed: int = 101,
        dt_nominal: int = 2,
        t_phys_primitive: int = 1000,
        gamma_nominal: float = 0.99,
    ) -> None:
        from dm_control import suite

        self.domain = str(domain)
        self.task = str(task)
        self.name = f"{self.domain}-{self.task.replace('_', '-')}"
        self.seed = int(seed)
        self.dt_nominal = int(dt_nominal)
        self.t_phys_primitive = int(t_phys_primitive)
        self.gamma_nominal = float(gamma_nominal)
        self.beta = -math.log(self.gamma_nominal)

        self._suite = suite
        self._env = self._suite.load(self.domain, self.task, task_kwargs={"random": self.seed})
        ts = self._env.reset()
        self.obs_dim = int(self._flatten_obs(ts.observation).shape[0])
        aspec = self._env.action_spec()
        self.action_dim = int(aspec.shape[0])
        self.action_low = np.asarray(aspec.minimum, dtype=np.float32)
        self.action_high = np.asarray(aspec.maximum, dtype=np.float32)
        self.action_limit = float(np.max(np.abs(self.action_high)))
        self.control_hz = float(1.0 / (self._env.physics.timestep() * self.dt_nominal))
        self.max_steps = int(self.t_phys_primitive // self.dt_nominal)

        self._prim_elapsed = 0
        self._last_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._obs_history: list[np.ndarray] = []

    @staticmethod
    def _flatten_obs(obs_dict: dict[str, Any]) -> np.ndarray:
        parts = [np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in obs_dict]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
            self._env = self._suite.load(self.domain, self.task, task_kwargs={"random": self.seed})
        ts = self._env.reset()
        self._prim_elapsed = 0
        obs = self._flatten_obs(ts.observation)
        self._last_obs = obs.copy()
        self._obs_history = [obs.copy()]
        return obs

    def step_dt(
        self,
        action: np.ndarray,
        dt_prim: int,
        latency_prim: int = 0,
        in_flight_action: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, bool, dict[str, Any]]:
        dt_req = max(1, int(dt_prim))
        rem = self.t_phys_primitive - self._prim_elapsed
        dt_exec = min(dt_req, max(0, rem))
        if dt_exec <= 0:
            return self._last_obs.copy(), 0.0, 0.0, True, {
                "dt_prim": 0,
                "tau_norm": 0.0,
                "prim_elapsed": self._prim_elapsed,
                "delayed_obs": self._last_obs.copy(),
                "true_obs": self._last_obs.copy(),
                "success": 0.0,
                "any_substep_success": 0.0,
                "terminal_success": 0.0,
            }

        act_cur = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        act_prev = (
            np.zeros_like(act_cur)
            if in_flight_action is None
            else np.clip(np.asarray(in_flight_action, dtype=np.float32), self.action_low, self.action_high)
        )
        lat = max(0, int(latency_prim))

        rew_sum = 0.0
        rew_disc = 0.0
        done_sim = False
        obs = self._last_obs
        for s in range(dt_exec):
            a_apply = act_prev if s < lat else act_cur
            ts = self._env.step(a_apply)
            r = float(ts.reward or 0.0)
            rew_sum += r
            rew_disc += math.exp(-self.beta * ((s + 0.5) / float(self.dt_nominal))) * r
            obs = self._flatten_obs(ts.observation)
            self._obs_history.append(obs.copy())
            self._prim_elapsed += 1
            if ts.last():
                done_sim = True
                break

        self._last_obs = obs.copy()
        done = bool(done_sim or (self._prim_elapsed >= self.t_phys_primitive))
        delay_idx = max(0, len(self._obs_history) - 1 - lat)
        return obs, float(rew_sum), float(rew_disc), done, {
            "dt_prim": int(dt_exec),
            "tau_norm": float(dt_exec) / float(self.dt_nominal),
            "prim_elapsed": int(self._prim_elapsed),
            "true_obs": obs.copy(),
            "delayed_obs": self._obs_history[delay_idx].copy(),
            "success": 0.0,
            "any_substep_success": 0.0,
            "terminal_success": 0.0,
        }


class MetaWorldMultiRateEnv:
    """Unmodified Meta-World-v3 (metaworld 3.1.2) standard `action_repeat = dt` multi-rate wrapper (P0-4)."""

    def __init__(
        self,
        env_name: str = "drawer-close-v3",
        seed: int = 101,
        dt_nominal: int = 2,
        t_phys_primitive: int = 200,
        gamma_nominal: float = 0.99,
    ) -> None:
        import gymnasium
        import metaworld  # noqa: F401 - registers Meta-World/MT1

        self.env_name = str(env_name)
        self.name = self.env_name
        self.seed = int(seed)
        self.dt_nominal = int(dt_nominal)
        self.t_phys_primitive = int(t_phys_primitive)
        self.gamma_nominal = float(gamma_nominal)
        self.beta = -math.log(self.gamma_nominal)

        self._gym = gymnasium
        self._env = self._gym.make("Meta-World/MT1", env_name=self.env_name, seed=self.seed)
        obs, _ = self._env.reset(seed=self.seed)
        self.obs_dim = int(np.asarray(obs, dtype=np.float32).shape[0])
        self.action_dim = int(self._env.action_space.shape[0])
        self.action_low = np.asarray(self._env.action_space.low, dtype=np.float32)
        self.action_high = np.asarray(self._env.action_space.high, dtype=np.float32)
        self.action_limit = float(np.max(np.abs(self.action_high)))
        self.control_hz = float(1.0 / (self._env.unwrapped.dt * self.dt_nominal))
        self.max_steps = int(self.t_phys_primitive // self.dt_nominal)

        self._prim_elapsed = 0
        self._any_success = False
        self._last_success = False
        self._last_obs = np.asarray(obs, dtype=np.float32).copy()
        self._obs_history: list[np.ndarray] = [self._last_obs.copy()]

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
            self._env.close()
            self._env = self._gym.make("Meta-World/MT1", env_name=self.env_name, seed=self.seed)
        obs, _ = self._env.reset(seed=self.seed)
        obs_f32 = np.asarray(obs, dtype=np.float32)
        self._prim_elapsed = 0
        self._any_success = False
        self._last_success = False
        self._last_obs = obs_f32.copy()
        self._obs_history = [obs_f32.copy()]
        return obs_f32

    def step_dt(
        self,
        action: np.ndarray,
        dt_prim: int,
        latency_prim: int = 0,
        in_flight_action: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, bool, dict[str, Any]]:
        dt_req = max(1, int(dt_prim))
        rem = self.t_phys_primitive - self._prim_elapsed
        dt_exec = min(dt_req, max(0, rem))
        if dt_exec <= 0:
            return self._last_obs.copy(), 0.0, 0.0, True, {
                "dt_prim": 0,
                "tau_norm": 0.0,
                "prim_elapsed": self._prim_elapsed,
                "delayed_obs": self._last_obs.copy(),
                "true_obs": self._last_obs.copy(),
                "success": float(self._any_success),
                "any_substep_success": float(self._any_success),
                "terminal_success": float(self._last_success),
            }

        act_cur = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        act_prev = (
            np.zeros_like(act_cur)
            if in_flight_action is None
            else np.clip(np.asarray(in_flight_action, dtype=np.float32), self.action_low, self.action_high)
        )
        lat = max(0, int(latency_prim))

        rew_sum = 0.0
        rew_disc = 0.0
        obs = self._last_obs
        for s in range(dt_exec):
            a_apply = act_prev if s < lat else act_cur
            obs_raw, r, _term, _trunc, info_s = self._env.step(a_apply)
            r_f = float(r)
            rew_sum += r_f
            rew_disc += math.exp(-self.beta * ((s + 0.5) / float(self.dt_nominal))) * r_f
            succ = bool(float(info_s.get("success", 0.0)) >= 1.0)
            self._any_success = self._any_success or succ
            self._last_success = succ
            obs = np.asarray(obs_raw, dtype=np.float32)
            self._obs_history.append(obs.copy())
            self._prim_elapsed += 1

        self._last_obs = obs.copy()
        done = bool(self._prim_elapsed >= self.t_phys_primitive)
        delay_idx = max(0, len(self._obs_history) - 1 - lat)
        return obs, float(rew_sum), float(rew_disc), done, {
            "dt_prim": int(dt_exec),
            "tau_norm": float(dt_exec) / float(self.dt_nominal),
            "prim_elapsed": int(self._prim_elapsed),
            "true_obs": obs.copy(),
            "delayed_obs": self._obs_history[delay_idx].copy(),
            "success": float(self._any_success),
            "any_substep_success": float(self._any_success),
            "terminal_success": float(self._last_success),
        }

    def close(self) -> None:
        self._env.close()


def make_multirate_env(task_name: str, seed: int = 101, dt_nominal: int = 2) -> Any:
    """Factory for DMControl and unmodified action_repeat=dt Meta-World-v3 tasks."""
    if task_name.endswith("-v3"):
        return MetaWorldMultiRateEnv(
            env_name=task_name,
            seed=seed,
            dt_nominal=dt_nominal,
            t_phys_primitive=200,
            gamma_nominal=0.99,
        )
    parts = task_name.split("-", 1)
    if len(parts) != 2:
        raise ValueError(f"Unknown task name format: {task_name}")
    domain, task = parts[0], parts[1].replace("-", "_")
    return DMCMultiRateEnv(
        domain=domain,
        task=task,
        seed=seed,
        dt_nominal=dt_nominal,
        t_phys_primitive=1000,
        gamma_nominal=0.99,
    )
