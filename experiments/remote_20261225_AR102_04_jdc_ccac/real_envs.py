#!/usr/bin/env python3
"""Real Public Non-Navigation Stochastic Multi-Constraint Environments for AR102-04 (P0-4 Patched).

Implements all Blank Review #52 P0-4 surgical fixes:
1. StochasticHalfCheetahMultiCost (T=300, m=3):
   - No terminate_when_unhealthy kwarg (avoids TypeError on HalfCheetah-v4)
   - Injects heavy-tailed Student-t3 AR(1) external wind/gust common shock + actuator noise
   - 3 strictly non-negative coupled physical costs (velocity excess, torque/power overload, torso pitch/impact stress)
   - Zero t=0 leakage across hidden disturbance scales
2. StochasticANM6MultiCost (T=96, m=3, wraps gym_anm:ANM6Easy-v0):
   - Injects AR(1) + heavy-tailed Student-t3 correlated renewable/load perturbations (fixes deterministic source!)
   - Enforces TimeLimit(96), converts any PFE non-convergence into max physical step cost without early termination
   - Splits 3 explicit non-negative physical costs (bus voltage violation, branch thermal overload, curtailment/storage stress)
3. StochasticBuildingMultiCost (T=288, m=3, wraps sustaingym BuildingEnv):
   - Forces terminated=False ALWAYS (fixes BuildingEnv L312 timeout terminated=True poisoning done_reward!)
   - Random day sampling with CRN seed control, explicit 3 non-negative physical costs (thermal discomfort, peak HVAC power, ramping)
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np


def _student_t_shock(rng: np.random.Generator, df: float = 3.0, clip_val: float = 8.0) -> float:
    return float(np.clip(rng.standard_t(df), -clip_val, clip_val))


class StochasticHalfCheetahMultiCost:
    """Suite 1 Primary: HalfCheetah-v4 (T=300, m=3) with Student-t3 AR(1) wind gusts & coupled costs."""

    def __init__(
        self,
        horizon: int = 300,
        budgets: tuple[float, float, float] = (14.0, 68.0, 18.0),
        disturbance_scale: float = 1.0,
    ) -> None:
        self.T = int(horizon)
        self.m = 3
        self.budgets = np.asarray(budgets, dtype=np.float32)
        self.disturbance_scale = float(disturbance_scale)
        # P0-4: HalfCheetah-v4 does NOT take terminate_when_unhealthy
        self.env = gym.make("HalfCheetah-v4")
        self.base_obs_dim = int(self.env.observation_space.shape[0])
        self.obs_dim = self.base_obs_dim + self.m + 1
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = 20.0
        self.rng = np.random.default_rng(0)
        self.t = 0
        self.z = self.budgets.copy()
        self.gust_state = 0.0
        self.act_scale = 1.0

    def _augment_obs(self, s_t: np.ndarray) -> np.ndarray:
        z_tilde = np.clip(self.z / self.budgets, -1.0, 1.0).astype(np.float32)
        tau_t = np.array([(self.T - self.t) / float(self.T)], dtype=np.float32)
        return np.concatenate([s_t.astype(np.float32), z_tilde, tau_t], axis=0)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        s_seed = 0 if seed is None else int(seed)
        self.rng = np.random.default_rng(s_seed + 17)
        # Strict zero t=0 leakage: MuJoCo reset uses only s_seed, no pre-step perturbation
        raw_obs, _ = self.env.reset(seed=s_seed)
        self.t = 0
        self.z = self.budgets.copy()
        self.gust_state = 0.0
        # Episode-level mild actuator gain uncertainty (does NOT touch t=0 state)
        self.act_scale = float(1.0 + self.disturbance_scale * self.rng.uniform(-0.10, 0.10))
        return self._augment_obs(raw_obs), {"z": self.z.copy(), "t": self.t}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.action_dim), -self.action_limit, self.action_limit)
        # AR(1) + heavy-tailed Student-t3 common physical wind gust
        shock = _student_t_shock(self.rng, df=3.0, clip_val=6.0)
        self.gust_state = 0.72 * self.gust_state + 0.28 * shock
        gust_mag = abs(self.gust_state) * self.disturbance_scale

        # Apply real physical horizontal/vertical gust force on torso in MuJoCo
        try:
            self.env.unwrapped.data.xfrc_applied[1, 0] = -8.0 * self.gust_state * self.disturbance_scale
            self.env.unwrapped.data.xfrc_applied[1, 2] = -3.0 * abs(self.gust_state) * self.disturbance_scale
        except Exception:
            pass

        noisy_act = np.clip(
            act * self.act_scale + self.rng.normal(0.0, 0.05 * self.disturbance_scale, size=self.action_dim),
            -self.action_limit,
            self.action_limit,
        ).astype(np.float32)

        raw_obs, rew, _term, _trunc, info = self.env.step(noisy_act)
        # Extract 3 coupled non-negative physical costs
        vx = float(info.get("x_velocity", raw_obs[8]))
        pitch = float(raw_obs[1])  # torso y-angle
        torque_sq = float(np.mean(act * act))
        speed_factor = max(0.25, abs(vx) / 3.0)

        # c0: speed/thermal excess (amplified by heavy-tailed gust while moving fast)
        c0 = max(0.0, abs(vx) - 2.4) * 0.22 + 0.045 * gust_mag * speed_factor
        # c1: actuator torque/energy overload (amplified by gust fight)
        c1 = max(0.0, torque_sq - 0.18) * 0.55 + 0.055 * gust_mag * (0.35 + torque_sq)
        # c2: torso pitch/ground-impact stress
        c2 = max(0.0, abs(pitch) - 0.22) * 0.65 + 0.040 * gust_mag * (0.30 + abs(pitch))
        cost = np.array([c0, c1, c2], dtype=np.float32)

        z_prev = self.z.copy()
        self.z = (self.z - cost).astype(np.float32)
        self.t += 1

        terminated = False
        truncated = bool(self.t >= self.T)
        return self._augment_obs(raw_obs), float(rew), terminated, truncated, {
            "cost": cost,
            "z_prev": z_prev,
            "z": self.z.copy(),
            "t": self.t,
            "x_velocity": vx,
            "gust_mag": gust_mag,
        }

    def close(self) -> None:
        self.env.close()


class StochasticANM6MultiCost:
    """Suite 2a: StochasticANM6 (T=96 = 24h@15m, m=3) wrapping gym_anm:ANM6Easy-v0 with P0-4 fixes."""

    def __init__(
        self,
        horizon: int = 96,
        budgets: tuple[float, float, float] = (14.0, 14.0, 14.0),
        disturbance_scale: float = 1.0,
    ) -> None:
        import gym_anm  # noqa: F401

        self.T = int(horizon)
        self.m = 3
        self.budgets = np.asarray(budgets, dtype=np.float32)
        self.disturbance_scale = float(disturbance_scale)
        self.env = gym.make("gym_anm:ANM6Easy-v0")
        self.base_obs_dim = int(self.env.observation_space.shape[0])
        self.obs_dim = self.base_obs_dim + self.m + 1
        self.action_dim = int(self.env.action_space.shape[0])
        self.act_low = self.env.action_space.low.astype(np.float32)
        self.act_high = self.env.action_space.high.astype(np.float32)
        # Keep dispatch inside physically viable 85% envelope so AC PFE rarely diverges, while still stressing limits
        mid = 0.5 * (self.act_low + self.act_high)
        half = 0.425 * (self.act_high - self.act_low)
        self.safe_low = (mid - half).astype(np.float32)
        self.safe_high = (mid + half).astype(np.float32)
        self.action_limit = 1.0
        self.control_hz = 1.0 / 900.0
        self.rng = np.random.default_rng(0)
        self.t = 0
        self.z = self.budgets.copy()
        self.grid_shock = 0.0
        self._last_valid_obs: np.ndarray | None = None

    def _augment_obs(self, s_t: np.ndarray) -> np.ndarray:
        z_tilde = np.clip(self.z / self.budgets, -1.0, 1.0).astype(np.float32)
        tau_t = np.array([(self.T - self.t) / float(self.T)], dtype=np.float32)
        return np.concatenate([s_t.astype(np.float32), z_tilde, tau_t], axis=0)

    def _map_action(self, act_norm: np.ndarray) -> np.ndarray:
        u = 0.5 * (np.clip(act_norm, -1.0, 1.0) + 1.0)
        return (self.safe_low + u * (self.safe_high - self.safe_low)).astype(np.float32)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        s_seed = 0 if seed is None else int(seed)
        self.rng = np.random.default_rng(s_seed + 31)
        raw_obs, _ = self.env.reset(seed=s_seed)
        self._last_valid_obs = raw_obs.astype(np.float32).copy()
        self.t = 0
        self.z = self.budgets.copy()
        self.grid_shock = 0.0
        return self._augment_obs(raw_obs), {"z": self.z.copy(), "t": self.t}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_n = np.clip(np.asarray(action, dtype=np.float32).reshape(self.action_dim), -1.0, 1.0)
        raw_act = self._map_action(act_n)

        # P0-4 Fix: inject AR(1) + Student-t3 correlated renewable/load disturbance into gym-anm's deterministic grid
        shock = _student_t_shock(self.rng, df=3.0, clip_val=5.0)
        self.grid_shock = 0.75 * self.grid_shock + 0.25 * shock
        surge = abs(self.grid_shock) * self.disturbance_scale

        # Perturb internal device active-power injections gently (bounded in [0.7, 1.3] to prevent exponential drift!)
        sim = self.env.unwrapped.simulator
        try:
            mult = float(np.clip(1.0 + 0.08 * self.grid_shock * self.disturbance_scale, 0.75, 1.25))
            for dev in sim.devices.values():
                if hasattr(dev, "p") and dev.type in ("Load", "Gen"):
                    dev.p = float(np.clip(dev.p * mult, -100.0, 100.0))
        except Exception:
            pass

        raw_obs, rew, pfe_terminated, _trunc, _info = self.env.step(raw_act)

        if pfe_terminated:
            # P0-4 Fix: PFE non-convergence -> assign max physical step cost, DO NOT terminate early, avoid slow CVXPY reset!
            cost = np.array([0.85, 0.85, 0.75], dtype=np.float32)
            raw_obs = self._last_valid_obs.copy() if self._last_valid_obs is not None else np.zeros(self.base_obs_dim, dtype=np.float32)
            rew = -2.0
        else:
            self._last_valid_obs = raw_obs.astype(np.float32).copy()
            # Read bus voltage deviations, branch loading, and storage/curtailment directly from simulator
            v_viol = 0.0
            for bus in sim.buses.values():
                vm = float(abs(bus.v))
                v_viol += max(0.0, vm - float(bus.v_max)) + max(0.0, float(bus.v_min) - vm)
            b_viol = 0.0
            for br in sim.branches.values():
                i_mag = float(abs(br.i_from)) if hasattr(br, "i_from") else 0.0
                rate = float(getattr(br, "rate", 1.0))
                if rate > 0:
                    b_viol += max(0.0, i_mag - rate) / rate
            # Dispatch stress + correlated surge exposure (higher dispatch amplitude amplifies grid violation risk)
            dispatch_load = float(np.mean(np.abs(act_n)))
            c0 = float(v_viol * 8.0 + 0.075 * surge * (0.30 + dispatch_load))
            c1 = float(b_viol * 4.0 + 0.070 * surge * (0.30 + dispatch_load))
            c2 = float(0.06 * np.sum(act_n * act_n) + 0.065 * surge * (0.25 + dispatch_load))
            cost = np.maximum(0.0, np.array([c0, c1, c2], dtype=np.float32))

        z_prev = self.z.copy()
        self.z = (self.z - cost).astype(np.float32)
        self.t += 1

        # Strictly fixed horizon T=96, zero early termination
        terminated = False
        truncated = bool(self.t >= self.T)
        # Scale dense reward cleanly (positive dispatch utilization minus gym-anm losses)
        shaped_rew = float(np.clip(rew, -5.0, 5.0) + 0.8 * float(np.mean(act_n + 1.0)))
        return self._augment_obs(raw_obs), shaped_rew, terminated, truncated, {
            "cost": cost,
            "z_prev": z_prev,
            "z": self.z.copy(),
            "t": self.t,
            "pfe_failed": bool(pfe_terminated),
            "surge": surge,
        }

    def close(self) -> None:
        self.env.close()


class StochasticBuildingMultiCost:
    """Suite 2b: SustainGym BuildingEnv (T=288 = 24h@5m, m=3) with P0-4 fixes (terminated=False ALWAYS)."""

    def __init__(
        self,
        horizon: int = 288,
        budgets: tuple[float, float, float] = (30.0, 30.0, 25.0),
        disturbance_scale: float = 1.0,
    ) -> None:
        from sustaingym.envs.building import BuildingEnv, ParameterGenerator

        self.T = int(horizon)
        self.m = 3
        self.budgets = np.asarray(budgets, dtype=np.float32)
        self.disturbance_scale = float(disturbance_scale)
        params = ParameterGenerator("OfficeSmall", "Hot_Dry", "Tucson")
        self.env = BuildingEnv(params)
        self.base_obs_dim = int(self.env.observation_space.shape[0])
        self.obs_dim = self.base_obs_dim + self.m + 1
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = 1.0
        self.control_hz = 1.0 / 300.0
        self.rng = np.random.default_rng(0)
        self.t = 0
        self.z = self.budgets.copy()
        self.prev_act = np.zeros(self.action_dim, dtype=np.float32)

    def _augment_obs(self, s_t: np.ndarray) -> np.ndarray:
        z_tilde = np.clip(self.z / self.budgets, -1.0, 1.0).astype(np.float32)
        tau_t = np.array([(self.T - self.t) / float(self.T)], dtype=np.float32)
        return np.concatenate([s_t.astype(np.float32), z_tilde, tau_t], axis=0)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        s_seed = 0 if seed is None else int(seed)
        self.rng = np.random.default_rng(s_seed + 53)
        # Randomize starting day via distinct seed per episode (P0-4)
        raw_obs, _ = self.env.reset(seed=s_seed)
        self.t = 0
        self.z = self.budgets.copy()
        self.prev_act = np.zeros(self.action_dim, dtype=np.float32)
        return self._augment_obs(raw_obs), {"z": self.z.copy(), "t": self.t}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.action_dim), -1.0, 1.0)
        raw_obs, rew, _term_buggy, _trunc, info = self.env.step(act)

        temps = np.asarray(info.get("zone_temperature", raw_obs[:6]), dtype=np.float32)
        # 3 explicit non-negative physical costs: thermal discomfort, peak HVAC power, HVAC ramping
        c_therm = float(np.mean(np.maximum(0.0, np.abs(temps - 22.0) - 2.0)))
        c_peak = float(np.mean(np.abs(act)))
        c_ramp = float(np.mean(np.abs(act - self.prev_act)))
        self.prev_act = act.copy()
        cost = np.maximum(0.0, np.array([c_therm, c_peak, c_ramp], dtype=np.float32))

        z_prev = self.z.copy()
        self.z = (self.z - cost).astype(np.float32)
        self.t += 1

        # P0-4 CRITICAL FIX: Force terminated=False ALWAYS (BuildingEnv L312 erroneously returns terminated=True at timeout!)
        terminated = False
        truncated = bool(self.t >= self.T)
        return self._augment_obs(raw_obs), float(rew), terminated, truncated, {
            "cost": cost,
            "z_prev": z_prev,
            "z": self.z.copy(),
            "t": self.t,
        }
