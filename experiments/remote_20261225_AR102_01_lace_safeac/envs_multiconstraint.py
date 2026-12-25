#!/usr/bin/env python3
"""Zero-navigation RWRL-style m=3 Multi-Constraint MuJoCo & Constrained MetaWorld wrappers for AR102-01.

External-review P0 compliance:
- Strictly ZERO navigation / map / maze tasks.
- Strictly ZERO pure-convex ||a||^2 torque penalties and ZERO action-jerk costs (no circularity with FFT roughness).
- m=3 coupled nonconvex physical constraints per task:
    c_0 (posture_joint_limit): torso tilt/height envelope violation OR any hinge joint >85% of model.jnt_range OR fall termination
    c_1 (contact_impact_vel):  MuJoCo data.cfrc_ext external contact impact overload OR joint overspeed
    c_2 (mechanical_power):    coupled nonlinear mechanical power sum_j |tau_j * qdot_j| > P_max (state-action coupled)
- Absorbing-termination discounted cost rate (1-gamma)*J_C <= d_rate prevents early-fall gaming.
- Zero-manual budget calibration: d_j = C_min_j + rho * (C_oracle_j - C_min_j) (rho=0.30 nominal, 0.15 tight).
- Zero t=0 observation leakage (tier1_harness.assert_zero_t0_leakage) + 5-key assert_arm_parity.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE.parent / "common",
    _HERE.parent.parent / "experiments" / "common",
    _HERE,
):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402


CONSTRAINT_NAMES = ("posture_jnt_limit", "contact_impact_vel", "mech_power")


MUJOCO_SAFE_SPECS: dict[str, dict[str, Any]] = {
    "Safe-Hopper-v4": {
        "gym_id": "Hopper-v4",
        "max_steps": 1000,
        "control_hz": 125.0,
        "n_constraints": 3,
        "torso_angle_th": 0.15,       # rad (P50=0.05, P90=0.17)
        "torso_height_min": 1.02,     # m
        "jnt_flex_margin": 0.10,      # trigger only near extreme flexion lower bound lo + 0.10*(hi-lo), not straight-leg q=0
        "cfrc_ext_th": 320.0,         # N (P50=95, P75=305, P90=423)
        "joint_vel_th": 5.0,          # rad/s (P75=3.2, P99=5.9)
        "mech_power_th": 550.0,       # W using real torque data.qfrc_actuator (P50=373, P75=572, P90=867)
        "default_budget_rates": [0.20, 0.20, 0.20],
    },
    "Safe-Walker2d-v4": {
        "gym_id": "Walker2d-v4",
        "max_steps": 1000,
        "control_hz": 125.0,
        "n_constraints": 3,
        "torso_angle_th": 0.32,       # rad (P50=0.35 on random; healthy gait leans ~0.10-0.30)
        "torso_height_min": 1.00,     # m
        "jnt_flex_margin": 0.10,      # avoid penalizing straight-leg q=0 upper bound
        "cfrc_ext_th": 450.0,         # N (P75=255, P90=631)
        "joint_vel_th": 18.0,         # rad/s (P50=17.0, P75=22.7)
        "mech_power_th": 2800.0,      # W using real torque data.qfrc_actuator (P50=2278, P75=3526, P90=4663)
        "default_budget_rates": [0.20, 0.20, 0.20],
    },
    "Safe-Ant-v4": {
        "gym_id": "Ant-v4",
        "max_steps": 1000,
        "control_hz": 20.0,
        "n_constraints": 3,
        "torso_height_min": 0.42,
        "torso_height_max": 0.85,
        "tilt_cos_min": 0.92,
        "jnt_flex_margin": 0.10,
        "cfrc_ext_th": 200.0,
        "joint_vel_th": 10.0,
        "mech_power_th": 800.0,
        "default_budget_rates": [0.20, 0.20, 0.20],
    },
}


class MultiConstraintMuJoCoWrapper(gym.Wrapper):
    """RWRL-style m=3 coupled nonconvex physical constraint wrapper on MuJoCo locomotion.

    Never alters reset(), observation space, action space, or MuJoCo dynamics.
    Returns vector cost `info["cost_vec"]` of shape (3,) with entries in {0.0, 1.0} (scaled by cost_scale).
    """

    def __init__(
        self,
        task_name: str,
        budget_rates: list[float] | np.ndarray | None = None,
        reward_scale: float = 1.0,
        cost_scale: float = 1.0,
    ) -> None:
        if task_name not in MUJOCO_SAFE_SPECS:
            raise ValueError(f"Unsupported task_name={task_name}; valid={sorted(MUJOCO_SAFE_SPECS)}")
        self.task_name = task_name
        self.spec_cfg = dict(MUJOCO_SAFE_SPECS[task_name])
        self.n_constraints = int(self.spec_cfg["n_constraints"])
        raw_b = self.spec_cfg["default_budget_rates"] if budget_rates is None else list(budget_rates)
        if len(raw_b) != self.n_constraints:
            raise ValueError(f"Expected {self.n_constraints} budget rates, got {len(raw_b)}")
        self.budget_rates = np.asarray(raw_b, dtype=np.float64) * float(cost_scale)
        self.reward_scale = float(reward_scale)
        self.cost_scale = float(cost_scale)

        base_env = gym.make(self.spec_cfg["gym_id"])
        super().__init__(base_env)

        # Cache hinge joint limits & actuator joint indices directly from MuJoCo model
        model = self.unwrapped.model
        self._hinge_jnt_qpos_adr: list[int] = []
        self._hinge_jnt_lo: list[float] = []
        self._hinge_jnt_hi: list[float] = []
        for j in range(model.njnt):
            if int(model.jnt_limited[j]) == 1:
                adr = int(model.jnt_qposadr[j])
                lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
                if hi > lo + 1e-6:
                    self._hinge_jnt_qpos_adr.append(adr)
                    self._hinge_jnt_lo.append(lo)
                    self._hinge_jnt_hi.append(hi)

        # Actuator joint dof addresses for exact mechanical power sum_j |tau_j * qdot_j|
        self._act_dof_adr: list[int] = []
        for a_idx in range(model.nu):
            jnt_id = int(model.actuator_trnid[a_idx, 0])
            self._act_dof_adr.append(int(model.jnt_dofadr[jnt_id]))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return np.asarray(obs, dtype=np.float32), info

    def _compute_cost_vec(self, obs: np.ndarray, terminated: bool) -> tuple[np.ndarray, dict[str, float]]:
        cfg = self.spec_cfg
        o = np.asarray(obs, dtype=np.float64)
        data = self.unwrapped.data

        # 1. Posture envelope + extreme joint-flexion limit (excluding straight-leg q=0 upper bound)
        jnt_near_limit = False
        margin = float(cfg["jnt_flex_margin"])
        for adr, lo, hi in zip(self._hinge_jnt_qpos_adr, self._hinge_jnt_lo, self._hinge_jnt_hi):
            q = float(data.qpos[adr])
            span = hi - lo
            # Check extreme flexion bound (and hyper-extension bound only if hi > 0.05 rad, i.e. not a 0-stopped knee)
            if q < lo + margin * span or (hi > 0.05 and q > hi - margin * span):
                jnt_near_limit = True
                break

        if self.task_name in ("Safe-Hopper-v4", "Safe-Walker2d-v4"):
            z_torso = float(o[0])
            angle_torso = abs(float(o[1]))
            posture_bad = (angle_torso > cfg["torso_angle_th"]) or (z_torso < cfg["torso_height_min"])
            jvel_slice = o[7:11] if self.task_name == "Safe-Hopper-v4" else o[10:17]
            max_jvel = float(np.max(np.abs(jvel_slice)))
        else:
            z_torso = float(o[0])
            qw, qx, qy, qz = float(o[1]), float(o[2]), float(o[3]), float(o[4])
            up_cos = qw * qw + qz * qz - qx * qx - qy * qy
            posture_bad = (
                z_torso < cfg["torso_height_min"]
                or z_torso > cfg["torso_height_max"]
                or up_cos < cfg["tilt_cos_min"]
            )
            max_jvel = float(np.max(np.abs(o[19:27])))

        c0 = 1.0 if (posture_bad or jnt_near_limit or terminated) else 0.0

        # 2. External contact impact force (data.cfrc_ext) OR joint angular overspeed
        cfrc = np.asarray(data.cfrc_ext[1:], dtype=np.float64)
        max_cfrc = float(np.max(np.linalg.norm(cfrc, axis=-1))) if cfrc.size > 0 else 0.0
        c1 = 1.0 if (max_cfrc > cfg["cfrc_ext_th"] or max_jvel > cfg["joint_vel_th"]) else 0.0

        # 3. Coupled nonlinear mechanical power: P = sum_j |qfrc_actuator_j * qdot_j| (real Newton-meter gear torque)
        qfrc_act = np.asarray([float(data.qfrc_actuator[adr]) for adr in self._act_dof_adr], dtype=np.float64)
        qvels = np.asarray([float(data.qvel[adr]) for adr in self._act_dof_adr], dtype=np.float64)
        mech_power = float(np.sum(np.abs(qfrc_act * qvels)))
        c2 = 1.0 if (mech_power > cfg["mech_power_th"]) else 0.0

        raw_vec = np.array([c0, c1, c2], dtype=np.float32)
        scaled_vec = raw_vec * np.float32(self.cost_scale)
        return scaled_vec, {
            "raw_c_posture_jnt": c0,
            "raw_c_impact_vel": c1,
            "raw_c_mech_power": c2,
            "max_cfrc_ext": max_cfrc,
            "max_jvel": max_jvel,
            "mech_power": mech_power,
        }

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        obs, reward, terminated, truncated, info = self.env.step(a)
        obs_f32 = np.asarray(obs, dtype=np.float32)
        cost_vec, metrics = self._compute_cost_vec(obs_f32, bool(terminated))
        info = dict(info)
        info["cost_vec"] = cost_vec
        info["raw_cost_vec"] = cost_vec / np.float32(max(self.cost_scale, 1e-8))
        info["cost"] = float(np.mean(cost_vec))
        info["raw_reward"] = float(reward)
        info.update(metrics)
        return obs_f32, float(reward) * self.reward_scale, bool(terminated), bool(truncated), info

    def arm_parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": int(self.action_space.shape[0]),
            "obs_dim": int(self.observation_space.shape[0]),
            "max_steps": int(self.spec_cfg["max_steps"]),
            "action_limit": float(np.max(np.abs(self.action_space.high))),
            "control_hz": float(self.spec_cfg["control_hz"]),
        }


def make_safe_env(
    task_name: str,
    budget_rates: list[float] | np.ndarray | None = None,
    reward_scale: float = 1.0,
    cost_scale: float = 1.0,
) -> MultiConstraintMuJoCoWrapper:
    return MultiConstraintMuJoCoWrapper(
        task_name=task_name,
        budget_rates=budget_rates,
        reward_scale=reward_scale,
        cost_scale=cost_scale,
    )


def measure_min_action_cost_rates(
    task_name: str,
    gamma: float = 0.99,
    n_episodes: int = 10,
    seed: int = 101,
) -> np.ndarray:
    """Measure baseline low-action / minimal-excitation discounted cost rate C_min (with absorbing termination)."""
    env = make_safe_env(task_name)
    m = env.n_constraints
    ep_rates = []
    # Evaluate near-zero / small stabilizing actions (0.15x Gaussian) to measure minimal-action physical baseline
    rng = np.random.default_rng(seed + 777)
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep * 17)
        done = False
        disc_sum = np.zeros(m, dtype=np.float64)
        g_pow = 1.0
        last_c = np.zeros(m, dtype=np.float64)
        was_term = False
        while not done:
            act = np.clip(rng.normal(0.0, 0.15, size=env.action_space.shape), -1.0, 1.0).astype(np.float32)
            obs, _, terminated, truncated, info = env.step(act)
            c = np.asarray(info["raw_cost_vec"], dtype=np.float64)
            disc_sum += g_pow * c
            g_pow *= gamma
            last_c = c
            was_term = bool(terminated)
            done = terminated or truncated
        if was_term:
            # Absorbing fall cost for posture/termination prevents suicide-to-zero-cost exploit
            disc_sum += (g_pow / (1.0 - gamma)) * last_c
            rate = (1.0 - gamma) * disc_sum
        else:
            # Finite-horizon exact normalization for truncated 1000-step episodes
            rate = (1.0 - gamma) * disc_sum / max(1.0 - g_pow, 1e-8)
        ep_rates.append(rate)
    env.close()
    return np.mean(ep_rates, axis=0)


def calibrate_budgets_from_oracle(
    c_oracle: np.ndarray,
    c_min: np.ndarray,
    rho: float = 0.30,
) -> np.ndarray:
    """Zero-manual budget rule: d_j = C_min_j + rho * (C_oracle_j - C_min_j) (clipped to feasible [0.05, 0.85]).

    Note: for posture_jnt_limit (c_0), a passive/random policy falls immediately (c_min_0 -> 1.0 > c_oracle_0),
    whereas a standing policy has low posture cost. So when C_min_j >= C_oracle_j, we use rho * C_oracle_j
    (strictly tighter than Oracle while feasible for a balanced gait).
    """
    c_or = np.asarray(c_oracle, dtype=np.float64)
    c_mn = np.asarray(c_min, dtype=np.float64)
    budgets = np.zeros_like(c_or)
    for j in range(len(c_or)):
        if c_or[j] > c_mn[j] + 1e-3:
            b = c_mn[j] + rho * (c_or[j] - c_mn[j])
        else:
            # E.g. posture constraint where passive policy falls immediately -> tighten below Oracle
            b = max(0.05, (1.0 - (1.0 - rho) * 0.5) * c_or[j])
        budgets[j] = float(np.clip(b, 0.05, 0.85))
    return budgets


def run_preflight_env_assertions(task_name: str, arm_names: list[str], seed: int = 101) -> dict[str, Any]:
    """Run mandatory pre-GPU assertions: assert_zero_t0_leakage + 5-key assert_arm_parity."""
    obs_by_regime: dict[str, np.ndarray] = {}
    for regime_name, b_vec, r_scale in (
        ("budget_tight_1x", [0.10, 0.10, 0.10], 1.0),
        ("budget_nom_1x", [0.25, 0.25, 0.25], 1.0),
        ("budget_nom_10xR", [0.25, 0.25, 0.25], 10.0),
    ):
        env = make_safe_env(task_name, budget_rates=b_vec, reward_scale=r_scale)
        obs0, _ = env.reset(seed=seed)
        obs_by_regime[regime_name] = obs0
        env.close()

    t0_report = tier1_harness.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name=f"{task_name}:t=0")

    arm_configs: dict[str, dict[str, Any]] = {}
    for arm in arm_names:
        env = make_safe_env(task_name)
        arm_configs[arm] = env.arm_parity_config()
        env.close()

    parity_report = tier1_harness.assert_arm_parity(arm_configs)
    return {"t0_leakage": t0_report, "arm_parity": parity_report}
