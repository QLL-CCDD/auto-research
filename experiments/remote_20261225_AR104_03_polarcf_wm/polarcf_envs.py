"""Public benchmark environment wrappers (DMControl + MetaWorld) for AR104-03 PolarCF-WM.

Surgical MuJoCo compliance (per strategy review):
  1. NEVER fake mass/friction via env.step(alpha * action). Modify REAL MuJoCo model fields
     (body_mass, geom_friction, dof_damping, actuator_gear, qfrc_applied) AND invoke
     mj_setConst(model, data) after every model parameter change.
  2. On counterfactual branch restore_state, ALWAYS reset solver/contact caches
     (mj_resetData + restore qpos/qvel + zero qacc_warmstart + mj_forward) to eliminate
     warmstart/contact-cache leakage from the factual branch.
  3. Recommended Path A: episode-constant physical parameters (sampled once per episode,
     fixed within episode, varying across episodes) for realistic offline Rung-3 counterfactuals.
  4. Narrow behavior policy pi_b(a | s) = clip(mu_b(s) + sigma_pi * eps, -1, 1) for excitation sweep.
  5. MetaWorld push-v2 explicit Pre-Contact, In-Contact, In-Contact Withdrawal (suction hallucination),
     and In-Contact Cross-Axis Push (+x -> +y shared scalar mass transfer) slices.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np


def flatten_dmc_obs(obs_dict: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    parts = []
    slices: dict[str, tuple[int, int]] = {}
    idx = 0
    for k in sorted(obs_dict.keys()):
        arr = np.asarray(obs_dict[k], dtype=np.float32).ravel()
        slices[k] = (idx, idx + arr.size)
        parts.append(arr)
        idx += arr.size
    return np.concatenate(parts, axis=0), slices


def _call_mj_set_const_dmc(physics: Any) -> None:
    """Invoke MuJoCo mj_setConst cleanly on dm_control Physics after modifying mass/inertia."""
    try:
        import mujoco

        mujoco.mj_setConst(physics.model.ptr, physics.data.ptr)
        return
    except Exception:
        pass
    try:
        from dm_control.mujoco.wrapper.mjbindings import mjlib

        mjlib.mj_setConst(physics.model.ptr, physics.data.ptr)
        return
    except Exception:
        pass
    import mujoco

    mujoco.mj_setConst(physics.model._model, physics.data._data)


def _call_mj_reset_data_dmc(physics: Any) -> None:
    """Clear qacc_warmstart, contact cache, and solver buffers before counterfactual branch."""
    try:
        import mujoco

        mujoco.mj_resetData(physics.model.ptr, physics.data.ptr)
        return
    except Exception:
        pass
    try:
        from dm_control.mujoco.wrapper.mjbindings import mjlib

        mjlib.mj_resetData(physics.model.ptr, physics.data.ptr)
        return
    except Exception:
        pass
    import mujoco

    mujoco.mj_resetData(physics.model._model, physics.data._data)


@dataclass
class DisturbanceSample:
    add_force: np.ndarray     # (nv,) external generalized force
    act_gain: np.ndarray      # (da,) per-actuator real gear multiplier
    mass_scale: np.ndarray    # (nbody,) per-body mass multiplier (uniform or link-scaled)
    fric_scale: float         # scalar geom_friction[0] multiplier
    damp_scale: np.ndarray    # (nv,) per-dof damping multiplier
    obs_noise_std: float      # sensor white noise fraction on delta_s


class DMControlCFEnv:
    """DMControl physics wrapper with real MuJoCo parameter shifts, mj_setConst, and clean branch restore."""

    TASK_SPECS = {
        "cheetah-run": ("cheetah", "run", 25.0, 20.0),
        "reacher-hard": ("reacher", "hard", 0.04, 50.0),
        "pendulum-swingup": ("pendulum", "swingup", 0.40, 50.0),
        "walker-walk": ("walker", "walk", 18.0, 40.0),
    }

    def __init__(self, task_name: str, regime: str, seed: int = 101) -> None:
        from dm_control import suite

        if task_name not in self.TASK_SPECS:
            raise ValueError(f"Unknown DMControl task: {task_name}")
        domain, task, default_add_scale, control_hz = self.TASK_SPECS[task_name]
        self.task_name = task_name
        self.domain = domain
        self.task = task
        self.regime = regime
        self.control_hz = float(control_hz)
        self.add_force_scale = float(default_add_scale)

        self.env = suite.load(domain, task, task_kwargs={"random": int(seed)})
        self.physics = self.env.physics
        self.action_spec = self.env.action_spec()
        self.action_dim = int(self.action_spec.shape[0])
        self.action_limit = float(np.max(np.abs(self.action_spec.maximum)))
        self.nv = int(self.physics.model.nv)
        self.nbody = int(self.physics.model.nbody)

        self.base_body_mass = self.physics.model.body_mass.copy()
        self.base_body_inertia = self.physics.model.body_inertia.copy()
        self.base_geom_friction = self.physics.model.geom_friction.copy()
        self.base_dof_damping = self.physics.model.dof_damping.copy()
        self.base_actuator_gear = self.physics.model.actuator_gear.copy()

        ts = self.env.reset()
        obs0, self.obs_slices = flatten_dmc_obs(ts.observation)
        self.obs_dim = int(obs0.shape[0])
        self.obs_noise_vec = np.zeros(self.obs_dim, dtype=np.float32)

        # Deterministic smooth behavior policy matrix for narrow-pi_b sweep
        pol_rng = np.random.default_rng(12345 + self.obs_dim * 17 + self.action_dim)
        self.pol_W = (pol_rng.normal(0.0, 1.0, size=(self.action_dim, self.obs_dim)) / np.sqrt(self.obs_dim)).astype(
            np.float32
        )
        self.pol_b = pol_rng.uniform(-0.3, 0.3, size=(self.action_dim,)).astype(np.float32)

    def _restore_nominal_model(self) -> None:
        self.physics.model.body_mass[:] = self.base_body_mass
        self.physics.model.body_inertia[:] = self.base_body_inertia
        self.physics.model.geom_friction[:] = self.base_geom_friction
        self.physics.model.dof_damping[:] = self.base_dof_damping
        self.physics.model.actuator_gear[:] = self.base_actuator_gear
        self.physics.data.qfrc_applied[:] = 0.0
        _call_mj_set_const_dmc(self.physics)

    def _apply_disturbance(self, d: DisturbanceSample) -> None:
        self.physics.model.body_mass[:] = self.base_body_mass * d.mass_scale
        self.physics.model.body_inertia[:] = self.base_body_inertia * d.mass_scale[:, None]
        self.physics.model.geom_friction[:, 0] = self.base_geom_friction[:, 0] * float(d.fric_scale)
        self.physics.model.dof_damping[:] = self.base_dof_damping * d.damp_scale
        self.physics.model.actuator_gear[:, 0] = self.base_actuator_gear[:, 0] * d.act_gain
        _call_mj_set_const_dmc(self.physics)
        self.physics.data.qfrc_applied[:] = d.add_force

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        self._restore_nominal_model()
        ts = self.env.reset()
        if rng is not None:
            qpos = self.physics.data.qpos.copy()
            qvel = self.physics.data.qvel.copy() + rng.normal(0.0, 0.05, size=self.physics.data.qvel.shape)
            self.set_state_snapshot((qpos, qvel))
            ts_obs = self.env.task.get_observation(self.physics)
            obs, _ = flatten_dmc_obs(ts_obs)
            return obs
        obs, _ = flatten_dmc_obs(ts.observation)
        return obs

    def get_state_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.physics.data.qpos.copy(), self.physics.data.qvel.copy()

    def set_state_snapshot(self, snap: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Hermetically restore state with zeroed qacc_warmstart & cleared contact cache."""
        qpos, qvel = snap
        self._restore_nominal_model()
        _call_mj_reset_data_dmc(self.physics)
        self.physics.data.qpos[:] = qpos
        self.physics.data.qvel[:] = qvel
        self.physics.data.qacc_warmstart[:] = 0.0
        self.physics.data.ctrl[:] = 0.0
        self.physics.data.qfrc_applied[:] = 0.0
        self.physics.forward()
        obs, _ = flatten_dmc_obs(self.env.task.get_observation(self.physics))
        return obs

    def step_with_disturbance(self, action: np.ndarray, d: DisturbanceSample) -> tuple[np.ndarray, float]:
        self._apply_disturbance(d)
        a_cmd = np.clip(action, -self.action_limit, self.action_limit)
        ts = self.env.step(a_cmd)
        obs, _ = flatten_dmc_obs(ts.observation)
        rew = float(ts.reward or 0.0)
        self._restore_nominal_model()
        return obs, rew

    def sample_disturbance(self, rng: np.random.Generator) -> DisturbanceSample:
        ones_body = np.ones(self.nbody, dtype=np.float64)
        ones_nv = np.ones(self.nv, dtype=np.float64)
        ones_da = np.ones(self.action_dim, dtype=np.float64)

        if self.regime == "pure_additive":
            add_f = rng.normal(0.0, self.add_force_scale, size=self.nv)
            return DisturbanceSample(add_f, ones_da, ones_body, 1.0, ones_nv, 0.0)
        elif self.regime == "anisotropic_mult":
            gains = rng.uniform(0.35, 1.65, size=self.action_dim)
            return DisturbanceSample(np.zeros(self.nv), gains, ones_body, 1.0, ones_nv, 0.0)
        elif self.regime == "shared_mass_friction":
            # Shared scalar body mass (cross-axis!) + real ground/contact friction + joint damping
            m_scal = float(rng.uniform(0.45, 2.00))
            fric = float(rng.uniform(0.25, 2.50))
            damp = rng.uniform(0.4, 2.0, size=self.nv)
            return DisturbanceSample(
                np.zeros(self.nv), ones_da, np.full(self.nbody, m_scal, dtype=np.float64), fric, damp, 0.0
            )
        elif self.regime == "mixed_add_mult":
            # Real external force + anisotropic real gear gains + correlated scalar mass + friction + damping
            z_corr = float(rng.normal(0.0, 1.0))
            add_f = rng.normal(0.0, 0.70 * self.add_force_scale, size=self.nv)
            add_f = add_f + 0.35 * self.add_force_scale * z_corr * np.linspace(1.0, -0.5, self.nv)
            gains = np.clip(rng.uniform(0.35, 1.65, size=self.action_dim) + 0.15 * z_corr, 0.25, 1.85)
            m_scal = float(np.clip(1.0 - 0.25 * z_corr + rng.uniform(-0.20, 0.20), 0.50, 1.80))
            fric = float(np.clip(1.0 + 0.35 * z_corr + rng.uniform(-0.30, 0.30), 0.25, 2.40))
            damp = np.clip(1.0 + 0.25 * z_corr + rng.uniform(-0.20, 0.20, size=self.nv), 0.4, 1.9)
            return DisturbanceSample(
                add_f, gains, np.full(self.nbody, m_scal, dtype=np.float64), fric, damp, 0.0
            )
        elif self.regime == "noisy_obs_lag":
            add_f = rng.normal(0.0, 0.70 * self.add_force_scale, size=self.nv)
            gains = rng.uniform(0.35, 1.65, size=self.action_dim)
            m_scal = float(rng.uniform(0.60, 1.50))
            fric = float(rng.uniform(0.40, 1.80))
            return DisturbanceSample(
                add_f, gains, np.full(self.nbody, m_scal, dtype=np.float64), fric, ones_nv, 0.35
            )
        raise ValueError(f"Unknown regime: {self.regime}")

    def check_zero_t0_leakage_obs(self, seed: int = 0) -> dict[str, np.ndarray]:
        self.reset()
        snap = self.get_state_snapshot()
        obs_by_regime: dict[str, np.ndarray] = {}
        extremes = {
            "nominal": DisturbanceSample(
                np.zeros(self.nv), np.ones(self.action_dim), np.ones(self.nbody), 1.0, np.ones(self.nv), 0.0
            ),
            "light_slippery_high_gain": DisturbanceSample(
                np.full(self.nv, self.add_force_scale),
                np.full(self.action_dim, 1.7),
                np.full(self.nbody, 0.45),
                0.25,
                np.full(self.nv, 0.4),
                0.0,
            ),
            "heavy_sticky_low_gain": DisturbanceSample(
                np.full(self.nv, -self.add_force_scale),
                np.full(self.action_dim, 0.3),
                np.full(self.nbody, 2.0),
                2.5,
                np.full(self.nv, 2.0),
                0.0,
            ),
        }
        for name, dist in extremes.items():
            self.set_state_snapshot(snap)
            self._apply_disturbance(dist)
            self.physics.forward()
            obs, _ = flatten_dmc_obs(self.env.task.get_observation(self.physics))
            obs_by_regime[name] = obs
        self._restore_nominal_model()
        return obs_by_regime

    def sample_behavior_action(
        self, s: np.ndarray, rng: np.random.Generator, sigma_pi: float | None = None, prev_action: np.ndarray | None = None
    ) -> np.ndarray:
        """If sigma_pi is None, use rich broad exploratory policy; else narrow pi_b(a|s)=clip(mu_b(s)+sigma_pi*eps)."""
        if sigma_pi is not None:
            mu = 0.65 * np.tanh(self.pol_W @ s + self.pol_b)
            a = mu + rng.normal(0.0, float(sigma_pi), size=self.action_dim)
            return np.clip(a, -self.action_limit, self.action_limit).astype(np.float32)
        return sample_exploratory_action(rng, self.action_dim, prev_action=prev_action)

    def state_reward_score(self, s_next: np.ndarray, action: np.ndarray) -> np.ndarray:
        if self.task_name == "cheetah-run":
            v0 = self.obs_slices["velocity"][0]
            return s_next[..., v0] - 0.05 * np.sum(action ** 2, axis=-1)
        elif self.task_name == "reacher-hard":
            t0, t1 = self.obs_slices["to_target"]
            return -np.linalg.norm(s_next[..., t0:t1], axis=-1) - 0.01 * np.sum(action ** 2, axis=-1)
        elif self.task_name == "pendulum-swingup":
            o0, _ = self.obs_slices["orientation"]
            v0, _ = self.obs_slices["velocity"]
            return s_next[..., o0] - 0.05 * (s_next[..., v0] ** 2) - 0.01 * np.sum(action ** 2, axis=-1)
        elif self.task_name == "walker-walk":
            v0 = self.obs_slices["velocity"][0]
            h0 = self.obs_slices["height"][0]
            return s_next[..., v0] + np.clip(s_next[..., h0] - 0.8, -1.0, 0.5) - 0.05 * np.sum(action ** 2, axis=-1)
        raise ValueError(self.task_name)


class MetaWorldContactCFEnv:
    """MetaWorld push-v2 contact manipulation wrapper with:
      - Real model.body_mass & model.geom_friction changes + mj_setConst
      - Clean state restore (mj_resetData + zero qacc_warmstart + mj_forward)
      - Episode-constant object mass & friction (no unphysical per-step mass resampling!)
      - Explicit slices: Pre-Contact, In-Contact, In-Contact Withdrawal (suction hallucination),
        and In-Contact Cross-Axis Push (+x -> +y shared scalar mass transfer).
    """

    def __init__(self, task_name: str = "push-v2", seed: int = 101) -> None:
        import metaworld

        self.task_name = task_name
        self.control_hz = 20.0
        mt1 = metaworld.MT1(task_name, seed=int(seed))
        self.env = mt1.train_classes[task_name]()
        self.tasks = mt1.train_tasks
        self.env.set_task(self.tasks[0])
        self.env.reset(seed=int(seed))

        self.model = self.env.model
        self.data = self.env.data
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = 1.0
        self.obs_dim = 14

        self.obj_body_ids = [
            i for i in range(self.model.nbody)
            if any(tok in (self.model.body(i).name or "").lower() for tok in ("obj", "puck", "drawer", "box", "cube"))
        ]
        self.obj_geom_ids = [i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] in self.obj_body_ids]
        self.base_body_mass = self.model.body_mass.copy()
        self.base_body_inertia = self.model.body_inertia.copy()
        self.base_geom_friction = self.model.geom_friction.copy()

    def _extract_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_obs, dtype=np.float32).ravel()
        return np.concatenate([raw[:11], raw[-3:]], axis=0).astype(np.float32)

    def is_in_contact(self, obs: np.ndarray) -> bool:
        return float(np.linalg.norm(obs[:3] - obs[4:7])) <= 0.085

    def _restore_nominal(self) -> None:
        import mujoco

        self.model.body_mass[:] = self.base_body_mass
        self.model.body_inertia[:] = self.base_body_inertia
        self.model.geom_friction[:] = self.base_geom_friction
        mujoco.mj_setConst(self.model, self.data)

    def _apply_contact_dist(self, obj_mass_scale: float, obj_fric_scale: float) -> None:
        import mujoco

        self.model.body_mass[:] = self.base_body_mass
        self.model.body_inertia[:] = self.base_body_inertia
        self.model.geom_friction[:] = self.base_geom_friction
        for bid in self.obj_body_ids:
            self.model.body_mass[bid] = self.base_body_mass[bid] * float(obj_mass_scale)
            self.model.body_inertia[bid] = self.base_body_inertia[bid] * float(obj_mass_scale)
        for gid in self.obj_geom_ids:
            self.model.geom_friction[gid, 0] = self.base_geom_friction[gid, 0] * float(obj_fric_scale)
        mujoco.mj_setConst(self.model, self.data)

    def reset(self, rng: np.random.Generator | None = None, near_object_prob: float = 0.0) -> np.ndarray:
        self._restore_nominal()
        if rng is not None:
            t_idx = int(rng.integers(0, len(self.tasks)))
            self.env.set_task(self.tasks[t_idx])
            raw, _ = self.env.reset(seed=int(rng.integers(1, 100000)))
        else:
            raw, _ = self.env.reset()
        obs = self._extract_obs(raw)
        if rng is not None and rng.random() < near_object_prob:
            for _ in range(20):
                delta = np.clip((obs[4:7] - obs[:3]) * 6.0, -1.0, 1.0)
                act = np.array([delta[0], delta[1], delta[2], 0.5], dtype=np.float32)
                raw, _, _, _, _ = self.env.step(act)
                obs = self._extract_obs(raw)
                if np.linalg.norm(obs[:3] - obs[4:7]) < 0.045:
                    break
        return obs

    def get_state_snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.data.qpos.copy(),
            self.data.qvel.copy(),
            self.data.mocap_pos.copy(),
            self.data.mocap_quat.copy(),
        )

    def set_state_snapshot(self, snap: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        import mujoco

        qpos, qvel, mpos, mquat = snap
        self._restore_nominal()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.mocap_pos[:] = mpos
        self.data.mocap_quat[:] = mquat
        self.data.qacc_warmstart[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._extract_obs(self.env._get_obs())

    def step_with_dist(self, action: np.ndarray, obj_mass_scale: float, obj_fric_scale: float) -> tuple[np.ndarray, float]:
        self._apply_contact_dist(obj_mass_scale, obj_fric_scale)
        raw, rew, _, _, _ = self.env.step(np.clip(action, -1.0, 1.0))
        obs = self._extract_obs(raw)
        self._restore_nominal()
        return obs, float(rew)

    def check_zero_t0_leakage_obs(self, seed: int = 0) -> dict[str, np.ndarray]:
        import mujoco

        self.reset()
        snap = self.get_state_snapshot()
        obs_by_regime: dict[str, np.ndarray] = {}
        for name, (ms, fs) in [("nominal", (1.0, 1.0)), ("light_slippery", (0.25, 0.2)), ("heavy_sticky", (3.5, 2.5))]:
            self.set_state_snapshot(snap)
            self._apply_contact_dist(ms, fs)
            mujoco.mj_forward(self.model, self.data)
            obs_by_regime[name] = self._extract_obs(self.env._get_obs())
        self._restore_nominal()
        return obs_by_regime


class DMControlFingerContactCFEnv:
    """Built-in DMControl finger-spin unilateral contact benchmark:
    2-DOF finger manipulating free 1-DOF spinner with unknown episode-constant spinner mass & damping/friction.
    Guarantees Pre-Contact (unexcited spinner) vs In-Contact vs In-Contact Withdrawal (suction check).
    """

    def __init__(self, seed: int = 101) -> None:
        from dm_control import suite

        self.task_name = "finger-spin"
        self.control_hz = 50.0
        self.env = suite.load("finger", "spin", task_kwargs={"random": int(seed)})
        self.physics = self.env.physics
        self.action_dim = int(self.env.action_spec().shape[0])
        self.action_limit = 1.0
        ts = self.env.reset()
        obs0, self.obs_slices = flatten_dmc_obs(ts.observation)
        self.obs_dim = int(obs0.shape[0])

        self.spinner_body_id = int(self.physics.model.name2id("spinner", "body"))
        self.spinner_dof_id = int(self.physics.model.joint("hinge").dofadr[0])
        self.base_body_mass = self.physics.model.body_mass.copy()
        self.base_body_inertia = self.physics.model.body_inertia.copy()
        self.base_dof_damping = self.physics.model.dof_damping.copy()
        self.base_geom_friction = self.physics.model.geom_friction.copy()
        # Identify spinner velocity index in flattened obs
        vel_start = self.obs_slices["velocity"][0]
        self.spinner_vel_obs_idx = vel_start + self.spinner_dof_id

    def _restore_nominal(self) -> None:
        self.physics.model.body_mass[:] = self.base_body_mass
        self.physics.model.body_inertia[:] = self.base_body_inertia
        self.physics.model.dof_damping[:] = self.base_dof_damping
        self.physics.model.geom_friction[:] = self.base_geom_friction
        _call_mj_set_const_dmc(self.physics)

    def _apply_contact_dist(self, spin_mass_scale: float, spin_fric_scale: float, spin_damp_scale: float) -> None:
        self.physics.model.body_mass[:] = self.base_body_mass
        self.physics.model.body_inertia[:] = self.base_body_inertia
        self.physics.model.dof_damping[:] = self.base_dof_damping
        self.physics.model.geom_friction[:] = self.base_geom_friction
        self.physics.model.body_mass[self.spinner_body_id] = self.base_body_mass[self.spinner_body_id] * float(spin_mass_scale)
        self.physics.model.body_inertia[self.spinner_body_id] = self.base_body_inertia[self.spinner_body_id] * float(spin_mass_scale)
        self.physics.model.dof_damping[self.spinner_dof_id] = max(self.base_dof_damping[self.spinner_dof_id], 0.05) * float(spin_damp_scale)
        self.physics.model.geom_friction[:, 0] = self.base_geom_friction[:, 0] * float(spin_fric_scale)
        _call_mj_set_const_dmc(self.physics)

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        self._restore_nominal()
        ts = self.env.reset()
        if rng is not None:
            qpos = self.physics.data.qpos.copy()
            qvel = self.physics.data.qvel.copy() + rng.normal(0.0, 0.05, size=self.physics.data.qvel.shape)
            self.set_state_snapshot((qpos, qvel))
            obs, _ = flatten_dmc_obs(self.env.task.get_observation(self.physics))
            return obs
        obs, _ = flatten_dmc_obs(ts.observation)
        return obs

    def get_state_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.physics.data.qpos.copy(), self.physics.data.qvel.copy()

    def set_state_snapshot(self, snap: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        qpos, qvel = snap
        self._restore_nominal()
        _call_mj_reset_data_dmc(self.physics)
        self.physics.data.qpos[:] = qpos
        self.physics.data.qvel[:] = qvel
        self.physics.data.qacc_warmstart[:] = 0.0
        self.physics.data.ctrl[:] = 0.0
        self.physics.forward()
        obs, _ = flatten_dmc_obs(self.env.task.get_observation(self.physics))
        return obs

    def step_with_dist(self, action: np.ndarray, ms: float, fs: float, ds: float) -> tuple[np.ndarray, float, bool]:
        self._apply_contact_dist(ms, fs, ds)
        ts = self.env.step(np.clip(action, -1.0, 1.0))
        in_contact = int(self.physics.data.ncon) > 0
        obs, _ = flatten_dmc_obs(ts.observation)
        rew = float(ts.reward or 0.0)
        self._restore_nominal()
        return obs, rew, in_contact

    def check_zero_t0_leakage_obs(self, seed: int = 0) -> dict[str, np.ndarray]:
        self.reset()
        snap = self.get_state_snapshot()
        obs_by_regime: dict[str, np.ndarray] = {}
        for name, (ms, fs, ds) in [("nominal", (1.0, 1.0, 1.0)), ("light", (0.3, 0.25, 0.3)), ("heavy", (3.0, 2.5, 3.0))]:
            self.set_state_snapshot(snap)
            self._apply_contact_dist(ms, fs, ds)
            self.physics.forward()
            obs, _ = flatten_dmc_obs(self.env.task.get_observation(self.physics))
            obs_by_regime[name] = obs
        self._restore_nominal()
        return obs_by_regime


def sample_exploratory_action(
    rng: np.random.Generator, action_dim: int, prev_action: np.ndarray | None = None
) -> np.ndarray:
    u = rng.random()
    if u < 0.45:
        return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
    elif u < 0.75 and prev_action is not None:
        return np.clip(0.65 * prev_action + rng.normal(0.0, 0.55, size=action_dim), -1.0, 1.0).astype(np.float32)
    return np.clip(rng.normal(0.0, 0.9, size=action_dim), -1.0, 1.0).astype(np.float32)


def sample_angle_diverse_counterfactuals(
    rng: np.random.Generator, a_fact: np.ndarray, n_cf: int = 12
) -> np.ndarray:
    """Span cos(a', a_fact) in [-1, +1] including exact opposing (-a_fact) and exact orthogonal (cos=0)."""
    d_a = a_fact.shape[0]
    a_norm = float(np.linalg.norm(a_fact))
    cands = [
        np.clip(-a_fact, -1.0, 1.0),
        np.clip(-0.8 * a_fact + rng.normal(0.0, 0.15, size=d_a), -1.0, 1.0),
        np.clip(0.5 * a_fact + rng.normal(0.0, 0.4, size=d_a), -1.0, 1.0),
    ]
    if d_a >= 2 and a_norm > 1e-4:
        u = a_fact / a_norm
        for _ in range(2):
            r = rng.normal(0.0, 1.0, size=d_a)
            r_orth = r - np.dot(r, u) * u
            rn = float(np.linalg.norm(r_orth))
            if rn > 1e-4:
                r_orth = r_orth / rn * min(max(a_norm, 0.5), 0.95)
            cands.append(np.clip(r_orth, -1.0, 1.0))
    while len(cands) < n_cf:
        cands.append(rng.uniform(-1.0, 1.0, size=d_a))
    return np.stack(cands[:n_cf], axis=0).astype(np.float32)


def fingerprint_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()
