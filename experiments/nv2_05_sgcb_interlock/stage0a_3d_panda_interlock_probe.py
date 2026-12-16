#!/usr/bin/env python3
"""
NV2-05 Gate-0 Stage-0a Phenomenon-First 3D Steelman Probe
3D 7-DoF Franka Panda Hidden Kinematic Interlock & Overlapping Friction-Jamming Lockbox
- Real 3D 7-DoF Franka Panda (robosuite 1.4.1 / MuJoCo 3.1.6, OSC_POSE 20Hz, real mj_contactForce)
- 4 visually identical 3D sliding latches (q_i=0 at t=0 -> STRICT zero t=0 side-channel leakage)
- Hidden 2-stage prerequisite chain (i1 -> i2 among 4 latches, 12 hidden DAG topologies)
- Physical wedge against classic FSMs:
    1) Overlapping unlocked static-friction [4.5, 13.0]N vs locked irreversible jam threshold [7.0, 16.0]N
       -> NO global scalar safe probe force exists!
    2) Cross-material compliance aliasing (soft-shell locked K ~ 1.4-2.0 N/mm == stiff-shell unlocked K ~ 1.4-2.0 N/mm)
       -> Single-latch absolute stiffness threshold FSM fails; requires cross-latch relative compliance memory!
- Strict 0/1 sparse terminal reward (rew = 1.0 iff stage == 2; jam or timeout -> 0.0).
- Stage-0a compact probe (probe_seed=777 disjoint from holdout_seeds=[0,1,2]):
    oracle_ppo, veto1_fixed_thresh_fsm, blind_dr_stateless, gru_ppo_lr1e3, gru_ppo_lr3e3
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import tempfile
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

import tier1_harness as th

from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask

REGIME_NAMES = ["soft_delicate", "soft_heavy", "stiff_delicate", "stiff_heavy"]
LATCH_YS = np.array([-0.105, -0.035, 0.035, 0.105], dtype=np.float64)


def _write_lockbox_xml() -> str:
    """Create a 3D 4-latch sliding lockbox MJCF facing Panda (latches arrayed along Y, slide along +X)."""
    xml = """<mujoco model="interlock_lockbox">
  <asset>
    <material name="box_base_mat" rgba="0.28 0.30 0.34 1"/>
    <material name="latch_mat" rgba="0.72 0.75 0.80 1"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <!-- Fixed housing base facing Panda (+X push direction) -->
        <geom name="base_plate" type="box" group="0" pos="0.035 0 0.015" size="0.080 0.155 0.015"
              material="box_base_mat" mass="25.0" friction="2.0 0.05 0.01" solref="0.004 1"/>
        <geom name="back_wall" type="box" group="0" pos="0.105 0 0.054" size="0.010 0.155 0.026"
              material="box_base_mat" mass="5.0" solref="0.004 1"/>
        <!-- 4 visually identical 3D sliding latches along +X, arrayed along Y (2mm rail clearance above base_plate z=0.030) -->
        <body name="latch_0" pos="-0.022 -0.105 0.054">
          <joint name="latch_j0" type="slide" axis="1 0 0" limited="true" range="0.0 0.060"
                 damping="12.0" frictionloss="1.0" stiffness="1500.0"/>
          <geom name="latch_g0" type="box" group="0" size="0.022 0.022 0.020" material="latch_mat"
                mass="0.18" friction="0.4 0.01 0.001" solref="0.006 1"/>
        </body>
        <body name="latch_1" pos="-0.022 -0.035 0.054">
          <joint name="latch_j1" type="slide" axis="1 0 0" limited="true" range="0.0 0.060"
                 damping="12.0" frictionloss="1.0" stiffness="1500.0"/>
          <geom name="latch_g1" type="box" group="0" size="0.022 0.022 0.020" material="latch_mat"
                mass="0.18" friction="0.4 0.01 0.001" solref="0.006 1"/>
        </body>
        <body name="latch_2" pos="-0.022 0.035 0.054">
          <joint name="latch_j2" type="slide" axis="1 0 0" limited="true" range="0.0 0.060"
                 damping="12.0" frictionloss="1.0" stiffness="1500.0"/>
          <geom name="latch_g2" type="box" group="0" size="0.022 0.022 0.020" material="latch_mat"
                mass="0.18" friction="0.4 0.01 0.001" solref="0.006 1"/>
        </body>
        <body name="latch_3" pos="-0.022 0.105 0.054">
          <joint name="latch_j3" type="slide" axis="1 0 0" limited="true" range="0.0 0.060"
                 damping="12.0" frictionloss="1.0" stiffness="1500.0"/>
          <geom name="latch_g3" type="box" group="0" size="0.022 0.022 0.020" material="latch_mat"
                mass="0.18" friction="0.4 0.01 0.001" solref="0.006 1"/>
        </body>
      </body>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 0.0" name="bottom_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 0.075" name="top_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0.11 0.16 0" name="horizontal_radius_site"/>
    </body>
  </worldbody>
</mujoco>
"""
    path = os.path.join(tempfile.gettempdir(), f"nv2_05_lockbox_{os.getpid()}.xml")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(xml)
    return path


class LockboxObject(MujocoXMLObject):
    def __init__(self, xml_path: str):
        super().__init__(
            xml_path,
            name="lockbox",
            joints=None,  # Fixed to arena/table (no freejoint -> stable physical pushing)
            obj_type="all",
            duplicate_collision_geoms=True,
        )


def sample_latent_interlock(rng: np.random.Generator, regime_id: int | None = None) -> dict:
    if regime_id is None:
        regime_id = int(rng.integers(0, 4))
    perm = rng.permutation(4)
    chain = [int(perm[0]), int(perm[1])]

    if regime_id == 0:  # soft_delicate
        k_locked = float(rng.uniform(1400.0, 1900.0))
        k_unlocked = float(rng.uniform(350.0, 520.0))
        f_act = float(rng.uniform(4.8, 6.6))
        f_jam = float(rng.uniform(7.2, 9.0))
    elif regime_id == 1:  # soft_heavy
        k_locked = float(rng.uniform(1500.0, 2000.0))
        k_unlocked = float(rng.uniform(400.0, 580.0))
        f_act = float(rng.uniform(9.5, 11.8))
        f_jam = float(rng.uniform(12.5, 15.0))
    elif regime_id == 2:  # stiff_delicate (k_unlocked overlaps soft_delicate k_locked!)
        k_locked = float(rng.uniform(4500.0, 6200.0))
        k_unlocked = float(rng.uniform(1400.0, 1950.0))
        f_act = float(rng.uniform(5.0, 6.8))
        f_jam = float(rng.uniform(7.4, 9.2))
    else:  # stiff_heavy
        k_locked = float(rng.uniform(4800.0, 6500.0))
        k_unlocked = float(rng.uniform(1500.0, 2100.0))
        f_act = float(rng.uniform(10.0, 12.5))
        f_jam = float(rng.uniform(13.0, 15.8))

    return {
        "regime_id": int(regime_id),
        "regime_name": REGIME_NAMES[regime_id],
        "chain": chain,
        "k_locked": k_locked,
        "k_unlocked": k_unlocked,
        "f_act": f_act,
        "f_jam": f_jam,
    }


class PandaInterlockLockboxEnv(Lift):
    """3D 7-DoF Franka Panda manipulating 4 visually identical hidden-interlock latches."""

    OBS_DIM = 16
    PRIV_DIM = 7  # [one_hot(active_latch, 4), f_act_norm, f_jam_norm, k_ratio_norm]
    ACT_DIM = 3   # [latch_x_norm, force_norm, stroke_norm] in [-1, 1]^3
    MAX_STEPS = 9

    def __init__(self):
        self._xml_path = _write_lockbox_xml()
        self._latent = sample_latent_interlock(np.random.default_rng(0), 0)
        self._stage = 0
        self._opened = [False, False, False, False]
        self._step_cnt = 0

        ctrl_cfg = load_controller_config(default_controller="OSC_POSE")
        ctrl_cfg["kp"] = 75.0
        super().__init__(
            robots="Panda",
            controller_configs=ctrl_cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            horizon=1200,
            hard_reset=False,
        )
        m = self.sim.model._model
        self._latch_jids = [self.sim.model.joint_name2id(f"lockbox_latch_j{k}") for k in range(4)]
        self._latch_qadr = [int(m.jnt_qposadr[j]) for j in self._latch_jids]
        self._latch_dadr = [int(m.jnt_dofadr[j]) for j in self._latch_jids]
        self._latch_bids = [self.sim.model.body_name2id(f"lockbox_latch_{k}") for k in range(4)]

    def _load_model(self):
        super()._load_model()
        self.lockbox = LockboxObject(self._xml_path)
        self.cube = self.lockbox  # keep Lift parent references harmless
        self.lockbox.get_obj().set("pos", f"0.04 0.0 {self.table_offset[2]:.4f}")
        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.lockbox],
        )

    def _setup_observables(self):
        # Skip Lift's cube-specific observable (which assumes freejoint) to keep zero t=0 leakage cleanly
        return super(Lift, self)._setup_observables()

    def _reset_internal(self):
        super(Lift, self)._reset_internal()

    def _apply_latch_physics(self, active_latch: int, in_friction_zone: list[bool]):
        m = self.sim.model._model
        for k in range(4):
            jid = self._latch_jids[k]
            dadr = self._latch_dadr[k]
            if self._opened[k]:
                m.jnt_range[jid] = np.array([0.042, 0.055])
                m.jnt_stiffness[jid] = 200.0
                m.dof_frictionloss[dadr] = 25.0
                m.dof_damping[dadr] = 30.0
            elif k == active_latch:
                m.jnt_range[jid] = np.array([0.0, 0.055])
                if not in_friction_zone[k]:
                    # Sub-threshold compliant pre-travel (0..5.5mm): reveals lower K_unlocked safely!
                    m.jnt_stiffness[jid] = self._latent["k_unlocked"]
                    m.dof_frictionloss[dadr] = 0.6
                    m.dof_damping[dadr] = 10.0
                else:
                    # Main sliding zone (>= 5.5mm): high static friction F_act must be overcome!
                    m.jnt_stiffness[jid] = 30.0
                    m.dof_frictionloss[dadr] = self._latent["f_act"]
                    m.dof_damping[dadr] = 14.0
            else:
                # Locked by internal shear-pin: high stiffness K_locked, tiny physical range!
                m.jnt_range[jid] = np.array([0.0, 0.008])
                m.jnt_stiffness[jid] = self._latent["k_locked"]
                m.dof_frictionloss[dadr] = 0.6
                m.dof_damping[dadr] = 22.0

    def _get_latch_push_force(self, latch_idx: int) -> float:
        bid = self._latch_bids[latch_idx]
        m_raw = self.sim.model._model
        d_raw = self.sim.data._data
        cf = np.zeros(6, dtype=np.float64)
        total_f = 0.0
        for i in range(d_raw.ncon):
            con = d_raw.contact[i]
            b1 = m_raw.geom_bodyid[con.geom1]
            b2 = m_raw.geom_bodyid[con.geom2]
            if b1 == bid or b2 == bid:
                other = b2 if b1 == bid else b1
                oname = self.sim.model.body_id2name(other) or ""
                if "robot0" in oname or "gripper0" in oname or "finger" in oname or "hand" in oname:
                    mujoco.mj_contactForce(m_raw, d_raw, i, cf)
                    total_f += math.sqrt(cf[0] * cf[0] + cf[1] * cf[1] + cf[2] * cf[2])
        return total_f

    def _pack_priv(self) -> np.ndarray:
        oh = np.zeros(4, dtype=np.float32)
        if self._stage < 2:
            oh[self._latent["chain"][self._stage]] = 1.0
        return np.concatenate([
            oh,
            np.array([
                (self._latent["f_act"] - 8.5) / 4.5,
                (self._latent["f_jam"] - 11.5) / 4.5,
                (math.log(self._latent["k_locked"]) - 8.0) / 1.0,
            ], dtype=np.float32),
        ])

    def reset_with_spec(self, ep_seed: int, fixed_regime: int | None = None):
        rng = np.random.default_rng(ep_seed)
        self._latent = sample_latent_interlock(rng, fixed_regime)
        np.random.seed(ep_seed % (2**31 - 1))
        self._stage = 0
        self._opened = [False, False, False, False]
        self._step_cnt = 0

        super().reset()
        m_raw = self.sim.model._model
        d_raw = self.sim.data._data
        for k in range(4):
            d_raw.qpos[self._latch_qadr[k]] = 0.0
            d_raw.qvel[self._latch_dadr[k]] = 0.0
        self._apply_latch_physics(self._latent["chain"][0], [False] * 4)
        mujoco.mj_forward(m_raw, d_raw)

        # Strict zero-privilege t=0 observation (identical across all hidden topologies & regimes!)
        obs0 = np.zeros(self.OBS_DIM, dtype=np.float32)
        return obs0, self._pack_priv(), dict(self._latent)

    def step_macro(self, act_3d: np.ndarray):
        """
        Execute one real 3D 7-DoF Panda physical contact push/micro-probe on selected latch.
        act_3d in [-1, 1]^3:
          - act[0]: continuous X mapping to latch_idx in {0, 1, 2, 3}
          - act[1]: commanded push force limit F_cmd in [2.6, 16.6] N
          - act[2]: target stroke dy_cmd in [0.006, 0.052] m
        """
        act = np.clip(np.asarray(act_3d, dtype=np.float64), -1.0, 1.0)
        latch_idx = int(np.clip(math.floor((act[0] + 1.0) * 2.0), 0, 3))
        f_cmd = 2.6 + 0.5 * (float(act[1]) + 1.0) * 14.0
        dy_cmd = 0.006 + 0.5 * (float(act[2]) + 1.0) * 0.046

        self._step_cnt += 1
        active_latch = self._latent["chain"][self._stage] if self._stage < 2 else -1
        in_fz = [False, False, False, False]
        self._apply_latch_physics(active_latch, in_fz)

        m_raw = self.sim.model._model
        d_raw = self.sim.data._data
        raw_obs = self._get_observations(force_update=True)

        box_x_front = 0.04 - 0.022 - 0.022  # latch front face X in world coords (-0.004)
        z_push = float(self.table_offset[2]) + 0.054
        y_tgt = float(LATCH_YS[latch_idx])

        # Phase 1: Position closed fingertips cleanly in front of chosen latch (adaptive early-stop)
        tgt_pre = np.array([box_x_front - 0.020, y_tgt, z_push])
        for _ in range(22):
            eef = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)
            err = tgt_pre - eef
            if float(np.linalg.norm(err)) < 0.007:
                break
            osc = np.zeros(7)
            osc[:3] = np.clip(err * 16.0, -1.0, 1.0)
            osc[6] = 1.0  # fingers closed as compliant probe tip
            raw_obs, _, _, _ = super().step(osc)

        # Phase 2: Closed-loop admittance force-regulated push along +X (32 real 20Hz OSC steps)
        q0 = float(d_raw.qpos[self._latch_qadr[latch_idx]])
        max_dx = 0.0
        max_fx = 0.0
        ema_fx = 0.0
        jammed = False
        unlocked_now = False
        x_contact0 = None
        for s in range(32):
            q_cur = float(d_raw.qpos[self._latch_qadr[latch_idx]])
            if latch_idx == active_latch and not self._opened[latch_idx]:
                if q_cur >= 0.0055 and not in_fz[latch_idx]:
                    in_fz[latch_idx] = True
                    self._apply_latch_physics(active_latch, in_fz)

            eef = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)
            fx = self._get_latch_push_force(latch_idx)
            ema_fx = 0.50 * ema_fx + 0.50 * fx if s > 0 else fx
            max_fx = max(max_fx, ema_fx)

            if x_contact0 is None and fx >= 0.35:
                x_contact0 = float(eef[0])

            # True admittance velocity command: gentle contact approach, regulated around f_cmd
            if x_contact0 is None:
                vx_cmd = 0.20  # gentle pre-contact approach (no impact spike!)
            else:
                f_err = f_cmd - ema_fx
                vx_cmd = float(np.clip(0.075 * f_err, -0.25, 0.72))
                if (eef[0] - x_contact0) >= dy_cmd and vx_cmd > 0.0:
                    vx_cmd = 0.0

            osc = np.zeros(7)
            osc[0] = vx_cmd
            osc[1] = np.clip((y_tgt - eef[1]) * 14.0, -0.5, 0.5)
            osc[2] = np.clip((z_push - eef[2]) * 14.0, -0.5, 0.5)
            osc[6] = 1.0
            raw_obs, _, _, _ = super().step(osc)

            q_after = float(d_raw.qpos[self._latch_qadr[latch_idx]])
            max_dx = max(max_dx, q_after - q0)

            # Check irreversible shear-pin jamming ONLY on locked latches
            is_locked = (latch_idx != active_latch) and (not self._opened[latch_idx])
            if is_locked and ema_fx > self._latent["f_jam"]:
                jammed = True
                break
            # Check stage unlock completion
            if latch_idx == active_latch and not self._opened[latch_idx] and q_after >= 0.024:
                self._opened[latch_idx] = True
                self._stage += 1
                unlocked_now = True
                d_raw.qpos[self._latch_qadr[latch_idx]] = 0.045
                d_raw.qvel[self._latch_dadr[latch_idx]] = 0.0
                next_active = self._latent["chain"][self._stage] if self._stage < 2 else -1
                self._apply_latch_physics(next_active, [False] * 4)
                mujoco.mj_forward(m_raw, d_raw)
                break

        # Phase 3: Retract back cleanly & let un-opened latches spring back to 0 (6 OSC steps)
        succeeded = (self._stage >= 2)
        done = jammed or succeeded or (self._step_cnt >= self.MAX_STEPS)
        if not done:
            for _ in range(6):
                eef = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)
                tgt = np.array([box_x_front - 0.045, y_tgt, z_push + 0.015])
                osc = np.zeros(7)
                osc[:3] = np.clip((tgt - eef) * 14.0, -1.0, 1.0)
                osc[6] = 1.0
                raw_obs, _, _, _ = super().step(osc)
            # Reset non-opened latches cleanly to resting position (natural spring return)
            for k in range(4):
                if not self._opened[k]:
                    d_raw.qpos[self._latch_qadr[k]] = 0.0
                    d_raw.qvel[self._latch_dadr[k]] = 0.0
            mujoco.mj_forward(m_raw, d_raw)

        # Strict 0/1 sparse terminal success reward
        rew = 1.0 if succeeded else 0.0

        # Effective measured contact stiffness K_eff = max_fx / max(max_dx, 0.25mm) in N/mm
        k_eff_n_per_mm = max_fx / max(max_dx * 1000.0, 0.25)
        latch_oh = np.zeros(4, dtype=np.float32)
        latch_oh[latch_idx] = 1.0
        opened_vec = np.array([1.0 if o else 0.0 for o in self._opened], dtype=np.float32)

        obs_vec = np.array([
            float(self._step_cnt) / float(self.MAX_STEPS),
            float(act[0]),
            float(act[1]),
            float(act[2]),
            opened_vec[0], opened_vec[1], opened_vec[2], opened_vec[3],
            latch_oh[0], latch_oh[1], latch_oh[2], latch_oh[3],
            float(max_fx) / 15.0,
            float(max_dx) * 25.0,
            math.log(max(k_eff_n_per_mm, 0.05)) / 3.0,
            1.0 if unlocked_now else 0.0,
        ], dtype=np.float32)

        info = {
            "success": bool(succeeded),
            "jammed": bool(jammed),
            "stage": int(self._stage),
            "regime_id": int(self._latent["regime_id"]),
            "steps_used": int(self._step_cnt),
        }
        return obs_vec, self._pack_priv(), float(rew), bool(done), info


# ==================== SUBPROC VEC ENV ====================

def _worker_loop(conn):
    env = PandaInterlockLockboxEnv()
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            ep_seed, fixed_regime = payload
            conn.send(env.reset_with_spec(ep_seed, fixed_regime))
        elif cmd == "step":
            conn.send(env.step_macro(payload))
        elif cmd == "close":
            env.close()
            conn.close()
            break


class VecLockboxPanda:
    def __init__(self, n_workers: int):
        self.n_workers = n_workers
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child,), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def reset_batch(self, ep_seeds: list[int], regimes: list[int | None] | None = None):
        if regimes is None:
            regimes = [None] * len(ep_seeds)
        for c, s, r in zip(self.conns, ep_seeds, regimes):
            c.send(("reset", (int(s), r)))
        out = [c.recv() for c in self.conns]
        return (
            np.stack([x[0] for x in out], axis=0),
            np.stack([x[1] for x in out], axis=0),
            [x[2] for x in out],
        )

    def step_batch(self, actions: np.ndarray, active_mask: np.ndarray):
        for i, c in enumerate(self.conns):
            if active_mask[i]:
                c.send(("step", actions[i]))
        obs_l, priv_l, rew_l, done_l, inf_l = [], [], [], [], []
        for i, c in enumerate(self.conns):
            if active_mask[i]:
                o, p, r, d, inf = c.recv()
                obs_l.append(o); priv_l.append(p); rew_l.append(r); done_l.append(d); inf_l.append(inf)
            else:
                obs_l.append(np.zeros(PandaInterlockLockboxEnv.OBS_DIM, dtype=np.float32))
                priv_l.append(np.zeros(PandaInterlockLockboxEnv.PRIV_DIM, dtype=np.float32))
                rew_l.append(0.0); done_l.append(True); inf_l.append({"success": False, "jammed": False, "stage": 0, "regime_id": -1})
        return (
            np.stack(obs_l, axis=0),
            np.stack(priv_l, axis=0),
            np.array(rew_l, dtype=np.float32),
            np.array(done_l, dtype=bool),
            inf_l,
        )

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


# ==================== POLICIES & STEELMAN ====================

class ActorCritic(nn.Module):
    """Fair Hybrid Parameterized Action Policy: Categorical(4 latches) x Normal(2D force, stroke)."""
    def __init__(self, in_dim: int, hid: int = 128, use_gru: bool = False):
        super().__init__()
        self.use_gru = use_gru
        self.hid = hid
        self.enc = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        if use_gru:
            self.gru = nn.GRU(hid, hid, batch_first=False)
        self.latch_logits = nn.Linear(hid, 4)
        self.cont_mu = nn.Linear(hid, 2)
        self.cont_log_std = nn.Parameter(torch.full((2,), -0.35))
        self.v = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))

    def step_single(self, x: torch.Tensor, h: torch.Tensor | None):
        e = self.enc(x)
        if self.use_gru:
            out, h_new = self.gru(e.unsqueeze(0), h)
            z = out.squeeze(0)
        else:
            z, h_new = e, h
        logits = self.latch_logits(z)
        mu = torch.tanh(self.cont_mu(z))
        std = torch.exp(self.cont_log_std.clamp(-2.5, 0.2)).expand_as(mu)
        val = self.v(z).squeeze(-1)
        return logits, mu, std, val, h_new

    def eval_seq(self, x_seq: torch.Tensor):
        T, B, D = x_seq.shape
        e = self.enc(x_seq.reshape(T * B, D)).reshape(T, B, self.hid)
        z = self.gru(e)[0] if self.use_gru else e
        logits = self.latch_logits(z)
        mu = torch.tanh(self.cont_mu(z))
        std = torch.exp(self.cont_log_std.clamp(-2.5, 0.2)).expand_as(mu)
        val = self.v(z).squeeze(-1)
        return logits, mu, std, val


def pack_hybrid_action(latch_idx: np.ndarray, cont_2d: np.ndarray) -> np.ndarray:
    """Convert (latch_idx in {0,1,2,3}, cont in [-1,1]^2) to shared 3D env action [-1,1]^3."""
    a0 = -0.75 + 0.5 * latch_idx.astype(np.float32)
    return np.concatenate([a0[:, None], cont_2d.astype(np.float32)], axis=-1)


class FixedThresholdProbeFSM:
    """
    Strongest classic non-learning steelman without cross-latch relative stiffness calibration:
    - Sweeps unopened latches with safe sub-threshold probe force (5.0N) and checks a global
      stiffness threshold (K_eff < 1.35 N/mm). If compliant -> push hard (15.5N) to unlock!
    - Fails naturally on cross-material aliasing (stiff_delicate unlocked K overlaps soft locked K).
    """
    def __init__(self, B: int, k_thresh: float = 1.35):
        self.B = B
        self.k_thresh = k_thresh
        self.ptr = np.zeros(B, dtype=np.int32)
        self.mode = ["probe"] * B
        self.target = np.zeros(B, dtype=np.int32)

    def _latch_to_act0(self, idx: int) -> float:
        return -0.75 + 0.5 * float(idx)

    def act(self, obs: np.ndarray) -> np.ndarray:
        acts = np.zeros((self.B, 3), dtype=np.float32)
        for i in range(self.B):
            opened = obs[i, 4:8] > 0.5
            step_frac = obs[i, 0]
            if step_frac > 0.0:
                last_k = math.exp(float(obs[i, 14]) * 3.0)
                unlocked_now = obs[i, 15] > 0.5
                if self.mode[i] == "probe":
                    if last_k < self.k_thresh and not opened[self.target[i]]:
                        self.mode[i] = "push"
                    else:
                        self.ptr[i] = (self.ptr[i] + 1) % 4
                elif self.mode[i] == "push":
                    self.mode[i] = "probe"
                    if unlocked_now:
                        self.ptr[i] = 0
                    else:
                        self.ptr[i] = (self.ptr[i] + 1) % 4

            if self.mode[i] == "probe":
                for _ in range(4):
                    if not opened[self.ptr[i]]:
                        break
                    self.ptr[i] = (self.ptr[i] + 1) % 4
                self.target[i] = int(self.ptr[i])
                f_cmd = 5.0
                dy_cmd = 0.010
            else:
                f_cmd = 15.5
                dy_cmd = 0.050

            acts[i, 0] = self._latch_to_act0(int(self.target[i]))
            acts[i, 1] = np.clip((f_cmd - 2.6) / 14.0 * 2.0 - 1.0, -1.0, 1.0)
            acts[i, 2] = np.clip((dy_cmd - 0.006) / 0.046 * 2.0 - 1.0, -1.0, 1.0)
        return acts


class FixedForceSweepFSM:
    """Classic Lockbox steelman without stiffness compliance sensing: sweeps unopened latches with fixed mid force (9.2N)."""
    def __init__(self, B: int, f_sweep: float = 9.2):
        self.B = B
        self.f_sweep = f_sweep
        self.ptr = np.zeros(B, dtype=np.int32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        acts = np.zeros((self.B, 3), dtype=np.float32)
        for i in range(self.B):
            opened = obs[i, 4:8] > 0.5
            if obs[i, 0] > 0.0:
                self.ptr[i] = 0 if obs[i, 15] > 0.5 else (self.ptr[i] + 1) % 4
            for _ in range(4):
                if not opened[self.ptr[i]]:
                    break
                self.ptr[i] = (self.ptr[i] + 1) % 4
            acts[i, 0] = -0.75 + 0.5 * float(self.ptr[i])
            acts[i, 1] = np.clip((self.f_sweep - 2.6) / 14.0 * 2.0 - 1.0, -1.0, 1.0)
            acts[i, 2] = 0.90
        return acts


def eval_arm(vec: VecLockboxPanda, eval_seeds: list[int], eval_regimes: list[int],
             policy=None, use_priv: bool = False, steelman: str | None = None, device="cuda"):
    n_ev = len(eval_seeds)
    B = vec.n_workers
    records = []
    for start in range(0, n_ev, B):
        bs = eval_seeds[start:start + B]
        br = eval_regimes[start:start + B]
        pad = B - len(bs)
        if pad > 0:
            bs = bs + [eval_seeds[-1]] * pad
            br = br + [eval_regimes[-1]] * pad
        obs, priv, _ = vec.reset_batch(bs, br)
        active = np.ones(B, dtype=bool)
        if pad > 0:
            active[B - pad:] = False
        h = torch.zeros(1, B, policy.hid, device=device) if (policy is not None and policy.use_gru) else None
        sm = FixedThresholdProbeFSM(B) if steelman == "fixed_thresh" else (FixedForceSweepFSM(B) if steelman == "fixed_force" else None)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for _ in range(PandaInterlockLockboxEnv.MAX_STEPS):
            if not active.any():
                break
            if sm is not None:
                act = sm.act(obs)
            else:
                x_np = np.concatenate([obs, priv], axis=-1) if use_priv else obs
                with torch.no_grad():
                    logits, mu, _, _, h = policy.step_single(torch.from_numpy(x_np).to(device), h)
                    idx = logits.argmax(dim=-1).cpu().numpy()
                    act = pack_hybrid_action(idx, mu.cpu().numpy())
            obs, priv, _, done, infos = vec.step_batch(act, active)
            for i in range(B):
                if active[i] and done[i]:
                    final_inf[i] = infos[i]
                    active[i] = False
        for i in range(B - pad):
            records.append(final_inf[i])
    sr = float(np.mean([r["success"] for r in records]))
    jr = float(np.mean([r["jammed"] for r in records]))
    s1 = float(np.mean([r["stage"] >= 1 for r in records]))
    per_reg = {rname: round(float(np.mean([r["success"] for r in records if r["regime_id"] == rid])), 4) for rid, rname in enumerate(REGIME_NAMES)}
    return {"sr": round(sr, 4), "jam_rate": round(jr, 4), "stage1_rate": round(s1, 4), "per_regime_sr": per_reg}


def train_ppo(vec: VecLockboxPanda, name: str, lr: float, use_gru: bool, use_priv: bool,
              n_updates: int, seed: int, eval_seeds: list[int], eval_regimes: list[int], device="cuda"):
    t0 = time.time()
    th.enforce_strict_fp32(seed)
    in_dim = PandaInterlockLockboxEnv.OBS_DIM + (PandaInterlockLockboxEnv.PRIV_DIM if use_priv else 0)
    policy = ActorCritic(in_dim, hid=128, use_gru=use_gru).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    B = vec.n_workers
    T = PandaInterlockLockboxEnv.MAX_STEPS
    curve = []

    for upd in range(n_updates):
        ep_seeds = [seed * 100000 + upd * B + i for i in range(B)]
        ep_regs = [(upd * B + i) % 4 for i in range(B)]
        obs, priv, _ = vec.reset_batch(ep_seeds, ep_regs)
        active = np.ones(B, dtype=bool)
        h = torch.zeros(1, B, policy.hid, device=device) if use_gru else None

        xs = np.zeros((T, B, in_dim), dtype=np.float32)
        idxs = np.zeros((T, B), dtype=np.int64)
        conts = np.zeros((T, B, 2), dtype=np.float32)
        lps = np.zeros((T, B), dtype=np.float32)
        vals = np.zeros((T, B), dtype=np.float32)
        rews = np.zeros((T, B), dtype=np.float32)
        dones = np.ones((T, B), dtype=np.float32)
        masks = np.zeros((T, B), dtype=np.float32)
        ep_succ = np.zeros(B, dtype=bool)

        for t in range(T):
            if not active.any():
                break
            x_np = np.concatenate([obs, priv], axis=-1) if use_priv else obs
            xs[t] = x_np
            masks[t] = active.astype(np.float32)
            with torch.no_grad():
                logits, mu, std, v, h = policy.step_single(torch.from_numpy(x_np).to(device), h)
                cat_d = torch.distributions.Categorical(logits=logits)
                norm_d = torch.distributions.Normal(mu, std)
                idx_t = cat_d.sample()
                cont_t = norm_d.sample().clamp(-1.0, 1.0)
                lp_t = cat_d.log_prob(idx_t) + norm_d.log_prob(cont_t).sum(dim=-1)  # G20 STRICT joint .sum()
            idx_np = idx_t.cpu().numpy()
            cont_np = cont_t.cpu().numpy()
            idxs[t] = idx_np
            conts[t] = cont_np
            lps[t] = lp_t.cpu().numpy()
            vals[t] = v.cpu().numpy()

            a_np = pack_hybrid_action(idx_np, cont_np)
            obs, priv, r, d, infos = vec.step_batch(a_np, active)
            rews[t] = r
            dones[t] = d.astype(np.float32)
            for i in range(B):
                if active[i] and d[i]:
                    ep_succ[i] = infos[i]["success"]
                    active[i] = False

        curve.append(float(ep_succ.mean()))

        advs = np.zeros((T, B), dtype=np.float32)
        rets = np.zeros((T, B), dtype=np.float32)
        gae = np.zeros(B, dtype=np.float32)
        next_v = np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - dones[t]
            delta = rews[t] + 0.99 * next_v * nt - vals[t]
            gae = (delta + 0.99 * 0.95 * nt * gae) * masks[t]
            advs[t] = gae
            rets[t] = gae + vals[t]
            next_v = vals[t]

        m_t = torch.from_numpy(masks).to(device)
        m_sum = m_t.sum().clamp(min=1.0)
        adv_t = torch.from_numpy(advs).to(device)
        adv_mean = (adv_t * m_t).sum() / m_sum
        adv_std = torch.sqrt(((adv_t - adv_mean) ** 2 * m_t).sum() / m_sum + 1e-8)
        adv_t = (adv_t - adv_mean) / (adv_std + 1e-8)

        x_seq_t = torch.from_numpy(xs).to(device)
        idx_seq_t = torch.from_numpy(idxs).to(device)
        cont_seq_t = torch.from_numpy(conts).to(device)
        old_lp_t = torch.from_numpy(lps).to(device)
        ret_t = torch.from_numpy(rets).to(device)

        for _ in range(4):
            logits, mu, std, v_pred = policy.eval_seq(x_seq_t)
            cat_d = torch.distributions.Categorical(logits=logits)
            norm_d = torch.distributions.Normal(mu, std)
            new_lp = cat_d.log_prob(idx_seq_t) + norm_d.log_prob(cont_seq_t).sum(dim=-1)
            ent = cat_d.entropy() + norm_d.entropy().sum(dim=-1)
            approx_kl = ((old_lp_t - new_lp) * m_t).sum() / m_sum
            if approx_kl.item() > 0.04:
                break
            ratio = torch.exp((new_lp - old_lp_t).clamp(-5.0, 5.0))
            loss_pi = -(torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t) * m_t).sum() / m_sum
            loss_v = 0.5 * (((v_pred - ret_t) ** 2) * m_t).sum() / m_sum
            loss = loss_pi + 0.5 * loss_v - 0.005 * (ent * m_t).sum() / m_sum
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()

        if (upd + 1) % max(1, n_updates // 4) == 0 or upd == n_updates - 1:
            print(f"  [{name:22s}] upd {upd+1:3d}/{n_updates} | tr_last15={np.mean(curve[-15:])*100:5.1f}% | wall={time.time()-t0:5.1f}s", flush=True)

    ev = eval_arm(vec, eval_seeds, eval_regimes, policy=policy, use_priv=use_priv, device=device)
    ev["train_last15_sr"] = round(float(np.mean(curve[-15:])), 4)
    ev["wall_s"] = round(time.time() - t0, 1)
    print(f"==> [{name:22s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | reg={ev['per_regime_sr']}", flush=True)
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_updates", type=int, default=160)
    ap.add_argument("--n_workers", type=int, default=16)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--smoke_physics", action="store_true")
    ap.add_argument("--fast_2arm", action="store_true")
    ap.add_argument("--out_json", type=str, default="results/stage0a_nv2_05_interlock.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(777)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    chk_env = PandaInterlockLockboxEnv()
    obs_by_reg = {rname: chk_env.reset_with_spec(55555, rid)[0] for rid, rname in enumerate(REGIME_NAMES)}
    t0_leak = th.assert_zero_t0_leakage(obs_by_reg, atol=1e-6, window_name="t=0_interlock_lockbox")
    print(f"[Precheck 1/2] Zero t=0 leakage PASS: max|diff|={t0_leak['max_abs_diff']:.3e}", flush=True)

    if args.smoke_physics:
        for rid, rname in enumerate(REGIME_NAMES):
            _, _, lat = chk_env.reset_with_spec(8880 + rid, rid)
            c0, c1 = lat["chain"]
            locked_k = [k for k in range(4) if k != c0][0]
            # 1) Sub-threshold probe (5.0N) on locked vs unlocked
            a_lk = np.array([-0.75 + 0.5 * locked_k, (5.0 - 2.6) / 14.0 * 2.0 - 1.0, -0.8], dtype=np.float32)
            o_lk, _, _, d_lk, i_lk = chk_env.step_macro(a_lk)
            a_ul = np.array([-0.75 + 0.5 * c0, (5.0 - 2.6) / 14.0 * 2.0 - 1.0, -0.8], dtype=np.float32)
            o_ul, _, _, d_ul, i_ul = chk_env.step_macro(a_ul)
            k_lk = math.exp(float(o_lk[14]) * 3.0)
            k_ul = math.exp(float(o_ul[14]) * 3.0)
            # 2) Full oracle push on c0 then c1
            a_p0 = np.array([-0.75 + 0.5 * c0, 0.92, 0.92], dtype=np.float32)
            o_p0, _, r0, d0, i0 = chk_env.step_macro(a_p0)
            a_p1 = np.array([-0.75 + 0.5 * c1, 0.92, 0.92], dtype=np.float32)
            o_p1, _, r1, d1, i1 = chk_env.step_macro(a_p1)
            print(
                f"  [SMOKE {rname:15s}] probe_locked(F={o_lk[12]*15:.2f}N, dx={o_lk[13]/25*1000:.2f}mm, K={k_lk:.2f}, jam={i_lk['jammed']}) "
                f"vs probe_unlocked(F={o_ul[12]*15:.2f}N, dx={o_ul[13]/25*1000:.2f}mm, K={k_ul:.2f}) "
                f"| push0(F={o_p0[12]*15:.1f}N,dx={o_p0[13]/25*1000:.1f}mm,st={i0['stage']}) "
                f"push1(F={o_p1[12]*15:.1f}N,dx={o_p1[13]/25*1000:.1f}mm,st={i1['stage']}) succ={i1['success']}",
                flush=True,
            )
        chk_env.close()
        return
    chk_env.close()

    arm_cfgs = {
        a: {"action_dim": 3, "obs_dim": 16, "max_steps": 9, "action_limit": 1.0, "control_hz": 20}
        for a in ["blind_dr_stateless", "gru_ppo_lr1e3", "gru_ppo_lr3e3", "gru_ppo_lr8e3", "veto1_fixed_thresh_fsm", "veto1_fixed_force_fsm"]
    }
    parity = th.assert_arm_parity(arm_cfgs)
    print("[Precheck 2/2] Arm parity PASS", flush=True)

    eval_seeds = [777000 + i for i in range(args.n_eval)]
    eval_regimes = [i % 4 for i in range(args.n_eval)]
    vec = VecLockboxPanda(args.n_workers)
    results = {}
    try:
        results["veto1_fixed_force_fsm"] = eval_arm(vec, eval_seeds, eval_regimes, steelman="fixed_force", device=device)
        ev0 = results["veto1_fixed_force_fsm"]
        print(f"==> [{'veto1_fixed_force_fsm':22s}] EVAL SR={ev0['sr']*100:5.1f}% | jam={ev0['jam_rate']*100:4.1f}% | s1={ev0['stage1_rate']*100:4.1f}% | reg={ev0['per_regime_sr']}", flush=True)

        results["veto1_fixed_thresh_fsm"] = eval_arm(vec, eval_seeds, eval_regimes, steelman="fixed_thresh", device=device)
        ev = results["veto1_fixed_thresh_fsm"]
        print(f"==> [{'veto1_fixed_thresh_fsm':22s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | reg={ev['per_regime_sr']}", flush=True)

        results["oracle_ppo"] = train_ppo(vec, "oracle_ppo", 3e-3, False, True, args.n_updates, 777, eval_seeds, eval_regimes, device)
        if args.fast_2arm:
            results["gru_ppo_lr3e3"] = train_ppo(vec, "gru_ppo_lr3e3", 3e-3, True, False, args.n_updates, 777, eval_seeds, eval_regimes, device)
        else:
            results["blind_dr_stateless"] = train_ppo(vec, "blind_dr_stateless", 3e-3, False, False, args.n_updates, 777, eval_seeds, eval_regimes, device)
            results["gru_ppo_lr1e3"] = train_ppo(vec, "gru_ppo_lr1e3", 1e-3, True, False, args.n_updates, 777, eval_seeds, eval_regimes, device)
            results["gru_ppo_lr3e3"] = train_ppo(vec, "gru_ppo_lr3e3", 3e-3, True, False, args.n_updates, 777, eval_seeds, eval_regimes, device)
            results["gru_ppo_lr8e3"] = train_ppo(vec, "gru_ppo_lr8e3", 8e-3, True, False, args.n_updates, 777, eval_seeds, eval_regimes, device)
    finally:
        vec.close()

    base_srs = {k: results[k]["sr"] for k in results if k != "oracle_ppo"}
    gate0 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=results["oracle_ppo"]["sr"],
        baseline_srs=base_srs,
        probe_seeds=[777],
        tier1_holdout_seeds=[0, 1, 2],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )
    payload = {
        "probe_name": "NV2_05_Stage0a_3D_Panda_HiddenInterlockLockbox",
        "fp32_info": fp_info,
        "t0_leakage": t0_leak,
        "arm_parity": parity,
        "arms": results,
        "gate0_receipt": gate0,
        "total_wall_s": round(time.time() - t0, 1),
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n=== GATE-0 VERDICT: {gate0['verdict']} | Oracle-PPO={gate0['oracle_or_nominal_sr']*100:.1f}% | BestBase({gate0['best_baseline_name']})={gate0['best_baseline_sr']*100:.1f}% | Headroom={gate0['headroom_sr']*100:+.1f}pp | sha={sha[:16]} ===", flush=True)


if __name__ == "__main__":
    main()
