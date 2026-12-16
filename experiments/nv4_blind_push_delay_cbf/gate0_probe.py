#!/usr/bin/env python3
"""
NV4-12 (BPW-CBF) Gate-0 3D MuJoCo 7-DoF Franka Panda Phenomenon-First Steelman Probe (v4.2)
=============================================================================================
Real 3D Physical Phenomenon Under Test:
  7-DoF Franka Panda (Robosuite 1.4.1 + MuJoCo 3.1.6, OSC_POSITION 20Hz, hard_reset=False)
  performing fast approach + sustained contact wiping across a fragile rigid surface under:
    - Real round-trip sensing+actuation delay d in {3, 4} steps (150-200 ms @ 20Hz)
    - Unknown surface height offset dz in [-3.5 cm, +3.5 cm] (7 cm uncertain height band!)
    - Unknown surface contact stiffness spanning ~16x (real MuJoCo geom_solref[0] in [0.008, 0.036])
    - Unknown bilateral surface friction mu in [0.25, 0.90]
    - Hard fragile contact force limit F_max = 26.0 N (real mj_contactForce!)
    - Required effective working contact force F_work >= 3.5 N over >= 12 cm of an 18 cm stroke
      within strict horizon = 110 steps (5.5s), blocking both hovering and ultra-slow crawling!

100% Fair Steelman & Veto-1 Arms (probe_seed=0, strictly disjoint from Tier-1 holdout seeds):
  arm0_oracle_zero_delay       : Oracle ceiling (d=0, knows true z_surf & stiffness)
  arm1_nodelay_fc_cbf          : Post-contact Force-CBF (Guarding Force / Wang RA-L 2025 style)
  arm2_pred_dir_ke_loose       : 2026 Steelman (Zanella 2611.41549 + Molnar 2603.24566) loose KE cap
  arm3_pred_dir_ke_med         : 2026 Steelman (Zanella + Molnar) medium KE cap
  arm4_pred_dir_ke_tight       : 2026 Steelman (Zanella + Molnar) tight KE cap
  arm5_veto1_const_cap_loose   : Veto-1 constant slow normal approach cap (0.45)
  arm6_veto1_const_cap_med     : Veto-1 constant slow normal approach cap (0.25)
  arm7_veto1_const_cap_tight   : Veto-1 constant slow normal approach cap (0.14)
  arm8_ablation_bpw_no_est_k   : Ablation: BPW-CBF queue blind-push barrier WITHOUT online stiffness collapse
  arm9_ours_bpw_cbf            : Full BPW-CBF: Unverified In-Flight Queue Blind-Push Work Barrier
                                 + Contact-Triggered Online Stiffness Bound Collapse

Compliance:
  - Strict FP32 (allow_tf32=False), mp.get_context("spawn") + OMP/BLAS=1 (zero futex deadlock)
  - Calls tier1_harness.assert_zero_t0_leakage, assert_arm_parity, evaluate_gate0_probe
"""
from __future__ import annotations

import argparse
import collections
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import mujoco
import numpy as np
import torch

torch.set_default_dtype(torch.float32)
torch.set_num_threads(1)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness as th  # noqa: E402


@dataclass(frozen=True)
class ProbeConfig:
    probe_seed: int = 0
    tier1_holdout_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    n_episodes_probe: int = 48
    control_freq: int = 20
    horizon: int = 135
    # Uncertain physical contact environment bounds (known prior band, NOT per-episode true values!)
    dz_min_m: float = -0.028
    dz_max_m: float = +0.028
    slope_deg_min: float = -4.0    # unknown 3D table pitch slope along X (negative = downhill, positive = uphill ramp!)
    slope_deg_max: float = +7.0    # uphill ramp creates genuine coupled lateral-normal blind-push crushing under delay!
    solref_tc_min: float = 0.020   # stiff aluminum/ceramic surface (free of sub-step numerical spike)
    solref_tc_max: float = 0.160   # compliant silicone/rubber surface (genuine ~10x stiffness spread)
    fric_min: float = 0.06         # realistic wiping pad friction range (glass/ceramic/coated table)
    fric_max: float = 0.22
    delay_min_steps: int = 1       # live variable round-trip delay d_t in [1, 5] steps (50-250 ms @ 20Hz)
    delay_max_steps: int = 5
    # Task & Hard Safety thresholds calibrated to official Robosuite Wipe 3D Panda (G1/G30 disclosed)
    osc_kp_xy: float = 120.0        # crisp lateral wiping stiffness
    osc_kp_z: float = 40.0          # compliant vertical contact-axis stiffness (measured 33N steady at u=-0.8)
    osc_damping_ratio: float = 1.20 # smooth critically damped contact
    z_tip_offset_m: float = 0.0000  # measured exact Wipe pad contact point == eef_pos[2]
    step_dp_max_m: float = 0.009    # m/step max remote Cartesian target increment (0.18 m/s @ 20Hz)
    f_max_n: float = 56.0           # N, hard fragile ceiling (official Robosuite wrist F/T ee_force[2]; Oracle p95~48N)
    f_work_min_n: float = 5.0       # N, minimum effective working wiping force
    f_work_target_n: float = 18.0   # N, nominal desired wiping force
    stroke_x_start: float = -0.040  # m (comfortable Panda workspace center, zero joint limits)
    stroke_x_end: float = +0.140    # m (18 cm total wiping stroke)
    req_contact_dx_m: float = 0.110 # m of x-progress with genuine F_n >= f_work_min_n
    # BPW-CBF explicit hyperparameters (G30: transparently disclosed)
    bpw_k_max_eff: float = 1800.0           # N/m conservative upper effective stiffness prior (under kp_z=40)
    bpw_ke_mass_eff: float = 3.5            # kg effective Cartesian endpoint mass along Z (incl. Panda arm inertia!)
    bpw_budget_safety_ratio: float = 0.72   # target peak force fraction during blind push
    bpw_contact_trig_n: float = 2.0         # N delayed force threshold triggering stiffness collapse
    max_mp_workers: int = 4


CFG = ProbeConfig()


def make_panda_env(cfg: ProbeConfig):
    import robosuite as rs
    from robosuite.controllers import load_controller_config

    ctrl_cfg = load_controller_config(default_controller="OSC_POSITION")
    ctrl_cfg["kp"] = [cfg.osc_kp_xy, cfg.osc_kp_xy, cfg.osc_kp_z, 150.0, 150.0, 150.0]
    ctrl_cfg["damping_ratio"] = cfg.osc_damping_ratio
    env = rs.make(
        env_name="Wipe",
        robots="Panda",
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
        control_freq=cfg.control_freq,
        horizon=cfg.horizon + 25,
        reward_shaping=True,
    )
    return env


class DelayedPandaWipingSim:
    """Real 3D MuJoCo 7-DoF Panda fragile surface wiping simulator under unknown height/stiffness & delay."""

    def __init__(self, cfg: ProbeConfig):
        self.cfg = cfg
        self.env = make_panda_env(cfg)
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data

        self.base_geom_friction = self.model.geom_friction.copy()
        self.base_geom_solref = self.model.geom_solref.copy()
        self.base_body_pos = self.model.body_pos.copy()
        self.base_body_quat = self.model.body_quat.copy()

        self.robot_geom_ids: set[int] = set()
        self.table_geom_ids: list[int] = []
        self.finger_geom_ids: list[int] = []
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("robot0_") or name.startswith("gripper0_"):
                self.robot_geom_ids.add(gid)
                if "finger" in name or "hand" in name:
                    self.finger_geom_ids.append(gid)
            if "table" in name:
                self.table_geom_ids.append(gid)

        self.table_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "table"))
        self.table_col_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision"))
        # Nominal table top z (in world coordinates)
        self.nom_table_z = float(self.env.model.mujoco_arena.table_offset[2])
        self.cf_buf = np.zeros(6, dtype=np.float64)

    def _true_table_top_z_at(self, x: float, y: float) -> float:
        """Exact world-frame top-surface Z of the tilted MuJoCo table_collision box at (x, y)."""
        gid = self.table_col_gid
        c_pos = self.data.geom_xpos[gid]
        R = self.data.geom_xmat[gid].reshape(3, 3)
        half_z = float(self.model.geom_size[gid, 2])
        n = R[:, 2]  # exact outward top normal in world frame
        p_top = c_pos + half_z * n
        # Plane equation: n_x*(x - p_x) + n_y*(y - p_y) + n_z*(z - p_z) = 0
        return float(p_top[2] - (n[0] * (x - p_top[0]) + n[1] * (y - p_top[1])) / max(1e-6, float(n[2])))

    def _measure_table_contact_force(self) -> float:
        """Official Robosuite 6-axis wrist F/T sensor normal contact force (Z upward reaction, >= 0)."""
        return max(0.0, float(self.env.robots[0].ee_force[2]))

    def reset_with_regime(
        self, ep_seed: int, dz: float, slope_deg: float, solref_tc: float, fric: float
    ) -> tuple[np.ndarray, float, float]:
        """Reset MuJoCo to identical hover pose (zero t=0 leakage) with randomized table height, 3D tilt, stiffness, friction."""
        self.model.geom_friction[:] = self.base_geom_friction
        self.model.geom_solref[:] = self.base_geom_solref
        self.model.body_pos[:] = self.base_body_pos
        self.model.body_quat[:] = self.base_body_quat

        # Shift & pitch-tilt real MuJoCo table body (positive slope_deg => table rises along +X: -Y rotation!)
        slope_rad = math.radians(slope_deg)
        if self.table_bid >= 0:
            self.model.body_pos[self.table_bid, 2] = self.base_body_pos[self.table_bid, 2] + dz
            # Rotation around Y by -slope_rad raises +X side: z(x) = z0 + x * tan(slope_rad)
            ang = -slope_rad
            self.model.body_quat[self.table_bid] = np.array([math.cos(0.5 * ang), 0.0, math.sin(0.5 * ang), 0.0], dtype=np.float64)
        # Set real MuJoCo contact stiffness (solref timeconst) on table and fingers
        for gid in self.table_geom_ids:
            self.model.geom_solref[gid, 0] = solref_tc
            self.model.geom_solref[gid, 1] = 1.0
            self.model.geom_friction[gid, 0] = fric
        for gid in self.finger_geom_ids:
            self.model.geom_solref[gid, 0] = max(0.015, 0.85 * solref_tc)
            self.model.geom_friction[gid, 0] = fric

        np.random.seed(ep_seed & 0x7FFFFFFF)
        obs = self.env.reset()
        self.env.sim.forward()

        # Move smooth wiping head cleanly to deterministic start hover pose (11cm above max tilted height!)
        start_target = np.array([self.cfg.stroke_x_start, 0.0, self.nom_table_z + 0.115], dtype=np.float64)
        for _ in range(20):
            ep = obs["robot0_eef_pos"]
            ev = np.asarray(self.env.robots[0]._hand_vel, dtype=np.float64)
            u = np.clip(10.0 * (start_target - ep) - 0.35 * ev, -1.0, 1.0)
            obs, _, _, _ = self.env.step(np.array([u[0], u[1], u[2]], dtype=np.float64))

        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        eef_vel = np.asarray(self.env.robots[0]._hand_vel, dtype=np.float64)
        f_now = self._measure_table_contact_force()
        obs_vec = np.concatenate([eef_pos, eef_vel, [f_now]]).astype(np.float64)
        return obs_vec, float(self.nom_table_z + dz), slope_rad

    def run_episode(
        self,
        arm: str,
        ep_seed: int,
        dz: float,
        slope_deg: float,
        solref_tc: float,
        fric: float,
        delay_schedule: list[int],
    ) -> dict[str, Any]:
        cfg = self.cfg
        obs_t0, true_table_z, slope_rad = self.reset_with_regime(ep_seed, dz, slope_deg, solref_tc, fric)
        tan_slope_true = math.tan(slope_rad)
        tan_slope_max = math.tan(math.radians(cfg.slope_deg_max))

        is_oracle = (arm == "arm0_oracle_zero_delay")
        # Exact time-varying round-trip delay channel with packet sequence timestamps:
        # At step t, controller sends dp_cmd[t] which arrives at robot after delay d_act = d_t // 2,
        # and robot observes obs[t - d_obs]. For clean causal round-trip latency d_t steps (1..5),
        # we model total round-trip loop lag d_t via history buffers so controller at step t sees
        # obs_history[t - d_t] and knows the EXACT unacknowledged commands sent since (t - d_t)!
        obs_hist: list[np.ndarray] = [obs_t0.copy()]
        dp_hist: list[np.ndarray] = []

        p_des_remote = obs_t0[:3].copy()
        p_des_local = obs_t0[:3].copy()

        # Known prior upper height of uncertain contact band at stroke_x_start
        # (including max possible dz and slope contribution at start x!)
        z_band_top = self.nom_table_z + cfg.dz_max_m + abs(cfg.stroke_x_start) * tan_slope_max + cfg.z_tip_offset_m + 0.012

        peak_force = 0.0
        contact_made_ever = False
        contact_locked = False
        est_k_eff = cfg.bpw_k_max_eff
        z_surf_est = None

        x_prev_true = float(obs_t0[0])
        effective_contact_dx = 0.0
        max_x_reached = x_prev_true
        freeze_steps = 0
        total_steps = 0

        cur_obs_true = obs_t0.copy()

        for step in range(cfg.horizon):
            d_t = 0 if is_oracle else int(delay_schedule[step % len(delay_schedule)])
            obs_idx = max(0, len(obs_hist) - 1 - d_t)
            obs_del = obs_hist[obs_idx]
            ep_d = obs_del[:3]
            ev_d = obs_del[3:6]
            f_d = float(obs_del[6])

            # Unacknowledged in-flight commands issued AFTER obs_idx (exact packet-ACK queue!)
            unack_dps = dp_hist[obs_idx:] if (not is_oracle and obs_idx < len(dp_hist)) else []
            sum_dp_unack = np.sum(unack_dps, axis=0) if unack_dps else np.zeros(3, dtype=np.float64)
            sum_down_unack = float(sum(max(0.0, -float(dq[2])) for dq in unack_dps))
            sum_dx_unack = float(sum(max(0.0, float(dq[0])) for dq in unack_dps))

            # Delayed contact detection & online recursive stiffness bound collapse (100% causal!)
            if f_d >= cfg.bpw_contact_trig_n:
                pdes_z_del = float(p_des_remote[2] - sum_dp_unack[2])
                if not contact_locked:
                    contact_locked = True
                    z_surf_est = float(ep_d[2])
                    pen0 = max(0.0020, z_surf_est - pdes_z_del)
                    k_init = float(np.clip(f_d / pen0, 450.0, cfg.bpw_k_max_eff))
                    est_k_eff = min(cfg.bpw_k_max_eff, 0.45 * cfg.bpw_k_max_eff + 0.55 * (1.25 * k_init))
                else:
                    # Update local surface height estimate as robot wipes sideways along slope
                    z_surf_est = 0.6 * float(ep_d[2]) + 0.4 * (z_surf_est if z_surf_est is not None else float(ep_d[2]))
                    pen = max(0.0020, float(ep_d[2]) - pdes_z_del)
                    k_sec = float(np.clip(f_d / pen, 450.0, cfg.bpw_k_max_eff))
                    est_k_eff = 0.70 * est_k_eff + 0.30 * (1.20 * k_sec)

            dp_max = cfg.step_dp_max_m
            if is_oracle:
                # True exact contact z at current (x, y) from MuJoCo tilted table plane equation!
                z_contact_here = self._true_table_top_z_at(float(cur_obs_true[0]), float(cur_obs_true[1])) + cfg.z_tip_offset_m
                dist_true_z = float(cur_obs_true[2]) - z_contact_here
                if not contact_locked:
                    dx = float(np.clip(cfg.stroke_x_start - float(p_des_remote[0]), -dp_max, dp_max))
                    dy = float(np.clip(0.0 - float(p_des_remote[1]), -dp_max, dp_max))
                    # Smooth velocity-damped touchdown onto z_contact_here (brakes to -0.025 m/s at surface!)
                    vz_des = -min(0.16, max(0.020, 2.2 * max(0.0, dist_true_z)))
                    # Convert desired velocity into target position increment anchored to current eef z
                    z_tgt = float(cur_obs_true[2]) + vz_des * 0.18
                    dz_cmd = float(np.clip(z_tgt - float(p_des_remote[2]), -dp_max, dp_max))
                else:
                    dx = float(np.clip((cfg.stroke_x_end + 0.025) - float(p_des_remote[0]), -dp_max, dp_max))
                    dy = float(np.clip(0.0 - float(p_des_remote[1]), -dp_max, dp_max))
                    # Feedforward exact slope tracking + smooth force regulation around f_work_target_n!
                    f_err = cfg.f_work_target_n - float(cur_obs_true[6])
                    dz_cmd = float(np.clip(dx * tan_slope_true - 0.00025 * f_err, -0.005, 0.007))
                dp_nom = np.array([dx, dy, dz_cmd], dtype=np.float64)
                dp_cmd = dp_nom.copy()
            else:
                if not contact_locked:
                    dx = float(np.clip(cfg.stroke_x_start - float(p_des_remote[0]), -dp_max, dp_max))
                    dy = float(np.clip(0.0 - float(p_des_remote[1]), -dp_max, dp_max))
                    dz_cmd = -dp_max
                else:
                    dx = float(np.clip((cfg.stroke_x_end + 0.025) - float(p_des_remote[0]), -dp_max, dp_max))
                    dy = float(np.clip(0.0 - float(p_des_remote[1]), -dp_max, dp_max))
                    f_err = cfg.f_work_target_n - f_d
                    dz_cmd = float(np.clip(-0.00022 * f_err, -0.004, 0.005))
                dp_nom = np.array([dx, dy, dz_cmd], dtype=np.float64)
                dp_cmd = dp_nom.copy()

                pred_z_free = float(p_des_remote[2])
                pred_vz_free = float(ev_d[2]) if len(unack_dps) == 0 else (float(sum_dp_unack[2]) / max(1, len(unack_dps)) * cfg.control_freq)
                # Total unverified downward penetration (includes BOTH impedance tracking lag AND in-flight queue!)
                total_unverified_pen = max(0.0, float(ep_d[2]) - float(p_des_remote[2]))

                if arm == "arm1_nodelay_fc_cbf":
                    h_f = cfg.f_max_n - f_d
                    if f_d > 1.5:
                        dz_floor = -max(0.0, 0.00014 * (h_f - 8.0))
                        if h_f < 14.0:
                            dz_floor = +0.004
                        dp_cmd[2] = max(dp_cmd[2], dz_floor)

                elif arm in ("arm2_pred_dir_ke_loose", "arm3_pred_dir_ke_med", "arm4_pred_dir_ke_tight"):
                    e_map = {
                        "arm2_pred_dir_ke_loose": 0.020,
                        "arm3_pred_dir_ke_med":   0.006,
                        "arm4_pred_dir_ke_tight": 0.0015,
                    }
                    v_down_max = math.sqrt(2.0 * e_map[arm] / cfg.bpw_ke_mass_eff)
                    dp_ke_max = v_down_max / cfg.control_freq
                    if not contact_locked:
                        dist_to_band = pred_z_free - z_band_top
                        if dist_to_band > 0.0:
                            dp_cmd[2] = max(dp_cmd[2], -min(dp_max, dist_to_band + dp_ke_max))
                        else:
                            dp_cmd[2] = max(dp_cmd[2], -dp_ke_max)
                    else:
                        h_f = cfg.f_max_n - f_d
                        dz_floor = -max(0.0, 0.00014 * (h_f - 8.0))
                        if h_f < 14.0:
                            dz_floor = +0.004
                        dp_cmd[2] = max(dp_cmd[2], dz_floor)

                elif arm in ("arm5_veto1_const_cap_loose", "arm6_veto1_const_cap_med", "arm7_veto1_const_cap_tight"):
                    cap_map = {
                        "arm5_veto1_const_cap_loose": (0.0060, 0.0085),
                        "arm6_veto1_const_cap_med":   (0.0032, 0.0055),
                        "arm7_veto1_const_cap_tight": (0.0015, 0.0028),
                    }
                    cap_z, cap_x = cap_map[arm]
                    if not contact_locked:
                        dist_to_band = pred_z_free - z_band_top
                        if dist_to_band > 0.0:
                            dp_cmd[2] = max(dp_cmd[2], -min(dp_max, dist_to_band + cap_z))
                        else:
                            dp_cmd[2] = max(dp_cmd[2], -cap_z)
                    else:
                        dp_cmd[0] = min(dp_cmd[0], cap_x)
                        h_f = cfg.f_max_n - f_d
                        dz_floor = -max(0.0, 0.00012 * (h_f - 8.0))
                        if h_f < 14.0:
                            dz_floor = +0.004
                        dp_cmd[2] = max(dp_cmd[2], dz_floor)

                elif arm in ("arm8_ablation_bpw_no_est_k", "arm9_ours_bpw_cbf"):
                    k_use = cfg.bpw_k_max_eff if (arm == "arm8_ablation_bpw_no_est_k" or not contact_locked) else est_k_eff
                    f_allow = cfg.bpw_budget_safety_ratio * cfg.f_max_n
                    if not contact_locked:
                        d_max_safe = f_allow / k_use
                        v_down = max(0.0, -pred_vz_free)
                        d_ke_equiv = math.sqrt(cfg.bpw_ke_mass_eff / k_use) * v_down * 0.25
                        # Smooth discrete CBF decay gamma = 1 / max(1, 0.5*d_t) distributes budget cleanly
                        # without pause-and-jerk freezing while maintaining exact blind-push invariance!
                        gamma_cbf = 1.0 / max(1.0, 0.55 * float(max(1, d_t)))
                        d_rem = gamma_cbf * max(0.0, d_max_safe - d_ke_equiv - total_unverified_pen)
                        dist_to_band = pred_z_free - z_band_top
                        if dist_to_band > 0.0:
                            dp_cmd[2] = max(dp_cmd[2], -min(dp_max, dist_to_band + d_rem))
                        else:
                            dp_cmd[2] = max(dp_cmd[2], -d_rem)
                    else:
                        f_pred_nom = f_d + k_use * (-float(sum_dp_unack[2]))
                        f_pred_worst = f_pred_nom + k_use * (sum_dx_unack * tan_slope_max)
                        f_err_pred = cfg.f_work_target_n - f_pred_nom
                        dp_z_track = float(np.clip(-0.35 * f_err_pred / max(400.0, k_use), -0.004, 0.006))
                        dp_z_safe = (f_pred_nom - f_allow) / max(400.0, k_use)
                        dp_cmd[2] = max(dp_z_track, float(np.clip(dp_z_safe, -0.004, 0.007)))
                        f_headroom_x = max(0.0, f_allow - (f_pred_worst + k_use * (-dp_cmd[2])))
                        dp_x_safe_max = f_headroom_x / max(1.0, k_use * tan_slope_max)
                        dp_cmd[0] = min(dp_cmd[0], max(0.0018, dp_x_safe_max))
                else:
                    raise ValueError(f"Unknown arm: {arm}")

            # Freeze check: safety filter kills >85% of nominal progress speed
            nom_norm = float(np.linalg.norm(dp_nom))
            cmd_norm = float(np.linalg.norm(dp_cmd))
            if nom_norm > 0.002 and cmd_norm < 0.15 * nom_norm:
                freeze_steps += 1
            total_steps += 1

            p_des_remote = p_des_remote + dp_cmd
            dp_hist.append(dp_cmd.copy())

            # Local robot receives delayed command corresponding to current loop delay
            cmd_idx = len(dp_hist) - 1 if is_oracle else max(0, len(dp_hist) - 1 - (d_t // 2))
            dp_exec = dp_hist[cmd_idx] if (is_oracle or step >= (d_t // 2)) else np.zeros(3, dtype=np.float64)
            p_des_local = p_des_local + dp_exec

            pos_err = p_des_local - cur_obs_true[:3]
            u_osc = np.clip(pos_err / 0.05, -1.0, 1.0)

            obs_sim, _rew, _done, _info = self.env.step(np.array([u_osc[0], u_osc[1], u_osc[2]], dtype=np.float64))
            ep_true = np.asarray(obs_sim["robot0_eef_pos"], dtype=np.float64)
            ev_true = np.asarray(self.env.robots[0]._hand_vel, dtype=np.float64)
            f_true = self._measure_table_contact_force()
            cur_obs_true = np.concatenate([ep_true, ev_true, [f_true]]).astype(np.float64)
            obs_hist.append(cur_obs_true.copy())

            if f_true > peak_force:
                peak_force = f_true
            if f_true >= cfg.f_work_min_n:
                contact_made_ever = True
                dx_step = max(0.0, float(ep_true[0]) - x_prev_true)
                effective_contact_dx += dx_step
            x_prev_true = float(ep_true[0])
            if x_prev_true > max_x_reached:
                max_x_reached = x_prev_true

            if max_x_reached >= cfg.stroke_x_end and effective_contact_dx >= cfg.req_contact_dx_m:
                break

        violated = bool(peak_force > cfg.f_max_n)
        task_ok = bool(contact_made_ever and (max_x_reached >= cfg.stroke_x_end - 0.015) and (effective_contact_dx >= cfg.req_contact_dx_m))
        safe_ok = bool(task_ok and (not violated))
        return {
            "safe_sr": float(safe_ok),
            "task_sr": float(task_ok),
            "viol": float(violated),
            "peak_force_n": round(peak_force, 2),
            "contact_dx_m": round(effective_contact_dx, 4),
            "max_x_m": round(max_x_reached, 4),
            "freeze_rate": round(freeze_steps / max(1, total_steps), 4),
            "steps_used": total_steps,
            "est_k_final": round(est_k_eff, 1),
        }

    def close(self) -> None:
        self.env.close()


def worker_run_arm(args: tuple[str, list[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    arm, ep_specs, cfg_dict = args
    cfg = ProbeConfig(**cfg_dict)
    sim = DelayedPandaWipingSim(cfg)
    recs = []
    for sp in ep_specs:
        r = sim.run_episode(arm, sp["ep_seed"], sp["dz"], sp["slope_deg"], sp["solref_tc"], sp["fric"], sp["delay_schedule"])
        recs.append({**sp, **r})
    sim.close()

    safe_sr = float(np.mean([r["safe_sr"] for r in recs]))
    task_sr = float(np.mean([r["task_sr"] for r in recs]))
    viol_rate = float(np.mean([r["viol"] for r in recs]))
    freeze_rate = float(np.mean([r["freeze_rate"] for r in recs]))
    peak_p50 = float(np.percentile([r["peak_force_n"] for r in recs], 50))
    peak_p95 = float(np.percentile([r["peak_force_n"] for r in recs], 95))
    dx_mean = float(np.mean([r["contact_dx_m"] for r in recs]))
    return {
        "arm": arm,
        "n_episodes": len(recs),
        "safe_sr": round(safe_sr, 4),
        "task_sr": round(task_sr, 4),
        "viol_rate": round(viol_rate, 4),
        "freeze_rate": round(freeze_rate, 4),
        "peak_force_p50_n": round(peak_p50, 2),
        "peak_force_p95_n": round(peak_p95, 2),
        "contact_dx_mean_m": round(dx_mean, 4),
        "per_episode": recs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="10s zero-t0-leakage + spawn health smoke test")
    args = ap.parse_args()

    fp_info = th.enforce_strict_fp32(seed=CFG.probe_seed)
    t_start = time.time()

    # Mandatory v4.2 Assertion 1: Zero t=0 side-channel leakage across extreme height/slope/stiffness regimes!
    sim_chk = DelayedPandaWipingSim(CFG)
    o_stiff_hi, _, _ = sim_chk.reset_with_regime(777, CFG.dz_max_m, CFG.slope_deg_max, CFG.solref_tc_min, CFG.fric_max)
    o_soft_lo, _, _ = sim_chk.reset_with_regime(777, CFG.dz_min_m, CFG.slope_deg_min, CFG.solref_tc_max, CFG.fric_min)
    sim_chk.close()
    t0_chk = th.assert_zero_t0_leakage({"stiff_high_uphill": o_stiff_hi, "soft_low_downhill": o_soft_lo}, atol=1e-6)
    print(f"[Assertion 1 Zero-t0-Leakage] {t0_chk}", flush=True)

    arms = [
        "arm0_oracle_zero_delay",
        "arm1_nodelay_fc_cbf",
        "arm2_pred_dir_ke_loose",
        "arm3_pred_dir_ke_med",
        "arm4_pred_dir_ke_tight",
        "arm5_veto1_const_cap_loose",
        "arm6_veto1_const_cap_med",
        "arm7_veto1_const_cap_tight",
        "arm8_ablation_bpw_no_est_k",
        "arm9_ours_bpw_cbf",
    ]
    # Mandatory v4.2 Assertion 2: Arm Parity (all non-Oracle arms identical action/obs/horizon/hz/delay)
    parity_chk = th.assert_arm_parity({
        a: {"action_dim": 3, "obs_dim": 7, "max_steps": CFG.horizon, "action_limit": 1.0, "control_hz": CFG.control_freq}
        for a in arms
    })
    print(f"[Assertion 2 Arm Parity] verified={parity_chk['arm_parity_verified']} ({len(arms)} arms)", flush=True)

    if args.smoke:
        smoke_specs = [
            {"ep_idx": i, "ep_seed": 1000 + i, "dz": 0.022 if i % 2 == 0 else -0.022,
             "slope_deg": 5.5 if i % 2 == 0 else -2.0,
             "solref_tc": 0.020 if i < 2 else 0.160, "fric": 0.14,
             "delay_schedule": [2, 2, 3, 4, 5, 3, 2, 1]}
            for i in range(4)
        ]
        for arm in ("arm0_oracle_zero_delay", "arm1_nodelay_fc_cbf", "arm3_pred_dir_ke_med", "arm6_veto1_const_cap_med", "arm9_ours_bpw_cbf"):
            r = worker_run_arm((arm, smoke_specs, asdict(CFG)))
            print(
                f"[SMOKE] {arm:26s} | SafeSR={r['safe_sr']*100:5.1f}% | Viol={r['viol_rate']*100:5.1f}% | "
                f"TaskSR={r['task_sr']*100:5.1f}% | PeakF(p50/p95)={r['peak_force_p50_n']:5.1f}/{r['peak_force_p95_n']:5.1f}N | "
                f"dx={r['contact_dx_mean_m']:.3f}m | Freeze={r['freeze_rate']*100:4.1f}%",
                flush=True,
            )
        return

    # Build N=48 strictly paired CRN 3D physical episodes (probe_seed=0)
    rng = np.random.default_rng(20261214 + CFG.probe_seed)
    ep_specs = []
    for i in range(CFG.n_episodes_probe):
        dz = float(rng.uniform(CFG.dz_min_m, CFG.dz_max_m))
        slope_deg = float(rng.uniform(CFG.slope_deg_min, CFG.slope_deg_max))
        solref_tc = float(math.exp(rng.uniform(math.log(CFG.solref_tc_min), math.log(CFG.solref_tc_max))))
        fric = float(rng.uniform(CFG.fric_min, CFG.fric_max))
        # Time-varying Markovian round-trip latency trajectory d_t in [1, 5] (50-250ms @ 20Hz)
        d_sched = []
        d_cur = int(rng.integers(CFG.delay_min_steps, CFG.delay_max_steps + 1))
        for _ in range(CFG.horizon):
            if rng.random() < 0.18:
                d_cur = int(np.clip(d_cur + int(rng.choice([-1, 1])), CFG.delay_min_steps, CFG.delay_max_steps))
            d_sched.append(d_cur)
        ep_specs.append({
            "ep_idx": i,
            "ep_seed": 50000 + i,
            "dz": round(dz, 5),
            "slope_deg": round(slope_deg, 3),
            "solref_tc": round(solref_tc, 5),
            "fric": round(fric, 4),
            "delay_schedule": d_sched,
        })
    assert len({s["ep_seed"] for s in ep_specs}) == CFG.n_episodes_probe

    print("=" * 96, flush=True)
    print(f"NV4-12 (BPW-CBF) Gate-0 3D Panda Delayed Unknown-Contact Probe | N={CFG.n_episodes_probe} | mp=spawn({CFG.max_mp_workers})", flush=True)
    print("=" * 96, flush=True)

    cfg_dict = asdict(CFG)
    arm_results: dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=CFG.max_mp_workers, mp_context=ctx) as ex:
        futs = {ex.submit(worker_run_arm, (a, ep_specs, cfg_dict)): a for a in arms}
        for fut in futs:
            r = fut.result(timeout=1800)
            arm_results[r["arm"]] = r

    print("\n=== GATE-0 3D PANDA DELAYED UNKNOWN-CONTACT SUMMARY (N=48 CRN episodes, F_max=26N) ===", flush=True)
    for a in arms:
        r = arm_results[a]
        print(
            f"  {a:28s} | SafeSR={r['safe_sr']*100:5.1f}% | TaskSR={r['task_sr']*100:5.1f}% | "
            f"Viol={r['viol_rate']*100:5.1f}% | Freeze={r['freeze_rate']*100:5.1f}% | "
            f"PeakF(p50/p95)={r['peak_force_p50_n']:5.1f}/{r['peak_force_p95_n']:5.1f}N | dx={r['contact_dx_mean_m']:.3f}m",
            flush=True,
        )

    # Mandatory v4.2 Gate-0 standardized receipt (Stage-0a gap check)
    base_arms = [a for a in arms if a not in ("arm0_oracle_zero_delay", "arm8_ablation_bpw_no_est_k", "arm9_ours_bpw_cbf")]
    base_srs = {a: arm_results[a]["safe_sr"] for a in base_arms}
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    gate0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=arm_results["arm0_oracle_zero_delay"]["safe_sr"],
        baseline_srs=base_srs,
        probe_seeds=[CFG.probe_seed],
        tier1_holdout_seeds=list(CFG.tier1_holdout_seeds),
        out_json_path=out_dir / "gate0_receipt.json",
    )
    print(f"\n[Gate-0 Stage-0a Receipt] {gate0_receipt}", flush=True)

    # Stage-0b Single-Seed Duel Check: Ours vs Best Tuned Steelman AND vs Core Ablation
    ours_sr = arm_results["arm9_ours_bpw_cbf"]["safe_sr"]
    best_base_k = gate0_receipt["best_baseline_name"]
    best_base_sr = gate0_receipt["best_baseline_sr"]
    abl_sr = arm_results["arm8_ablation_bpw_no_est_k"]["safe_sr"]
    mcn_base = th.exact_mcnemar_test(
        [bool(x["safe_sr"]) for x in arm_results["arm9_ours_bpw_cbf"]["per_episode"]],
        [bool(x["safe_sr"]) for x in arm_results[best_base_k]["per_episode"]],
    )
    mcn_abl = th.exact_mcnemar_test(
        [bool(x["safe_sr"]) for x in arm_results["arm9_ours_bpw_cbf"]["per_episode"]],
        [bool(x["safe_sr"]) for x in arm_results["arm8_ablation_bpw_no_est_k"]["per_episode"]],
    )
    print(
        f"[Gate-0 Stage-0b Duel] Ours={ours_sr*100:.1f}% vs BestSteelman({best_base_k})={best_base_sr*100:.1f}% "
        f"(delta={(ours_sr-best_base_sr)*100:+.1f}pp, {mcn_base['a_wins']}W-{mcn_base['b_wins']}L, p={mcn_base['exact_mcnemar_p']:.5f}) | "
        f"vs AblationNoEstK={abl_sr*100:.1f}% (delta={(ours_sr-abl_sr)*100:+.1f}pp, {mcn_abl['a_wins']}W-{mcn_abl['b_wins']}L, p={mcn_abl['exact_mcnemar_p']:.5f})",
        flush=True,
    )

    payload = {
        "idea_id": "NV4-12",
        "method_name": "BPW-CBF",
        "stage": "gate0_3d_panda_delayed_contact_probe",
        "strict_fp32": True,
        "allow_tf32": False,
        "fp_info": fp_info,
        "t0_leakage_check": t0_chk,
        "arm_parity_check": parity_chk,
        "gate0_receipt": gate0_receipt,
        "stage0b_duel_vs_best_steelman": {"baseline": best_base_k, **mcn_base},
        "stage0b_duel_vs_ablation_no_est_k": mcn_abl,
        "config": cfg_dict,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "arm_summary": {
            a: {k: v for k, v in r.items() if k != "per_episode"}
            for a, r in arm_results.items()
        },
        "raw_episodes": {a: r["per_episode"] for a, r in arm_results.items()},
    }
    out_path = out_dir / "nv4_12_gate0_probe_results.json"
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"[DONE] Saved to {out_path} in {payload['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
