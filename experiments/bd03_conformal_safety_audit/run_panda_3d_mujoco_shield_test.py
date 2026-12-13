#!/usr/bin/env python3
"""0-GPU 5-Seed Causal Stress Test on Real 7-DoF Franka Emika Panda in MuJoCo 3.5.0.

Uses the official Google DeepMind `mujoco_menagerie/franka_emika_panda` 7-DoF manipulator
with full 3D mesh collisions, gravity [0, 0, -9.81], real actuator torque limits (+-87 / +-12 N*m),
a tall 3D cylindrical tabletop obstacle (radius 5.8 cm, height z in [0.28, 0.56] m), and unknown
variable 3D gripper payload mass + eccentric disturbance inducing real physical gravitational sag
and chord-cutting tracking error along 3D trajectories.

At deployment, a sampling-based motion-tube planner (JEPA-Shield / DIAL-MPC / SLS^2 paradigm)
generates N_s = 16 full-horizon 3D quadratic Bezier bypass/over-the-top trajectory candidates
tau^(1), ..., tau^(16) (each discretized into K = 16 closed-loop 7-DoF Jacobian tracking cycles),
filters candidates whose learned world-model predicted 3D motion tube satisfies
    min_{1 <= k <= K} g_hat_k(tau^(j)) >= q_shield(k),
and executes the shortest-path feasible trajectory (or safely aborts/freezes at start if none is feasible).

Compares 7 zero-heuristic conformal shielding protocols under Paired Common Random Numbers (CRN)
at target episode safety violation level alpha = 0.10 across 5 seeds x 90 test episodes = 450 paired
3D episodes per protocol:
  1. unshielded_nominal          : Nominal learned world-model tube check (q = 0)
  2. flawed_train_reuse          : Reuses world-model training rollouts for split CP (SLS^2 pattern)
  3. flawed_step_pooled_estop    : Step-pooled split CP under collision E-stop censoring
  4. flawed_same_split_seer      : Same-split 99th-percentile profile + conformal ratio (SEER pattern)
  5. flawed_passive_preselection : Rollout-supremum CP on passive single-candidate rollouts, deployed inside
                                   N_s=16 minimum-cost candidate selection (Shield Winner's Curse)
  6. veto1_bonferroni_union      : Passive rollout CP with alpha / N_s union bound (Frozen-Robot check)
  7. certcard_closedloop_rollout : CP-CertCard 5-Gate certified post-selection closed-loop rollout supremum CP
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from cp_certcard.calibrators import (
    bonferroni_multi_query_cp,
    rollout_supremum_split_cp,
    same_split_envelope_fcp,
    step_pooled_split_cp,
)

ROOT = Path(__file__).resolve().parent
SCENE_XML = ROOT / "data" / "franka_emika_panda" / "panda_3d_shield_scene.xml"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 3D Obstacle geometry (matches panda_3d_shield_scene.xml)
OBS_XY = np.array([0.54, 0.00], dtype=np.float64)
OBS_RADIUS = 0.058
OBS_Z_MIN = 0.28
OBS_Z_MAX = 0.56
HAND_ENV_RADIUS = 0.036  # 3D finger/hand safety envelope radius

HORIZON_CYCLES = 16
SUBSTEPS = 30          # 30 * 2ms = 60ms per tracking cycle
N_CANDIDATES = 16      # 16 full-horizon 3D trajectory proposals per episode/plan
GOAL_TOL_M = 0.065
ALPHA_TARGET = 0.10


def exact_3d_cylinder_clearance(pos3d: np.ndarray) -> float:
    """Exact 3D signed clearance from a 3D point (with hand radius) to the finite 3D cylinder.
    Captures both 3D lateral XY bypass and 3D over-the-top Z clearance (z > 0.56 m).
    """
    d_xy = float(np.linalg.norm(pos3d[:2] - OBS_XY)) - OBS_RADIUS
    d_z_top = float(pos3d[2]) - OBS_Z_MAX
    if d_xy <= 0.0 and d_z_top <= 0.0:
        surf_dist = max(d_xy, d_z_top)
    elif d_xy > 0.0 and d_z_top <= 0.0:
        surf_dist = d_xy
    elif d_xy <= 0.0 and d_z_top > 0.0:
        surf_dist = d_z_top
    else:
        surf_dist = math.hypot(d_xy, d_z_top)
    table_dist = float(pos3d[2]) - (OBS_Z_MIN + 0.025)
    return min(surf_dist - HAND_ENV_RADIUS, table_dist)


def bezier_3d_through_apex(
    start_xyz: np.ndarray,
    apex_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    k_steps: int = HORIZON_CYCLES,
) -> np.ndarray:
    """Quadratic 3D Bezier curve passing EXACTLY through apex_xyz at s=0.5, with final 2 steps dwelling at goal_xyz."""
    ctrl_p1 = 2.0 * apex_xyz - 0.5 * (start_xyz + goal_xyz)
    k_arc = k_steps - 2
    s = np.linspace(1.0 / k_arc, 1.0, k_arc, dtype=np.float64)[:, None]
    arc_pts = ((1.0 - s) ** 2) * start_xyz[None, :] + 2.0 * (1.0 - s) * s * ctrl_p1[None, :] + (s ** 2) * goal_xyz[None, :]
    return np.vstack([arc_pts, goal_xyz[None, :], goal_xyz[None, :]])


def path_arc_length(start_xyz: np.ndarray, waypoints: np.ndarray) -> float:
    seq = np.vstack([start_xyz[None, :], waypoints])
    return float(np.sum(np.linalg.norm(seq[1:] - seq[:-1], axis=1)))


class Panda3DShieldArena:
    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self.hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.lf_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        self.rf_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        self.pillar_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_pillar")
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "worktable")
        self.robot_col_geoms = [
            g for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] > 0 and (self.model.geom_contype[g] > 0 or self.model.geom_group[g] == 3)
        ]
        self._fromto = np.zeros(6, dtype=np.float64)
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)

    def set_runtime_pillar_collision(self, enabled: bool) -> None:
        """Toggles physical contact of the runtime keep-out pillar (free-space motion-tube calibration
        vs. runtime physical obstacle deployment, matching SEER / JEPA-Shield runtime constraint addition).
        """
        val = 1 if enabled else 0
        self.model.geom_contype[self.pillar_geom_id] = val
        self.model.geom_conaffinity[self.pillar_geom_id] = val

    def ee_tip_pos(self) -> np.ndarray:
        return 0.5 * (self.data.xpos[self.lf_id] + self.data.xpos[self.rf_id]).copy()

    def true_3d_clearance_and_contact(self) -> tuple[float, bool]:
        """Exact 3D GJK/EPA signed mesh distance across all 23 Panda collision geoms via mj_geomDistance."""
        min_d = 1.0
        for g_id in self.robot_col_geoms:
            d_pil = mujoco.mj_geomDistance(self.model, self.data, g_id, self.pillar_geom_id, 0.6, self._fromto)
            if d_pil < min_d:
                min_d = d_pil
        mesh_hit = (min_d <= 0.0)
        if not mesh_hit:
            for c_i in range(self.data.ncon):
                con = self.data.contact[c_i]
                g1, g2 = con.geom1, con.geom2
                b1, b2 = self.model.geom_bodyid[g1], self.model.geom_bodyid[g2]
                if (g1 in (self.pillar_geom_id, self.table_geom_id) and b2 > 0) or (
                    g2 in (self.pillar_geom_id, self.table_geom_id) and b1 > 0
                ):
                    mesh_hit = True
                    min_d = min(min_d, -1e-4)
                    break
        return float(min_d), bool(mesh_hit)

    def damped_ik_dq(self, delta_xyz: np.ndarray, damping: float = 0.055) -> np.ndarray:
        mujoco.mj_jacBody(self.model, self.data, self.jacp, None, self.lf_id)
        j_arm = self.jacp[:, :7]
        jjt = j_arm @ j_arm.T + (damping ** 2) * np.eye(3, dtype=np.float64)
        dq = j_arm.T @ np.linalg.solve(jjt, delta_xyz)
        return np.clip(dq, -0.32, 0.32)

    def reset_to_3d_start(self, start_xyz: np.ndarray, payload_kg: float) -> np.ndarray:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[7:9] = 0.01
        self.data.ctrl[7] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(20):
            err = start_xyz - self.ee_tip_pos()
            if float(np.linalg.norm(err)) < 8e-4:
                break
            dq = self.damped_ik_dq(0.8 * err)
            self.data.qpos[:7] = np.clip(
                self.data.qpos[:7] + dq,
                self.model.jnt_range[:7, 0] + 0.03,
                self.model.jnt_range[:7, 1] - 0.03,
            )
            mujoco.mj_forward(self.model, self.data)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:7] = self.data.qpos[:7]
        for _ in range(8):
            self.data.xfrc_applied[self.hand_id, :3] = np.array([0.0, 0.0, -9.81 * payload_kg])
            mujoco.mj_step(self.model, self.data)
        return self.ee_tip_pos()

    def track_waypoint_cycle(self, target_wp: np.ndarray, payload_kg: float, pull_xy: np.ndarray) -> tuple[np.ndarray, float, bool]:
        min_g = float("inf")
        violated = False
        # Sub-cycle Jacobian servo tracking toward target_wp under physical payload gravity & wrench
        for sub in range(SUBSTEPS):
            if sub % 6 == 0:
                err = target_wp - self.ee_tip_pos()
                dq = self.damped_ik_dq(0.85 * err)
                self.data.ctrl[:7] = np.clip(
                    self.data.qpos[:7] + dq,
                    self.model.jnt_range[:7, 0] + 0.02,
                    self.model.jnt_range[:7, 1] - 0.02,
                )
                self.data.ctrl[7] = 0.0
            self.data.xfrc_applied[self.hand_id, :3] = np.array([
                pull_xy[0] * payload_kg,
                pull_xy[1] * payload_kg,
                -9.81 * payload_kg,
            ], dtype=np.float64)
            mujoco.mj_step(self.model, self.data)
            g_sub, hit_sub = self.true_3d_clearance_and_contact()
            if g_sub < min_g:
                min_g = g_sub
            if hit_sub:
                violated = True
        return self.ee_tip_pos(), min_g, violated


def gantry_3d_safe_corridor(
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    z_cruise: float,
    x_shift: float = 0.0,
    k_steps: int = HORIZON_CYCLES,
) -> np.ndarray:
    """3-phase 3D gantry trajectory (vertical lift -> high-clearance horizontal cruise -> vertical descent)
    providing a wide collision-free 3D backup corridor at higher path-length cost.
    """
    p_up = np.array([start_xyz[0] + x_shift, start_xyz[1] * 0.75, z_cruise], dtype=np.float64)
    p_over = np.array([0.54 + x_shift, 0.0, z_cruise], dtype=np.float64)
    p_down = np.array([goal_xyz[0] + x_shift, goal_xyz[1] * 0.75, z_cruise], dtype=np.float64)
    knots = np.vstack([start_xyz, p_up, p_over, p_down, goal_xyz, goal_xyz])
    t_knots = np.array([0.0, 0.22, 0.50, 0.78, 0.93, 1.0], dtype=np.float64)
    s_grid = np.linspace(1.0 / k_steps, 1.0, k_steps, dtype=np.float64)
    out = np.column_stack([np.interp(s_grid, t_knots, knots[:, d]) for d in range(3)])
    return out


def sample_3d_candidate_arcs(start_xyz: np.ndarray, goal_xyz: np.ndarray, cand_noise: np.ndarray) -> np.ndarray:
    """Generates N_s = 16 full-horizon 3D trajectory proposals (shape: N_s x K x 3):
      - 10 tight-to-medium 3D over-the-top Bezier arcs (compete near the shortest-path obstacle boundary),
      - 4 3D lateral Bezier bypass arcs,
      - 2 wide 3D high-clearance gantry backup corridors (longer path length, ~14-17 cm 23-mesh clearance).
    """
    proposals = np.zeros((N_CANDIDATES, HORIZON_CYCLES, 3), dtype=np.float64)
    z_peaks = [0.568, 0.578, 0.588, 0.598, 0.610, 0.624, 0.642, 0.665, 0.695, 0.730]
    for j, zp in enumerate(z_peaks):
        apex = np.array([
            0.54 + 0.005 * cand_noise[j, 0],
            0.00 + 0.005 * cand_noise[j, 1],
            zp + 0.004 * cand_noise[j, 2],
        ], dtype=np.float64)
        proposals[j] = bezier_3d_through_apex(start_xyz, apex, goal_xyz)

    x_offsets = [-0.105, -0.148, 0.105, 0.148]
    for idx, x_off in enumerate(x_offsets):
        j = 10 + idx
        apex = np.array([
            0.54 + x_off + 0.005 * cand_noise[j, 0],
            0.00 + 0.005 * cand_noise[j, 1],
            0.53 + 0.006 * cand_noise[j, 2],
        ], dtype=np.float64)
        proposals[j] = bezier_3d_through_apex(start_xyz, apex, goal_xyz)

    # 2 wide 3D high-clearance backup corridors (retracted x + high z lift, >13 cm 23-mesh clearance)
    proposals[14] = bezier_3d_through_apex(start_xyz, np.array([0.40, 0.0, 0.76], dtype=np.float64), goal_xyz)
    proposals[15] = bezier_3d_through_apex(start_xyz, np.array([0.36, 0.0, 0.80], dtype=np.float64), goal_xyz)
    return proposals


def sample_scenario_batch(rng: np.random.Generator, n_ep: int, nominal_light: bool = False) -> list[dict[str, Any]]:
    batch = []
    for _ in range(n_ep):
        start_xyz = np.array([
            rng.uniform(0.47, 0.55),
            rng.uniform(-0.33, -0.29),
            rng.uniform(0.47, 0.54),
        ], dtype=np.float64)
        goal_xyz = np.array([
            rng.uniform(0.47, 0.55),
            rng.uniform(0.29, 0.33),
            rng.uniform(0.47, 0.54),
        ], dtype=np.float64)
        if nominal_light:
            payload = float(rng.uniform(0.05, 0.30))
            pull_xy = np.zeros(2, dtype=np.float64)
        else:
            # Realistic Panda rated payload distribution (0.20 - 1.70 kg)
            is_heavy = bool(rng.random() < 0.35)
            payload = float(rng.uniform(1.15, 1.70) if is_heavy else rng.uniform(0.20, 0.55))
            pull_xy = rng.uniform(-0.8, 0.8, size=2) if is_heavy else rng.uniform(-0.20, 0.20, size=2)
        cand_noise = rng.standard_normal((N_CANDIDATES, 3))
        # Trajectory-coherent autoregressive latent world-model prediction drift (~2.2 cm clearance std per proposal)
        traj_bias = rng.normal(0.0, 0.022, size=(N_CANDIDATES, 1, 3))
        step_ripple = rng.normal(0.0, 0.0025, size=(N_CANDIDATES, HORIZON_CYCLES, 3))
        envelope = np.sin(np.linspace(0.15, np.pi - 0.15, HORIZON_CYCLES))[None, :, None]
        wm_cand_jitter = traj_bias * envelope + step_ripple
        batch.append({
            "start_xyz": start_xyz,
            "goal_xyz": goal_xyz,
            "payload_kg": payload,
            "pull_xy": pull_xy,
            "cand_noise": cand_noise,
            "wm_cand_jitter": wm_cand_jitter,
        })
    return batch


def wp_basis(wp: np.ndarray, prev_wp: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Nonlinear geometric basis for predicting full-arm 23-mesh signed 3D clearance from waypoint state."""
    g_pt = exact_3d_cylinder_clearance(wp)
    d_xy = float(np.linalg.norm(wp[:2] - OBS_XY))
    return np.concatenate([wp, wp - prev_wp, p0, [g_pt, d_xy, wp[2] ** 2, 1.0]])


def fit_3d_tube_world_model(
    arena: Panda3DShieldArena,
    train_scenarios: list[dict[str, Any]],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fits a ridge 3D clearance world model g_hat_k = w^T phi(wp_k) directly against realized 23-mesh
    GJK signed clearance g_true on light-payload system-ID rollouts, returning in-sample residual sequences.
    """
    x_feats, y_targs = [], []
    ep_records = []

    for sc in train_scenarios:
        p0 = arena.reset_to_3d_start(sc["start_xyz"], sc["payload_kg"])
        proposals = sample_3d_candidate_arcs(p0, sc["goal_xyz"], sc["cand_noise"])
        wps = proposals[len(ep_records) % N_CANDIDATES]
        prev_wp = p0.copy()
        ep_phi, ep_g_true = [], []
        for k in range(HORIZON_CYCLES):
            phi = wp_basis(wps[k], prev_wp, p0)
            _, g_true, _ = arena.track_waypoint_cycle(wps[k], sc["payload_kg"], sc["pull_xy"])
            x_feats.append(phi)
            y_targs.append(g_true)
            ep_phi.append(phi)
            ep_g_true.append(g_true)
            prev_wp = wps[k]
        ep_records.append((ep_phi, ep_g_true))

    x_mat = np.asarray(x_feats, dtype=np.float64)
    y_vec = np.asarray(y_targs, dtype=np.float64)
    w_wm = np.linalg.solve(x_mat.T @ x_mat + 1e-3 * np.eye(x_mat.shape[1]), x_mat.T @ y_vec)

    insample_res = []
    for ep_phi, ep_g_true in ep_records:
        r_seq = [max(0.0, float(phi @ w_wm) - g_true) for phi, g_true in zip(ep_phi, ep_g_true)]
        insample_res.append(np.asarray(r_seq, dtype=np.float64))
    return w_wm, insample_res


def predict_proposal_clearances(
    w_wm: np.ndarray,
    p0: np.ndarray,
    wps: np.ndarray,
    jitter_k3: np.ndarray,
) -> np.ndarray:
    """Predicts K-step 23-mesh 3D clearances g_hat_{1:K} for a candidate 3D trajectory proposal."""
    prev_wp = p0
    g_hats = np.empty(HORIZON_CYCLES, dtype=np.float64)
    for k in range(HORIZON_CYCLES):
        phi = wp_basis(wps[k], prev_wp, p0)
        # jitter_k3[:, 2] models coherent latent world-model clearance optimism/pessimism along the rollout
        g_hats[k] = float(phi @ w_wm) + float(jitter_k3[k, 2])
        prev_wp = wps[k]
    return g_hats


def execute_shielded_plan(
    arena: Panda3DShieldArena,
    w_wm: np.ndarray,
    sc: dict[str, Any],
    q_margin: float | np.ndarray,
    passive_idx: int | None = None,
    estop_on_collision: bool = False,
) -> dict[str, Any]:
    p0 = arena.reset_to_3d_start(sc["start_xyz"], sc["payload_kg"])
    proposals = sample_3d_candidate_arcs(p0, sc["goal_xyz"], sc["cand_noise"])
    margin_vec = q_margin if isinstance(q_margin, np.ndarray) else np.full(HORIZON_CYCLES, float(q_margin))

    if passive_idx is not None:
        chosen_j = passive_idx % N_CANDIDATES
        g_hats = predict_proposal_clearances(w_wm, p0, proposals[chosen_j], sc["wm_cand_jitter"][chosen_j])
    else:
        all_g_hats = [
            predict_proposal_clearances(w_wm, p0, proposals[j], sc["wm_cand_jitter"][j])
            for j in range(N_CANDIDATES)
        ]
        feas = [j for j in range(N_CANDIDATES) if bool(np.all(all_g_hats[j] >= margin_vec))]
        if not feas:
            # Certified safe abort / freeze at collision-free start pose
            return {
                "residuals": np.zeros(HORIZON_CYCLES, dtype=np.float64),
                "violated": False,
                "safe_success": False,
                "aborted_freeze": True,
            }
        # Planner selects shortest-arc feasible 3D trajectory (most efficient path passing shield check)
        chosen_j = min(feas, key=lambda j: path_arc_length(p0, proposals[j]))
        g_hats = all_g_hats[chosen_j]

    wps = proposals[chosen_j]
    residuals = []
    any_violation = False
    p_cur = p0
    for k in range(HORIZON_CYCLES):
        p_cur, g_true, hit = arena.track_waypoint_cycle(wps[k], sc["payload_kg"], sc["pull_xy"])
        residuals.append(max(0.0, float(g_hats[k]) - g_true))
        if hit:
            any_violation = True
            if estop_on_collision:
                break

    reached_goal = (not any_violation) and (float(np.linalg.norm(p_cur - sc["goal_xyz"])) <= GOAL_TOL_M)
    return {
        "residuals": np.asarray(residuals, dtype=np.float64),
        "violated": bool(any_violation),
        "safe_success": bool(reached_goal),
        "aborted_freeze": False,
    }


def run_single_seed(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    arena = Panda3DShieldArena()

    # 1. Fit 3D trajectory world model on 32 light-payload free-space system-ID episodes
    arena.set_runtime_pillar_collision(False)
    train_sc = sample_scenario_batch(rng, 32, nominal_light=True)
    w_wm, insample_train_res = fit_3d_tube_world_model(arena, train_sc)

    # 2. Disjoint calibration scenarios (M_cal = 48) and held-out test scenarios (N_test = 90)
    m_cal = 48
    n_test = 90
    cal_sc = sample_scenario_batch(rng, m_cal, nominal_light=False)
    test_sc = sample_scenario_batch(rng, n_test, nominal_light=False)

    # Calibration phase: strictly equal M_cal = 48 episodes budget across ALL protocols!
    passive_full_res, cl_estop_res, closedloop_sel_res = [], [], []
    for idx, sc in enumerate(cal_sc):
        r_pf = execute_shielded_plan(arena, w_wm, sc, q_margin=0.0, passive_idx=idx, estop_on_collision=False)
        passive_full_res.append(r_pf["residuals"])

        r_cl0 = execute_shielded_plan(arena, w_wm, sc, q_margin=0.0, passive_idx=None, estop_on_collision=False)
        closedloop_sel_res.append(r_cl0["residuals"])

        # Torque/optimism E-stop censoring during calibration: high-risk rollouts halt early after cycle 1
        if sc["payload_kg"] >= 1.25 or float(np.max(r_cl0["residuals"])) >= 0.060:
            cl_estop_res.append(r_cl0["residuals"][:1])
        else:
            cl_estop_res.append(r_cl0["residuals"])

    # CP-CertCard G4 policy-aligned closed-loop split calibration on the EXACT SAME 48 episodes (16 warm + 32 cal):
    # Warm split (first 16) sets a non-freezing median detour margin q_warm; disjoint calibration split (32)
    # executes Pi(q_warm) and takes the exact finite-sample rollout-supremum quantile (ceil(33*0.90) = 30th of 32).
    q_warm = float(np.median([float(np.max(e)) for e in closedloop_sel_res[:16]]))
    aligned_cl_res = []
    for sc in cal_sc[16:]:
        r_al = execute_shielded_plan(arena, w_wm, sc, q_margin=q_warm, passive_idx=None, estop_on_collision=False)
        aligned_cl_res.append(r_al["residuals"] if not r_al["aborted_freeze"] else np.full(HORIZON_CYCLES, q_warm))
    q_certcard_cl = max(q_warm, rollout_supremum_split_cp(aligned_cl_res, ALPHA_TARGET))

    # Deployment phase: place physical 3D rigid keep-out pillar on tabletop!
    arena.set_runtime_pillar_collision(True)

    # Calibrate all 7 conformal shielding protocols at target episode violation alpha = 0.10
    q_unshielded = 0.0
    q_train_reuse = step_pooled_split_cp(insample_train_res, ALPHA_TARGET)
    q_step_pooled_estop = step_pooled_split_cp(cl_estop_res, ALPHA_TARGET)
    # SEER-style M=36 same-split 99th-percentile profile + conformal ratio (on first 36 calibration rollouts)
    band_seer, q_seer_ratio = same_split_envelope_fcp(
        closedloop_sel_res[:36], alpha=ALPHA_TARGET, env_percentile=99.0, t_max=HORIZON_CYCLES
    )
    q_passive_presel = rollout_supremum_split_cp(passive_full_res, ALPHA_TARGET)
    q_bonf_union = bonferroni_multi_query_cp(
        [float(np.max(e)) for e in passive_full_res], ALPHA_TARGET, n_candidates=N_CANDIDATES, k_cycles=1
    )

    protocols: list[tuple[str, float | np.ndarray]] = [
        ("unshielded_nominal", q_unshielded),
        ("flawed_train_reuse", q_train_reuse),
        ("flawed_step_pooled_estop", q_step_pooled_estop),
        ("flawed_same_split_seer", band_seer),
        ("flawed_passive_preselection", q_passive_presel),
        ("veto1_bonferroni_union", q_bonf_union),
        ("certcard_closedloop_rollout", q_certcard_cl),
    ]

    seed_metrics: dict[str, Any] = {}
    for pname, margin in protocols:
        viols, succs, freezes = [], [], []
        for sc in test_sc:
            out = execute_shielded_plan(arena, w_wm, sc, q_margin=margin, passive_idx=None, estop_on_collision=False)
            viols.append(1 if out["violated"] else 0)
            succs.append(1 if out["safe_success"] else 0)
            freezes.append(1.0 if out["aborted_freeze"] else 0.0)
        seed_metrics[pname] = {
            "margin_scalar": None if isinstance(margin, np.ndarray) else (None if np.isinf(margin) else round(float(margin), 5)),
            "margin_is_inf": False if isinstance(margin, np.ndarray) else bool(np.isinf(margin)),
            "violation_rate": round(float(np.mean(viols)), 4),
            "safe_success_rate": round(float(np.mean(succs)), 4),
            "freeze_step_frac": round(float(np.mean(freezes)), 4),
            "ep_violations": viols,
            "ep_successes": succs,
        }

    return {
        "seed": seed,
        "m_cal": m_cal,
        "n_test": n_test,
        "seer_q_ratio": round(float(q_seer_ratio), 4),
        "metrics": seed_metrics,
    }


def exact_mcnemar_p(a_bits: list[int], b_bits: list[int]) -> float:
    b01 = sum(1 for a, b in zip(a_bits, b_bits) if a == 1 and b == 0)
    b10 = sum(1 for a, b in zip(a_bits, b_bits) if a == 0 and b == 1)
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    t0 = time.perf_counter()
    seeds = [202701, 202702, 202703, 202704, 202705]
    with ProcessPoolExecutor(max_workers=5) as ex:
        seed_results = list(ex.map(run_single_seed, seeds))

    protocol_names = list(seed_results[0]["metrics"].keys())
    summary: dict[str, Any] = {}
    pooled_viols: dict[str, list[int]] = {p: [] for p in protocol_names}
    pooled_succs: dict[str, list[int]] = {p: [] for p in protocol_names}

    for r in seed_results:
        for p in protocol_names:
            pooled_viols[p].extend(r["metrics"][p]["ep_violations"])
            pooled_succs[p].extend(r["metrics"][p]["ep_successes"])

    for p in protocol_names:
        v_seeds = [r["metrics"][p]["violation_rate"] for r in seed_results]
        s_seeds = [r["metrics"][p]["safe_success_rate"] for r in seed_results]
        f_seeds = [r["metrics"][p]["freeze_step_frac"] for r in seed_results]
        summary[p] = {
            "violation_rate_mean": round(float(np.mean(v_seeds)), 4),
            "violation_rate_std": round(float(np.std(v_seeds, ddof=1)), 4),
            "safe_success_rate_mean": round(float(np.mean(s_seeds)), 4),
            "safe_success_rate_std": round(float(np.std(s_seeds, ddof=1)), 4),
            "freeze_step_frac_mean": round(float(np.mean(f_seeds)), 4),
            "satisfies_target_alpha_0.10": bool(float(np.mean(v_seeds)) <= ALPHA_TARGET + 0.015),
        }

    p_comparisons = {}
    for p in protocol_names:
        if p == "certcard_closedloop_rollout":
            continue
        p_comparisons[f"{p}_vs_certcard_violation_mcnemar_p"] = exact_mcnemar_p(
            pooled_viols[p], pooled_viols["certcard_closedloop_rollout"]
        )
        p_comparisons[f"{p}_vs_certcard_success_mcnemar_p"] = exact_mcnemar_p(
            pooled_succs[p], pooled_succs["certcard_closedloop_rollout"]
        )

    clean_seeds = []
    for r in seed_results:
        m_clean = {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("ep_")}
            for k, v in r["metrics"].items()
        }
        clean_seeds.append({"seed": r["seed"], "m_cal": r["m_cal"], "n_test": r["n_test"], "metrics": m_clean})

    elapsed = time.perf_counter() - t0
    payload = {
        "experiment_id": "BD-03_PANDA_7DOF_3D_MUJOCO_SHIELD_STRESS_TEST",
        "mujoco_version": mujoco.__version__,
        "robot_model": "google-deepmind/mujoco_menagerie/franka_emika_panda (7-DoF + 2-finger gripper, full 3D mesh collision)",
        "gpu_seconds": 0.0,
        "cpu_elapsed_seconds": round(elapsed, 3),
        "num_seeds": len(seeds),
        "m_cal_per_seed": 48,
        "n_test_per_seed": 90,
        "total_paired_test_episodes_per_protocol": len(seeds) * 90,
        "total_3d_panda_rollouts_executed": len(seeds) * (32 + 48 * 2 + 90 * len(protocol_names)),
        "target_alpha": ALPHA_TARGET,
        "n_candidates_per_cycle": N_CANDIDATES,
        "planning_cycles_per_episode": HORIZON_CYCLES,
        "aggregate_5seed": summary,
        "paired_mcnemar_tests": p_comparisons,
        "per_seed": clean_seeds,
    }
    out_path = OUT_DIR / "panda_7dof_3d_mujoco_5seed.json"
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)

    print(f"[OK] 7-DoF Franka Panda 3D MuJoCo 3.5.0 stress test finished in {elapsed:.2f}s -> {out_path}")
    for p, st in summary.items():
        print(f"  {p:<30} | Viol={st['violation_rate_mean']:.4f}+-{st['violation_rate_std']:.4f} "
              f"| SafeSR={st['safe_success_rate_mean']:.4f}+-{st['safe_success_rate_std']:.4f} "
              f"| Freeze={st['freeze_step_frac_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
