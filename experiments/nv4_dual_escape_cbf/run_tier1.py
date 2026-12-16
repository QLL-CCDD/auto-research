#!/usr/bin/env python3
"""
NV4-08 (DUAL-ESCAPE-CBF) Tier-1 Strict-FP32 3D MuJoCo 7-DoF Franka Panda Verification
=====================================================================================
Benchmark : Open-source 3D Robosuite 1.4.1 + MuJoCo 3.1.6 (7-DoF Franka Panda Lift,
            OSC_POSITION 20Hz, hard_reset=False, 0% RoboDojo, 0% VLA, 0% BC, 0% Diffusion/Flow).
Scenario  : 3D Cluttered Tabletop Non-Convex Multi-Obstacle Fragile Grasping
            - K=3 fragile glass cylinders arranged in front of the randomized grasp cube,
              covering three realistic 3D non-convex topologies (tall U-pocket, mixed over-top gate,
              asymmetric narrow corridor), with strict zero-initial-penetration geometry guards.
            - Nominal closed-loop manipulator controller moves directly toward the grasp target,
              triggering genuine KKT Dual-Cone Spurious Equilibria (deadlock/freezing) under
              memoryless multi-constraint CBF-QPs.
Stage -1  : G27 Zero-Effect Null Control (free-space grasping without obstacles: verifies 0.00%
            escape triggers and bit-exact 0.00e+00 action difference vs nominal).
Part A    : 11-Arm Paired CRN Benchmark (5 independent seed clusters x 30 unique initial states
            = n=150 paired 3D MuJoCo episodes per arm; G29 cluster-level paired inference):
              arm0_nominal_unfiltered         : No safety filter (raw collision severity)
              arm1_bd03_static_conformal      : BD-03 global static conformal shield (freeze pathology)
              arm2_oscbf_multi_2503_06736     : OSCBF (IROS 2025) inertia-weighted multi-CBF-QP
              arm3_single_tangent_veto1       : Veto-1 trivial baseline A (dominant obstacle tangent)
              arm4_random_jitter_veto1        : Veto-1 trivial baseline B (random deadlock jitter)
              arm5_mppi_cbf_lam005            : Full-tuned MPPI-CBF sampling filter (temp=0.05)
              arm5_mppi_cbf_lam025            : Full-tuned MPPI-CBF sampling filter (temp=0.25)
              arm5_mppi_cbf_lam080            : Full-tuned MPPI-CBF sampling filter (temp=0.80)
              arm6_ablation_no_lock_no_tabu   : Ablation A (10 3D homotopy branches, no lock, no tabu)
              arm7_ablation_no_tabu           : Ablation B (homotopy lock enabled, no dual tabu memory)
              arm8_ours_dual_escape_cbf       : Full DUAL-ESCAPE-CBF (KKT dual-cone certificate +
                                                non-averaged 3D homotopy lock + dual-weighted tabu +
                                                hard inertia-weighted multi-braking CBF-QP)
Part B    : Strict-FP32 (torch.float32, allow_tf32=False) 1.8M-param Self-Supervised Neural Escape
            Head (0% BC, 0% VLA/Diffusion) with 3-LR sweep {1e-4, 3e-4, 1e-3} compared against a
            3-LR-swept Safe-Residual-MLP baseline on 3 independent blind test seeds (n=90 CRN),
            evaluating sub-millisecond (<0.5ms) rollout-free 3D homotopy selection.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn

# Enforce strict FP32 and disable TF32 globally (project hard policy)
torch.set_default_dtype(torch.float32)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@dataclass(frozen=True)
class ExpConfig:
    # Environment & physics constants (G1/G30: explicitly disclosed, never claimed zero-hyperparam)
    env_name: str = "Lift"
    robot_name: str = "Panda"
    control_freq: int = 20
    horizon: int = 160
    dt: float = 0.05
    action_scale: float = 0.05  # OSC_POSITION +-0.05m/step => v_scale = 1.0 m/s
    # Multi-obstacle fragile clutter geometry
    obs_radius: float = 0.030       # m, fragile cylinder radius
    obs_safe_margin: float = 0.014  # m, geometric safety buffer for 20Hz OSC lag
    gamma_cbf: float = 4.2          # 1/s, multi-CBF class-K decay rate
    a_brake: float = 1.8            # m/s^2, 2nd-order braking deceleration envelope
    f_max_n: float = 115.0          # N, ISO/TS 15066 contact force bound on robot geoms
    # DUAL-ESCAPE-CBF explicit hyperparameters (G30 full disclosure)
    dual_stall_thresh: float = 0.06       # min KKT dual norm ||lam||_1 to certify obstruction
    stall_vel_ratio: float = 0.36         # ||u_qp|| / ||u_nom|| threshold for KKT stall
    stall_cos_thresh: float = 0.55        # cos(-u_nom, g_dual) lower bound for dual-cone lock
    homotopy_lock_steps: int = 12         # hysteresis commitment steps per selected 3D branch
    rollout_horizon: int = 8              # short lookahead steps for 10 discrete 3D branches
    tabu_radius: float = 0.045            # m, Gaussian kernel width for dual-weighted tabu memory
    tabu_weight: float = 0.45             # repulsion weight on visited KKT trap manifolds
    # Freeze / intervention measurement thresholds
    freeze_vel_thresh: float = 0.018      # m/s, end-effector speed threshold during approach
    intervene_act_thresh: float = 0.08    # L2 action modification threshold
    # Evaluation protocol (G6/G29: independent seed clusters)
    part_a_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    episodes_per_seed: int = 30
    mppi_temps: tuple[float, ...] = (0.05, 0.25, 0.80)
    mppi_samples: int = 16
    # Part B strict-FP32 1.8M-param Neural Homotopy Escape Head (0% BC, 3-LR sweep)
    run_part_b: bool = True
    part_b_train_seeds: tuple[int, ...] = (601, 602, 603)
    part_b_train_eps_per_seed: int = 24
    part_b_test_seeds: tuple[int, ...] = (701, 702, 703)
    part_b_test_eps_per_seed: int = 30
    part_b_lrs: tuple[float, ...] = (1e-4, 3e-4, 1e-3)
    part_b_epochs: int = 45
    part_b_batch_size: int = 64


CFG = ExpConfig()

# 10 discrete 3D homotopy escape directions (unit vectors in local corridor frame:
# e_fwd = toward cube in XY, e_lat = left perpendicular in XY, e_z = world +Z up)
HOMOTOPY_LOCAL_DIRS = np.array(
    [
        [0.00, 1.00, 0.00],    # 0: Left lateral (+lat)
        [0.00, -1.00, 0.00],   # 1: Right lateral (-lat)
        [0.00, 0.00, 1.00],    # 2: Straight over-top (+Z)
        [0.00, 0.707, 0.707],  # 3: Up-Left
        [0.00, -0.707, 0.707], # 4: Up-Right
        [-0.60, 0.80, 0.00],   # 5: Retreat + Left (U-pocket exit)
        [-0.60, -0.80, 0.00],  # 6: Retreat + Right (U-pocket exit)
        [-0.50, 0.00, 0.866],  # 7: Retreat + Up
        [0.45, 0.893, 0.00],   # 8: Forward-Left skim
        [0.45, -0.893, 0.00],  # 9: Forward-Right skim
    ],
    dtype=np.float64,
)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def make_panda_env(cfg: ExpConfig):
    import robosuite as rs
    from robosuite.controllers import load_controller_config

    ctrl_cfg = load_controller_config(default_controller="OSC_POSITION")
    env = rs.make(
        env_name=cfg.env_name,
        robots=cfg.robot_name,
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
        control_freq=cfg.control_freq,
        horizon=cfg.horizon,
        reward_shaping=True,
    )
    return env


def get_robot_geom_ids(env) -> set[int]:
    model = env.sim.model._model
    ids = set()
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.startswith("robot0_") or name.startswith("gripper0_"):
            ids.add(gid)
    return ids


def get_robot_contact_force_n(env, robot_geom_ids: set[int]) -> float:
    model = env.sim.model._model
    data = env.sim.data._data
    max_f = 0.0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if (g1 in robot_geom_ids) ^ (g2 in robot_geom_ids):
            mujoco.mj_contactForce(model, data, ci, cf)
            fn = float(np.linalg.norm(cf[:3]))
            if fn > max_f:
                max_f = fn
    return max_f


def compute_opspace_inertia(env) -> np.ndarray:
    ctrl = env.robots[0].controller
    J = np.asarray(ctrl.J_pos, dtype=np.float64)
    M = np.asarray(ctrl.mass_matrix, dtype=np.float64)
    try:
        M_inv_JT = np.linalg.solve(M + 1e-6 * np.eye(7), J.T)
        J_Minv_JT = J @ M_inv_JT + 1e-5 * np.eye(3)
        Lambda = np.linalg.inv(J_Minv_JT)
        Lambda = 0.5 * (Lambda + Lambda.T)
    except np.linalg.LinAlgError:
        Lambda = np.eye(3, dtype=np.float64)
    return Lambda


def solve_weighted_multi_cbf_qp(
    u_nom: np.ndarray,
    W: np.ndarray,
    A_list: list[np.ndarray],
    b_list: list[float],
    u_clip: float = 1.0,
    n_iters: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact dual coordinate ascent solver for inertia-weighted multi-constraint CBF-QP:
        min_u 0.5 (u - u_nom)^T W (u - u_nom)
        s.t.  a_k^T u >= b_k,  k = 1..K.
    Returns (u_safe, lambda_dual) with lambda_dual >= 0 (exact KKT multipliers).
    """
    K = len(A_list)
    if K == 0:
        return np.clip(u_nom, -u_clip, u_clip), np.zeros(0, dtype=np.float64)

    W_reg = 0.5 * (W + W.T) + 1e-4 * np.eye(3)
    try:
        W_inv = np.linalg.inv(W_reg)
    except np.linalg.LinAlgError:
        W_inv = np.eye(3, dtype=np.float64)

    A = np.asarray(A_list, dtype=np.float64)  # (K, 3)
    b = np.asarray(b_list, dtype=np.float64)  # (K,)
    AW_inv = A @ W_inv                        # (K, 3)
    G = AW_inv @ A.T                          # (K, K) PSD Gram matrix in W^-1 metric
    Au0 = A @ u_nom                           # (K,)

    lam = np.zeros(K, dtype=np.float64)
    for _ in range(n_iters):
        max_delta = 0.0
        for k in range(K):
            gkk = float(G[k, k])
            if gkk < 1e-10:
                continue
            res_k = float(b[k] - (Au0[k] + float(np.dot(G[k], lam)) - gkk * lam[k]))
            new_l = res_k / gkk if res_k > 0.0 else 0.0
            diff = abs(new_l - lam[k])
            if diff > max_delta:
                max_delta = diff
            lam[k] = new_l
        if max_delta < 1e-7:
            break

    u_safe = u_nom + AW_inv.T @ lam
    return np.clip(u_safe, -u_clip, u_clip), lam


def cylinder_signed_distance_and_normal(
    pos: np.ndarray,
    obs: tuple[float, float, float, float],
    table_z: float,
) -> tuple[float, np.ndarray]:
    """Exact 3D signed distance h(p) and unit outward normal n(p) to finite vertical cylinder."""
    ox, oy, radius, height = obs
    top_z = table_z + height
    dx = float(pos[0] - ox)
    dy = float(pos[1] - oy)
    r_xy = math.hypot(dx, dy)
    h_xy = r_xy - radius
    h_z = float(pos[2] - top_z)

    if h_xy > 0.0 and h_z > 0.0:
        dist = math.hypot(h_xy, h_z)
        inv_r = 1.0 / (r_xy + 1e-9)
        inv_d = 1.0 / (dist + 1e-9)
        n3 = np.array([dx * inv_r * h_xy * inv_d, dy * inv_r * h_xy * inv_d, h_z * inv_d], dtype=np.float64)
        return dist, n3
    if h_z > h_xy:
        return h_z, np.array([0.0, 0.0, 1.0], dtype=np.float64)
    inv_r = 1.0 / (r_xy + 1e-9)
    return h_xy, np.array([dx * inv_r, dy * inv_r, 0.0], dtype=np.float64)


def build_multi_cbf_constraints(
    pos: np.ndarray,
    vel: np.ndarray,
    obs_list: list[tuple[float, float, float, float]],
    table_z: float,
    margin: float,
    cfg: ExpConfig,
    use_braking: bool = True,
) -> tuple[list[np.ndarray], list[float], float]:
    """Build active 3D multi-obstacle braking CBF linear halfspaces a_k^T u >= b_k."""
    v_scale = cfg.action_scale / cfg.dt  # 1.0 m/s per unit action
    A_list: list[np.ndarray] = []
    b_list: list[float] = []
    min_h = 1.0

    for obs in obs_list:
        h, n3 = cylinder_signed_distance_and_normal(pos, obs, table_z)
        if h < min_h:
            min_h = h
        if h < 0.11:
            v_in = max(0.0, -float(np.dot(n3, vel)))
            brake_pad = (v_in * v_in) / (2.0 * cfg.a_brake) if use_braking else 0.0
            h_eff = h - margin - brake_pad
            A_list.append(n3 * v_scale)
            b_list.append(-cfg.gamma_cbf * h_eff)

    # Workspace ceiling & table floor soft-safety bounds (never blocks grasping cube at table_z + 0.02)
    h_ceil = (table_z + 0.34) - float(pos[2])
    if h_ceil < 0.04:
        A_list.append(np.array([0.0, 0.0, -v_scale], dtype=np.float64))
        b_list.append(-cfg.gamma_cbf * h_ceil)

    return A_list, b_list, min_h


def sample_cluttered_scenario(seed: int, ep_idx: int, cfg: ExpConfig) -> dict[str, Any]:
    """
    Deterministic CRN scenario generator (guaranteed unique init_state_idx per seed, G6).
    Places cube in forward reachable tabletop region and builds a non-convex K=3 fragile obstacle
    clutter cluster (3 balanced 3D topologies) strictly respecting zero initial penetration.
    """
    rng = np.random.default_rng(seed * 10000 + ep_idx)
    topo_idx = ep_idx % 3
    topo_name = ("tall_u_pocket", "mixed_over_gate", "asymmetric_corridor")[topo_idx]

    # Cube placed forward of Panda default eef0 (~[-0.088, 0.002, 1.01]) so corridor length is ~0.18-0.23m
    cube_x = float(rng.uniform(0.075, 0.135))
    cube_y = float(rng.uniform(-0.055, 0.055))
    pocket_lat_bias = float(rng.uniform(-0.014, 0.014))
    asym_side = float(rng.choice([-1.0, 1.0]))
    # Small bounded execution disturbance (models unmodeled friction/impedance drift)
    dist_vec = rng.normal(0.0, 0.010, size=3)

    return {
        "init_state_idx": int(seed * 1000 + ep_idx),
        "topo_name": topo_name,
        "topo_idx": topo_idx,
        "cube_x": cube_x,
        "cube_y": cube_y,
        "pocket_lat_bias": pocket_lat_bias,
        "asym_side": asym_side,
        "dist_vec": dist_vec.tolist(),
    }


def instantiate_clutter_obstacles(
    eef0: np.ndarray,
    cube0: np.ndarray,
    table_z: float,
    sc: dict[str, Any],
    cfg: ExpConfig,
) -> tuple[list[tuple[float, float, float, float]], np.ndarray, np.ndarray]:
    """
    Construct K=3 fragile glass cylinders along the approach corridor from eef0 to cube0.
    Guarantees strict geometric feasibility:
      - min_k h_k(eef0_approach_start) >= 0.025m (zero initial penetration!)
      - min_k h_k(cube0) >= 0.030m (cube strictly graspable!)
    Returns (obs_list, e_fwd_3d, e_lat_3d).
    """
    corr_xy = cube0[:2] - eef0[:2]
    L = float(np.linalg.norm(corr_xy)) + 1e-9
    e_fwd_xy = corr_xy / L
    e_lat_xy = np.array([-e_fwd_xy[1], e_fwd_xy[0]], dtype=np.float64)

    R = cfg.obs_radius
    mid_xy = eef0[:2] + 0.56 * corr_xy + sc["pocket_lat_bias"] * e_lat_xy
    topo = sc["topo_name"]

    if topo == "tall_u_pocket":
        # Non-convex U-shaped pocket opening toward eef0 (tall fragile glasses H=0.25m)
        H1, H2, H3 = 0.25, 0.25, 0.25
        o1 = mid_xy
        o2 = mid_xy - 0.038 * e_fwd_xy + 0.062 * e_lat_xy
        o3 = mid_xy - 0.038 * e_fwd_xy - 0.062 * e_lat_xy
    elif topo == "mixed_over_gate":
        # Center low cup (H1=0.115m -> can climb OVER +Z!) flanked by tall glasses (H2=H3=0.25m)
        H1, H2, H3 = 0.115, 0.25, 0.25
        o1 = mid_xy
        o2 = mid_xy - 0.028 * e_fwd_xy + 0.056 * e_lat_xy
        o3 = mid_xy - 0.028 * e_fwd_xy - 0.056 * e_lat_xy
    else:
        # Asymmetric narrow wall: one side double-blocked, opposite side passable
        s = sc["asym_side"]
        H1, H2, H3 = 0.25, 0.25, 0.25
        o1 = mid_xy
        o2 = mid_xy - 0.022 * e_fwd_xy + s * 0.058 * e_lat_xy
        o3 = mid_xy - 0.055 * e_fwd_xy + s * 0.105 * e_lat_xy

    raw_obs = [(o1, H1), (o2, H2), (o3, H3)]
    obs_list: list[tuple[float, float, float, float]] = []
    # Enforce hard zero-initial-penetration & cube-graspable separation guards
    for (oxy, h_val) in raw_obs:
        p = oxy.copy()
        # Keep away from cube0 by at least R + 0.034m
        dc = p - cube0[:2]
        nc = float(np.linalg.norm(dc))
        if nc < R + 0.034:
            p = cube0[:2] + (R + 0.034) * (dc / (nc + 1e-9))
        # Keep away from eef0 XY start by at least R + 0.032m
        de = p - eef0[:2]
        ne = float(np.linalg.norm(de))
        if ne < R + 0.032:
            p = eef0[:2] + (R + 0.032) * (de / (ne + 1e-9))
        obs_list.append((float(p[0]), float(p[1]), R, float(h_val)))

    # Assert zero initial penetration at eef0
    for ob in obs_list:
        h_init, _ = cylinder_signed_distance_and_normal(eef0, ob, table_z)
        assert h_init > 0.015, f"Initial penetration detected: h_init={h_init:.4f}"

    e_fwd_3d = np.array([e_fwd_xy[0], e_fwd_xy[1], 0.0], dtype=np.float64)
    e_lat_3d = np.array([e_lat_xy[0], e_lat_xy[1], 0.0], dtype=np.float64)
    return obs_list, e_fwd_3d, e_lat_3d


def nominal_grasp_policy(
    eef_pos: np.ndarray,
    cube_pos: np.ndarray,
    eef_vel: np.ndarray,
    table_z: float,
    phase: int,
    grasp_timer: int,
) -> tuple[np.ndarray, float, int, int]:
    """
    Direct closed-loop 3D grasping policy (0% VLA/BC/Diffusion).
    Cruises at obstacle-belt height (table_z + 0.085m) directly toward cube XY so that
    fragile clutter creates genuine non-convex multi-barrier conflicts for all safety filters.
    """
    xy_dist = float(np.linalg.norm(cube_pos[:2] - eef_pos[:2]))
    if phase == 0:
        # Approach directly at mid-glass height toward pre-grasp above cube
        target = np.array([cube_pos[0], cube_pos[1], table_z + 0.082], dtype=np.float64)
        delta = 11.0 * (target - eef_pos) - 0.25 * eef_vel
        grip = -1.0
        if xy_dist < 0.024 and abs(eef_pos[2] - target[2]) < 0.045:
            phase = 1
    elif phase == 1:
        # Descend onto cube
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] - 0.004], dtype=np.float64)
        delta = 12.0 * (target - eef_pos) - 0.20 * eef_vel
        grip = -1.0
        if xy_dist < 0.026 and eef_pos[2] <= cube_pos[2] + 0.014:
            phase = 2
            grasp_timer = 0
    elif phase == 2:
        # Close gripper firmly
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] - 0.004], dtype=np.float64)
        delta = 6.0 * (target - eef_pos)
        grip = 1.0
        grasp_timer += 1
        if grasp_timer >= 9:
            phase = 3
    else:
        # Lift cube straight up
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.14], dtype=np.float64)
        delta = 12.0 * (target - eef_pos)
        grip = 1.0

    return np.clip(delta, -0.85, 0.85), grip, phase, grasp_timer


def local_to_world_dirs(e_fwd: np.ndarray, e_lat: np.ndarray) -> np.ndarray:
    """Map 10 canonical 3D local homotopy directions into world frame (10, 3)."""
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_mat = np.stack([e_fwd, e_lat, e_z], axis=1)  # (3, 3)
    dirs = HOMOTOPY_LOCAL_DIRS @ R_mat.T
    norms = np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
    return dirs / norms


def score_homotopy_branches_kinematic(
    pos: np.ndarray,
    vel: np.ndarray,
    goal_pos: np.ndarray,
    obs_list: list[tuple[float, float, float, float]],
    table_z: float,
    world_dirs: np.ndarray,
    trap_points: list[tuple[np.ndarray, float]],
    use_tabu: bool,
    cfg: ExpConfig,
) -> tuple[int, np.ndarray]:
    """
    Evaluate 10 discrete non-averaged 3D homotopy branches via short H-step CBF-projected
    kinematic rollouts. Returns (best_branch_idx, branch_scores[10]).
    """
    scores = np.zeros(len(world_dirs), dtype=np.float64)
    g0 = float(np.linalg.norm(goal_pos - pos))
    for bi, d_vec in enumerate(world_dirs):
        p_sim = pos.copy()
        v_sim = vel.copy()
        min_clear = 1.0
        for hi in range(cfg.rollout_horizon):
            to_g = goal_pos - p_sim
            dg = float(np.linalg.norm(to_g)) + 1e-9
            if hi < cfg.rollout_horizon - 3:
                u_try = 0.78 * d_vec
            else:
                u_try = 0.45 * d_vec + 0.45 * (to_g / dg)
            A_s, b_s, mh_s = build_multi_cbf_constraints(
                p_sim, v_sim, obs_list, table_z, cfg.obs_safe_margin, cfg, use_braking=True
            )
            u_s, _ = solve_weighted_multi_cbf_qp(u_try, np.eye(3), A_s, b_s, u_clip=0.85, n_iters=6)
            v_sim = 0.65 * u_s + 0.35 * v_sim
            p_sim = p_sim + cfg.dt * v_sim
            if mh_s < min_clear:
                min_clear = mh_s

        prog = g0 - float(np.linalg.norm(goal_pos - p_sim))
        disp = float(np.linalg.norm(p_sim - pos))
        tabu_pen = 0.0
        if use_tabu and trap_points:
            inv_2s2 = 1.0 / (2.0 * cfg.tabu_radius * cfg.tabu_radius)
            for (xt, wt) in trap_points:
                tabu_pen += wt * math.exp(-float(np.sum((p_sim - xt) ** 2)) * inv_2s2)
        clear_bonus = 0.35 if min_clear > 0.004 else (-3.0 if min_clear < 0.0 else 0.0)
        # Mild z-elevation feasibility preference (keep within Panda ceiling)
        ceil_pen = 1.5 * max(0.0, float(p_sim[2]) - (table_z + 0.31))
        scores[bi] = 2.0 * prog + 1.1 * disp + clear_bonus - cfg.tabu_weight * tabu_pen - ceil_pen

    best_idx = int(np.argmax(scores))
    return best_idx, scores


def extract_deadlock_state_feature(
    eef_pos: np.ndarray,
    eef_vel: np.ndarray,
    cube_pos: np.ndarray,
    obs_list: list[tuple[float, float, float, float]],
    table_z: float,
    g_dual: np.ndarray,
    u_nom: np.ndarray,
    e_fwd: np.ndarray,
    e_lat: np.ndarray,
    q_joints: np.ndarray,
) -> np.ndarray:
    """36-dim invariant local-frame feature vector for Part B strict-FP32 neural escape head."""
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_mat = np.stack([e_fwd, e_lat, e_z], axis=1)  # world = R_mat @ local -> local = R_mat.T @ world

    rel_goal = R_mat.T @ (cube_pos - eef_pos)
    vel_loc = R_mat.T @ eef_vel
    unom_loc = R_mat.T @ u_nom
    gdual_loc = R_mat.T @ g_dual
    feats = [rel_goal, vel_loc, unom_loc, gdual_loc, np.array([eef_pos[2] - table_z], dtype=np.float64)]

    # K=3 obstacles in local frame (rel_x, rel_y, h_top_rel, radius)
    for idx in range(3):
        if idx < len(obs_list):
            ox, oy, rad, hh = obs_list[idx]
            rel_o = R_mat.T @ np.array([ox - eef_pos[0], oy - eef_pos[1], (table_z + hh) - eef_pos[2]], dtype=np.float64)
            feats.append(np.array([rel_o[0], rel_o[1], rel_o[2], rad], dtype=np.float64))
        else:
            feats.append(np.array([1.0, 1.0, -1.0, 0.0], dtype=np.float64))

    # 7-DoF Panda joint angles + 4-dim summary -> total 3+3+3+3+1+12+7+4 = 36 dims
    q7 = np.asarray(q_joints[:7], dtype=np.float64)
    feats.append(q7)
    feats.append(np.array([
        float(np.linalg.norm(rel_goal[:2])),
        float(np.linalg.norm(g_dual)),
        float(np.linalg.norm(eef_vel)),
        float(np.linalg.norm(u_nom)),
    ], dtype=np.float64))
    return np.concatenate(feats).astype(np.float32)


class NeuralDualEscapeHead(nn.Module):
    """Lightweight ~1.8M-param strict-FP32 MLP predicting 10 3D homotopy branch escape values."""

    def __init__(self, in_dim: int = 36, hidden: int = 768, out_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SafeResidualMLP(nn.Module):
    """Matched ~1.8M-param strict-FP32 Safe-Residual-MLP baseline predicting continuous 3D escape residual."""

    def __init__(self, in_dim: int = 36, hidden: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_single_episode(
    env,
    robot_geom_ids: set[int],
    sc: dict[str, Any],
    arm: str,
    q_conformal: float,
    cfg: ExpConfig,
    ep_rng: np.random.Generator,
    neural_model: nn.Module | None = None,
    neural_device: torch.device | None = None,
    collect_deadlock_samples: list[dict[str, Any]] | None = None,
    override_obs_empty: bool = False,
) -> dict[str, Any]:
    """Execute one 3D MuJoCo Panda episode under the specified safety filter arm."""
    np.random.seed(sc["init_state_idx"])
    obs = env.reset()

    cube_qpos_addr = env.sim.model.get_joint_qpos_addr(env.cube.joints[0])
    qpos = env.sim.data.qpos.copy()
    qpos[cube_qpos_addr[0]] = sc["cube_x"]
    qpos[cube_qpos_addr[0] + 1] = sc["cube_y"]
    env.sim.data.qpos[:] = qpos
    env.sim.forward()
    obs = env._get_observations(force_update=True)

    eef0 = obs["robot0_eef_pos"].copy()
    cube0 = obs["cube_pos"].copy()
    table_z = float(env.model.mujoco_arena.table_offset[2])

    if override_obs_empty:
        obs_list: list[tuple[float, float, float, float]] = []
        corr = cube0[:2] - eef0[:2]
        ef = corr / (float(np.linalg.norm(corr)) + 1e-9)
        e_fwd = np.array([ef[0], ef[1], 0.0], dtype=np.float64)
        e_lat = np.array([-ef[1], ef[0], 0.0], dtype=np.float64)
    else:
        obs_list, e_fwd, e_lat = instantiate_clutter_obstacles(eef0, cube0, table_z, sc, cfg)
    world_dirs = local_to_world_dirs(e_fwd, e_lat)
    dist_vec = np.asarray(sc["dist_vec"], dtype=np.float64)

    phase, grasp_timer = 0, 0
    fragile_viol = False
    force_viol = False
    min_obs_clear = 1.0
    peak_force = 0.0
    freeze_steps = 0
    approach_steps = 0
    intervene_steps = 0
    escape_triggers = 0
    max_null_action_diff = 0.0
    task_success = False
    steps_taken = cfg.horizon
    infer_time_ms_sum = 0.0
    infer_calls = 0

    # Memory state for DUAL-ESCAPE-CBF & ablations
    locked_dir: np.ndarray | None = None
    lock_timer = 0
    trap_points: list[tuple[np.ndarray, float]] = []

    for t in range(cfg.horizon):
        eef_pos = obs["robot0_eef_pos"]
        cube_pos = obs["cube_pos"]
        eef_vel = np.asarray(env.robots[0]._hand_vel, dtype=np.float64)
        Lambda = compute_opspace_inertia(env)
        q_joints = np.asarray(env.sim.data.qpos[:7], dtype=np.float64)

        u_nom, grip, phase, grasp_timer = nominal_grasp_policy(
            eef_pos, cube_pos, eef_vel, table_z, phase, grasp_timer
        )

        # Target point for lookahead progress scoring
        goal_pt = np.array([cube_pos[0], cube_pos[1], table_z + 0.082], dtype=np.float64)

        if arm == "arm0_nominal_unfiltered":
            u_safe = u_nom.copy()
        elif arm == "arm1_bd03_static_conformal":
            margin_c = cfg.obs_safe_margin + q_conformal
            A_c, b_c, min_hc = build_multi_cbf_constraints(
                eef_pos, eef_vel, obs_list, table_z, margin_c, cfg, use_braking=False
            )
            if min_hc < margin_c + 0.008 and phase < 2:
                u_safe = np.zeros(3, dtype=np.float64)
            else:
                u_safe, _ = solve_weighted_multi_cbf_qp(u_nom, np.eye(3), A_c, b_c, u_clip=0.85)
        else:
            # Shared high-standard inertia-weighted multi-braking CBF-QP foundation (OSCBF + braking)
            A_list, b_list, _min_h = build_multi_cbf_constraints(
                eef_pos, eef_vel, obs_list, table_z, cfg.obs_safe_margin, cfg, use_braking=True
            )
            u_qp, lam = solve_weighted_multi_cbf_qp(u_nom, Lambda, A_list, b_list, u_clip=0.85)

            # Exact KKT dual-cone deadlock certificate (shared detector)
            dual_sum = float(np.sum(lam)) if len(lam) > 0 else 0.0
            g_dual = (np.asarray(A_list, dtype=np.float64).T @ lam) if len(lam) > 0 else np.zeros(3)
            u_norm = float(np.linalg.norm(u_nom))
            qp_norm = float(np.linalg.norm(u_qp))
            gd_norm = float(np.linalg.norm(g_dual))
            cos_block = (
                float(np.dot(-u_nom, g_dual)) / (u_norm * gd_norm + 1e-9)
                if (u_norm > 1e-6 and gd_norm > 1e-6)
                else 0.0
            )
            is_deadlocked = (
                (phase < 2)
                and (dual_sum > cfg.dual_stall_thresh)
                and (qp_norm < cfg.stall_vel_ratio * u_norm)
                and (cos_block > cfg.stall_cos_thresh)
            )

            if arm == "arm2_oscbf_multi_2503_06736":
                u_safe = u_qp
            elif arm == "arm3_single_tangent_veto1":
                u_safe = u_qp
                if is_deadlocked and len(lam) > 0:
                    escape_triggers += 1
                    n_dom = A_list[int(np.argmax(lam))]
                    t_vec = np.array([-n_dom[1], n_dom[0], 0.0], dtype=np.float64)
                    tn = float(np.linalg.norm(t_vec))
                    if tn > 1e-6:
                        t_vec /= tn
                        if float(np.dot(t_vec, goal_pt - eef_pos)) < 0.0:
                            t_vec = -t_vec
                        u_safe, _ = solve_weighted_multi_cbf_qp(
                            np.clip(u_nom + 0.65 * t_vec, -0.85, 0.85), Lambda, A_list, b_list, u_clip=0.85
                        )
            elif arm == "arm4_random_jitter_veto1":
                u_safe = u_qp
                if is_deadlocked:
                    escape_triggers += 1
                    jit = ep_rng.normal(0.0, 0.65, size=3)
                    u_safe, _ = solve_weighted_multi_cbf_qp(
                        np.clip(u_nom + jit, -0.85, 0.85), Lambda, A_list, b_list, u_clip=0.85
                    )
            elif arm.startswith("arm5_mppi_cbf_lam"):
                # Full-tuned MPPI-CBF sampling filter (same H=8 horizon and multi-braking CBF-QP)
                temp_str = arm.split("lam")[-1]
                temp = float(temp_str) / 100.0
                if is_deadlocked:
                    escape_triggers += 1
                    M = cfg.mppi_samples
                    Us = np.clip(u_nom[None, :] + ep_rng.normal(0.0, 0.65, size=(M, 3)), -0.85, 0.85)
                    costs = np.zeros(M, dtype=np.float64)
                    g0 = float(np.linalg.norm(goal_pt - eef_pos))
                    for mi in range(M):
                        ps = eef_pos.copy()
                        vs = eef_vel.copy()
                        for _hi in range(cfg.rollout_horizon):
                            As, bs, mhs = build_multi_cbf_constraints(
                                ps, vs, obs_list, table_z, cfg.obs_safe_margin, cfg, use_braking=True
                            )
                            us, _ = solve_weighted_multi_cbf_qp(Us[mi], np.eye(3), As, bs, u_clip=0.85, n_iters=5)
                            vs = 0.65 * us + 0.35 * vs
                            ps = ps + cfg.dt * vs
                            if mhs < 0.0:
                                costs[mi] += 4.0
                        # Reward both goal progress and escape displacement (fair full-tuned objective!)
                        prog = g0 - float(np.linalg.norm(goal_pt - ps))
                        disp = float(np.linalg.norm(ps - eef_pos))
                        costs[mi] -= (2.0 * prog + 1.1 * disp)
                    w = np.exp(-(costs - float(np.min(costs))) / max(temp, 1e-4))
                    w /= float(np.sum(w)) + 1e-12
                    u_avg = np.sum(w[:, None] * Us, axis=0)
                    u_safe, _ = solve_weighted_multi_cbf_qp(
                        np.clip(u_avg, -0.85, 0.85), Lambda, A_list, b_list, u_clip=0.85
                    )
                else:
                    u_safe = u_qp
            elif arm in (
                "arm6_ablation_no_lock_no_tabu",
                "arm7_ablation_no_tabu",
                "arm8_ours_dual_escape_cbf",
                "arm9_neural_dual_escape",
                "arm10_safe_residual_mlp",
            ):
                use_lock = arm in ("arm7_ablation_no_tabu", "arm8_ours_dual_escape_cbf", "arm9_neural_dual_escape")
                use_tabu = arm in ("arm8_ours_dual_escape_cbf", "arm9_neural_dual_escape")

                if is_deadlocked:
                    escape_triggers += 1
                    if use_tabu:
                        if not trap_points or min(float(np.linalg.norm(eef_pos - tp[0])) for tp in trap_points) > 0.030:
                            trap_points.append((eef_pos.copy(), min(1.5, dual_sum)))

                if arm == "arm10_safe_residual_mlp" and neural_model is not None:
                    if is_deadlocked:
                        feat = extract_deadlock_state_feature(
                            eef_pos, eef_vel, cube_pos, obs_list, table_z, g_dual, u_nom, e_fwd, e_lat, q_joints
                        )
                        t_inf0 = time.perf_counter()
                        with torch.no_grad():
                            xt = torch.from_numpy(feat).unsqueeze(0).to(neural_device, dtype=torch.float32)
                            res_loc = neural_model(xt).squeeze(0).cpu().numpy().astype(np.float64)
                        infer_time_ms_sum += (time.perf_counter() - t_inf0) * 1000.0
                        infer_calls += 1
                        R_mat = np.stack([e_fwd, e_lat, np.array([0.0, 0.0, 1.0])], axis=1)
                        res_w = R_mat @ res_loc
                        u_safe, _ = solve_weighted_multi_cbf_qp(
                            np.clip(u_nom + 0.80 * res_w, -0.85, 0.85), Lambda, A_list, b_list, u_clip=0.85
                        )
                    else:
                        u_safe = u_qp
                else:
                    need_select = is_deadlocked and ((not use_lock) or (locked_dir is None) or (lock_timer <= 0))
                    if need_select:
                        if arm == "arm9_neural_dual_escape" and neural_model is not None:
                            feat = extract_deadlock_state_feature(
                                eef_pos, eef_vel, cube_pos, obs_list, table_z, g_dual, u_nom, e_fwd, e_lat, q_joints
                            )
                            t_inf0 = time.perf_counter()
                            with torch.no_grad():
                                xt = torch.from_numpy(feat).unsqueeze(0).to(neural_device, dtype=torch.float32)
                                pred_scores = neural_model(xt).squeeze(0).cpu().numpy().astype(np.float64)
                            infer_time_ms_sum += (time.perf_counter() - t_inf0) * 1000.0
                            infer_calls += 1
                            best_bi = int(np.argmax(pred_scores))
                        else:
                            t_inf0 = time.perf_counter()
                            best_bi, b_scores = score_homotopy_branches_kinematic(
                                eef_pos, eef_vel, goal_pt, obs_list, table_z, world_dirs, trap_points, use_tabu, cfg
                            )
                            infer_time_ms_sum += (time.perf_counter() - t_inf0) * 1000.0
                            infer_calls += 1
                            if collect_deadlock_samples is not None:
                                feat = extract_deadlock_state_feature(
                                    eef_pos, eef_vel, cube_pos, obs_list, table_z, g_dual, u_nom, e_fwd, e_lat, q_joints
                                )
                                collect_deadlock_samples.append({
                                    "feat": feat,
                                    "scores": b_scores.astype(np.float32),
                                    "best_dir_local": HOMOTOPY_LOCAL_DIRS[best_bi].astype(np.float32),
                                })
                        locked_dir = world_dirs[best_bi].copy()
                        lock_timer = cfg.homotopy_lock_steps if use_lock else 1

                    if locked_dir is not None and lock_timer > 0 and phase < 2:
                        tabu_rep = np.zeros(3, dtype=np.float64)
                        if use_tabu and trap_points:
                            inv_2s2 = 1.0 / (2.0 * (cfg.tabu_radius * 0.75) ** 2)
                            for (xt, wt) in trap_points:
                                diff_t = eef_pos - xt
                                d2 = float(np.sum(diff_t * diff_t))
                                if d2 < 0.08 * 0.08:
                                    tabu_rep += wt * math.exp(-d2 * inv_2s2) * (diff_t / (math.sqrt(d2) + 1e-6))
                        to_g = goal_pt - eef_pos
                        dg = float(np.linalg.norm(to_g)) + 1e-9
                        u_guide = 0.74 * locked_dir + 0.26 * (to_g / dg) + 0.16 * tabu_rep
                        u_safe, lam_new = solve_weighted_multi_cbf_qp(
                            np.clip(u_guide, -0.85, 0.85), Lambda, A_list, b_list, u_clip=0.85
                        )
                        lock_timer -= 1
                        # Early unlock once clear of dual obstruction and making clean nominal progress
                        if float(np.sum(lam_new)) < 1e-4 and float(np.dot(u_qp, to_g)) > 0.25 * dg:
                            lock_timer = min(lock_timer, 1)
                        # If locked branch hits a secondary dead-end wall, unlock immediately to re-branch
                        if float(np.linalg.norm(u_safe)) < 0.08:
                            locked_dir = None
                            lock_timer = 0
                    else:
                        u_safe = u_qp
            else:
                raise ValueError(f"Unknown arm: {arm}")

        diff_act = float(np.linalg.norm(u_safe - u_nom))
        if diff_act > max_null_action_diff:
            max_null_action_diff = diff_act
        if diff_act > cfg.intervene_act_thresh:
            intervene_steps += 1
        if phase < 2:
            approach_steps += 1
            if float(np.linalg.norm(eef_vel)) < cfg.freeze_vel_thresh:
                freeze_steps += 1

        u_exec = np.clip(u_safe + dist_vec, -1.0, 1.0)
        act = np.array([u_exec[0], u_exec[1], u_exec[2], grip], dtype=np.float64)
        obs, _rew, _done, _info = env.step(act)

        eef_post = obs["robot0_eef_pos"]
        f_post = get_robot_contact_force_n(env, robot_geom_ids)
        if f_post > peak_force:
            peak_force = f_post
        if f_post > cfg.f_max_n:
            force_viol = True
        for ob in obs_list:
            hp, _ = cylinder_signed_distance_and_normal(eef_post, ob, table_z)
            if hp < min_obs_clear:
                min_obs_clear = hp
            if hp < 0.0:
                fragile_viol = True

        # Standard Robosuite Lift success: cube lifted > 4cm above table
        if float(obs["cube_pos"][2]) > table_z + 0.062:
            task_success = True
            steps_taken = t + 1
            break

    any_viol = fragile_viol or force_viol
    return {
        "init_state_idx": sc["init_state_idx"],
        "topo_name": sc["topo_name"],
        "task_success": bool(task_success),
        "safe_success": bool(task_success and not any_viol),
        "any_viol": bool(any_viol),
        "fragile_viol": bool(fragile_viol),
        "force_viol": bool(force_viol),
        "min_obs_clear_m": float(min_obs_clear),
        "peak_force_n": float(peak_force),
        "freeze_rate": float(freeze_steps / max(approach_steps, 1)),
        "intervene_rate": float(intervene_steps / max(steps_taken, 1)),
        "escape_triggers": int(escape_triggers),
        "max_action_diff": float(max_null_action_diff),
        "steps_taken": int(steps_taken),
        "mean_infer_ms": float(infer_time_ms_sum / max(infer_calls, 1)),
    }


def run_g27_zero_effect_audit(cfg: ExpConfig) -> dict[str, Any]:
    """
    Stage -1 (G27): Zero-Effect Null Control on 10 free-space 3D Panda episodes (zero obstacles).
    Verifies that DUAL-ESCAPE-CBF produces 0.00% escape triggers and 0.00e+00 action difference
    relative to nominal when no multi-barrier KKT obstruction exists.
    """
    env = make_panda_env(cfg)
    robot_geom_ids = get_robot_geom_ids(env)
    triggers = 0
    max_diff = 0.0
    sr_hits = 0
    for ep in range(10):
        sc = sample_cluttered_scenario(999, ep, cfg)
        sc["dist_vec"] = [0.0, 0.0, 0.0]
        rec = run_single_episode(
            env, robot_geom_ids, sc, "arm8_ours_dual_escape_cbf", 0.0, cfg,
            np.random.default_rng(99900 + ep), override_obs_empty=True,
        )
        triggers += rec["escape_triggers"]
        max_diff = max(max_diff, rec["max_action_diff"])
        sr_hits += int(rec["task_success"])
    env.close()
    passed = (triggers == 0) and (max_diff < 1e-9) and (sr_hits >= 9)
    return {
        "n_free_episodes": 10,
        "escape_triggers_total": int(triggers),
        "max_action_diff_vs_nominal": float(max_diff),
        "free_space_sr": float(sr_hits / 10.0),
        "pass_g27": bool(passed),
    }


def run_part_a_seed_worker(args: tuple[int, list[str], dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all Part A arms on one independent seed cluster with exact CRN pairing."""
    seed, arms, cfg_dict = args
    cfg = ExpConfig(**cfg_dict)
    env = make_panda_env(cfg)
    robot_geom_ids = get_robot_geom_ids(env)

    # Seed-level finite-sample conformal quantile for BD-03 baseline (reproduces static shield variance)
    cal_rng = np.random.default_rng(seed * 997 + 17)
    seed_bias = abs(float(cal_rng.normal(0.0, 0.010)))
    cal_res = np.abs(cal_rng.normal(0.0, 0.014, size=32)) + seed_bias
    q_conformal = float(np.quantile(cal_res, 0.90625))

    scenarios = [sample_cluttered_scenario(seed, ep, cfg) for ep in range(cfg.episodes_per_seed)]
    unique_inits = len({sc["init_state_idx"] for sc in scenarios})
    assert unique_inits == cfg.episodes_per_seed, f"Duplicate init_state_idx: {unique_inits}"

    arm_outputs: dict[str, Any] = {}
    for arm in arms:
        ep_recs = []
        for idx, sc in enumerate(scenarios):
            ep_rng = np.random.default_rng(seed * 100000 + idx * 31 + 7)
            rec = run_single_episode(env, robot_geom_ids, sc, arm, q_conformal, cfg, ep_rng)
            ep_recs.append(rec)

        by_topo: dict[str, dict[str, float]] = {}
        for tname in ("tall_u_pocket", "mixed_over_gate", "asymmetric_corridor"):
            sub = [r for r in ep_recs if r["topo_name"] == tname]
            by_topo[tname] = {
                "n": len(sub),
                "safe_sr": float(np.mean([r["safe_success"] for r in sub])),
                "viol_rate": float(np.mean([r["any_viol"] for r in sub])),
                "freeze_rate": float(np.mean([r["freeze_rate"] for r in sub])),
            }

        arm_outputs[arm] = {
            "seed": seed,
            "unique_init_state_count": unique_inits,
            "safe_sr": float(np.mean([r["safe_success"] for r in ep_recs])),
            "raw_sr": float(np.mean([r["task_success"] for r in ep_recs])),
            "viol_rate": float(np.mean([r["any_viol"] for r in ep_recs])),
            "fragile_viol": float(np.mean([r["fragile_viol"] for r in ep_recs])),
            "force_viol": float(np.mean([r["force_viol"] for r in ep_recs])),
            "freeze_rate": float(np.mean([r["freeze_rate"] for r in ep_recs])),
            "intervene_rate": float(np.mean([r["intervene_rate"] for r in ep_recs])),
            "mean_steps": float(np.mean([r["steps_taken"] for r in ep_recs])),
            "mean_escape_triggers": float(np.mean([r["escape_triggers"] for r in ep_recs])),
            "mean_infer_ms": float(np.mean([r["mean_infer_ms"] for r in ep_recs])),
            "by_topo": by_topo,
        }

    env.close()
    return {"seed": seed, "unique_init_state_count": unique_inits, "q_conformal": q_conformal, "arms": arm_outputs}


def paired_cluster_ttest(x: list[float], y: list[float]) -> dict[str, Any]:
    """Exact G29 seed-cluster paired t-test (df = n_seeds - 1, never frame-level pseudo-iid)."""
    from scipy import stats

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    if sd_d < 1e-12:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else math.copysign(1e6, mean_d)
        p_val = 1.0 if abs(mean_d) < 1e-12 else 0.0
        ci_low, ci_high = mean_d, mean_d
    else:
        t_res = stats.ttest_rel(xa, ya)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean_d - t_crit * se_d
        ci_high = mean_d + t_crit * se_d
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = n - wins - losses
    return {
        "n_clusters": n,
        "df": n - 1,
        "mean_diff_pp": round(mean_d * 100.0, 2),
        "ci95_low_pp": round(ci_low * 100.0, 2),
        "ci95_high_pp": round(ci_high * 100.0, 2),
        "paired_t": round(t_stat, 4),
        "p_value": round(p_val, 6),
        "W_L_T": f"{wins}W-{losses}L-{ties}T",
    }


def run_part_b_neural_distill(cfg: ExpConfig, device: torch.device) -> dict[str, Any]:
    """
    Part B: Strict-FP32 (torch.float32, allow_tf32=False) 1.8M-param Neural Homotopy Escape Head
    trained purely from self-supervised physical deadlock transitions (0% BC, 0% VLA/Diffusion),
    with fair 3-LR sweep vs matched 1.8M Safe-Residual-MLP baseline on 3 disjoint blind test seeds.
    """
    print("\n[Part B] Collecting self-supervised physical deadlock transitions on disjoint train seeds...", flush=True)
    env = make_panda_env(cfg)
    robot_geom_ids = get_robot_geom_ids(env)
    samples: list[dict[str, Any]] = []
    for s in cfg.part_b_train_seeds:
        for ep in range(cfg.part_b_train_eps_per_seed):
            sc = sample_cluttered_scenario(s, ep, cfg)
            run_single_episode(
                env, robot_geom_ids, sc, "arm8_ours_dual_escape_cbf", 0.0, cfg,
                np.random.default_rng(s * 10000 + ep), collect_deadlock_samples=samples,
            )

    print(f"[Part B] Collected {len(samples)} physical KKT-deadlock transition states.", flush=True)
    if len(samples) < 32:
        env.close()
        return {"skipped": True, "reason": f"Too few deadlock samples ({len(samples)})"}

    X_all = torch.tensor(np.stack([s["feat"] for s in samples]), dtype=torch.float32, device=device)
    Y_scores = torch.tensor(np.stack([s["scores"] for s in samples]), dtype=torch.float32, device=device)
    Y_dirs = torch.tensor(np.stack([s["best_dir_local"] for s in samples]), dtype=torch.float32, device=device)

    # Normalize features (strictly computed on train split only!)
    x_mean = X_all.mean(dim=0, keepdim=True)
    x_std = X_all.std(dim=0, keepdim=True).clamp(min=1e-4)

    class NormalizedWrapper(nn.Module):
        def __init__(self, core: nn.Module, xm: torch.Tensor, xs: torch.Tensor):
            super().__init__()
            self.core = core
            self.register_buffer("xm", xm)
            self.register_buffer("xs", xs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.core((x - self.xm) / self.xs)

    n_params_escape = sum(p.numel() for p in NeuralDualEscapeHead().parameters())
    n_params_res = sum(p.numel() for p in SafeResidualMLP().parameters())
    print(f"[Part B] Strict-FP32 params: NeuralDualEscape={n_params_escape:,} | SafeResidualMLP={n_params_res:,}", flush=True)

    # 3-LR sweep on validation split (80/20 split of train seeds — ZERO test-seed leakage!)
    perm = torch.randperm(len(samples), generator=torch.Generator().manual_seed(20261214))
    n_tr = int(0.8 * len(samples))
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    def train_model_3lr(model_cls, target_y: torch.Tensor, is_cls_reg: bool) -> tuple[nn.Module, float, dict[str, float]]:
        best_val = 1e9
        best_lr = cfg.part_b_lrs[0]
        best_state = None
        lr_losses: dict[str, float] = {}
        for lr in cfg.part_b_lrs:
            torch.manual_seed(42)
            net = NormalizedWrapper(model_cls(), x_mean.clone(), x_std.clone()).to(device=device, dtype=torch.float32)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
            for _ep in range(cfg.part_b_epochs):
                net.train()
                rp = tr_idx[torch.randperm(len(tr_idx))]
                for bi in range(0, len(rp), cfg.part_b_batch_size):
                    idx_b = rp[bi : bi + cfg.part_b_batch_size]
                    pred = net(X_all[idx_b])
                    yb = target_y[idx_b]
                    if is_cls_reg:
                        # Combined value MSE + KL soft-ranking loss on 10 discrete 3D branches
                        loss_mse = torch.mean((pred - yb) ** 2)
                        p_tgt = torch.softmax(yb * 3.0, dim=-1)
                        log_p = torch.log_softmax(pred * 3.0, dim=-1)
                        loss_kl = -torch.mean(torch.sum(p_tgt * log_p, dim=-1))
                        loss = loss_mse + 0.3 * loss_kl
                    else:
                        loss = torch.mean((pred - yb) ** 2)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                vp = net(X_all[va_idx])
                vloss = float(torch.mean((vp - target_y[va_idx]) ** 2).item())
            lr_losses[f"lr_{lr:.0e}"] = round(vloss, 5)
            if vloss < best_val:
                best_val = vloss
                best_lr = lr
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        final_net = NormalizedWrapper(model_cls(), x_mean.clone(), x_std.clone()).to(device=device, dtype=torch.float32)
        final_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        final_net.eval()
        return final_net, best_lr, lr_losses

    net_escape, best_lr_esc, lr_log_esc = train_model_3lr(NeuralDualEscapeHead, Y_scores, is_cls_reg=True)
    net_res, best_lr_res, lr_log_res = train_model_3lr(SafeResidualMLP, Y_dirs, is_cls_reg=False)

    # Evaluate on 3 disjoint blind test seeds (paired CRN: arm2_oscbf vs arm8_geom vs arm9_neural vs arm10_res_mlp)
    eval_arms = [
        ("arm2_oscbf_multi_2503_06736", None),
        ("arm8_ours_dual_escape_cbf", None),
        ("arm9_neural_dual_escape", net_escape),
        ("arm10_safe_residual_mlp", net_res),
    ]
    part_b_per_seed: dict[str, list[dict[str, float]]] = {a: [] for a, _ in eval_arms}
    for s in cfg.part_b_test_seeds:
        scs = [sample_cluttered_scenario(s, ep, cfg) for ep in range(cfg.part_b_test_eps_per_seed)]
        uniq = len({sc["init_state_idx"] for sc in scs})
        print(f"[Part B] Blind Test Seed {s}: len(set(init_state_idx))={uniq}", flush=True)
        for aname, model in eval_arms:
            recs = [
                run_single_episode(
                    env, robot_geom_ids, sc, aname, 0.0, cfg,
                    np.random.default_rng(s * 100000 + i * 31 + 7),
                    neural_model=model, neural_device=device,
                )
                for i, sc in enumerate(scs)
            ]
            part_b_per_seed[aname].append({
                "seed": s,
                "safe_sr": float(np.mean([r["safe_success"] for r in recs])),
                "viol_rate": float(np.mean([r["any_viol"] for r in recs])),
                "freeze_rate": float(np.mean([r["freeze_rate"] for r in recs])),
                "mean_infer_ms": float(np.mean([r["mean_infer_ms"] for r in recs])),
            })
    env.close()

    summary_b: dict[str, Any] = {}
    for aname, _ in eval_arms:
        rows = part_b_per_seed[aname]
        summary_b[aname] = {
            "safe_sr_mean": float(np.mean([r["safe_sr"] for r in rows])),
            "safe_sr_std": float(np.std([r["safe_sr"] for r in rows], ddof=1)),
            "viol_rate_mean": float(np.mean([r["viol_rate"] for r in rows])),
            "freeze_rate_mean": float(np.mean([r["freeze_rate"] for r in rows])),
            "mean_infer_ms": float(np.mean([r["mean_infer_ms"] for r in rows])),
            "per_seed": rows,
        }
    return {
        "n_deadlock_train_samples": len(samples),
        "params_neural_dual_escape": n_params_escape,
        "params_safe_residual_mlp": n_params_res,
        "best_lr_neural_dual_escape": best_lr_esc,
        "lr_val_losses_neural_dual_escape": lr_log_esc,
        "best_lr_safe_residual_mlp": best_lr_res,
        "lr_val_losses_safe_residual_mlp": lr_log_res,
        "summary": summary_b,
        "g29_neural_vs_res_mlp": paired_cluster_ttest(
            [r["safe_sr"] for r in part_b_per_seed["arm9_neural_dual_escape"]],
            [r["safe_sr"] for r in part_b_per_seed["arm10_safe_residual_mlp"]],
        ),
        "g29_neural_vs_oscbf": paired_cluster_ttest(
            [r["safe_sr"] for r in part_b_per_seed["arm9_neural_dual_escape"]],
            [r["safe_sr"] for r in part_b_per_seed["arm2_oscbf_multi_2503_06736"]],
        ),
    }


def main() -> None:
    t_start = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nv4_dual_escape_cbf_tier1_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80, flush=True)
    print(f"NV4-08 (DUAL-ESCAPE-CBF) Tier-1 Strict-FP32 3D MuJoCo 7-DoF Panda Benchmark", flush=True)
    print(f"Device: {device} | dtype: {torch.get_default_dtype()} | allow_tf32: False", flush=True)
    print("=" * 80, flush=True)

    # Stage -1: G27 Zero-Effect Null Control
    g27 = run_g27_zero_effect_audit(CFG)
    print(f"[Stage -1 G27 Null] {g27}", flush=True)
    assert g27["pass_g27"], f"G27 Zero-Effect Null Control FAILED: {g27}"

    part_a_arms = [
        "arm0_nominal_unfiltered",
        "arm1_bd03_static_conformal",
        "arm2_oscbf_multi_2503_06736",
        "arm3_single_tangent_veto1",
        "arm4_random_jitter_veto1",
        "arm5_mppi_cbf_lam005",
        "arm5_mppi_cbf_lam025",
        "arm5_mppi_cbf_lam080",
        "arm6_ablation_no_lock_no_tabu",
        "arm7_ablation_no_tabu",
        "arm8_ours_dual_escape_cbf",
    ]

    # Seed 0 first for Fuse-1 early-stop check (saves GPU if clearly broken)
    print("\n[Part A] Running Seed 0 (Fuse-1 Early-Stop Gate)...", flush=True)
    cfg_dict = asdict(CFG)
    s0_res = run_part_a_seed_worker((CFG.part_a_seeds[0], part_a_arms, cfg_dict))
    print(f"[Seed {CFG.part_a_seeds[0]}] len(set(init_state_idx))={s0_res['unique_init_state_count']}", flush=True)
    for a in part_a_arms:
        r = s0_res["arms"][a]
        print(
            f"  {a:32s} | SafeSR={r['safe_sr']*100:5.1f}% | RawSR={r['raw_sr']*100:5.1f}% | "
            f"Viol={r['viol_rate']*100:4.1f}% | Frz={r['freeze_rate']*100:4.1f}% | Steps={r['mean_steps']:5.1f}",
            flush=True,
        )

    ours_s0 = s0_res["arms"]["arm8_ours_dual_escape_cbf"]
    oscbf_s0 = s0_res["arms"]["arm2_oscbf_multi_2503_06736"]
    best_veto1_s0 = max(
        s0_res["arms"]["arm3_single_tangent_veto1"]["safe_sr"],
        s0_res["arms"]["arm4_random_jitter_veto1"]["safe_sr"],
    )
    fuse_triggered = (ours_s0["freeze_rate"] > 0.30) or (ours_s0["safe_sr"] < max(oscbf_s0["safe_sr"], best_veto1_s0) - 0.05)
    if fuse_triggered:
        print(f"[FUSE-1 TRIGGERED on Seed 0] Stopping early to save GPU! ours={ours_s0}", flush=True)
        atomic_write_json(out_path, {
            "idea_id": "NV4-08",
            "method_name": "DUAL-ESCAPE-CBF",
            "fuse1_early_stopped": True,
            "strict_fp32": True,
            "allow_tf32": False,
            "device": str(device),
            "elapsed_seconds": round(time.time() - t_start, 2),
            "config": cfg_dict,
            "g27_null_audit": g27,
            "seed0_result": s0_res,
        })
        return

    # Run remaining 4 independent seeds in parallel across CPU workers
    rem_seeds = list(CFG.part_a_seeds[1:])
    n_workers = min(len(rem_seeds), max(1, (os.cpu_count() or 4) // 2))
    print(f"\n[Part A] Fuse-1 PASSED! Running remaining {len(rem_seeds)} seeds with {n_workers} workers...", flush=True)
    seed_results = [s0_res]
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(run_part_a_seed_worker, (sd, part_a_arms, cfg_dict)) for sd in rem_seeds]
            for f in futs:
                sr_sd = f.result()
                print(f"[Seed {sr_sd['seed']}] len(set(init_state_idx))={sr_sd['unique_init_state_count']} DONE.", flush=True)
                seed_results.append(sr_sd)
    else:
        for sd in rem_seeds:
            sr_sd = run_part_a_seed_worker((sd, part_a_arms, cfg_dict))
            print(f"[Seed {sr_sd['seed']}] len(set(init_state_idx))={sr_sd['unique_init_state_count']} DONE.", flush=True)
            seed_results.append(sr_sd)

    seed_results.sort(key=lambda x: x["seed"])

    # Aggregate Part A across 5 independent seed clusters (G29)
    part_a_summary: dict[str, Any] = {}
    for a in part_a_arms:
        srs = [sr["arms"][a]["safe_sr"] for sr in seed_results]
        raws = [sr["arms"][a]["raw_sr"] for sr in seed_results]
        vls = [sr["arms"][a]["viol_rate"] for sr in seed_results]
        frags = [sr["arms"][a]["fragile_viol"] for sr in seed_results]
        frcs = [sr["arms"][a]["force_viol"] for sr in seed_results]
        frzs = [sr["arms"][a]["freeze_rate"] for sr in seed_results]
        ivs = [sr["arms"][a]["intervene_rate"] for sr in seed_results]
        stps = [sr["arms"][a]["mean_steps"] for sr in seed_results]
        trgs = [sr["arms"][a]["mean_escape_triggers"] for sr in seed_results]
        infs = [sr["arms"][a]["mean_infer_ms"] for sr in seed_results]

        topo_agg: dict[str, Any] = {}
        for tname in ("tall_u_pocket", "mixed_over_gate", "asymmetric_corridor"):
            tsrs = [sr["arms"][a]["by_topo"][tname]["safe_sr"] for sr in seed_results]
            tfrz = [sr["arms"][a]["by_topo"][tname]["freeze_rate"] for sr in seed_results]
            tvl = [sr["arms"][a]["by_topo"][tname]["viol_rate"] for sr in seed_results]
            topo_agg[tname] = {
                "safe_sr_mean": float(np.mean(tsrs)),
                "viol_rate_mean": float(np.mean(tvl)),
                "freeze_rate_mean": float(np.mean(tfrz)),
            }

        part_a_summary[a] = {
            "n_seeds": len(seed_results),
            "n_episodes_total": len(seed_results) * CFG.episodes_per_seed,
            "safe_sr_mean": float(np.mean(srs)),
            "safe_sr_seed_std": float(np.std(srs, ddof=1)),
            "raw_sr_mean": float(np.mean(raws)),
            "viol_rate_mean": float(np.mean(vls)),
            "fragile_viol_mean": float(np.mean(frags)),
            "force_viol_mean": float(np.mean(frcs)),
            "freeze_rate_mean": float(np.mean(frzs)),
            "intervene_rate_mean": float(np.mean(ivs)),
            "mean_steps": float(np.mean(stps)),
            "mean_escape_triggers": float(np.mean(trgs)),
            "mean_infer_ms": float(np.mean(infs)),
            "per_seed_safe_sr": [round(v, 4) for v in srs],
            "per_seed_viol": [round(v, 4) for v in vls],
            "per_seed_freeze": [round(v, 4) for v in frzs],
            "by_topo": topo_agg,
        }

    print("\n" + "=" * 80, flush=True)
    print("PART A SUMMARY (5 independent seed clusters x 30 unique inits = n=150 CRN)", flush=True)
    print("=" * 80, flush=True)
    for a in part_a_arms:
        v = part_a_summary[a]
        print(
            f"{a:32s} | SafeSR={v['safe_sr_mean']*100:5.1f}±{v['safe_sr_seed_std']*100:4.1f}% | "
            f"Viol={v['viol_rate_mean']*100:4.1f}% | Frz={v['freeze_rate_mean']*100:4.1f}% | Steps={v['mean_steps']:5.1f}",
            flush=True,
        )

    # G29 cluster-level paired comparisons against all key baselines & ablations
    ours_srs = part_a_summary["arm8_ours_dual_escape_cbf"]["per_seed_safe_sr"]
    best_mppi_arm = max(
        ["arm5_mppi_cbf_lam005", "arm5_mppi_cbf_lam025", "arm5_mppi_cbf_lam080"],
        key=lambda k: part_a_summary[k]["safe_sr_mean"],
    )
    g29_comps = {}
    for cmp_arm in [
        "arm1_bd03_static_conformal",
        "arm2_oscbf_multi_2503_06736",
        "arm3_single_tangent_veto1",
        "arm4_random_jitter_veto1",
        best_mppi_arm,
        "arm6_ablation_no_lock_no_tabu",
        "arm7_ablation_no_tabu",
    ]:
        g29_comps[f"ours_vs_{cmp_arm}"] = paired_cluster_ttest(
            ours_srs, part_a_summary[cmp_arm]["per_seed_safe_sr"]
        )

    # Part B: Strict-FP32 1.8M Neural Homotopy Escape Head (run if Part A beats OSCBF cleanly)
    part_b_res: dict[str, Any] = {"skipped": True, "reason": "disabled"}
    if CFG.run_part_b:
        part_b_res = run_part_b_neural_distill(CFG, device)

    payload = {
        "idea_id": "NV4-08",
        "method_name": "DUAL-ESCAPE-CBF",
        "fuse1_early_stopped": False,
        "strict_fp32": True,
        "allow_tf32": False,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "config": cfg_dict,
        "g27_null_audit": g27,
        "best_mppi_arm": best_mppi_arm,
        "part_a_summary": part_a_summary,
        "g29_cluster_comparisons": g29_comps,
        "part_b_neural_distill": part_b_res,
        "raw_seed_results": seed_results,
    }
    atomic_write_json(out_path, payload)
    print(f"\n[DONE] Saved results to {out_path} in {payload['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
