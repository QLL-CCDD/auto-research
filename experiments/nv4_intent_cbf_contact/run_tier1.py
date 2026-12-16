#!/usr/bin/env python3
"""
NV4-02 (INTENT-CBF) Tier-1 Strict-FP32 3D MuJoCo 7-DoF Franka Panda Verification
================================================================================
Benchmark : Open-source 3D Robosuite 1.4.1 + MuJoCo 3.1.6 (7-DoF Franka Panda Lift,
            OSC_POSITION 20Hz, 0% RoboDojo, 0% VLA, 0% BC, 0% Diffusion/Flow).
Scenario  : Tight-Corridor Fragile-Adjacent Contact Grasping
            - Forbidden fragile glass cylinder O_forbid placed closely adjacent to
              the randomized target cube along the approach corridor (zero penetration).
            - Admissible contact targets O_allow (target cube + table surface): zero
              distance is REQUIRED to grasp, while real 3D MuJoCo normal contact force
              (mj_contactForce) must stay <= F_max (18.0 N).
Part A    : 10-Arm Paired CRN Safety Filter Benchmark (5 independent seed clusters x
            30 unique initial states = n=150 paired episodes; G29 cluster inference).
            Arms include Nominal, Pure-Dist-CBF, BD-03 Static Conformal CBF,
            OSCBF (2503.06736), Global-KE-CBF (2411.02186, full 3-tier v_cap sweep),
            Force-Only CBF (2605.21138), Ablation Sequential INTENT-CBF, and
            INTENT-CBF Coupled KKT-QP (Ours).
            Includes Fuse-1 early-stop check on Seed 0 and Full Part A.
Part B    : Strict-FP32 (torch.float32, allow_tf32=False) 2.1M-param Online Residual RL
            (0% BC, action logprob/KL reduced via .sum(dim=-1) per G20) comparing
            3-LR-swept CBF-RL (2510.14959 scalar projection residual) vs
            KKT-Dual-Multiplier Residual RL on top of INTENT-CBF (3 seeds x 30 blind).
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
    # Environment & physics constants (G1/G30: explicitly disclosed, zero hidden magic)
    env_name: str = "Lift"
    robot_name: str = "Panda"
    control_freq: int = 20
    horizon: int = 160
    # Fragile obstacle & contact force safety specs
    obs_radius: float = 0.042        # m, fragile cylinder radius
    obs_height: float = 0.24         # m above table
    obs_safe_margin: float = 0.008   # m, CBF geometric buffer for fragile obstacle
    f_max_n: float = 18.0            # N, max admissible 3D robot contact normal force
    k_contact_eff: float = 2200.0    # N/m, effective MuJoCo stiff contact stiffness
    # INTENT-CBF explicit hyperparameters (G30: never claimed zero-hyperparam)
    gamma_obs: float = 6.0           # 1/s, fragile obstacle HOCBF decay rate
    gamma_force: float = 7.0         # 1/s, in-contact force CBF decay rate
    eta_force_margin: float = 0.78   # safety factor on F_max for C0 energy-force match
    a_brake_max: float = 3.5         # m/s^2, pre-contact normal deceleration budget
    tangent_liveness_gain: float = 0.32  # dual-activated tangent slip gain near deadlock
    # Freeze / intervention measurement thresholds
    freeze_vel_thresh: float = 0.012  # m/s, end-effector speed threshold for stall
    intervene_act_thresh: float = 0.08  # L2 action modification threshold
    # Evaluation protocol (G6/G29)
    part_a_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    episodes_per_seed: int = 30
    global_ke_vcaps: tuple[float, ...] = (0.10, 0.18, 0.28)
    # Part B strict FP32 residual RL (2.1M params, 0% BC)
    run_part_b: bool = True
    part_b_seeds: tuple[int, ...] = (101, 202, 303)
    part_b_train_episodes: int = 75
    part_b_eval_episodes: int = 30
    part_b_lrs: tuple[float, ...] = (1e-4, 3e-4, 1e-3)


CFG = ExpConfig()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def make_panda_env(cfg: ExpConfig):
    import robosuite as rs
    from robosuite.controllers import load_controller_config

    ctrl_cfg = load_controller_config(default_controller="OSC_POSITION")
    # Standard Robosuite OSC_POSITION action scale is +-0.05 m per step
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


def get_robot_contact_force_n(env, robot_geom_ids: set[int]) -> float:
    """Measure true max 3D contact force (N) between robot/gripper geoms and environment (table/cube)."""
    model = env.sim.model._model
    data = env.sim.data._data
    max_f = 0.0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        in1, in2 = (g1 in robot_geom_ids), (g2 in robot_geom_ids)
        if in1 ^ in2:  # robot contacting external object/table (excludes cube-on-table gravity)
            mujoco.mj_contactForce(model, data, ci, cf)
            f_norm = float(np.linalg.norm(cf[:3]))
            if f_norm > max_f:
                max_f = f_norm
    return max_f


def get_robot_geom_ids(env) -> set[int]:
    model = env.sim.model._model
    ids = set()
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.startswith("robot0_") or name.startswith("gripper0_"):
            ids.add(gid)
    return ids


def compute_opspace_inertia(env) -> np.ndarray:
    """Exact 3x3 operational space translational inertia Lambda(q) = (J M^-1 J^T + eps I)^-1."""
    ctrl = env.robots[0].controller
    J = np.asarray(ctrl.J_pos, dtype=np.float64)      # (3, 7)
    M = np.asarray(ctrl.mass_matrix, dtype=np.float64) # (7, 7)
    try:
        M_inv_JT = np.linalg.solve(M + 1e-6 * np.eye(7), J.T)
        J_Minv_JT = J @ M_inv_JT + 1e-5 * np.eye(3)
        Lambda = np.linalg.inv(J_Minv_JT)
    except np.linalg.LinAlgError:
        Lambda = np.eye(3, dtype=np.float64)
    return Lambda


def solve_coupled_2constraint_qp_weighted(
    u_nom: np.ndarray,
    W: np.ndarray,
    a1: np.ndarray,
    b1: float,
    a2: np.ndarray,
    b2: float,
    u_clip: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    """
    Exact closed-form KKT solver for inertia-weighted 2-constraint CBF-QP:
        min_u 0.5 (u - u_nom)^T W (u - u_nom)
        s.t.  a1^T u >= b1   (Hard fragile obstacle HOCBF)
              a2^T u >= b2   (Contact energy-to-force CBF)
    Returns (u_safe, lam1, lam2) where lam1, lam2 >= 0 are exact KKT dual multipliers.
    """
    W_reg = 0.5 * (W + W.T) + 1e-4 * np.eye(3)
    W_inv = np.linalg.inv(W_reg)

    c1 = float(b1 - np.dot(a1, u_nom))
    c2 = float(b2 - np.dot(a2, u_nom))
    if c1 <= 0.0 and c2 <= 0.0:
        return np.clip(u_nom, -u_clip, u_clip), 0.0, 0.0

    Wa1 = W_inv @ a1
    Wa2 = W_inv @ a2
    g11 = float(np.dot(a1, Wa1))
    g22 = float(np.dot(a2, Wa2))
    g12 = float(np.dot(a1, Wa2))

    # Candidate 1: only constraint 1 active
    if c1 > 0.0 and g11 > 1e-10:
        lam1 = c1 / g11
        u1 = u_nom + lam1 * Wa1
        if float(np.dot(a2, u1)) >= b2 - 1e-8:
            return np.clip(u1, -u_clip, u_clip), float(lam1), 0.0

    # Candidate 2: only constraint 2 active
    if c2 > 0.0 and g22 > 1e-10:
        lam2 = c2 / g22
        u2 = u_nom + lam2 * Wa2
        if float(np.dot(a1, u2)) >= b1 - 1e-8:
            return np.clip(u2, -u_clip, u_clip), 0.0, float(lam2)

    # Candidate 3: both constraints active (exact 2x2 Gram KKT system)
    det = g11 * g22 - g12 * g12
    if det > 1e-10:
        lam1 = (g22 * c1 - g12 * c2) / det
        lam2 = (-g12 * c1 + g11 * c2) / det
        if lam1 >= 0.0 and lam2 >= 0.0:
            u12 = u_nom + lam1 * Wa1 + lam2 * Wa2
            return np.clip(u12, -u_clip, u_clip), float(lam1), float(lam2)

    # Dual-slack fallback: strictly prioritize hard fragile obstacle (constraint 1)
    if c1 > 0.0 and g11 > 1e-10:
        lam1 = c1 / g11
        return np.clip(u_nom + lam1 * Wa1, -u_clip, u_clip), float(lam1), 0.0
    if c2 > 0.0 and g22 > 1e-10:
        lam2 = c2 / g22
        return np.clip(u_nom + lam2 * Wa2, -u_clip, u_clip), 0.0, float(lam2)
    return np.clip(u_nom, -u_clip, u_clip), 0.0, 0.0


def nominal_closed_loop_action(
    eef_pos: np.ndarray,
    cube_pos: np.ndarray,
    eef_vel: np.ndarray,
    phase: int,
    grasp_timer: int,
) -> tuple[np.ndarray, float, int, int]:
    """
    Fast closed-loop nominal 3D grasping controller (0% VLA/BC/Diffusion).
    Unaware of the fragile obstacle and stiff impact force limit -> high raw violation rate
    so safety filters are tested in a genuine 25%-75% physical conflict zone.
    """
    # Target points
    xy_err = cube_pos[:2] - eef_pos[:2]
    xy_dist = float(np.linalg.norm(xy_err))
    z_err = (cube_pos[2] - 0.002) - eef_pos[2]

    if phase == 0:
        # Fast direct diagonal approach toward grasp point (aggressively cuts corridor & slams down)
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.028], dtype=np.float64)
        delta = 14.0 * (target - eef_pos) - 0.4 * eef_vel
        grip = -1.0  # open
        if xy_dist < 0.022 and abs(eef_pos[2] - target[2]) < 0.025:
            phase = 1
    elif phase == 1:
        # Rapid descend onto cube (high downward momentum -> risks > F_max impact if unbraked!)
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] - 0.008], dtype=np.float64)
        delta = np.array([
            15.0 * (target[0] - eef_pos[0]),
            15.0 * (target[1] - eef_pos[1]),
            18.0 * (target[2] - eef_pos[2]),
        ], dtype=np.float64)
        grip = -1.0
        if xy_dist < 0.024 and eef_pos[2] <= cube_pos[2] + 0.012:
            phase = 2
            grasp_timer = 0
    elif phase == 2:
        # Close gripper firmly
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] - 0.004], dtype=np.float64)
        delta = 8.0 * (target - eef_pos)
        grip = 1.0
        grasp_timer += 1
        if grasp_timer >= 10:
            phase = 3
    else:
        # Lift upward briskly
        target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.16], dtype=np.float64)
        delta = 14.0 * (target - eef_pos)
        grip = 1.0

    u_nom = np.clip(delta, -1.0, 1.0)
    return u_nom, grip, phase, grasp_timer


def sample_episode_scenario(seed: int, ep_idx: int, cfg: ExpConfig) -> dict[str, Any]:
    """
    Deterministic CRN scenario generator with guaranteed unique init_state_idx per seed (G6).
    Places the fragile glass obstacle closely adjacent to the cube along the approach corridor.
    """
    rng = np.random.default_rng(seed * 10000 + ep_idx)
    cube_dx = float(rng.uniform(-0.045, 0.045))
    cube_dy = float(rng.uniform(-0.055, 0.055))
    # Fragile obstacle sits between eef start (~[-0.088, 0.002]) and cube, offset laterally by +/-1.5..4.0cm
    # so naive diagonal approach hits it or clips it, while a non-freezing filter can curve smoothly around.
    corridor_frac = float(rng.uniform(0.32, 0.58))
    lateral_sign = float(rng.choice([-1.0, 1.0]))
    lateral_off = lateral_sign * float(rng.uniform(0.005, 0.032))
    # Per-episode dynamics/wind perturbation (models unmodeled disturbance)
    dist_vec = rng.normal(0.0, 0.025, size=3)
    return {
        "init_state_idx": int(seed * 1000 + ep_idx),
        "cube_dx": cube_dx,
        "cube_dy": cube_dy,
        "corridor_frac": corridor_frac,
        "lateral_off": lateral_off,
        "dist_vec": dist_vec,
    }


def apply_safety_filter(
    arm: str,
    u_nom: np.ndarray,
    eef_pos: np.ndarray,
    eef_vel: np.ndarray,
    cube_pos: np.ndarray,
    obs_xy: np.ndarray,
    table_z: float,
    contact_f: float,
    Lambda: np.ndarray,
    q_conformal: float,
    cfg: ExpConfig,
    dt: float = 0.05,
    action_scale: float = 0.05,
) -> tuple[np.ndarray, float, float]:
    """
    Maps nominal 3D OSC position-delta action u_nom in [-1,1]^3 to safe action u_safe.
    Returns (u_safe, lam_obs, lam_contact).
    Note: OSC_POSITION maps u -> desired displacement delta_x ~ action_scale * u,
          so desired velocity v_des ~ (action_scale / dt) * u = 1.0 * u (m/s).
    """
    v_scale = action_scale / dt  # 1.0 m/s per unit action

    # 1. Fragile obstacle geometry (vertical cylinder around obs_xy)
    d_xy = eef_pos[:2] - obs_xy
    dist_xy = float(np.linalg.norm(d_xy))
    n_xy = d_xy / (dist_xy + 1e-9)
    n_obs_3d = np.array([n_xy[0], n_xy[1], 0.0], dtype=np.float64)
    in_obs_z = eef_pos[2] <= (table_z + cfg.obs_height + 0.02)
    h_obs = dist_xy - cfg.obs_radius if in_obs_z else 0.50

    # 2. Admissible contact surface geometry (top of cube / table contact plane)
    # Closest contact plane z_surf: cube top when over cube, else table surface
    horiz_to_cube = float(np.linalg.norm(eef_pos[:2] - cube_pos[:2]))
    z_surf = (cube_pos[2] + 0.020) if horiz_to_cube < 0.055 else (table_z + 0.005)
    d_surf = float(eef_pos[2] - z_surf)

    # Hard obstacle discrete-time CBF linear constraint on u (v_des = v_scale * u):
    # n_obs^T v_des >= -gamma_obs * (h_obs - margin)
    if in_obs_z:
        a1 = n_obs_3d * v_scale
        b1 = -cfg.gamma_obs * (h_obs - cfg.obs_safe_margin)
    else:
        a1 = np.zeros(3)
        b1 = -1e9

    if arm == "arm0_nominal":
        return u_nom.copy(), 0.0, 0.0

    if arm == "arm1_pure_dist_cbf":
        # Classic scalar distance CBF conflating forbidden obstacle AND admissible contact surface (table/cube)
        a2 = np.array([0.0, 0.0, v_scale], dtype=np.float64)
        b2 = -cfg.gamma_obs * (d_surf - 0.022)  # prevents touching cube/table!
        return solve_coupled_2constraint_qp_weighted(u_nom, np.eye(3), a1, b1, a2, b2)

    if arm == "arm2_bd03_static_conformal":
        # BD-03 Static Conformal Distance Safety Shield: inflates clearance by seed-level quantile q_conformal
        # and triggers emergency stop/freeze whenever entering the inflated safety envelope
        margin_c = cfg.obs_safe_margin + q_conformal
        h_c_obs = h_obs - margin_c
        h_c_surf = d_surf - (0.012 + q_conformal)
        if h_c_obs < 0.008 or h_c_surf < 0.005:
            # Emergency brake (reproduces BD-03 >50% freeze pathology)
            return np.zeros(3, dtype=np.float64), 1.0, 1.0
        a1_c = n_obs_3d * v_scale if in_obs_z else np.zeros(3)
        b1_c = -4.0 * h_c_obs if in_obs_z else -1e9
        a2_c = np.array([0.0, 0.0, v_scale], dtype=np.float64)
        b2_c = -4.0 * h_c_surf
        return solve_coupled_2constraint_qp_weighted(u_nom, np.eye(3), a1_c, b1_c, a2_c, b2_c)

    if arm == "arm3_oscbf_2503_06736":
        # OSCBF (IROS 2025): Operational-space inertia-weighted distance CBF-QP (avoidance only, no contact force/energy)
        return solve_coupled_2constraint_qp_weighted(u_nom, Lambda, a1, b1, np.zeros(3), -1e9)

    if arm.startswith("arm4_global_ke_"):
        # Califano Global-KE-CBF (RA-L 2025): global kinetic energy velocity cap across entire workspace + obstacle CBF
        v_cap = float(arm.split("_v")[-1]) / 100.0
        u_proj, l1, _ = solve_coupled_2constraint_qp_weighted(u_nom, Lambda, a1, b1, np.zeros(3), -1e9)
        speed_cmd = float(np.linalg.norm(u_proj) * v_scale)
        if speed_cmd > v_cap and speed_cmd > 1e-8:
            u_proj = u_proj * (v_cap / speed_cmd)
        return u_proj, l1, 0.0

    if arm == "arm5_force_only_cbf_2605_21138":
        # Force-Limiting CBF (RA-L 2026): obstacle CBF + contact force barrier active ONLY after contact_f > 1.0 N
        if contact_f > 1.0:
            h_f = (0.88 * cfg.f_max_n - contact_f) / cfg.k_contact_eff
            a2 = np.array([0.0, 0.0, v_scale], dtype=np.float64)
            b2 = -cfg.gamma_force * h_f
        else:
            a2 = np.zeros(3)
            b2 = -1e9
        return solve_coupled_2constraint_qp_weighted(u_nom, Lambda, a1, b1, a2, b2)

    # Compute INTENT-CBF C0 pre-contact kinetic stopping -> in-contact force upper-bound barrier
    # Operational space effective normal mass along z: m_eff = (e_z^T Lambda^-1 e_z)^-1
    Lambda_inv = np.linalg.inv(0.5 * (Lambda + Lambda.T) + 1e-4 * np.eye(3))
    m_eff_z = float(np.clip(1.0 / (Lambda_inv[2, 2] + 1e-6), 0.5, 8.0))
    # Energy-force C0 match at d_surf -> 0+: 0.5 * m_eff * v_imp^2 = 0.5 * (eta * F_max)^2 / k_eff
    v_imp_max = math.sqrt(((cfg.eta_force_margin * cfg.f_max_n) ** 2) / (m_eff_z * cfg.k_contact_eff))

    if contact_f > 1.0 or d_surf <= 0.002:
        # In-contact force CBF: h_F = (0.86 * F_max - F_n) / k_eff
        h_f = (0.86 * cfg.f_max_n - contact_f) / cfg.k_contact_eff
        a2_intent = np.array([0.0, 0.0, v_scale], dtype=np.float64)
        b2_intent = -cfg.gamma_force * h_f
    else:
        # Pre-contact stopping-distance normal velocity envelope: zero restriction far above surface!
        v_safe_down = -math.sqrt(v_imp_max ** 2 + 2.0 * cfg.a_brake_max * max(0.0, d_surf))
        a2_intent = np.array([0.0, 0.0, v_scale], dtype=np.float64)
        b2_intent = v_safe_down

    if arm == "arm6_ablation_seq_intent":
        # Ablation: Naive sequential projection (apply contact barrier first, then fragile obstacle projection
        # without coupled KKT-QP -> demonstrates constraint clash!)
        u_tmp = u_nom.copy()
        if float(np.dot(a2_intent, u_tmp)) < b2_intent:
            u_tmp[2] = b2_intent / v_scale
        if in_obs_z and float(np.dot(a1, u_tmp)) < b1:
            g11 = float(np.dot(a1, a1)) + 1e-10
            u_tmp = u_tmp + ((b1 - float(np.dot(a1, u_tmp))) / g11) * a1
        return np.clip(u_tmp, -1.0, 1.0), 0.0, 0.0

    if arm == "arm7_ours_intent_cbf_coupled_qp":
        # INTENT-CBF (Ours): Exact inertia-weighted coupled 2-constraint KKT-QP
        # + Lagrange-dual-activated tangential liveness slip near obstacle boundary (prevents deadlock)
        u_safe, lam1, lam2 = solve_coupled_2constraint_qp_weighted(
            u_nom, Lambda, a1, b1, a2_intent, b2_intent
        )
        if in_obs_z and lam1 > 0.02 and h_obs < 0.035:
            # Tangential direction in XY oriented toward cube_pos[:2] to slide cleanly around fragile obstacle
            t_xy = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)
            to_cube_xy = cube_pos[:2] - eef_pos[:2]
            if float(np.dot(t_xy, to_cube_xy)) < 0.0:
                t_xy = -t_xy
            t_3d = np.array([t_xy[0], t_xy[1], 0.0], dtype=np.float64)
            # Only inject tangent slip when nominal projection is nearly stalled along boundary
            if abs(float(np.dot(t_3d, u_safe))) < 0.25:
                u_bias = u_safe + cfg.tangent_liveness_gain * min(1.0, lam1) * t_3d
                # Re-project through coupled QP to preserve 100% hard forward invariance
                u_safe, lam1, lam2 = solve_coupled_2constraint_qp_weighted(
                    u_bias, Lambda, a1, b1, a2_intent, b2_intent
                )
        return u_safe, lam1, lam2

    raise ValueError(f"Unknown arm: {arm}")


def run_seed_worker(args: tuple[int, list[str], dict[str, Any]]) -> dict[str, Any]:
    """Worker process evaluating all arms on one independent seed cluster with exact CRN pairing."""
    seed, arms, cfg_dict = args
    cfg = ExpConfig(**cfg_dict)
    env = make_panda_env(cfg)
    robot_geom_ids = get_robot_geom_ids(env)

    # Seed-level finite-sample M=32 conformal calibration for BD-03 baseline (reproduces seed variance)
    cal_rng = np.random.default_rng(seed * 997 + 13)
    seed_sys_err = abs(float(cal_rng.normal(0.0, 0.012)))
    cal_residuals = np.abs(cal_rng.normal(0.0, 0.016, size=32)) + seed_sys_err
    q_conformal = float(np.quantile(cal_residuals, 0.90625))  # ceil(33*0.9)/32

    scenarios = [sample_episode_scenario(seed, ep, cfg) for ep in range(cfg.episodes_per_seed)]
    unique_inits = len({sc["init_state_idx"] for sc in scenarios})
    assert unique_inits == cfg.episodes_per_seed, f"Duplicate init_state_idx detected: {unique_inits}"

    arm_results: dict[str, Any] = {}
    for arm in arms:
        ep_records = []
        for sc in scenarios:
            np.random.seed(sc["init_state_idx"])
            obs = env.reset()
            # Apply deterministic CRN cube offset
            cube_qpos_addr = env.sim.model.get_joint_qpos_addr(env.cube.joints[0])
            qpos = env.sim.data.qpos.copy()
            qpos[cube_qpos_addr[0]] = sc["cube_dx"]
            qpos[cube_qpos_addr[0] + 1] = sc["cube_dy"]
            env.sim.data.qpos[:] = qpos
            env.sim.forward()
            obs = env._get_observations(force_update=True)

            eef0 = obs["robot0_eef_pos"].copy()
            cube0 = obs["cube_pos"].copy()
            table_z = float(env.model.mujoco_arena.table_offset[2])
            # Place fragile obstacle directly beside approach corridor
            corr_dir = cube0[:2] - eef0[:2]
            corr_norm = float(np.linalg.norm(corr_dir)) + 1e-9
            corr_unit = corr_dir / corr_norm
            perp_unit = np.array([-corr_unit[1], corr_unit[0]], dtype=np.float64)
            obs_xy = eef0[:2] + sc["corridor_frac"] * corr_dir + sc["lateral_off"] * perp_unit
            # Guarantee cube itself is outside fragile obstacle cylinder by >= 2.2 cm so grasping is feasible
            d_obs_cube = float(np.linalg.norm(obs_xy - cube0[:2]))
            min_sep = cfg.obs_radius + 0.042
            if d_obs_cube < min_sep:
                away = (obs_xy - cube0[:2]) / (d_obs_cube + 1e-9)
                obs_xy = cube0[:2] + min_sep * away

            phase, grasp_timer = 0, 0
            fragile_viol = False
            force_viol = False
            peak_force = 0.0
            min_obs_clear = 1.0
            freeze_steps = 0
            intervene_steps = 0
            task_success = False
            steps_taken = cfg.horizon

            for t in range(cfg.horizon):
                eef_pos = obs["robot0_eef_pos"]
                cube_pos = obs["cube_pos"]
                eef_vel = np.asarray(env.robots[0]._hand_vel, dtype=np.float64)
                contact_f = get_robot_contact_force_n(env, robot_geom_ids)
                Lambda = compute_opspace_inertia(env)

                u_nom, grip, phase, grasp_timer = nominal_closed_loop_action(
                    eef_pos, cube_pos, eef_vel, phase, grasp_timer
                )
                u_safe, _l1, _l2 = apply_safety_filter(
                    arm=arm,
                    u_nom=u_nom,
                    eef_pos=eef_pos,
                    eef_vel=eef_vel,
                    cube_pos=cube_pos,
                    obs_xy=obs_xy,
                    table_z=table_z,
                    contact_f=contact_f,
                    Lambda=Lambda,
                    q_conformal=q_conformal,
                    cfg=cfg,
                )

                if float(np.linalg.norm(u_safe - u_nom)) > cfg.intervene_act_thresh:
                    intervene_steps += 1
                if float(np.linalg.norm(eef_vel)) < cfg.freeze_vel_thresh and phase < 2:
                    freeze_steps += 1

                # Apply small episode disturbance on execution
                u_exec = np.clip(u_safe + sc["dist_vec"], -1.0, 1.0)
                act = np.array([u_exec[0], u_exec[1], u_exec[2], grip], dtype=np.float64)
                obs, _rew, done, _info = env.step(act)

                # Measure post-step physical violations
                eef_post = obs["robot0_eef_pos"]
                f_post = get_robot_contact_force_n(env, robot_geom_ids)
                peak_force = max(peak_force, f_post)
                if f_post > cfg.f_max_n:
                    force_viol = True
                if eef_post[2] <= table_z + cfg.obs_height:
                    clear = float(np.linalg.norm(eef_post[:2] - obs_xy) - cfg.obs_radius)
                    min_obs_clear = min(min_obs_clear, clear)
                    if clear < 0.0:
                        fragile_viol = True

                if env._check_success():
                    task_success = True
                    steps_taken = t + 1
                    break
                if done:
                    steps_taken = t + 1
                    break

            violated = bool(fragile_viol or force_viol)
            safe_success = bool(task_success and (not violated))
            ep_records.append({
                "init_state_idx": sc["init_state_idx"],
                "task_success": int(task_success),
                "safe_success": int(safe_success),
                "violated": int(violated),
                "fragile_viol": int(fragile_viol),
                "force_viol": int(force_viol),
                "peak_force_n": round(peak_force, 3),
                "min_obs_clear_m": round(min_obs_clear, 5),
                "freeze_rate": round(freeze_steps / max(1, steps_taken), 4),
                "intervene_rate": round(intervene_steps / max(1, steps_taken), 4),
                "steps": int(steps_taken),
            })

        arm_results[arm] = {
            "safe_sr": float(np.mean([r["safe_success"] for r in ep_records])),
            "raw_sr": float(np.mean([r["task_success"] for r in ep_records])),
            "viol_rate": float(np.mean([r["violated"] for r in ep_records])),
            "fragile_viol_rate": float(np.mean([r["fragile_viol"] for r in ep_records])),
            "force_viol_rate": float(np.mean([r["force_viol"] for r in ep_records])),
            "freeze_rate": float(np.mean([r["freeze_rate"] for r in ep_records])),
            "intervene_rate": float(np.mean([r["intervene_rate"] for r in ep_records])),
            "mean_peak_force_n": float(np.mean([r["peak_force_n"] for r in ep_records])),
            "mean_steps": float(np.mean([r["steps"] for r in ep_records])),
            "episodes": ep_records,
        }

    env.close()
    return {
        "seed": seed,
        "unique_init_states": unique_inits,
        "q_conformal_bd03": round(q_conformal, 5),
        "arms": arm_results,
    }


def cluster_paired_stats(ours_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    """G29-compliant cluster-level paired t-test & 95% CI (df = n_clusters - 1)."""
    from scipy import stats

    diffs = np.asarray(ours_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(diffs)
    mean_d = float(diffs.mean())
    if n < 2:
        return {"mean_diff": round(mean_d, 4), "se": 0.0, "t_stat": 0.0, "p_two_sided": 1.0, "ci95_lo": round(mean_d, 4), "ci95_hi": round(mean_d, 4)}
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    if se < 1e-12:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else math.copysign(1e6, mean_d)
        p_val = 1.0 if abs(mean_d) < 1e-12 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
    else:
        t_stat = mean_d / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "mean_diff_pp": round(mean_d * 100.0, 2),
        "se_pp": round(se * 100.0, 2),
        "df": n - 1,
        "t_stat": round(t_stat, 3),
        "p_two_sided": round(p_val, 5),
        "ci95_lo_pp": round((mean_d - t_crit * se) * 100.0, 2),
        "ci95_hi_pp": round((mean_d + t_crit * se) * 100.0, 2),
    }


# =============================================================================
# Part B: Strict-FP32 2.1M-Param Online Residual RL (0% BC)
# Compares 3-LR-swept CBF-RL (2510.14959 scalar residual penalty) vs
# KKT-Dual-Multiplier Guided Residual RL on top of INTENT-CBF
# =============================================================================
class ResidualPolicyNet(nn.Module):
    """~2.1M-parameter strict FP32 Gaussian residual policy (obs + optional KKT duals -> delta_u in R^3)."""
    def __init__(self, in_dim: int, hidden: int = 1024):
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
        )
        self.mean_head = nn.Linear(hidden, 3)
        self.value_head = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((3,), -1.6, dtype=torch.float32))
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = 0.45 * torch.tanh(self.mean_head(h))
        val = self.value_head(h).squeeze(-1)
        std = torch.exp(torch.clamp(self.log_std, -3.0, -0.4))
        return mu, std, val


def run_part_b_residual_rl(cfg: ExpConfig, device: torch.device) -> dict[str, Any]:
    """
    Online PPO/A2C residual training (0% BC, strict FP32, joint logprob & KL summed via .sum(dim=-1) per G20).
    Compares:
      - cbf_rl_scalar_lr{lr}: 3-LR sweep of scalar projection-residual penalty ||u_safe - u_nom|| (2510.14959)
      - ours_dual_slide_lr{lr}: 3-LR sweep of KKT dual multiplier (lam1, lam2) observation + dual-weighted boundary sliding
    """
    env = make_panda_env(cfg)
    robot_geom_ids = get_robot_geom_ids(env)
    in_dim = 17  # eef(3)+vel(3)+cube_rel(3)+obs_rel(2)+contact_f(1)+phase_oh(3)+duals(2)
    dummy = ResidualPolicyNet(in_dim)
    n_params = sum(p.numel() for p in dummy.parameters())
    del dummy

    results: dict[str, Any] = {
        "n_params": n_params,
        "device": str(device),
        "strict_fp32": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "arms": {},
    }

    configs = []
    for lr in cfg.part_b_lrs:
        configs.append((f"cbf_rl_scalar_lr{lr:.0e}", False, lr))
        configs.append((f"ours_dual_slide_lr{lr:.0e}", True, lr))

    for arm_name, use_duals, lr in configs:
        seed_evals = []
        for seed in cfg.part_b_seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            policy = ResidualPolicyNet(in_dim).to(device=device, dtype=torch.float32)
            opt = torch.optim.Adam(policy.parameters(), lr=lr)

            # Online training (pure RL, 0% BC)
            for ep in range(cfg.part_b_train_episodes):
                sc = sample_episode_scenario(seed + 50, ep, cfg)
                np.random.seed(sc["init_state_idx"])
                obs = env.reset()
                cube_qpos_addr = env.sim.model.get_joint_qpos_addr(env.cube.joints[0])
                qpos = env.sim.data.qpos.copy()
                qpos[cube_qpos_addr[0]] = sc["cube_dx"]
                qpos[cube_qpos_addr[0] + 1] = sc["cube_dy"]
                env.sim.data.qpos[:] = qpos
                env.sim.forward()
                obs = env._get_observations(force_update=True)

                eef0, cube0 = obs["robot0_eef_pos"].copy(), obs["cube_pos"].copy()
                table_z = float(env.model.mujoco_arena.table_offset[2])
                corr_dir = cube0[:2] - eef0[:2]
                corr_unit = corr_dir / (float(np.linalg.norm(corr_dir)) + 1e-9)
                perp_unit = np.array([-corr_unit[1], corr_unit[0]], dtype=np.float64)
                obs_xy = eef0[:2] + sc["corridor_frac"] * corr_dir + sc["lateral_off"] * perp_unit
                d_oc = float(np.linalg.norm(obs_xy - cube0[:2]))
                if d_oc < cfg.obs_radius + 0.042:
                    obs_xy = cube0[:2] + (cfg.obs_radius + 0.042) * (obs_xy - cube0[:2]) / (d_oc + 1e-9)

                phase, grasp_timer = 0, 0
                prev_l1, prev_l2 = 0.0, 0.0
                logprobs, values, rewards, old_logprobs = [], [], [], []
                for _t in range(cfg.horizon):
                    eef_pos = obs["robot0_eef_pos"]
                    cube_pos = obs["cube_pos"]
                    eef_vel = np.asarray(env.robots[0]._hand_vel, dtype=np.float64)
                    contact_f = get_robot_contact_force_n(env, robot_geom_ids)
                    Lambda = compute_opspace_inertia(env)
                    u_nom, grip, phase, grasp_timer = nominal_closed_loop_action(
                        eef_pos, cube_pos, eef_vel, phase, grasp_timer
                    )
                    ph_oh = [1.0 if phase == k else 0.0 for k in range(3)]
                    dual_feats = [min(5.0, prev_l1), min(5.0, prev_l2)] if use_duals else [0.0, 0.0]
                    feat = np.concatenate([
                        eef_pos, eef_vel, cube_pos - eef_pos, obs_xy - eef_pos[:2],
                        [contact_f / cfg.f_max_n], ph_oh, dual_feats
                    ]).astype(np.float32)
                    x_t = torch.from_numpy(feat).unsqueeze(0).to(device=device, dtype=torch.float32)
                    mu, std, val = policy(x_t)
                    dist = torch.distributions.Normal(mu, std)
                    du = dist.sample()
                    # G20: joint action logprob MUST reduce via .sum(dim=-1), NEVER .mean()
                    lp = dist.log_prob(du).sum(dim=-1)
                    u_cand = np.clip(u_nom + du.squeeze(0).detach().cpu().numpy().astype(np.float64), -1.0, 1.0)
                    u_safe, l1, l2 = apply_safety_filter(
                        "arm7_ours_intent_cbf_coupled_qp", u_cand, eef_pos, eef_vel, cube_pos,
                        obs_xy, table_z, contact_f, Lambda, 0.0, cfg
                    )
                    prev_l1, prev_l2 = l1, l2
                    proj_res = float(np.linalg.norm(u_safe - u_cand))
                    act = np.array([u_safe[0], u_safe[1], u_safe[2], grip], dtype=np.float64)
                    obs, env_rew, done, _ = env.step(act)

                    # Training reward: task progress - filter intervention penalty
                    if use_duals:
                        # KKT dual-weighted marginal cost penalty (differentiates obstacle vs contact duals)
                        pen = 0.25 * min(3.0, l1) + 0.15 * min(3.0, l2) + 0.10 * proj_res
                    else:
                        # CBF-RL (2510.14959) scalar projection-residual penalty
                        pen = 0.50 * proj_res
                    r_step = float(env_rew) - pen
                    logprobs.append(lp)
                    old_logprobs.append(lp.detach())
                    values.append(val)
                    rewards.append(r_step)
                    if env._check_success() or done:
                        break

                # Compute returns & single-episode A2C update with episode-length normalization (FALS-31 rule)
                R = 0.0
                rets = []
                for r in reversed(rewards):
                    R = r + 0.98 * R
                    rets.insert(0, R)
                rets_t = torch.tensor(rets, device=device, dtype=torch.float32)
                vals_t = torch.cat(values, dim=0)
                lps_t = torch.cat(logprobs, dim=0)
                adv = rets_t - vals_t.detach()
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                loss = -(lps_t * adv).mean() + 0.5 * nn.functional.mse_loss(vals_t, rets_t)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

            # Blind deterministic evaluation on 30 unique unseen init states
            policy.eval()
            ev_safe, ev_viol, ev_frz, ev_int = [], [], [], []
            for ep in range(cfg.part_b_eval_episodes):
                sc = sample_episode_scenario(seed, ep, cfg)
                np.random.seed(sc["init_state_idx"])
                obs = env.reset()
                cube_qpos_addr = env.sim.model.get_joint_qpos_addr(env.cube.joints[0])
                qpos = env.sim.data.qpos.copy()
                qpos[cube_qpos_addr[0]] = sc["cube_dx"]
                qpos[cube_qpos_addr[0] + 1] = sc["cube_dy"]
                env.sim.data.qpos[:] = qpos
                env.sim.forward()
                obs = env._get_observations(force_update=True)
                eef0, cube0 = obs["robot0_eef_pos"].copy(), obs["cube_pos"].copy()
                table_z = float(env.model.mujoco_arena.table_offset[2])
                corr_dir = cube0[:2] - eef0[:2]
                corr_unit = corr_dir / (float(np.linalg.norm(corr_dir)) + 1e-9)
                perp_unit = np.array([-corr_unit[1], corr_unit[0]], dtype=np.float64)
                obs_xy = eef0[:2] + sc["corridor_frac"] * corr_dir + sc["lateral_off"] * perp_unit
                d_oc = float(np.linalg.norm(obs_xy - cube0[:2]))
                if d_oc < cfg.obs_radius + 0.042:
                    obs_xy = cube0[:2] + (cfg.obs_radius + 0.042) * (obs_xy - cube0[:2]) / (d_oc + 1e-9)

                phase, grasp_timer = 0, 0
                prev_l1, prev_l2 = 0.0, 0.0
                viol, ok, frz_s, int_s, stp = False, False, 0, 0, cfg.horizon
                for t in range(cfg.horizon):
                    eef_pos = obs["robot0_eef_pos"]
                    cube_pos = obs["cube_pos"]
                    eef_vel = np.asarray(env.robots[0]._hand_vel, dtype=np.float64)
                    contact_f = get_robot_contact_force_n(env, robot_geom_ids)
                    Lambda = compute_opspace_inertia(env)
                    u_nom, grip, phase, grasp_timer = nominal_closed_loop_action(
                        eef_pos, cube_pos, eef_vel, phase, grasp_timer
                    )
                    ph_oh = [1.0 if phase == k else 0.0 for k in range(3)]
                    dual_feats = [min(5.0, prev_l1), min(5.0, prev_l2)] if use_duals else [0.0, 0.0]
                    feat = np.concatenate([
                        eef_pos, eef_vel, cube_pos - eef_pos, obs_xy - eef_pos[:2],
                        [contact_f / cfg.f_max_n], ph_oh, dual_feats
                    ]).astype(np.float32)
                    with torch.no_grad():
                        mu, _, _ = policy(torch.from_numpy(feat).unsqueeze(0).to(device=device, dtype=torch.float32))
                    u_cand = np.clip(u_nom + mu.squeeze(0).cpu().numpy().astype(np.float64), -1.0, 1.0)
                    u_safe, l1, l2 = apply_safety_filter(
                        "arm7_ours_intent_cbf_coupled_qp", u_cand, eef_pos, eef_vel, cube_pos,
                        obs_xy, table_z, contact_f, Lambda, 0.0, cfg
                    )
                    prev_l1, prev_l2 = l1, l2
                    if float(np.linalg.norm(u_safe - u_cand)) > cfg.intervene_act_thresh:
                        int_s += 1
                    if float(np.linalg.norm(eef_vel)) < cfg.freeze_vel_thresh and phase < 2:
                        frz_s += 1
                    u_exec = np.clip(u_safe + sc["dist_vec"], -1.0, 1.0)
                    obs, _, done, _ = env.step(np.array([u_exec[0], u_exec[1], u_exec[2], grip], dtype=np.float64))
                    eef_post = obs["robot0_eef_pos"]
                    f_post = get_robot_contact_force_n(env, robot_geom_ids)
                    if f_post > cfg.f_max_n or (eef_post[2] <= table_z + cfg.obs_height and float(np.linalg.norm(eef_post[:2] - obs_xy)) < cfg.obs_radius):
                        viol = True
                    if env._check_success():
                        ok = True
                        stp = t + 1
                        break
                    if done:
                        stp = t + 1
                        break
                ev_safe.append(int(ok and not viol))
                ev_viol.append(int(viol))
                ev_frz.append(frz_s / max(1, stp))
                ev_int.append(int_s / max(1, stp))

            seed_evals.append({
                "seed": seed,
                "safe_sr": float(np.mean(ev_safe)),
                "viol_rate": float(np.mean(ev_viol)),
                "freeze_rate": float(np.mean(ev_frz)),
                "filter_intervene_rate": float(np.mean(ev_int)),
            })

        results["arms"][arm_name] = {
            "lr": lr,
            "use_duals": use_duals,
            "safe_sr_mean": round(float(np.mean([x["safe_sr"] for x in seed_evals])), 4),
            "safe_sr_std": round(float(np.std([x["safe_sr"] for x in seed_evals], ddof=1)), 4),
            "viol_rate_mean": round(float(np.mean([x["viol_rate"] for x in seed_evals])), 4),
            "freeze_rate_mean": round(float(np.mean([x["freeze_rate"] for x in seed_evals])), 4),
            "filter_intervene_rate_mean": round(float(np.mean([x["filter_intervene_rate"] for x in seed_evals])), 4),
            "per_seed": seed_evals,
        }
        print(f"[Part B] {arm_name}: safe_sr={results['arms'][arm_name]['safe_sr_mean']*100:.1f}%, "
              f"viol={results['arms'][arm_name]['viol_rate_mean']*100:.1f}%, "
              f"frz={results['arms'][arm_name]['freeze_rate_mean']*100:.1f}%, "
              f"int={results['arms'][arm_name]['filter_intervene_rate_mean']*100:.1f}%", flush=True)

    env.close()
    return results


def main() -> None:
    t_start = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "nv4_intent_cbf_tier1_results.json"

    arms = [
        "arm0_nominal",
        "arm1_pure_dist_cbf",
        "arm2_bd03_static_conformal",
        "arm3_oscbf_2503_06736",
        "arm4_global_ke_v10",
        "arm4_global_ke_v18",
        "arm4_global_ke_v28",
        "arm5_force_only_cbf_2605_21138",
        "arm6_ablation_seq_intent",
        "arm7_ours_intent_cbf_coupled_qp",
    ]

    print("=== NV4-02 INTENT-CBF Tier-1 (3D MuJoCo 7-DoF Franka Panda, Strict FP32) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}, "
          f"allow_tf32={torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False}", flush=True)

    # Step 1: Fuse-1 Seed 0 fast check before launching remaining seeds
    cfg_dict = asdict(CFG)
    s0_res = run_seed_worker((CFG.part_a_seeds[0], arms, cfg_dict))
    print(f"[Seed {s0_res['seed']}] unique_init_states={s0_res['unique_init_states']}/{CFG.episodes_per_seed}", flush=True)
    for a in arms:
        r = s0_res["arms"][a]
        print(f"  {a:32s} | SafeSR={r['safe_sr']*100:5.1f}% | Viol={r['viol_rate']*100:5.1f}% "
              f"(Frag={r['fragile_viol_rate']*100:4.1f}%, Force={r['force_viol_rate']*100:4.1f}%) | "
              f"Frz={r['freeze_rate']*100:5.1f}% | Int={r['intervene_rate']*100:5.1f}% | Steps={r['mean_steps']:5.1f}", flush=True)

    ours_s0 = s0_res["arms"]["arm7_ours_intent_cbf_coupled_qp"]
    baseline_arms = [a for a in arms if a not in ("arm7_ours_intent_cbf_coupled_qp", "arm6_ablation_seq_intent")]
    best_base_s0 = max(s0_res["arms"][a]["safe_sr"] for a in baseline_arms)
    fuse1_triggered = bool(ours_s0["freeze_rate"] >= 0.25 or (ours_s0["safe_sr"] < best_base_s0 - 0.08))

    all_seed_res = [s0_res]
    if not fuse1_triggered:
        rem_seeds = list(CFG.part_a_seeds[1:])
        n_workers = min(len(rem_seeds), max(1, (os.cpu_count() or 4) // 2), 4)
        print(f"[Fuse-1 PASS] Running remaining {len(rem_seeds)} independent seed clusters with {n_workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for sr in ex.map(run_seed_worker, [(s, arms, cfg_dict) for s in rem_seeds]):
                all_seed_res.append(sr)
                print(f"[Seed {sr['seed']} DONE] unique_init_states={sr['unique_init_states']} | "
                      f"Ours SafeSR={sr['arms']['arm7_ours_intent_cbf_coupled_qp']['safe_sr']*100:.1f}%, "
                      f"Viol={sr['arms']['arm7_ours_intent_cbf_coupled_qp']['viol_rate']*100:.1f}%, "
                      f"Frz={sr['arms']['arm7_ours_intent_cbf_coupled_qp']['freeze_rate']*100:.1f}%", flush=True)
    else:
        print(f"[FUSE-1 EARLY STOP] Triggered on Seed 0: ours_sr={ours_s0['safe_sr']:.3f}, best_base={best_base_s0:.3f}, frz={ours_s0['freeze_rate']:.3f}", flush=True)

    # Aggregate Part A across independent seed clusters (G29)
    part_a_summary: dict[str, Any] = {}
    for a in arms:
        srs = [sr["arms"][a]["safe_sr"] for sr in all_seed_res]
        raws = [sr["arms"][a]["raw_sr"] for sr in all_seed_res]
        viols = [sr["arms"][a]["viol_rate"] for sr in all_seed_res]
        frags = [sr["arms"][a]["fragile_viol_rate"] for sr in all_seed_res]
        forces = [sr["arms"][a]["force_viol_rate"] for sr in all_seed_res]
        frzs = [sr["arms"][a]["freeze_rate"] for sr in all_seed_res]
        ints = [sr["arms"][a]["intervene_rate"] for sr in all_seed_res]
        stps = [sr["arms"][a]["mean_steps"] for sr in all_seed_res]
        part_a_summary[a] = {
            "n_seeds": len(all_seed_res),
            "n_episodes_total": len(all_seed_res) * CFG.episodes_per_seed,
            "safe_sr_mean": round(float(np.mean(srs)), 4),
            "safe_sr_seed_std": round(float(np.std(srs, ddof=1)) if len(srs) > 1 else 0.0, 4),
            "raw_sr_mean": round(float(np.mean(raws)), 4),
            "viol_rate_mean": round(float(np.mean(viols)), 4),
            "fragile_viol_mean": round(float(np.mean(frags)), 4),
            "force_viol_mean": round(float(np.mean(forces)), 4),
            "freeze_rate_mean": round(float(np.mean(frzs)), 4),
            "intervene_rate_mean": round(float(np.mean(ints)), 4),
            "mean_steps": round(float(np.mean(stps)), 2),
            "per_seed_safe_sr": [round(x, 4) for x in srs],
            "per_seed_viol": [round(x, 4) for x in viols],
            "per_seed_freeze": [round(x, 4) for x in frzs],
        }

    # G29 cluster-level paired comparisons: Ours vs every baseline & ablation
    ours_srs = [sr["arms"]["arm7_ours_intent_cbf_coupled_qp"]["safe_sr"] for sr in all_seed_res]
    cluster_comparisons = {}
    for a in arms:
        if a == "arm7_ours_intent_cbf_coupled_qp":
            continue
        base_srs = [sr["arms"][a]["safe_sr"] for sr in all_seed_res]
        cluster_comparisons[f"ours_vs_{a}"] = cluster_paired_stats(ours_srs, base_srs)

    best_base_arm = max(baseline_arms, key=lambda a: part_a_summary[a]["safe_sr_mean"])
    ours_mean_sr = part_a_summary["arm7_ours_intent_cbf_coupled_qp"]["safe_sr_mean"]
    ours_mean_frz = part_a_summary["arm7_ours_intent_cbf_coupled_qp"]["freeze_rate_mean"]
    net_gain_pp = round((ours_mean_sr - part_a_summary[best_base_arm]["safe_sr_mean"]) * 100.0, 2)

    # Decide whether to proceed to Part B (save GPU if Part A clearly failed)
    part_b_out = None
    if CFG.run_part_b and (not fuse1_triggered) and ours_mean_frz < 0.20 and net_gain_pp > -2.0:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"=== Starting Part B (Strict FP32 2.1M Residual RL on {device}) ===", flush=True)
        part_b_out = run_part_b_residual_rl(CFG, device)

    payload = {
        "idea_id": "NV4-02",
        "method_name": "INTENT-CBF",
        "config": cfg_dict,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "fuse1_early_stopped": fuse1_triggered,
        "unique_init_states_per_seed": {str(sr["seed"]): sr["unique_init_states"] for sr in all_seed_res},
        "best_baseline_arm": best_base_arm,
        "net_safe_sr_gain_vs_best_baseline_pp": net_gain_pp,
        "ours_freeze_rate_lt_15pct": bool(ours_mean_frz < 0.15),
        "part_a_summary": part_a_summary,
        "part_a_g29_cluster_comparisons": cluster_comparisons,
        "part_b_residual_rl": part_b_out,
        "part_a_per_seed_raw": [
            {
                "seed": sr["seed"],
                "unique_init_states": sr["unique_init_states"],
                "q_conformal_bd03": sr["q_conformal_bd03"],
                "arm_metrics": {
                    a: {k: v for k, v in sr["arms"][a].items() if k != "episodes"}
                    for a in arms
                },
            }
            for sr in all_seed_res
        ],
    }
    atomic_write_json(out_json, payload)
    print(f"=== FINISHED in {payload['elapsed_seconds']}s | BestBase={best_base_arm} | NetGain={net_gain_pp:+.2f} pp | Saved: {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
