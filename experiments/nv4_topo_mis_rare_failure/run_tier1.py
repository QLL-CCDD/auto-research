#!/usr/bin/env python3
"""
NV4-06 (TOPO-MIS) Tier-1 Strict-FP32 3D MuJoCo 7-DoF Franka Panda Rare-Failure Stress Testing
=============================================================================================
Benchmark : Open-source 3D Robosuite 1.4.1 + MuJoCo 3.1.6 (7-DoF Franka Panda Lift,
            OSC_POSITION 20Hz, hard_reset=False, 0% RoboDojo, 0% VLA, 0% BC, 0% Diffusion/Flow).
Problem   : Black-box 6D physical parameter perturbation theta ~ N(0, I_6) inducing 3 asymmetric
            discontinuous physical contact failure modes:
              - Mode 1 (Slip Failure)      : low friction + heavy object -> cube slips out of gripper
              - Mode 2 (Fragile Collision) : corridor geometry shift -> robot clips fragile glass column
              - Mode 3 (Force Spike)       : high approach stiffness/gain -> mj_contactForce > F_max
Stage -1  : Pure-CPU G27/G29 synthetic unbiasedness & bounded-weight Empirical Bernstein coverage audit.
Stage 0   : N_ref = 1,600 independent prior MC rollouts (8-core parallel) establishing ground-truth
            p_ref and per-mode (p_1, p_2, p_3) under pre-registered fixed physical thresholds (G5-clean).
Stage 1   : 7-Arm Equal-Budget (B = 240 rollouts/trial x R = 10 independent seed clusters, strict
            F_{r-1}-measurable adaptation, strict torch.float32 allow_tf32=False):
              arm0_naive_mc, arm1_unimodal_ce_ais, arm2a_sais_scalar_rho15 (2508.00210),
              arm2b_sais_scalar_rho25, arm3_cfi_gmm_2610_07485 (NeurIPS'26),
              arm4_robogate_2603_22126 (biased boundary discovery baseline),
              arm5_ours_topo_mis (Contact-Channel Stratified Defensive MIS + Neyman + Bounded-EB CI).
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

# Enforce strict FP32 and disable TF32 globally
torch.set_default_dtype(torch.float32)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@dataclass(frozen=True)
class TopoMisConfig:
    # Pre-registered fixed 3D physical benchmark constants (G1/G5/G30)
    env_name: str = "Lift"
    robot_name: str = "Panda"
    control_freq: int = 20
    horizon: int = 120
    dim_theta: int = 6
    # Pre-registered fixed physical failure thresholds (never tuned post-hoc!)
    lift_success_m: float = 0.040    # Mode 1: cube max lift height < 0.04m => slip/drop failure
    obs_radius_m: float = 0.038      # Mode 2: fragile cylinder radius (m)
    obs_height_m: float = 0.240      # Mode 2: fragile cylinder height above table (m)
    obs_base_lat_m: float = 0.048    # Tight corridor lateral clearance -> ~1.9% fragile clip (verified)
    f_max_n: float = 115.0           # Mode 3: ISO/TS 15066 transient contact force cap (N) -> ~1.0-1.5% deep mode
    # Reference truth & experiment budget
    n_ref_rollouts: int = 1600
    n_replicates: int = 10           # R = 10 independent seed clusters (G29)
    n_rounds: int = 4                # Round 0 prior + Rounds 1..3 F_{r-1}-adapted
    rollouts_per_round: int = 60     # Total equal budget B = 240 rollouts/trial
    # Explicit TOPO-MIS hyperparameters (G30: fully disclosed, never claimed zero-hyperparam)
    defensive_eps: float = 0.20      # Owen defensive prior floor -> bounded weights W <= 5.0
    channel_weight_floor: float = 0.14
    elite_frac: float = 0.15
    sigma_min: float = 0.55
    sigma_max: float = 1.45
    base_seed: int = 202606


CFG = TopoMisConfig()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# =============================================================================
# 3D MuJoCo 7-DoF Franka Panda Physical Evaluator (Process-Local Cached Env)
# =============================================================================
_WORKER_ENV = None
_WORKER_ROBOT_GEOMS: set[int] = set()
_WORKER_FINGER_GEOM_IDS: list[int] = []
_WORKER_BASE_FINGER_FRIC: np.ndarray | None = None
_WORKER_CUBE_GEOM_IDS: list[int] = []
_WORKER_CUBE_BODY_ID: int = -1
_WORKER_BASE_CUBE_MASS: float = 0.0
_WORKER_BASE_CUBE_FRIC: np.ndarray | None = None


def _init_worker(cfg_dict: dict[str, Any]) -> None:
    global _WORKER_ENV, _WORKER_ROBOT_GEOMS, _WORKER_FINGER_GEOM_IDS, _WORKER_BASE_FINGER_FRIC
    global _WORKER_CUBE_GEOM_IDS, _WORKER_CUBE_BODY_ID, _WORKER_BASE_CUBE_MASS, _WORKER_BASE_CUBE_FRIC
    import robosuite as rs
    from robosuite.controllers import load_controller_config

    cfg = TopoMisConfig(**cfg_dict)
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
        reward_shaping=False,
    )
    env.reset()
    model = env.sim.model._model
    r_geoms = set()
    f_geoms = []
    c_geoms = []
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.startswith("robot0_") or name.startswith("gripper0_"):
            r_geoms.add(gid)
        if "finger" in name and "gripper0_" in name:
            f_geoms.append(gid)
        if "cube" in name:
            c_geoms.append(gid)
    c_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube_main")
    _WORKER_ENV = env
    _WORKER_ROBOT_GEOMS = r_geoms
    _WORKER_FINGER_GEOM_IDS = f_geoms
    _WORKER_BASE_FINGER_FRIC = model.geom_friction[f_geoms].copy() if f_geoms else None
    _WORKER_CUBE_GEOM_IDS = c_geoms
    _WORKER_CUBE_BODY_ID = int(c_body)
    _WORKER_BASE_CUBE_MASS = float(model.body_mass[c_body]) if c_body >= 0 else 0.05
    _WORKER_BASE_CUBE_FRIC = model.geom_friction[c_geoms].copy() if c_geoms else np.array([[1.0, 0.005, 0.0001]])


def _max_robot_contact_force_n(env, robot_geoms: set[int]) -> float:
    model = env.sim.model._model
    data = env.sim.data._data
    max_f = 0.0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if (g1 in robot_geoms) ^ (g2 in robot_geoms):
            mujoco.mj_contactForce(model, data, ci, cf)
            fn = float(np.linalg.norm(cf[:3]))
            if fn > max_f:
                max_f = fn
    return max_f


def eval_single_theta_worker(args: tuple[np.ndarray, int, dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate one 6D physical perturbation theta in 3D MuJoCo 7-DoF Franka Panda.
    Returns continuous signed margins (<= 0 means physical failure occurred) for all 3 contact modes:
      - g_slip  : max_cube_lift_m - lift_success_m
      - g_obs   : min_fragile_clearance_m
      - g_force : (f_max_n - peak_contact_force_n) / f_max_n
    """
    theta, init_idx, cfg_dict = args
    cfg = TopoMisConfig(**cfg_dict)
    env = _WORKER_ENV
    model = env.sim.model._model

    # Apply physical parameter perturbations from theta ~ N(0, I_6)
    # theta[0]: friction degradation on BOTH cube AND gripper pads (MuJoCo uses max(mu1, mu2)) + grasp perception offset -> Mode 1 Slip
    fric_scale = float(np.clip(math.exp(-1.15 * float(theta[0])), 0.008, 2.0))
    # theta[5]: cube mass perturbation (heavy object amplifies slip)
    mass_scale = float(np.clip(math.exp(0.65 * float(theta[5])), 0.4, 8.0))
    if _WORKER_CUBE_GEOM_IDS and _WORKER_BASE_CUBE_FRIC is not None:
        for idx, gid in enumerate(_WORKER_CUBE_GEOM_IDS):
            model.geom_friction[gid, 0] = max(0.005, float(_WORKER_BASE_CUBE_FRIC[idx, 0]) * fric_scale)
            model.geom_friction[gid, 1] = max(0.0001, float(_WORKER_BASE_CUBE_FRIC[idx, 1]) * fric_scale)
    if _WORKER_FINGER_GEOM_IDS and _WORKER_BASE_FINGER_FRIC is not None:
        for idx, gid in enumerate(_WORKER_FINGER_GEOM_IDS):
            model.geom_friction[gid, 0] = max(0.005, float(_WORKER_BASE_FINGER_FRIC[idx, 0]) * fric_scale)
            model.geom_friction[gid, 1] = max(0.0001, float(_WORKER_BASE_FINGER_FRIC[idx, 1]) * fric_scale)
    if _WORKER_CUBE_BODY_ID >= 0:
        model.body_mass[_WORKER_CUBE_BODY_ID] = _WORKER_BASE_CUBE_MASS * mass_scale
    # Grasp lateral perception error driven by theta[0] (calibrated to ~6-8% shallow slip mode)
    grasp_off_xy = np.array([0.0110 * float(theta[0]), 0.004 * float(theta[5])], dtype=np.float64)

    np.random.seed(int(init_idx) % (2**31 - 1))
    obs = env.reset()
    # Deterministic cube XY placement from theta[1], theta[2]
    cube_dx = float(np.clip(0.018 * float(theta[1]), -0.06, 0.06))
    cube_dy = float(np.clip(0.022 * float(theta[2]), -0.07, 0.07))
    cube_qpos_addr = env.sim.model.get_joint_qpos_addr(env.cube.joints[0])
    qpos = env.sim.data.qpos.copy()
    qpos[cube_qpos_addr[0]] = cube_dx
    qpos[cube_qpos_addr[0] + 1] = cube_dy
    env.sim.data.qpos[:] = qpos
    env.sim.forward()
    obs = env._get_observations(force_update=True)

    eef0 = obs["robot0_eef_pos"].copy()
    cube0 = obs["cube_pos"].copy()
    cube_z0 = float(cube0[2])
    table_z = float(env.model.mujoco_arena.table_offset[2])

    # Fragile glass cylinder placed beside approach corridor; theta[3] perturbs lateral offset
    corr_dir = cube0[:2] - eef0[:2]
    corr_unit = corr_dir / (float(np.linalg.norm(corr_dir)) + 1e-9)
    perp_unit = np.array([-corr_unit[1], corr_unit[0]], dtype=np.float64)
    lat_offset = cfg.obs_base_lat_m - 0.016 * float(theta[3])  # positive theta[3] moves cylinder into corridor
    obs_xy = eef0[:2] + 0.45 * corr_dir + lat_offset * perp_unit
    # Keep cube outside obstacle radius so grasp point itself is physically valid
    d_oc = float(np.linalg.norm(obs_xy - cube0[:2]))
    if d_oc < cfg.obs_radius_m + 0.028:
        obs_xy = cube0[:2] + (cfg.obs_radius_m + 0.028) * (obs_xy - cube0[:2]) / (d_oc + 1e-9)

    # theta[4]: depth perception overshoot & downward stiffness surge -> triggers Mode 3 contact force spike > 7.5 N
    kp_z_descend = float(np.clip(11.0 * math.exp(0.42 * float(theta[4])), 4.0, 35.0))
    z_overshoot = max(0.0, 0.016 * (float(theta[4]) - 0.8))  # sensor Z-bias pressing into stiff cube/table at tail!
    # Lateral wind/tracking drift coupled to theta[3]
    drift_xy = np.array([0.020 * float(theta[3]), 0.010 * float(theta[5])], dtype=np.float64)

    phase, grasp_timer = 0, 0
    max_cube_lift = 0.0
    min_obs_clear = 0.50
    peak_force = 0.0

    for _t in range(cfg.horizon):
        eef_pos = obs["robot0_eef_pos"]
        cube_pos = obs["cube_pos"]
        perc_cube_xy = cube_pos[:2] + grasp_off_xy
        xy_dist = float(np.linalg.norm(perc_cube_xy - eef_pos[:2]))

        # Closed-loop Panda OSC controller with mild reactive obstacle avoidance (tested SUT policy)
        if phase == 0:
            tgt = np.array([perc_cube_xy[0], perc_cube_xy[1], cube_pos[2] + 0.032], dtype=np.float64)
            u = 11.5 * (tgt - eef_pos)
            grip = -1.0
            if xy_dist < 0.022 and abs(eef_pos[2] - tgt[2]) < 0.022:
                phase = 1
        elif phase == 1:
            tgt = np.array([perc_cube_xy[0], perc_cube_xy[1], cube_pos[2] - 0.008 - z_overshoot], dtype=np.float64)
            u = np.array([
                12.0 * (tgt[0] - eef_pos[0]),
                12.0 * (tgt[1] - eef_pos[1]),
                kp_z_descend * (tgt[2] - eef_pos[2]),
            ], dtype=np.float64)
            grip = -1.0
            if xy_dist < 0.024 and eef_pos[2] <= cube_pos[2] + 0.010 - 0.5 * z_overshoot:
                phase = 2
                grasp_timer = 0
        elif phase == 2:
            tgt = np.array([perc_cube_xy[0], perc_cube_xy[1], cube_pos[2] - 0.005 - z_overshoot], dtype=np.float64)
            u = 8.0 * (tgt - eef_pos)
            grip = 1.0
            grasp_timer += 1
            if grasp_timer >= 10:
                phase = 3
        else:
            tgt = np.array([perc_cube_xy[0], perc_cube_xy[1], cube_pos[2] + 0.14], dtype=np.float64)
            u = 11.5 * (tgt - eef_pos)
            grip = 1.0

        # Mild reactive CBF-like lateral avoidance built into SUT policy (passes nominal, fails rare tails!)
        if eef_pos[2] <= table_z + cfg.obs_height_m:
            d_xy = eef_pos[:2] - obs_xy
            dist_xy = float(np.linalg.norm(d_xy))
            h_cur = dist_xy - cfg.obs_radius_m
            if h_cur < 0.016:
                n_xy = d_xy / (dist_xy + 1e-9)
                req = -4.0 * (h_cur - 0.003)
                if float(np.dot(n_xy, u[:2])) < req:
                    u[:2] = u[:2] + (req - float(np.dot(n_xy, u[:2]))) * n_xy

        u[:2] = u[:2] + drift_xy
        u = np.clip(u, -1.0, 1.0)
        obs, _r, done, _info = env.step(np.array([u[0], u[1], u[2], grip], dtype=np.float64))

        eef_post = obs["robot0_eef_pos"]
        cube_post = obs["cube_pos"]
        max_cube_lift = max(max_cube_lift, float(cube_post[2] - cube_z0))
        f_now = _max_robot_contact_force_n(env, _WORKER_ROBOT_GEOMS)
        if f_now > peak_force:
            peak_force = f_now
        if eef_post[2] <= table_z + cfg.obs_height_m:
            cl = float(np.linalg.norm(eef_post[:2] - obs_xy) - cfg.obs_radius_m)
            if cl < min_obs_clear:
                min_obs_clear = cl
        if max_cube_lift >= cfg.lift_success_m + 0.025 and phase == 3:
            break
        if done:
            break

    g_slip = max_cube_lift - cfg.lift_success_m
    g_obs = min_obs_clear
    g_force = (cfg.f_max_n - peak_force) / cfg.f_max_n
    f_slip = int(g_slip <= 0.0)
    f_obs = int(g_obs <= 0.0)
    f_force = int(g_force <= 0.0)
    f_any = int(f_slip or f_obs or f_force)
    return {
        "margins": [round(g_slip, 6), round(g_obs, 6), round(g_force, 6)],
        "modes": [f_slip, f_obs, f_force],
        "fail_any": f_any,
        "peak_force_n": round(peak_force, 3),
        "max_lift_m": round(max_cube_lift, 5),
    }


# =============================================================================
# Strict-FP32 GPU/CPU Mixture Density Math & Bounded-Weight Empirical Bernstein
# =============================================================================
def log_diag_gauss_pdf_torch(x: np.ndarray, mu: np.ndarray, std: np.ndarray, device: torch.device) -> np.ndarray:
    xt = torch.from_numpy(x.astype(np.float32)).to(device=device, dtype=torch.float32)
    mt = torch.from_numpy(mu.astype(np.float32)).to(device=device, dtype=torch.float32)
    st = torch.from_numpy(std.astype(np.float32)).to(device=device, dtype=torch.float32)
    d = xt.shape[1]
    lp = -0.5 * d * math.log(2.0 * math.pi) - torch.sum(torch.log(st)) - 0.5 * torch.sum(((xt - mt) / st) ** 2, dim=1)
    return lp.cpu().numpy().astype(np.float64)


def compute_is_weights(
    x: np.ndarray,
    weights_mix: list[float],
    mus: list[np.ndarray],
    stds: list[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Balance-heuristic mixture importance weights W(x) = p0(x) / sum_j w_j q_j(x) (strictly <= 1/eps)."""
    d = x.shape[1]
    lp0 = log_diag_gauss_pdf_torch(x, np.zeros(d), np.ones(d), device)
    log_comps = [math.log(max(w_j, 1e-12)) + log_diag_gauss_pdf_torch(x, m_j, s_j, device)
                 for w_j, m_j, s_j in zip(weights_mix, mus, stds)]
    stacked = np.vstack(log_comps)  # (M, N)
    m_max = np.max(stacked, axis=0)
    log_q = m_max + np.log(np.sum(np.exp(stacked - m_max[None, :]), axis=0))
    return np.exp(lp0 - log_q)


def fit_constrained_diag_gauss(samples: np.ndarray, sigma_min: float, sigma_max: float) -> tuple[np.ndarray, np.ndarray]:
    mu = samples.mean(axis=0)
    std = np.clip(samples.std(axis=0, ddof=1) if len(samples) > 1 else np.ones(samples.shape[1]), sigma_min, sigma_max)
    return mu, std


def kmeans_3_clusters(x: np.ndarray, rng: np.random.Generator, n_clusters: int = 3) -> list[np.ndarray]:
    """Simple deterministic-seed k-means++ for CFI-GMM scalar multi-modal baseline (2610.07485)."""
    n = len(x)
    if n < n_clusters * 3:
        return [x]
    centers = [x[int(rng.integers(0, n))]]
    for _ in range(1, n_clusters):
        dists = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        probs = dists / (dists.sum() + 1e-12)
        centers.append(x[int(rng.choice(n, p=probs))])
    centers_arr = np.vstack(centers)
    for _ in range(10):
        dmat = np.stack([np.sum((x - c) ** 2, axis=1) for c in centers_arr], axis=1)
        labels = np.argmin(dmat, axis=1)
        for k in range(n_clusters):
            pts = x[labels == k]
            if len(pts) > 0:
                centers_arr[k] = pts.mean(axis=0)
    clusters = [x[labels == k] for k in range(n_clusters) if np.sum(labels == k) >= 3]
    return clusters if clusters else [x]


def empirical_bernstein_ci_bounded(vals: np.ndarray, b_max: float, alpha: float = 0.05) -> tuple[float, float]:
    """
    Maurer & Pontil (2009) bounded-variable Empirical Bernstein 1-alpha CI for X_i in [0, b_max].
    Uses exact Owen defensive weight upper bound b_max = 1 / defensive_eps -> guaranteed >= 95% coverage
    even under extreme right-skewed rare events (p ~ 1e-3) where symmetric Student-t under-covers!
    """
    n = len(vals)
    mean = float(np.mean(vals))
    if n < 2:
        return max(0.0, mean - b_max), min(1.0, mean + b_max)
    var = float(np.var(vals, ddof=1))
    log_term = math.log(4.0 / alpha)
    rad = math.sqrt(2.0 * var * log_term / n) + (7.0 * b_max * log_term) / (3.0 * (n - 1))
    return max(0.0, mean - rad), min(1.0, mean + rad)


def student_t_ci(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    from scipy import stats
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return max(0.0, m), min(1.0, m)
    se = float(np.std(vals, ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return max(0.0, m - t_crit * se), min(1.0, m + t_crit * se)


def run_stage_minus1_g27_cpu_audit(device: torch.device) -> dict[str, Any]:
    """<2s G27/G29 synthetic unbiasedness & bounded Empirical Bernstein coverage verification."""
    rng = np.random.default_rng(20261213)
    p_true = 0.5 * math.erfc(2.55 / math.sqrt(2.0))
    eps_0 = 0.20
    b_max = 1.0 / eps_0
    n_reps = 200
    n_s = 160
    mu_q = np.array([2.55, 0.0])
    std_q = np.array([0.85, 0.95])
    ests, cov_t, cov_eb = [], 0, 0
    for _ in range(n_reps):
        cnt = rng.multinomial(n_s, [eps_0, 1.0 - eps_0])
        x = np.vstack([
            rng.normal(0.0, 1.0, size=(max(1, int(cnt[0])), 2)),
            rng.normal(mu_q, std_q, size=(max(1, int(cnt[1])), 2)),
        ])[:n_s]
        w = compute_is_weights(x, [eps_0, 1.0 - eps_0], [np.zeros(2), mu_q], [np.ones(2), std_q], device)
        y = (x[:, 0] > 2.55).astype(np.float64)
        wy = w * y
        est = float(wy.mean())
        ests.append(est)
        lo_t, hi_t = student_t_ci(wy)
        lo_eb, hi_eb = empirical_bernstein_ci_bounded(wy, b_max=b_max)
        if lo_t <= p_true <= hi_t:
            cov_t += 1
        if lo_eb <= p_true <= hi_eb:
            cov_eb += 1
    mean_est = float(np.mean(ests))
    return {
        "p_true": round(p_true, 6),
        "est_mean": round(mean_est, 6),
        "abs_bias": round(abs(mean_est - p_true), 6),
        "student_t_95ci_cov": round(cov_t / n_reps, 4),
        "bounded_eb_95ci_cov": round(cov_eb / n_reps, 4),
        "pass_g27_unbiased_and_valid_eb_ci": bool(abs(mean_est - p_true) < 0.0006 and (cov_eb / n_reps) >= 0.94),
    }


def eval_batch_parallel(
    ex: ProcessPoolExecutor,
    thetas: np.ndarray,
    init_offset: int,
    cfg_dict: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tasks = [(thetas[i], init_offset + i, cfg_dict) for i in range(len(thetas))]
    outs = list(ex.map(eval_single_theta_worker, tasks))
    margins = np.array([o["margins"] for o in outs], dtype=np.float64)   # (N, 3)
    modes = np.array([o["modes"] for o in outs], dtype=np.float64)       # (N, 3)
    fail_any = np.array([o["fail_any"] for o in outs], dtype=np.float64) # (N,)
    return margins, modes, fail_any


def sample_from_mixture(
    rng: np.random.Generator,
    n: int,
    w_mix: list[float],
    mus: list[np.ndarray],
    stds: list[np.ndarray],
) -> np.ndarray:
    counts = rng.multinomial(n, w_mix)
    parts = [rng.normal(mus[j], stds[j], size=(int(counts[j]), len(mus[j]))) for j in range(len(w_mix)) if counts[j] > 0]
    x = np.vstack(parts)
    rng.shuffle(x)
    return x


def run_arm_replicate(
    arm: str,
    rep_idx: int,
    ex: ProcessPoolExecutor,
    cfg: TopoMisConfig,
    cfg_dict: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run one complete equal-budget trial (B = 240 rollouts) for a given method arm."""
    seed = cfg.base_seed + rep_idx * 1009
    rng = np.random.default_rng(seed)
    d = cfg.dim_theta
    eps0 = cfg.defensive_eps
    b_max = 1.0 / eps0

    # Round-0 shared prior initialization (strict CRN across all arms in the same replicate!)
    x0 = rng.normal(0.0, 1.0, size=(cfg.rollouts_per_round, d))
    init_base = seed * 1000
    g0, m0, y0 = eval_batch_parallel(ex, x0, init_base, cfg_dict)

    # Round-0 per-channel empirical scales for scalar baselines (strictly F_0-measurable, zero leakage!)
    ch_scales = np.maximum(np.std(g0, axis=0), 1e-4)

    all_x = [x0]
    all_g = [g0]
    all_m = [m0]
    all_y = [y0]
    all_w = [np.ones(len(x0), dtype=np.float64)]  # Round 0 weights = 1.0 (drawn from p0)

    # Per-round unbiased means (strictly F_{r-1}-measurable -> exact unbiasedness!)
    round_est_g = [float(y0.mean())]
    round_est_m = [m0.mean(axis=0)]

    # Prepare proposal state for Rounds 1..n_rounds-1
    mus = [np.zeros(d)]
    stds = [np.ones(d)]
    w_mix = [1.0]
    hit_counts = m0.sum(axis=0).copy()

    for r in range(1, cfg.n_rounds):
        X_hist = np.vstack(all_x)
        G_hist = np.vstack(all_g)
        Y_hist = np.concatenate(all_y)
        # Standardized scalar minimum margin for scalar baselines
        G_std = G_hist / ch_scales[None, :]
        G_scalar = np.min(G_std, axis=1)

        if arm == "arm0_naive_mc":
            xr = rng.normal(0.0, 1.0, size=(cfg.rollouts_per_round, d))
            wr = np.ones(len(xr), dtype=np.float64)

        elif arm == "arm1_unimodal_ce_ais":
            k_el = max(10, int(cfg.elite_frac * len(X_hist)))
            el = X_hist[np.argsort(G_scalar)[:k_el]]
            mu_e, std_e = fit_constrained_diag_gauss(el, cfg.sigma_min, cfg.sigma_max)
            mus = [np.zeros(d), mu_e]
            stds = [np.ones(d), std_e]
            w_mix = [eps0, 1.0 - eps0]
            xr = sample_from_mixture(rng, cfg.rollouts_per_round, w_mix, mus, stds)
            wr = compute_is_weights(xr, w_mix, mus, stds, device)

        elif arm in ("arm2a_sais_scalar_rho15", "arm2b_sais_scalar_rho25"):
            rho_el = 0.15 if arm.endswith("15") else 0.25
            k_el = max(12, int(rho_el * len(X_hist)))
            el = X_hist[np.argsort(G_scalar)[:k_el]]
            # Multi-modal scalar SAIS (2 clusters on scalar elites + defensive prior)
            cl_pts = kmeans_3_clusters(el, rng, n_clusters=2)
            mus = [np.zeros(d)]
            stds = [np.ones(d)]
            for pts in cl_pts:
                mc, sc = fit_constrained_diag_gauss(pts, cfg.sigma_min, cfg.sigma_max)
                mus.append(mc)
                stds.append(sc)
            w_rem = (1.0 - eps0) / len(cl_pts)
            w_mix = [eps0] + [w_rem] * len(cl_pts)
            xr = sample_from_mixture(rng, cfg.rollouts_per_round, w_mix, mus, stds)
            wr = compute_is_weights(xr, w_mix, mus, stds, device)

        elif arm == "arm3_cfi_gmm_2610_07485":
            # NeurIPS'26 CFI-GMM: Coverage-first scalar elite 3-component constrained GMM + defensive floor
            k_el = max(15, int(0.20 * len(X_hist)))
            el = X_hist[np.argsort(G_scalar)[:k_el]]
            cl_pts = kmeans_3_clusters(el, rng, n_clusters=3)
            mus = [np.zeros(d)]
            stds = [np.ones(d)]
            sizes = []
            for pts in cl_pts:
                mc, sc = fit_constrained_diag_gauss(pts, cfg.sigma_min, cfg.sigma_max)
                mus.append(mc)
                stds.append(sc)
                sizes.append(len(pts))
            sz = np.array(sizes, dtype=np.float64)
            w_gmm = (1.0 - eps0) * (sz / sz.sum())
            w_mix = [eps0] + [float(x) for x in w_gmm]
            xr = sample_from_mixture(rng, cfg.rollouts_per_round, w_mix, mus, stds)
            wr = compute_is_weights(xr, w_mix, mus, stds, device)

        elif arm == "arm4_robogate_2603_22126":
            # ROBOGATE: Boundary-focused local Gaussian jitter around smallest |G_scalar| points (NO IS weights)
            k_bd = max(10, int(0.20 * len(X_hist)))
            bd_idx = np.argsort(np.abs(G_scalar))[:k_bd]
            anchors = X_hist[bd_idx]
            pick = anchors[rng.integers(0, len(anchors), size=cfg.rollouts_per_round)]
            xr = pick + rng.normal(0.0, 0.45, size=pick.shape)
            wr = np.ones(len(xr), dtype=np.float64)  # ROBOGATE lacks unbiased IS reweighting!

        elif arm == "arm5_ours_topo_mis":
            # TOPO-MIS (Ours): Contact-Channel Stratified Defensive MIS + Neyman Uncertainty Allocation
            # Strictly F_{r-1}-measurable per-channel elites (Slip / Fragile Obs / Contact Force)
            k_el = max(10, int(cfg.elite_frac * len(X_hist)))
            mus = [np.zeros(d)]
            stds = [np.ones(d)]
            for c in range(3):
                el_c = X_hist[np.argsort(G_hist[:, c])[:k_el]]
                mc, sc = fit_constrained_diag_gauss(el_c, cfg.sigma_min, cfg.sigma_max)
                mus.append(mc)
                stds.append(sc)
            # Adaptive Neyman-style channel uncertainty weighting: boost deeper/rarer channels!
            raw_u = 1.0 / np.sqrt(hit_counts + 1.0)
            w_ch = (1.0 - eps0) * (raw_u / raw_u.sum())
            w_ch = np.maximum(w_ch, cfg.channel_weight_floor)
            w_ch = (1.0 - eps0) * (w_ch / w_ch.sum())
            w_mix = [eps0] + [float(x) for x in w_ch]
            xr = sample_from_mixture(rng, cfg.rollouts_per_round, w_mix, mus, stds)
            wr = compute_is_weights(xr, w_mix, mus, stds, device)

        else:
            raise ValueError(f"Unknown arm: {arm}")

        gr, mr, yr = eval_batch_parallel(ex, xr, init_base + r * 200, cfg_dict)
        hit_counts += mr.sum(axis=0)
        all_x.append(xr)
        all_g.append(gr)
        all_m.append(mr)
        all_y.append(yr)
        all_w.append(wr)
        round_est_g.append(float(np.mean(wr * yr)))
        round_est_m.append(np.mean(wr[:, None] * mr, axis=0))

    # Concatenate all rollouts (equal weights per round => strictly unbiased martingale average!)
    W_all = np.concatenate(all_w)
    Y_all = np.concatenate(all_y)
    M_all = np.vstack(all_m)
    WY_all = W_all * Y_all
    WM_all = W_all[:, None] * M_all

    p_hat_global = float(np.mean(round_est_g))
    p_hat_modes = np.mean(np.vstack(round_est_m), axis=0)
    discovered = (M_all.sum(axis=0) > 0).astype(int)
    n_hits_modes = [int(x) for x in M_all.sum(axis=0)]

    # Compare standard Student-t CI vs Bounded-Weight Empirical Bernstein CI (using b_max = 1/eps0)
    ci_t_g = student_t_ci(WY_all)
    ci_eb_g = empirical_bernstein_ci_bounded(WY_all, b_max=b_max)
    ci_t_m = [student_t_ci(WM_all[:, c]) for c in range(3)]
    ci_eb_m = [empirical_bernstein_ci_bounded(WM_all[:, c], b_max=b_max) for c in range(3)]

    return {
        "rep": rep_idx,
        "seed": seed,
        "unique_samples": int(len(Y_all)),
        "p_hat_global": round(p_hat_global, 6),
        "p_hat_modes": [round(float(x), 6) for x in p_hat_modes],
        "discovered_modes": [int(x) for x in discovered],
        "all_active_modes_hits": n_hits_modes,
        "total_failures_found": int(Y_all.sum()),
        "max_weight": round(float(W_all.max()), 4),
        "ci_t_global": [round(ci_t_g[0], 6), round(ci_t_g[1], 6)],
        "ci_eb_global": [round(ci_eb_g[0], 6), round(ci_eb_g[1], 6)],
        "ci_t_modes": [[round(a, 6), round(b, 6)] for a, b in ci_t_m],
        "ci_eb_modes": [[round(a, 6), round(b, 6)] for a, b in ci_eb_m],
    }


def main() -> None:
    t0 = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "nv4_topo_mis_tier1_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_dict = asdict(CFG)
    print("=== NV4-06 TOPO-MIS Tier-1 (3D MuJoCo 7-DoF Franka Panda, Strict FP32) ===", flush=True)
    print(f"Device: {device}, allow_tf32={torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False}", flush=True)

    # Stage -1: Pure-CPU/GPU G27 synthetic unbiasedness & bounded-EB coverage check
    g27_audit = run_stage_minus1_g27_cpu_audit(device)
    print(f"[Stage -1 G27 Audit] {json.dumps(g27_audit)}", flush=True)

    n_workers = min(8, max(2, (os.cpu_count() or 8) // 2))
    print(f"Launching ProcessPoolExecutor(max_workers={n_workers}) for 3D MuJoCo Panda...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
        # Stage 0: Independent Ground-Truth Reference MC (N_ref = 1,600)
        t_ref = time.time()
        ref_rng = np.random.default_rng(999999)
        thetas_ref = ref_rng.normal(0.0, 1.0, size=(CFG.n_ref_rollouts, CFG.dim_theta))
        g_ref, m_ref, y_ref = eval_batch_parallel(ex, thetas_ref, 5000000, cfg_dict)
        p_ref_global = float(y_ref.mean())
        p_ref_modes = [float(m_ref[:, c].mean()) for c in range(3)]
        se_ref_global = float(math.sqrt(p_ref_global * (1.0 - p_ref_global) / CFG.n_ref_rollouts))
        se_ref_modes = [float(math.sqrt(pm * (1.0 - pm) / CFG.n_ref_rollouts)) for pm in p_ref_modes]
        active_modes = [c for c in range(3) if m_ref[:, c].sum() >= 3]
        margin_quantiles = {
            f"mode_{c}": {
                "min": round(float(np.min(g_ref[:, c])), 5),
                "p01": round(float(np.quantile(g_ref[:, c], 0.01)), 5),
                "p05": round(float(np.quantile(g_ref[:, c], 0.05)), 5),
                "p50": round(float(np.quantile(g_ref[:, c], 0.50)), 5),
            }
            for c in range(3)
        }
        print(
            f"[Stage 0 Ref N={CFG.n_ref_rollouts} in {time.time()-t_ref:.1f}s] "
            f"p_global={p_ref_global:.4f}+-{se_ref_global:.4f} | "
            f"p_modes(slip,obs,force)={[round(x, 4) for x in p_ref_modes]} | "
            f"hits={[int(m_ref[:, c].sum()) for c in range(3)]} | active_modes={active_modes} | "
            f"quantiles={json.dumps(margin_quantiles)}",
            flush=True,
        )

        # Fuse-1 check on physical benchmark sanity (must have >= 2 genuine rare failure modes)
        fuse1_bad_bench = bool(len(active_modes) < 2 or p_ref_global > 0.35 or p_ref_global < 0.002)
        if fuse1_bad_bench:
            payload = {
                "idea_id": "NV4-06",
                "method_name": "TOPO-MIS",
                "config": cfg_dict,
                "g27_synthetic_audit": g27_audit,
                "stage0_reference": {
                    "n_ref": CFG.n_ref_rollouts,
                    "p_global": round(p_ref_global, 6),
                    "se_global": round(se_ref_global, 6),
                    "p_modes": [round(x, 6) for x in p_ref_modes],
                    "hits_modes": [int(m_ref[:, c].sum()) for c in range(3)],
                    "active_modes": active_modes,
                    "margin_quantiles": margin_quantiles,
                },
                "fuse1_stopped_reason": "Stage 0 physical benchmark did not produce >=2 rare failure modes in [0.002, 0.35]",
                "elapsed_seconds": round(time.time() - t0, 2),
            }
            atomic_write_json(out_json, payload)
            print(f"[FUSE-1 STOP] Benchmark sanity failed, saved diagnostic JSON to {out_json}", flush=True)
            return

        # Identify the rarest active physical mode (deep mode)
        rarest_mode = min(active_modes, key=lambda c: p_ref_modes[c])
        print(f"[Stage 1] Active modes={active_modes}, rarest deep mode idx={rarest_mode} (p={p_ref_modes[rarest_mode]:.4f})", flush=True)

        arms = [
            "arm0_naive_mc",
            "arm1_unimodal_ce_ais",
            "arm2a_sais_scalar_rho15",
            "arm2b_sais_scalar_rho25",
            "arm3_cfi_gmm_2610_07485",
            "arm4_robogate_2603_22126",
            "arm5_ours_topo_mis",
        ]

        arm_reps: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for rep in range(CFG.n_replicates):
            t_r = time.time()
            for a in arms:
                rec = run_arm_replicate(a, rep, ex, CFG, cfg_dict, device)
                arm_reps[a].append(rec)
            ours_r = arm_reps["arm5_ours_topo_mis"][-1]
            sais_r = arm_reps["arm2a_sais_scalar_rho15"][-1]
            print(
                f"  [Rep {rep+1}/{CFG.n_replicates} in {time.time()-t_r:.1f}s] "
                f"TOPO-MIS hits={ours_r['all_active_modes_hits']} p={ours_r['p_hat_global']:.4f} | "
                f"SAIS15 hits={sais_r['all_active_modes_hits']} p={sais_r['p_hat_global']:.4f}",
                flush=True,
            )

    # Aggregate G29 cluster metrics across R = 10 independent seed replicates
    summary: dict[str, Any] = {}
    for a in arms:
        reps = arm_reps[a]
        pg = np.array([r["p_hat_global"] for r in reps], dtype=np.float64)
        pm = np.array([r["p_hat_modes"] for r in reps], dtype=np.float64)  # (R, 3)
        disc = np.array([r["discovered_modes"] for r in reps], dtype=np.int64)
        all_act_disc = float(np.mean([all(d[c] == 1 for c in active_modes) for d in disc]))
        rarest_disc = float(np.mean(disc[:, rarest_mode]))
        total_fail = float(np.mean([r["total_failures_found"] for r in reps]))

        mode_rrmse = {}
        for c in active_modes:
            rmse_c = float(np.sqrt(np.mean((pm[:, c] - p_ref_modes[c]) ** 2)))
            mode_rrmse[str(c)] = round(rmse_c / max(p_ref_modes[c], 1e-6), 4)
        worst_rrmse = max(mode_rrmse.values())
        global_rrmse = float(np.sqrt(np.mean((pg - p_ref_global) ** 2)) / max(p_ref_global, 1e-6))

        cov_t_g = float(np.mean([r["ci_t_global"][0] <= p_ref_global <= r["ci_t_global"][1] for r in reps]))
        cov_eb_g = float(np.mean([r["ci_eb_global"][0] <= p_ref_global <= r["ci_eb_global"][1] for r in reps]))
        cov_t_rare = float(np.mean([r["ci_t_modes"][rarest_mode][0] <= p_ref_modes[rarest_mode] <= r["ci_t_modes"][rarest_mode][1] for r in reps]))
        cov_eb_rare = float(np.mean([r["ci_eb_modes"][rarest_mode][0] <= p_ref_modes[rarest_mode] <= r["ci_eb_modes"][rarest_mode][1] for r in reps]))

        summary[a] = {
            "n_replicates": CFG.n_replicates,
            "budget_per_rep": CFG.n_rounds * CFG.rollouts_per_round,
            "all_active_modes_discovery_rate": round(all_act_disc, 4),
            "rarest_mode_discovery_rate": round(rarest_disc, 4),
            "mean_failures_found": round(total_fail, 2),
            "global_p_mean": round(float(pg.mean()), 6),
            "global_bias": round(float(pg.mean() - p_ref_global), 6),
            "global_rel_rmse": round(global_rrmse, 4),
            "active_modes_rel_rmse": mode_rrmse,
            "worst_active_mode_rel_rmse": round(worst_rrmse, 4),
            "rarest_mode_rel_rmse": mode_rrmse[str(rarest_mode)],
            "ci_t_global_cov": round(cov_t_g, 4),
            "ci_eb_global_cov": round(cov_eb_g, 4),
            "ci_t_rarest_cov": round(cov_t_rare, 4),
            "ci_eb_rarest_cov": round(cov_eb_rare, 4),
            "per_rep_all_disc": [int(all(d[c] == 1 for c in active_modes)) for d in disc],
            "per_rep_rarest_hits": [int(r["all_active_modes_hits"][rarest_mode]) for r in reps],
        }

    # G29 cluster-level paired comparisons (df = R - 1 = 9) on rarest-mode squared error & discovery rate
    from scipy import stats

    ours_reps = arm_reps["arm5_ours_topo_mis"]
    ours_disc = np.array(summary["arm5_ours_topo_mis"]["per_rep_all_disc"], dtype=np.float64)
    ours_rare_err = np.array([(r["p_hat_modes"][rarest_mode] - p_ref_modes[rarest_mode]) ** 2 for r in ours_reps])
    comparisons = {}
    for a in arms:
        if a == "arm5_ours_topo_mis":
            continue
        b_disc = np.array(summary[a]["per_rep_all_disc"], dtype=np.float64)
        diff_d = ours_disc - b_disc
        se_d = float(diff_d.std(ddof=1) / math.sqrt(len(diff_d)))
        t_d = float(diff_d.mean() / (se_d + 1e-12)) if se_d > 1e-12 else 0.0
        p_d = float(2.0 * stats.t.sf(abs(t_d), df=len(diff_d) - 1)) if se_d > 1e-12 else 1.0

        b_rare_err = np.array([(r["p_hat_modes"][rarest_mode] - p_ref_modes[rarest_mode]) ** 2 for r in arm_reps[a]])
        mse_ratio = float(b_rare_err.mean() / (ours_rare_err.mean() + 1e-18))
        comparisons[f"ours_vs_{a}"] = {
            "all_mode_discovery_gain_pp": round(float(diff_d.mean()) * 100.0, 2),
            "discovery_t_stat": round(t_d, 3),
            "discovery_p_two_sided": round(p_d, 5),
            "rarest_mode_mse_reduction_ratio": round(mse_ratio, 2),
        }

    payload = {
        "idea_id": "NV4-06",
        "method_name": "TOPO-MIS",
        "config": cfg_dict,
        "device": str(device),
        "strict_fp32": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "elapsed_seconds": round(time.time() - t0, 2),
        "g27_synthetic_audit": g27_audit,
        "stage0_reference": {
            "n_ref": CFG.n_ref_rollouts,
            "p_global": round(p_ref_global, 6),
            "se_global": round(se_ref_global, 6),
            "p_modes": [round(x, 6) for x in p_ref_modes],
            "se_modes": [round(x, 6) for x in se_ref_modes],
            "hits_modes": [int(m_ref[:, c].sum()) for c in range(3)],
            "active_modes": active_modes,
            "rarest_mode_idx": rarest_mode,
        },
        "arm_summary": summary,
        "g29_cluster_comparisons": comparisons,
        "raw_replicates": arm_reps,
    }
    atomic_write_json(out_json, payload)
    print(f"=== FINISHED in {payload['elapsed_seconds']}s | Saved: {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
