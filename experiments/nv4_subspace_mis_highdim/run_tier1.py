#!/usr/bin/env python3
"""
NV4-07 (SUBSPACE-MIS) Tier-1 Strict-FP32 16D High-Dim 3D MuJoCo 7-DoF Franka Panda Stress Testing
==================================================================================================
Core Discovery (from NV4-06 empirical failure in 6D):
  In realistic high-dimensional robotic domain randomization (d = 16 physical parameters:
  friction, mass, object XY, fragile obstacle offset, lateral wind, approach stiffness/Z-bias,
  7-DoF joint dampings, controller gain), full-dimensional AIS (SAIS 2508.00210, CFI-GMM 2610.07485,
  CE-AIS, Full-Dim TOPO-MIS) fits all d coordinates from finite samples and suffers severe
  nuisance-dimension likelihood-ratio variance blowup—often underperforming Naive MC!
  Meanwhile, single scalar active-subspace IS (Scalar-AS-IS, cf. 2603.01763) collapses onto the
  shallowest mode when heterogeneous contact failures lie along orthogonal physical directions.

Method (SUBSPACE-MIS):
  For each physical contact failure channel c in {Slip, Fragile-Obs, Contact-Force}, estimate a
  strictly F_{r-1}-measurable unit active direction v_c in R^d via regularized ridge margin gradient,
  and tilt ONLY along the 1D projection z_c = v_c^T theta while keeping the (d-1)-dim orthogonal
  complement strictly at the prior N(0, I). Exact Balance-Heuristic density ratio:
      q(x)/p0(x) = eps0 + sum_c w_c * N(v_c^T x; mu_c, sig_c^2) / N(v_c^T x; 0, 1)
  is STRICTLY O(1) independent of ambient dimension d, strictly unbiased, bounded by W <= 1/eps0,
  and paired with Bounded-Weight Empirical Bernstein 95% CIs (G27/G29 compliant, G30 explicit).

7-Arm Equal-Budget Benchmark (B = 320 rollouts/trial x R = 10 independent seed clusters, FP32):
  arm0_naive_mc (Veto-1), arm1_unimodal_ce_ais, arm2_sais_fulldim_2508_00210,
  arm3_cfi_gmm_2610_07485, arm4_scalar_as_is_2603_01763, arm5_fulldim_topo_mis (ablation),
  arm6_ours_subspace_mis (Ours).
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

torch.set_default_dtype(torch.float32)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@dataclass(frozen=True)
class SubspaceMisConfig:
    # Pre-registered fixed 3D physical benchmark constants (G1/G5/G30)
    env_name: str = "Lift"
    robot_name: str = "Panda"
    control_freq: int = 20
    horizon: int = 120
    dim_theta: int = 16              # Realistic 16D Sim-to-Real physical domain randomization
    # Pre-registered fixed physical failure thresholds (calibrated from NV4-06 Stage 0 quantiles)
    lift_success_m: float = 0.040    # Mode 0: Slip / drop failure
    obs_radius_m: float = 0.038      # Mode 1: Fragile glass cylinder radius (m)
    obs_height_m: float = 0.240
    obs_base_lat_m: float = 0.048
    f_max_n: float = 115.0           # Mode 2: ISO/TS 15066 transient contact force cap (N)
    # Reference truth & equal budget
    n_ref_rollouts: int = 1600
    n_replicates: int = 10           # R = 10 independent seed clusters (G29)
    n_rounds: int = 4                # Round 0 prior + Rounds 1..3 F_{r-1}-adapted
    rollouts_per_round: int = 80     # B = 320 rollouts/trial (needed for clean 16D ridge fit)
    # Explicit SUBSPACE-MIS hyperparameters (G30: fully disclosed)
    defensive_eps: float = 0.20      # Owen defensive prior floor -> bounded W <= 5.0
    channel_weight_floor: float = 0.16
    elite_frac: float = 0.15
    ridge_lambda: float = 6.0        # L2 regularization for 16D active direction estimation
    tilt_mu_min: float = 0.60
    tilt_mu_max: float = 3.20
    tilt_sig_min: float = 0.70
    tilt_sig_max: float = 1.30
    fulldim_sig_min: float = 0.55
    fulldim_sig_max: float = 1.45
    base_seed: int = 202607


CFG = SubspaceMisConfig()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# =============================================================================
# 16D Real-Physics 3D MuJoCo 7-DoF Franka Panda Evaluator
# =============================================================================
_WORKER_ENV = None
_WORKER_ROBOT_GEOMS: set[int] = set()
_WORKER_FINGER_GEOM_IDS: list[int] = []
_WORKER_BASE_FINGER_FRIC: np.ndarray | None = None
_WORKER_CUBE_GEOM_IDS: list[int] = []
_WORKER_CUBE_BODY_ID: int = -1
_WORKER_BASE_CUBE_MASS: float = 0.0
_WORKER_BASE_CUBE_FRIC: np.ndarray | None = None
_WORKER_BASE_DOF_DAMP: np.ndarray | None = None


def _init_worker(cfg_dict: dict[str, Any]) -> None:
    global _WORKER_ENV, _WORKER_ROBOT_GEOMS, _WORKER_FINGER_GEOM_IDS, _WORKER_BASE_FINGER_FRIC
    global _WORKER_CUBE_GEOM_IDS, _WORKER_CUBE_BODY_ID, _WORKER_BASE_CUBE_MASS
    global _WORKER_BASE_CUBE_FRIC, _WORKER_BASE_DOF_DAMP
    import robosuite as rs
    from robosuite.controllers import load_controller_config

    cfg = SubspaceMisConfig(**cfg_dict)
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
    r_geoms, f_geoms, c_geoms = set(), [], []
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
    _WORKER_BASE_DOF_DAMP = model.dof_damping[:7].copy()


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


def eval_single_theta_16d(args: tuple[np.ndarray, int, dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate one 16D Sim-to-Real physical perturbation theta ~ N(0, I_16):
      theta[0]     : cube + gripper finger friction degradation -> Mode 0 (Slip)
      theta[1]     : cube mass multiplier -> coupled to Mode 0 (Slip)
      theta[2,3]   : cube initial placement XY
      theta[4]     : fragile obstacle lateral shift -> Mode 1 (Fragile Obs)
      theta[5,6]   : lateral wind/execution drift XY -> coupled to Mode 1
      theta[7]     : downward approach stiffness & Z-sensor overshoot -> Mode 2 (Force Spike > 115N)
      theta[8..14] : 7-DoF Panda arm joint damping randomization (real hardware uncertainty)
      theta[15]    : horizontal OSC proportional gain scaling
    """
    theta, init_idx, cfg_dict = args
    cfg = SubspaceMisConfig(**cfg_dict)
    env = _WORKER_ENV
    model = env.sim.model._model

    fric_scale = float(np.clip(math.exp(-1.15 * float(theta[0])), 0.008, 2.0))
    mass_scale = float(np.clip(math.exp(0.65 * float(theta[1])), 0.4, 8.0))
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
    if _WORKER_BASE_DOF_DAMP is not None:
        for j in range(7):
            d_scale = float(np.clip(math.exp(0.18 * float(theta[8 + j])), 0.5, 2.0))
            model.dof_damping[j] = float(_WORKER_BASE_DOF_DAMP[j]) * d_scale

    grasp_off_xy = np.array([0.0110 * float(theta[0]), 0.004 * float(theta[1])], dtype=np.float64)
    kp_xy_scale = float(np.clip(math.exp(0.10 * float(theta[15])), 0.75, 1.35))

    np.random.seed(int(init_idx) % (2**31 - 1))
    obs = env.reset()
    cube_dx = float(np.clip(0.018 * float(theta[2]), -0.06, 0.06))
    cube_dy = float(np.clip(0.022 * float(theta[3]), -0.07, 0.07))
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

    corr_dir = cube0[:2] - eef0[:2]
    corr_unit = corr_dir / (float(np.linalg.norm(corr_dir)) + 1e-9)
    perp_unit = np.array([-corr_unit[1], corr_unit[0]], dtype=np.float64)
    lat_offset = cfg.obs_base_lat_m - 0.016 * float(theta[4])
    obs_xy = eef0[:2] + 0.45 * corr_dir + lat_offset * perp_unit
    d_oc = float(np.linalg.norm(obs_xy - cube0[:2]))
    if d_oc < cfg.obs_radius_m + 0.028:
        obs_xy = cube0[:2] + (cfg.obs_radius_m + 0.028) * (obs_xy - cube0[:2]) / (d_oc + 1e-9)

    kp_z_descend = float(np.clip(11.0 * math.exp(0.42 * float(theta[7])), 4.0, 35.0))
    z_overshoot = max(0.0, 0.016 * (float(theta[7]) - 0.8))
    drift_xy = np.array([0.018 * float(theta[5]), 0.010 * float(theta[6])], dtype=np.float64)

    phase, grasp_timer = 0, 0
    max_cube_lift, min_obs_clear, peak_force = 0.0, 0.50, 0.0

    for _t in range(cfg.horizon):
        eef_pos = obs["robot0_eef_pos"]
        cube_pos = obs["cube_pos"]
        perc_cube_xy = cube_pos[:2] + grasp_off_xy
        xy_dist = float(np.linalg.norm(perc_cube_xy - eef_pos[:2]))

        if phase == 0:
            tgt = np.array([perc_cube_xy[0], perc_cube_xy[1], cube_pos[2] + 0.032], dtype=np.float64)
            u = np.array([11.5 * kp_xy_scale * (tgt[0] - eef_pos[0]),
                          11.5 * kp_xy_scale * (tgt[1] - eef_pos[1]),
                          11.5 * (tgt[2] - eef_pos[2])], dtype=np.float64)
            grip = -1.0
            if xy_dist < 0.022 and abs(eef_pos[2] - tgt[2]) < 0.022:
                phase = 1
        elif phase == 1:
            tgt = np.array([perc_cube_xy[0], perc_cube_xy[1], cube_pos[2] - 0.008 - z_overshoot], dtype=np.float64)
            u = np.array([12.0 * kp_xy_scale * (tgt[0] - eef_pos[0]),
                          12.0 * kp_xy_scale * (tgt[1] - eef_pos[1]),
                          kp_z_descend * (tgt[2] - eef_pos[2])], dtype=np.float64)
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
    f_slip, f_obs, f_force = int(g_slip <= 0.0), int(g_obs <= 0.0), int(g_force <= 0.0)
    return {
        "margins": [round(g_slip, 6), round(g_obs, 6), round(g_force, 6)],
        "modes": [f_slip, f_obs, f_force],
        "fail_any": int(f_slip or f_obs or f_force),
    }


# =============================================================================
# Strict-FP32 Subspace & Full-Dim Importance Sampling Math
# =============================================================================
def log_1d_gauss(z: np.ndarray, mu: float, sig: float) -> np.ndarray:
    return -0.5 * math.log(2.0 * math.pi * sig * sig) - 0.5 * ((z - mu) / sig) ** 2


def log_diag_gauss_torch(x: np.ndarray, mu: np.ndarray, std: np.ndarray, device: torch.device) -> np.ndarray:
    xt = torch.from_numpy(x.astype(np.float32)).to(device=device, dtype=torch.float32)
    mt = torch.from_numpy(mu.astype(np.float32)).to(device=device, dtype=torch.float32)
    st = torch.from_numpy(std.astype(np.float32)).to(device=device, dtype=torch.float32)
    d = xt.shape[1]
    lp = -0.5 * d * math.log(2.0 * math.pi) - torch.sum(torch.log(st)) - 0.5 * torch.sum(((xt - mt) / st) ** 2, dim=1)
    return lp.cpu().numpy().astype(np.float64)


def fulldim_is_weights(
    x: np.ndarray, w_mix: list[float], mus: list[np.ndarray], stds: list[np.ndarray], device: torch.device
) -> np.ndarray:
    d = x.shape[1]
    lp0 = log_diag_gauss_torch(x, np.zeros(d), np.ones(d), device)
    stacked = np.vstack([
        math.log(max(w_j, 1e-12)) + log_diag_gauss_torch(x, m_j, s_j, device)
        for w_j, m_j, s_j in zip(w_mix, mus, stds)
    ])
    mmax = np.max(stacked, axis=0)
    lq = mmax + np.log(np.sum(np.exp(stacked - mmax[None, :]), axis=0))
    return np.exp(lp0 - lq)


def estimate_active_dir_ridge_torch(X: np.ndarray, g_c: np.ndarray, lam: float, device: torch.device) -> np.ndarray:
    """Strictly F_{r-1}-measurable L2-regularized ridge active direction using robust clipped margin rank/z-score."""
    # Clip extreme margin outliers (e.g. stiff force spikes) to prevent one huge spike from hijacking direction!
    g_lo, g_hi = float(np.quantile(g_c, 0.02)), float(np.quantile(g_c, 0.98))
    g_clip = np.clip(g_c, g_lo, g_hi)
    Xt = torch.from_numpy(X.astype(np.float32)).to(device=device, dtype=torch.float32)
    yt = torch.from_numpy((-(g_clip - g_clip.mean())).astype(np.float32)).to(device=device, dtype=torch.float32)
    Xc = Xt - Xt.mean(dim=0, keepdim=True)
    d = Xc.shape[1]
    A = Xc.T @ Xc + float(lam) * torch.eye(d, device=device, dtype=torch.float32)
    b = Xc.T @ yt
    w = torch.linalg.solve(A, b)
    wn = float(torch.linalg.norm(w).item())
    if wn < 1e-8:
        v = np.zeros(d, dtype=np.float64)
        v[0] = 1.0
        return v
    return (w / wn).cpu().numpy().astype(np.float64)


def sample_rank1_tilted_mixture(
    rng: np.random.Generator,
    n: int,
    d: int,
    eps0: float,
    w_ch: list[float],
    vs: list[np.ndarray],
    mu_zs: list[float],
    sig_zs: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample from defensive rank-1 active-subspace mixture and return (x, exact_weights).
    Orthogonal (d-1)-dim complement stays strictly N(0, I) -> exact unit nuisance likelihood ratio!
    """
    w_all = [eps0] + w_ch
    cnts = rng.multinomial(n, w_all)
    parts = []
    if cnts[0] > 0:
        parts.append(rng.normal(0.0, 1.0, size=(int(cnts[0]), d)))
    for c in range(len(vs)):
        nc = int(cnts[c + 1])
        if nc > 0:
            z_raw = rng.normal(0.0, 1.0, size=(nc, d))
            z_perp = z_raw - np.outer(z_raw @ vs[c], vs[c])
            z_tilt = rng.normal(mu_zs[c], sig_zs[c], size=nc)
            parts.append(z_perp + np.outer(z_tilt, vs[c]))
    x = np.vstack(parts)
    rng.shuffle(x)
    # Exact O(1)-dimensional Balance-Heuristic ratio q(x)/p0(x)
    ratio = np.full(len(x), eps0, dtype=np.float64)
    for c in range(len(vs)):
        zc = x @ vs[c]
        ratio += w_ch[c] * np.exp(log_1d_gauss(zc, mu_zs[c], sig_zs[c]) - log_1d_gauss(zc, 0.0, 1.0))
    return x, 1.0 / ratio


def fit_constrained_diag_gauss(samples: np.ndarray, smin: float, smax: float) -> tuple[np.ndarray, np.ndarray]:
    mu = samples.mean(axis=0)
    std = np.clip(samples.std(axis=0, ddof=1) if len(samples) > 1 else np.ones(samples.shape[1]), smin, smax)
    return mu, std


def kmeans_clusters(x: np.ndarray, rng: np.random.Generator, k: int) -> list[np.ndarray]:
    n = len(x)
    if n < k * 3:
        return [x]
    centers = [x[int(rng.integers(0, n))]]
    for _ in range(1, k):
        dists = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(x[int(rng.choice(n, p=dists / (dists.sum() + 1e-12)))])
    c_arr = np.vstack(centers)
    for _ in range(10):
        labels = np.argmin(np.stack([np.sum((x - c) ** 2, axis=1) for c in c_arr], axis=1), axis=1)
        for j in range(k):
            pts = x[labels == j]
            if len(pts) > 0:
                c_arr[j] = pts.mean(axis=0)
    out = [x[labels == j] for j in range(k) if np.sum(labels == j) >= 3]
    return out if out else [x]


def empirical_bernstein_ci(vals: np.ndarray, b_max: float, alpha: float = 0.05) -> tuple[float, float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return max(0.0, m - b_max), min(1.0, m + b_max)
    v = float(np.var(vals, ddof=1))
    lt = math.log(4.0 / alpha)
    rad = math.sqrt(2.0 * v * lt / n) + (7.0 * b_max * lt) / (3.0 * (n - 1))
    return max(0.0, m - rad), min(1.0, m + rad)


def student_t_ci(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    from scipy import stats
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return max(0.0, m), min(1.0, m)
    se = float(np.std(vals, ddof=1) / math.sqrt(n))
    tc = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return max(0.0, m - tc * se), min(1.0, m + tc * se)


def run_stage_minus1_g27_audit(device: torch.device) -> dict[str, Any]:
    """<2s G27/G29 16D synthetic unbiasedness & dimension-invariance audit."""
    rng = np.random.default_rng(20261214)
    d = 16
    p_true = 0.5 * math.erfc(2.35 / math.sqrt(2.0))
    eps0 = 0.20
    v_hat = np.zeros(d); v_hat[0] = 0.8; v_hat[1] = 0.6
    ests, cov_eb = [], 0
    for _ in range(200):
        x, w = sample_rank1_tilted_mixture(rng, 200, d, eps0, [1.0 - eps0], [v_hat], [2.35], [0.90])
        y = ((x @ v_hat) > 2.35).astype(np.float64)
        wy = w * y
        ests.append(float(wy.mean()))
        lo, hi = empirical_bernstein_ci(wy, b_max=1.0 / eps0)
        if lo <= p_true <= hi:
            cov_eb += 1
    m_est = float(np.mean(ests))
    return {
        "dim_d": d,
        "p_true": round(p_true, 6),
        "est_mean": round(m_est, 6),
        "abs_bias": round(abs(m_est - p_true), 6),
        "bounded_eb_95ci_cov": round(cov_eb / 200.0, 4),
        "pass_g27": bool(abs(m_est - p_true) < 0.0006 and (cov_eb / 200.0) >= 0.94),
    }


def eval_batch(ex: ProcessPoolExecutor, thetas: np.ndarray, init_off: int, cfg_dict: dict[str, Any]):
    outs = list(ex.map(eval_single_theta_16d, [(thetas[i], init_off + i, cfg_dict) for i in range(len(thetas))]))
    return (
        np.array([o["margins"] for o in outs], dtype=np.float64),
        np.array([o["modes"] for o in outs], dtype=np.float64),
        np.array([o["fail_any"] for o in outs], dtype=np.float64),
    )


def sample_fulldim_mixture(rng: np.random.Generator, n: int, w_mix: list[float], mus: list[np.ndarray], stds: list[np.ndarray]) -> np.ndarray:
    cnts = rng.multinomial(n, w_mix)
    x = np.vstack([rng.normal(mus[j], stds[j], size=(int(cnts[j]), len(mus[j]))) for j in range(len(w_mix)) if cnts[j] > 0])
    rng.shuffle(x)
    return x


def run_arm_replicate(
    arm: str,
    rep_idx: int,
    ex: ProcessPoolExecutor,
    cfg: SubspaceMisConfig,
    cfg_dict: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    seed = cfg.base_seed + rep_idx * 1009
    rng = np.random.default_rng(seed)
    d = cfg.dim_theta
    eps0 = cfg.defensive_eps
    b_max = 1.0 / eps0

    # Shared Round-0 CRN prior samples across all 7 arms
    x0 = rng.normal(0.0, 1.0, size=(cfg.rollouts_per_round, d))
    init_base = seed * 1000
    g0, m0, y0 = eval_batch(ex, x0, init_base, cfg_dict)
    ch_scales = np.maximum(np.std(g0, axis=0), 1e-4)

    all_x, all_g, all_m, all_y, all_w = [x0], [g0], [m0], [y0], [np.ones(len(x0), dtype=np.float64)]
    round_est_g = [float(y0.mean())]
    round_est_m = [m0.mean(axis=0)]
    hit_counts = m0.sum(axis=0).copy()

    for r in range(1, cfg.n_rounds):
        Xh = np.vstack(all_x)
        Gh = np.vstack(all_g)
        G_scalar = np.min(Gh / ch_scales[None, :], axis=1)

        if arm == "arm0_naive_mc":
            xr = rng.normal(0.0, 1.0, size=(cfg.rollouts_per_round, d))
            wr = np.ones(len(xr), dtype=np.float64)

        elif arm == "arm1_unimodal_ce_ais":
            el = Xh[np.argsort(G_scalar)[:max(12, int(cfg.elite_frac * len(Xh)))]]
            mu_e, std_e = fit_constrained_diag_gauss(el, cfg.fulldim_sig_min, cfg.fulldim_sig_max)
            mus, stds, wm = [np.zeros(d), mu_e], [np.ones(d), std_e], [eps0, 1.0 - eps0]
            xr = sample_fulldim_mixture(rng, cfg.rollouts_per_round, wm, mus, stds)
            wr = fulldim_is_weights(xr, wm, mus, stds, device)

        elif arm == "arm2_sais_fulldim_2508_00210":
            el = Xh[np.argsort(G_scalar)[:max(16, int(0.20 * len(Xh)))]]
            cls = kmeans_clusters(el, rng, k=2)
            mus, stds = [np.zeros(d)], [np.ones(d)]
            for pts in cls:
                mc, sc = fit_constrained_diag_gauss(pts, cfg.fulldim_sig_min, cfg.fulldim_sig_max)
                mus.append(mc); stds.append(sc)
            wm = [eps0] + [(1.0 - eps0) / len(cls)] * len(cls)
            xr = sample_fulldim_mixture(rng, cfg.rollouts_per_round, wm, mus, stds)
            wr = fulldim_is_weights(xr, wm, mus, stds, device)

        elif arm == "arm3_cfi_gmm_2610_07485":
            el = Xh[np.argsort(G_scalar)[:max(18, int(0.22 * len(Xh)))]]
            cls = kmeans_clusters(el, rng, k=3)
            mus, stds, szs = [np.zeros(d)], [np.ones(d)], []
            for pts in cls:
                mc, sc = fit_constrained_diag_gauss(pts, cfg.fulldim_sig_min, cfg.fulldim_sig_max)
                mus.append(mc); stds.append(sc); szs.append(len(pts))
            sz = np.array(szs, dtype=np.float64)
            wm = [eps0] + [float(v) for v in (1.0 - eps0) * (sz / sz.sum())]
            xr = sample_fulldim_mixture(rng, cfg.rollouts_per_round, wm, mus, stds)
            wr = fulldim_is_weights(xr, wm, mus, stds, device)

        elif arm == "arm4_scalar_as_is_2603_01763":
            # Strongest de-embodied baseline: Single Scalar Active-Subspace Rank-1 Tilted IS
            v_s = estimate_active_dir_ridge_torch(Xh, G_scalar, cfg.ridge_lambda, device)
            zs = Xh @ v_s
            el_z = zs[np.argsort(G_scalar)[:max(12, int(cfg.elite_frac * len(Xh)))]]
            mu_z = float(np.clip(el_z.mean(), cfg.tilt_mu_min, cfg.tilt_mu_max))
            sig_z = float(np.clip(el_z.std(ddof=1), cfg.tilt_sig_min, cfg.tilt_sig_max))
            xr, wr = sample_rank1_tilted_mixture(rng, cfg.rollouts_per_round, d, eps0, [1.0 - eps0], [v_s], [mu_z], [sig_z])

        elif arm == "arm5_fulldim_topo_mis":
            # Ablation (NV4-06): Full-dimensional per-channel MIS (suffers 16D nuisance-dim variance!)
            k_el = max(12, int(cfg.elite_frac * len(Xh)))
            mus, stds = [np.zeros(d)], [np.ones(d)]
            for c in range(3):
                mc, sc = fit_constrained_diag_gauss(Xh[np.argsort(Gh[:, c])[:k_el]], cfg.fulldim_sig_min, cfg.fulldim_sig_max)
                mus.append(mc); stds.append(sc)
            raw_u = 1.0 / np.sqrt(hit_counts + 1.0)
            w_ch = np.maximum((1.0 - eps0) * (raw_u / raw_u.sum()), cfg.channel_weight_floor)
            w_ch = (1.0 - eps0) * (w_ch / w_ch.sum())
            wm = [eps0] + [float(x) for x in w_ch]
            xr = sample_fulldim_mixture(rng, cfg.rollouts_per_round, wm, mus, stds)
            wr = fulldim_is_weights(xr, wm, mus, stds, device)

        elif arm == "arm6_ours_subspace_mis":
            # SUBSPACE-MIS (Ours): Per-channel Rank-1 Active-Subspace Tilted Defensive MIS + Neyman allocation
            k_el = max(12, int(cfg.elite_frac * len(Xh)))
            vs, mu_zs, sig_zs = [], [], []
            for c in range(3):
                vc = estimate_active_dir_ridge_torch(Xh, Gh[:, c], cfg.ridge_lambda, device)
                zs = Xh @ vc
                el_z = zs[np.argsort(Gh[:, c])[:k_el]]
                vs.append(vc)
                mu_zs.append(float(np.clip(el_z.mean(), cfg.tilt_mu_min, cfg.tilt_mu_max)))
                sig_zs.append(float(np.clip(el_z.std(ddof=1), cfg.tilt_sig_min, cfg.tilt_sig_max)))
            raw_u = 1.0 / np.sqrt(hit_counts + 1.0)
            w_ch = np.maximum((1.0 - eps0) * (raw_u / raw_u.sum()), cfg.channel_weight_floor)
            w_ch = [float(x) for x in (1.0 - eps0) * (w_ch / w_ch.sum())]
            xr, wr = sample_rank1_tilted_mixture(rng, cfg.rollouts_per_round, d, eps0, w_ch, vs, mu_zs, sig_zs)

        else:
            raise ValueError(arm)

        gr, mr, yr = eval_batch(ex, xr, init_base + r * 200, cfg_dict)
        hit_counts += mr.sum(axis=0)
        all_x.append(xr); all_g.append(gr); all_m.append(mr); all_y.append(yr); all_w.append(wr)
        round_est_g.append(float(np.mean(wr * yr)))
        round_est_m.append(np.mean(wr[:, None] * mr, axis=0))

    W_all = np.concatenate(all_w)
    Y_all = np.concatenate(all_y)
    M_all = np.vstack(all_m)
    WY_all = W_all * Y_all
    WM_all = W_all[:, None] * M_all

    p_hat_g = float(np.mean(round_est_g))
    p_hat_m = np.mean(np.vstack(round_est_m), axis=0)
    ci_t_g = student_t_ci(WY_all)
    ci_eb_g = empirical_bernstein_ci(WY_all, b_max=b_max)
    ci_t_m = [student_t_ci(WM_all[:, c]) for c in range(3)]
    ci_eb_m = [empirical_bernstein_ci(WM_all[:, c], b_max=b_max) for c in range(3)]

    return {
        "rep": rep_idx,
        "seed": seed,
        "unique_samples": int(len(Y_all)),
        "p_hat_global": round(p_hat_g, 6),
        "p_hat_modes": [round(float(x), 6) for x in p_hat_m],
        "discovered_modes": [int(x > 0) for x in M_all.sum(axis=0)],
        "hits_modes": [int(x) for x in M_all.sum(axis=0)],
        "total_failures_found": int(Y_all.sum()),
        "max_weight": round(float(W_all.max()), 4),
        "ess_ratio": round(float((W_all.sum() ** 2) / (len(W_all) * np.sum(W_all ** 2) + 1e-12)), 4),
        "ci_t_global": [round(ci_t_g[0], 6), round(ci_t_g[1], 6)],
        "ci_eb_global": [round(ci_eb_g[0], 6), round(ci_eb_g[1], 6)],
        "ci_t_modes": [[round(a, 6), round(b, 6)] for a, b in ci_t_m],
        "ci_eb_modes": [[round(a, 6), round(b, 6)] for a, b in ci_eb_m],
    }


def main() -> None:
    t0 = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "nv4_subspace_mis_tier1_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_dict = asdict(CFG)
    print("=== NV4-07 SUBSPACE-MIS Tier-1 (16D 3D MuJoCo 7-DoF Panda, Strict FP32) ===", flush=True)
    print(f"Device: {device}, allow_tf32={torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False}", flush=True)

    g27_audit = run_stage_minus1_g27_audit(device)
    print(f"[Stage -1 G27 Audit 16D] {json.dumps(g27_audit)}", flush=True)

    n_workers = min(8, max(2, (os.cpu_count() or 8) // 2))
    print(f"Launching ProcessPoolExecutor(max_workers={n_workers})...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
        t_ref = time.time()
        ref_rng = np.random.default_rng(777777)
        thetas_ref = ref_rng.normal(0.0, 1.0, size=(CFG.n_ref_rollouts, CFG.dim_theta))
        g_ref, m_ref, y_ref = eval_batch(ex, thetas_ref, 8000000, cfg_dict)
        p_ref_g = float(y_ref.mean())
        p_ref_m = [float(m_ref[:, c].mean()) for c in range(3)]
        se_ref_g = float(math.sqrt(p_ref_g * (1.0 - p_ref_g) / CFG.n_ref_rollouts))
        se_ref_m = [float(math.sqrt(pm * (1.0 - pm) / CFG.n_ref_rollouts)) for pm in p_ref_m]
        active_modes = [c for c in range(3) if m_ref[:, c].sum() >= 3]
        print(
            f"[Stage 0 Ref N={CFG.n_ref_rollouts} in {time.time()-t_ref:.1f}s] "
            f"p_global={p_ref_g:.4f}+-{se_ref_g:.4f} | p_modes={[round(x, 4) for x in p_ref_m]} | "
            f"hits={[int(m_ref[:, c].sum()) for c in range(3)]} | active={active_modes}",
            flush=True,
        )

        if len(active_modes) < 2 or p_ref_g > 0.35 or p_ref_g < 0.002:
            atomic_write_json(out_json, {
                "idea_id": "NV4-07", "fuse1_stopped": True, "p_global": p_ref_g, "p_modes": p_ref_m,
                "hits": [int(m_ref[:, c].sum()) for c in range(3)], "elapsed_seconds": round(time.time() - t0, 2)
            })
            print("[FUSE-1 STOP] Benchmark sanity failed.", flush=True)
            return

        rarest = min(active_modes, key=lambda c: p_ref_m[c])
        arms = [
            "arm0_naive_mc",
            "arm1_unimodal_ce_ais",
            "arm2_sais_fulldim_2508_00210",
            "arm3_cfi_gmm_2610_07485",
            "arm4_scalar_as_is_2603_01763",
            "arm5_fulldim_topo_mis",
            "arm6_ours_subspace_mis",
        ]
        arm_reps: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for rep in range(CFG.n_replicates):
            tr = time.time()
            for a in arms:
                arm_reps[a].append(run_arm_replicate(a, rep, ex, CFG, cfg_dict, device))
            o = arm_reps["arm6_ours_subspace_mis"][-1]
            m_rec = arm_reps["arm0_naive_mc"][-1]
            print(
                f"  [Rep {rep+1}/{CFG.n_replicates} in {time.time()-tr:.1f}s] "
                f"SUBSPACE-MIS hits={o['hits_modes']} p={o['p_hat_global']:.4f} ess={o['ess_ratio']:.2f} | "
                f"MC hits={m_rec['hits_modes']} p={m_rec['p_hat_global']:.4f}",
                flush=True,
            )

    from scipy import stats

    summary: dict[str, Any] = {}
    for a in arms:
        reps = arm_reps[a]
        pg = np.array([r["p_hat_global"] for r in reps], dtype=np.float64)
        pm = np.array([r["p_hat_modes"] for r in reps], dtype=np.float64)
        disc = np.array([r["discovered_modes"] for r in reps], dtype=np.int64)
        m_rrmse = {str(c): round(float(np.sqrt(np.mean((pm[:, c] - p_ref_m[c]) ** 2)) / max(p_ref_m[c], 1e-6)), 4) for c in active_modes}
        summary[a] = {
            "n_replicates": CFG.n_replicates,
            "budget_per_rep": CFG.n_rounds * CFG.rollouts_per_round,
            "all_active_modes_discovery_rate": round(float(np.mean([all(d[c] == 1 for c in active_modes) for d in disc])), 4),
            "rarest_mode_discovery_rate": round(float(np.mean(disc[:, rarest])), 4),
            "mean_failures_found": round(float(np.mean([r["total_failures_found"] for r in reps])), 2),
            "mean_rarest_hits": round(float(np.mean([r["hits_modes"][rarest] for r in reps])), 2),
            "mean_ess_ratio": round(float(np.mean([r["ess_ratio"] for r in reps])), 4),
            "global_p_mean": round(float(pg.mean()), 6),
            "global_bias": round(float(pg.mean() - p_ref_g), 6),
            "global_rel_rmse": round(float(np.sqrt(np.mean((pg - p_ref_g) ** 2)) / max(p_ref_g, 1e-6)), 4),
            "active_modes_rel_rmse": m_rrmse,
            "worst_active_mode_rel_rmse": round(max(m_rrmse.values()), 4),
            "rarest_mode_rel_rmse": m_rrmse[str(rarest)],
            "ci_t_global_cov": round(float(np.mean([r["ci_t_global"][0] <= p_ref_g <= r["ci_t_global"][1] for r in reps])), 4),
            "ci_eb_global_cov": round(float(np.mean([r["ci_eb_global"][0] <= p_ref_g <= r["ci_eb_global"][1] for r in reps])), 4),
            "ci_t_rarest_cov": round(float(np.mean([r["ci_t_modes"][rarest][0] <= p_ref_m[rarest] <= r["ci_t_modes"][rarest][1] for r in reps])), 4),
            "ci_eb_rarest_cov": round(float(np.mean([r["ci_eb_modes"][rarest][0] <= p_ref_m[rarest] <= r["ci_eb_modes"][rarest][1] for r in reps])), 4),
        }

    # G29 cluster-level paired comparisons (df = 9) on log squared error & absolute error across R=10 clusters
    ours_reps = arm_reps["arm6_ours_subspace_mis"]
    ours_g_se = np.array([(r["p_hat_global"] - p_ref_g) ** 2 for r in ours_reps])
    ours_r_se = np.array([(r["p_hat_modes"][rarest] - p_ref_m[rarest]) ** 2 for r in ours_reps])
    ours_r_ae = np.sqrt(ours_r_se)
    comparisons = {}
    for a in arms:
        if a == "arm6_ours_subspace_mis":
            continue
        b_reps = arm_reps[a]
        b_g_se = np.array([(r["p_hat_global"] - p_ref_g) ** 2 for r in b_reps])
        b_r_se = np.array([(r["p_hat_modes"][rarest] - p_ref_m[rarest]) ** 2 for r in b_reps])
        b_r_ae = np.sqrt(b_r_se)
        diff_ae = b_r_ae - ours_r_ae  # > 0 means Ours has lower error
        se_ae = float(diff_ae.std(ddof=1) / math.sqrt(len(diff_ae)))
        t_ae = float(diff_ae.mean() / (se_ae + 1e-12)) if se_ae > 1e-12 else 0.0
        p_ae = float(2.0 * stats.t.sf(abs(t_ae), df=len(diff_ae) - 1)) if se_ae > 1e-12 else 1.0
        comparisons[f"ours_vs_{a}"] = {
            "global_mse_reduction_ratio": round(float(b_g_se.mean() / (ours_g_se.mean() + 1e-18)), 2),
            "rarest_mse_reduction_ratio": round(float(b_r_se.mean() / (ours_r_se.mean() + 1e-18)), 2),
            "rarest_abs_err_diff_paired_t": round(t_ae, 3),
            "rarest_abs_err_diff_p_two_sided": round(p_ae, 5),
            "wins_on_rarest_ae": int(np.sum(ours_r_ae < b_r_ae)),
            "losses_on_rarest_ae": int(np.sum(ours_r_ae > b_r_ae)),
        }

    payload = {
        "idea_id": "NV4-07",
        "method_name": "SUBSPACE-MIS",
        "config": cfg_dict,
        "device": str(device),
        "strict_fp32": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "elapsed_seconds": round(time.time() - t0, 2),
        "g27_synthetic_audit": g27_audit,
        "stage0_reference": {
            "n_ref": CFG.n_ref_rollouts,
            "p_global": round(p_ref_g, 6),
            "se_global": round(se_ref_g, 6),
            "p_modes": [round(x, 6) for x in p_ref_m],
            "se_modes": [round(x, 6) for x in se_ref_m],
            "hits_modes": [int(m_ref[:, c].sum()) for c in range(3)],
            "active_modes": active_modes,
            "rarest_mode_idx": rarest,
        },
        "arm_summary": summary,
        "g29_cluster_comparisons": comparisons,
        "raw_replicates": arm_reps,
    }
    atomic_write_json(out_json, payload)
    print(f"=== FINISHED in {payload['elapsed_seconds']}s | Saved: {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
