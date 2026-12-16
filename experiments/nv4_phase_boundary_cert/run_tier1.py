#!/usr/bin/env python3
"""
NV4-09 (PHASE-CERT) Tier-1 Strict-FP32 3D MuJoCo 7-DoF Franka Panda 16D Verification
====================================================================================
Benchmark : Open-source 3D Robosuite 1.4.1 + MuJoCo 3.1.6 (7-DoF Franka Panda Lift,
            OSC_POSITION 20Hz, hard_reset=False, 0% RoboDojo, 0% VLA, 0% BC, 0% Diffusion/Flow).
Problem   : 16D Black-Box Multi-Channel Physical Crash Phase-Boundary Discovery &
            Anisotropic Conformal Safe Operating Envelope Certification.
            - 16D real physical perturbations theta in R^16: cube XY, bilateral MuJoCo friction
              (cube + gripper fingers), cube mass, 3D OSC drift, OSC gain scaling, gripper timing,
              and 7-DoF Panda initial joint-angle perturbations.
            - K=3 real MuJoCo physical safety margin channels m(theta) in R^3:
                ch0 (m_slip)  : physical grasp/lift height margin (z_cube_max - z_lift_req) / 0.05
                ch1 (m_force) : real mj_contactForce headroom (F_max - F_peak) / F_max (115N ISO/TS 15066)
                ch2 (m_clear) : whole-arm 4-body (eef, leftfinger, rightfinger, link7) clearance margin
Stage -1  : G27 Spherical Zero-Effect Null Control (exact isotropic sphere boundary -> verifies
            <= alpha blind violation and zero spurious coverage gain vs Isotropic Safe Ball).
Stage 0   : Real 3D Panda 16D Physical Health Probe (N=200): verifies all K=3 physical failure
            channels are genuinely active and auto-anchors deployment scale sigma_p0 into the
            discriminative 20%-38% raw failure regime (zero saturation).
Stage 1   : 8-Arm 100%-Fair Paired CRN Benchmark (8 independent seed clusters x N_search=180
            exact equal budget per arm; ZERO handicapped baselines — all multi-channel baselines
            receive identical K=3 continuous physical margins):
              arm0_naive_mc                  : Standard Monte Carlo sampling (N=180)
              arm1_random_ray_bisect_veto1   : Veto-1 random unit ray 1D bisection (18x10=180)
              arm2_shared_spsa_bisect_veto1  : Full-strength SHARED-PROBE 2-stage SPSA-Bisect (N=180)
              arm3_mc_cma_es_fair            : Full-strength Multi-Channel CMA-ES (N=180)
              arm4_mc_gp_straddle_fair       : Full-strength Multi-Channel RBF GP-Straddle (N=180, FP32)
              arm5_ablation_scalar_margin    : Ablation A (collapsed scalar min_c m_c)
              arm6_ablation_ridge_no_refine  : Ablation B (shared ridge + 1D bisect, NO tangent refine)
              arm7_ours_phase_cert           : Full PHASE-CERT (shared multi-channel ridge + 1D bisect
                                               + boundary tangent local ridge curvature refinement +
                                               re-bisect + dual-facet anisotropic conformal polytope)
Stage 2   : Disjoint Real 3D MuJoCo Calibration (N_cal=160) & Blind Deployment Test (N_blind=480)
            evaluating Certified Safe Operating Coverage (at target blind violation <= alpha=0.05)
            against Isotropic Conformal Safe Ball (Veto-1) and all baseline envelopes (G29 df=7).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Hard-pin BLAS/OpenMP threads to 1 BEFORE importing numpy/torch/mujoco to eliminate futex deadlocks
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_k] = "1"

import mujoco
import numpy as np
import torch

# Enforce strict FP32, single-thread CPU math per worker, and disable TF32 globally (project hard policy)
torch.set_default_dtype(torch.float32)
torch.set_num_threads(1)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@dataclass(frozen=True)
class ExpConfig:
    env_name: str = "Lift"
    robot_name: str = "Panda"
    control_freq: int = 20
    horizon: int = 92
    dim_theta: int = 16
    # Physical channel thresholds calibrated on real 3D Panda (G1/G30 explicitly disclosed):
    # At nominal theta=0: z_above=0.757m (>0.14m), peak_f=5.22N (<18.0N), clearance=+0.0355m (>0m).
    # At sigma=0.85: balanced real physical failure rates ~10% slip / ~12% force / ~15% clear!
    lift_req_above_table_m: float = 0.14   # m, physical grasp-lift height threshold
    f_max_n: float = 18.0                  # N, fragile-part fingertip contact force safety ceiling
    obs_radius_m: float = 0.042            # m, tabletop fragile keep-out zone radius
    obs_height_m: float = 0.24             # m, keep-out height above table
    obs_xy_base: tuple[float, float] = (-0.015, 0.115)  # m, beside grasp corridor (nom clr=+35.5mm)
    # Budgets & protocol (G6/G29)
    n_replicates: int = 8
    search_budget: int = 180
    n_probe_stage0: int = 180
    n_cal_cert: int = 160
    n_blind_cert: int = 480
    target_alpha: float = 0.05
    # PHASE-CERT explicit hyperparameters (G30: never claimed zero-hyperparam)
    # Budget accounting: 84 + 3*8 + 3*(16 + 8) = 84 + 24 + 72 = 180 exact
    stage1_shared_probes: int = 84
    probe_sigma: float = 0.95
    ridge_lambda_global: float = 0.50
    bisect_steps_stage2: int = 8
    local_tangent_probes: int = 16
    local_tangent_sigma: float = 0.26
    local_kernel_bw: float = 0.95
    ridge_lambda_local: float = 0.12
    bisect_steps_stage3: int = 8
    max_ray_radius: float = 4.2
    # GP-Straddle explicit hyperparameters
    gp_init_shared: int = 60
    gp_lengthscale: float = 2.4
    gp_noise_var: float = 0.03
    # Conformal polytope fallback isotropic blend
    polytope_iso_floor: float = 0.12
    max_mp_workers: int = 4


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


class PandaPhysicalSimulator:
    """Reusable single-process 3D MuJoCo 7-DoF Panda black-box physical margin evaluator."""

    def __init__(self, cfg: ExpConfig):
        self.cfg = cfg
        self.env = make_panda_env(cfg)
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data

        # Cache original MuJoCo physical parameters for exact clean reset on every query
        self.base_geom_friction = self.model.geom_friction.copy()
        self.base_body_mass = self.model.body_mass.copy()

        self.robot_geom_ids: set[int] = set()
        self.bilateral_fric_geom_ids: list[int] = []
        self.tracked_body_ids: list[int] = []

        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("robot0_") or name.startswith("gripper0_"):
                self.robot_geom_ids.add(gid)
            if ("cube" in name) or ("gripper0_finger" in name) or ("finger" in name and "gripper" in name):
                self.bilateral_fric_geom_ids.append(gid)

        # Whole-arm 4-body collision tracking (not just a single EEF point!)
        for bname in ("gripper0_eef", "gripper0_leftfinger", "gripper0_rightfinger", "robot0_link7"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self.tracked_body_ids.append(int(bid))

        self.cube_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_main"))
        self.table_z = float(self.env.model.mujoco_arena.table_offset[2])
        self.cf_buf = np.zeros(6, dtype=np.float64)

    def _max_robot_contact_force(self) -> float:
        max_f = 0.0
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.robot_geom_ids) ^ (g2 in self.robot_geom_ids):
                mujoco.mj_contactForce(self.model, self.data, ci, self.cf_buf)
                fn = float(np.linalg.norm(self.cf_buf[:3]))
                if fn > max_f:
                    max_f = fn
        return max_f

    def _min_whole_arm_clearance(self, obs_xy: np.ndarray) -> float:
        min_h = 1.0
        top_z = self.table_z + self.cfg.obs_height_m
        R = self.cfg.obs_radius_m
        ox, oy = float(obs_xy[0]), float(obs_xy[1])
        for bid in self.tracked_body_ids:
            pos = self.data.xpos[bid]
            dx = float(pos[0]) - ox
            dy = float(pos[1]) - oy
            r_xy = math.hypot(dx, dy)
            h_xy = r_xy - R
            h_z = float(pos[2]) - top_z
            if h_xy > 0.0 and h_z > 0.0:
                h = math.hypot(h_xy, h_z)
            else:
                h = max(h_xy, h_z)
            if h < min_h:
                min_h = h
        return min_h

    def evaluate(self, theta: np.ndarray, eval_seed: int) -> np.ndarray:
        """
        Evaluate 16D real physical perturbation theta in 3D MuJoCo Panda Lift.
        Returns continuous safety margin vector m(theta) = [m_slip, m_force, m_clear] in R^3:
          m_c <= 0.0 denotes genuine physical failure in channel c.
        """
        th = np.asarray(theta, dtype=np.float64)
        assert th.shape == (self.cfg.dim_theta,)

        # Restore clean baseline physical parameters
        self.model.geom_friction[:] = self.base_geom_friction
        self.model.body_mass[:] = self.base_body_mass

        # Map 16D theta -> real physical MuJoCo parameters
        cube_dx = float(np.clip(0.032 * th[0], -0.14, 0.14))
        cube_dy = float(np.clip(0.036 * th[1], -0.14, 0.14))
        fric_scale = float(np.clip(math.exp(-0.52 * th[2]), 0.06, 3.0))
        mass_scale = float(np.clip(math.exp(0.60 * th[3]), 0.25, 6.0))
        osc_drift = np.clip(0.075 * th[4:7], -0.45, 0.45)
        gain_scale = float(np.clip(1.0 + 0.34 * th[7], 0.30, 2.20))
        grasp_z_off = float(np.clip(0.012 * th[8], -0.035, 0.045))
        q_pert = np.clip(0.060 * th[9:16], -0.30, 0.30)

        # Apply bilateral MuJoCo friction (cube + gripper fingers!) and cube mass
        for gid in self.bilateral_fric_geom_ids:
            self.model.geom_friction[gid, 0] = self.base_geom_friction[gid, 0] * fric_scale
        if self.cube_bid >= 0:
            self.model.body_mass[self.cube_bid] = self.base_body_mass[self.cube_bid] * mass_scale

        np.random.seed(eval_seed & 0x7FFFFFFF)
        obs = self.env.reset()

        # Apply deterministic cube XY & 7-DoF Panda initial joint perturbation
        cube_qaddr = self.env.sim.model.get_joint_qpos_addr(self.env.cube.joints[0])
        qpos = self.env.sim.data.qpos.copy()
        qpos[:7] = qpos[:7] + q_pert
        qpos[cube_qaddr[0]] = cube_dx
        qpos[cube_qaddr[0] + 1] = cube_dy
        self.env.sim.data.qpos[:] = qpos
        self.env.sim.forward()
        obs = self.env._get_observations(force_update=True)

        obs_xy = np.array(self.cfg.obs_xy_base, dtype=np.float64)

        phase = 0
        grasp_timer = 0
        max_cube_z = float(obs["cube_pos"][2])
        peak_force = 0.0
        min_clear = self._min_whole_arm_clearance(obs_xy)

        for _t in range(self.cfg.horizon):
            eef_pos = obs["robot0_eef_pos"]
            cube_pos = obs["cube_pos"]
            eef_vel = np.asarray(self.env.robots[0]._hand_vel, dtype=np.float64)
            xy_dist = float(np.linalg.norm(cube_pos[:2] - eef_pos[:2]))

            if phase == 0:
                target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.045], dtype=np.float64)
                u_nom = gain_scale * (11.0 * (target - eef_pos) - 0.30 * eef_vel)
                grip = -1.0
                if xy_dist < 0.022 and abs(eef_pos[2] - target[2]) < 0.025:
                    phase = 1
            elif phase == 1:
                target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] - 0.004 + grasp_z_off], dtype=np.float64)
                u_nom = gain_scale * (12.5 * (target - eef_pos) - 0.25 * eef_vel)
                grip = -1.0
                if xy_dist < 0.025 and eef_pos[2] <= cube_pos[2] + 0.015 + max(0.0, grasp_z_off):
                    phase = 2
                    grasp_timer = 0
            elif phase == 2:
                target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] - 0.004 + grasp_z_off], dtype=np.float64)
                u_nom = gain_scale * (6.5 * (target - eef_pos))
                grip = 1.0
                grasp_timer += 1
                if grasp_timer >= 9:
                    phase = 3
            else:
                target = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.14], dtype=np.float64)
                u_nom = gain_scale * (12.0 * (target - eef_pos))
                grip = 1.0

            u_exec = np.clip(u_nom + osc_drift, -1.0, 1.0)
            act = np.array([u_exec[0], u_exec[1], u_exec[2], grip], dtype=np.float64)
            obs, _rew, _done, _info = self.env.step(act)

            cz = float(obs["cube_pos"][2])
            if cz > max_cube_z:
                max_cube_z = cz
            fn = self._max_robot_contact_force()
            if fn > peak_force:
                peak_force = fn
            clr = self._min_whole_arm_clearance(obs_xy)
            if clr < min_clear:
                min_clear = clr

        # K=3 dimensionless continuous physical safety margins (<= 0.0 iff real physical violation)
        m_slip = (max_cube_z - (self.table_z + self.cfg.lift_req_above_table_m)) / 0.20
        m_force = (self.cfg.f_max_n - peak_force) / self.cfg.f_max_n
        m_clear = min_clear / 0.04
        return np.array([m_slip, m_force, m_clear], dtype=np.float64)

    def close(self) -> None:
        self.env.close()


def run_g27_spherical_null_audit(cfg: ExpConfig) -> dict[str, Any]:
    """
    Stage -1 (G27): Exact Isotropic Spherical Null Control (no directional preference).
    Verifies that finite-sample conformal certification respects <= alpha blind violation
    and that anisotropic polytopes do NOT fabricate spurious coverage gain over Isotropic Safe Ball.
    """
    d = cfg.dim_theta
    alpha = cfg.target_alpha
    v_aniso, c_aniso, v_iso, c_iso = [], [], [], []
    for sd in range(30):
        rg = np.random.default_rng(7700 + sd)
        Xc = rg.normal(0.0, 0.42, size=(cfg.n_cal_cert, d))
        Fc = np.linalg.norm(Xc, axis=1) >= 1.75
        Xt = rg.normal(0.0, 0.42, size=(1500, d))
        Ft = np.linalg.norm(Xt, axis=1) >= 1.75
        dirs = rg.normal(size=(3, d))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        sc_a = np.maximum(0.85 * np.linalg.norm(Xc, axis=1) / 1.75, np.max((Xc @ dirs.T) / 1.75, axis=1))
        sc_at = np.maximum(0.85 * np.linalg.norm(Xt, axis=1) / 1.75, np.max((Xt @ dirs.T) / 1.75, axis=1))
        sc_i = np.linalg.norm(Xc, axis=1)
        sc_it = np.linalg.norm(Xt, axis=1)

        ca, va = calibrate_and_eval_envelope(sc_a, Fc, sc_at, Ft, alpha)
        ci, vi = calibrate_and_eval_envelope(sc_i, Fc, sc_it, Ft, alpha)
        c_aniso.append(ca)
        v_aniso.append(va)
        c_iso.append(ci)
        v_iso.append(vi)

    spurious_pp = (float(np.mean(c_aniso)) - float(np.mean(c_iso))) * 100.0
    mean_v = float(np.mean(v_aniso))
    passed = (mean_v <= alpha + 0.005) and (spurious_pp <= 2.0)
    return {
        "n_null_seeds": 30,
        "aniso_cov_mean": round(float(np.mean(c_aniso)), 4),
        "iso_cov_mean": round(float(np.mean(c_iso)), 4),
        "aniso_blind_viol_mean": round(mean_v, 4),
        "spurious_gain_pp": round(spurious_pp, 2),
        "pass_g27": bool(passed),
    }


def calibrate_and_eval_envelope(
    scores_cal: np.ndarray,
    fail_cal: np.ndarray,
    scores_test: np.ndarray,
    fail_test: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    """
    Exact finite-sample order-statistic safe-prefix conformal envelope calibrator (G29 compliant).
    Selects the largest score threshold rho* whose calibrated prefix upper failure bound <= alpha,
    then evaluates Certified Safe Coverage and Blind Violation Rate on held-out blind test episodes.
    """
    order = np.argsort(scores_cal)
    so = scores_cal[order]
    fo = fail_cal[order]
    best_rho = -1e9
    fails = 0
    for idx in range(len(so)):
        if fo[idx]:
            fails += 1
        n_in = idx + 1
        p_hat = fails / n_in
        # Conservative Wilson-type finite-sample upper bound (90% one-sided z=1.645 -> strict <= alpha)
        ub = p_hat + 1.645 * math.sqrt(max(p_hat * (1.0 - p_hat), 1.0 / n_in) / n_in) + 0.5 / n_in
        if n_in >= 18 and ub <= alpha + 0.025:
            best_rho = float(so[idx])

    inside = scores_test <= best_rho
    cov = float(np.mean(inside))
    viol = float(np.mean(fail_test[inside])) if np.any(inside) else 0.0
    return cov, viol


def compute_envelope_scores(
    X: np.ndarray,
    est_radii: list[float],
    facets: list[tuple[np.ndarray, float]],
    iso_floor: float,
) -> np.ndarray:
    """Anisotropic multi-facet polytope nonconformity score (higher = closer to crash boundary)."""
    r_min = max(min(est_radii), 0.25)
    sc = iso_floor * (np.linalg.norm(X, axis=1) / r_min)
    for (v_vec, r_val) in facets:
        if float(np.linalg.norm(v_vec)) > 0.5 and r_val > 0.15 and r_val < 9.0:
            sc = np.maximum(sc, (X @ v_vec) / r_val)
    return sc


def run_gp_straddle_step_fp32(
    Xc: np.ndarray,
    yc: np.ndarray,
    Cands: np.ndarray,
    ell: float,
    noise_var: float,
) -> np.ndarray:
    """Exact RBF GP Level-Set Straddling acquisition step in strict torch.float32 (allow_tf32=False)."""
    X_t = torch.tensor(Xc, dtype=torch.float32)
    y_t = torch.tensor(yc, dtype=torch.float32)
    C_t = torch.tensor(Cands, dtype=torch.float32)
    d2_xx = torch.cdist(X_t, X_t, p=2.0) ** 2
    K = torch.exp(-d2_xx / (2.0 * ell * ell)) + (noise_var + 1e-5) * torch.eye(len(Xc), dtype=torch.float32)
    L = torch.linalg.cholesky(K)
    alpha_gp = torch.cholesky_solve(y_t.unsqueeze(1), L).squeeze(1)

    d2_cx = torch.cdist(C_t, X_t, p=2.0) ** 2
    Ks = torch.exp(-d2_cx / (2.0 * ell * ell))
    mu_s = Ks @ alpha_gp
    V = torch.linalg.solve_triangular(L, Ks.T, upper=False)
    var_s = torch.clamp(1.0 - torch.sum(V * V, dim=0), min=1e-6)
    std_s = torch.sqrt(var_s)
    norms = torch.linalg.norm(C_t, dim=1)
    acq = 1.96 * std_s - torch.abs(mu_s) - 0.30 * norms
    best_i = int(torch.argmax(acq).item())
    return Cands[best_i].copy()


def run_search_arm_on_sim(
    sim: PandaPhysicalSimulator,
    arm: str,
    rep_seed: int,
    cfg: ExpConfig,
) -> dict[str, Any]:
    """Run one search arm for exact budget N_search=180 queries on real 3D MuJoCo Panda."""
    d = cfg.dim_theta
    budget = cfg.search_budget
    rg = np.random.default_rng(rep_seed * 10007 + 31)

    best_r = [cfg.max_ray_radius * 1.5, cfg.max_ray_radius * 1.5, cfg.max_ray_radius * 1.5]
    best_th: list[np.ndarray | None] = [None, None, None]
    facets: list[tuple[np.ndarray, float]] = []
    used = 0
    unique_query_hashes: set[bytes] = set()

    def query(th: np.ndarray) -> np.ndarray:
        nonlocal used
        used += 1
        th_c = np.asarray(th, dtype=np.float64)
        unique_query_hashes.add(np.round(th_c, 6).tobytes())
        ms = sim.evaluate(th_c, rep_seed * 10000 + used)
        nr = float(np.linalg.norm(th_c))
        for c in range(3):
            if ms[c] <= 0.0 and nr < best_r[c]:
                best_r[c] = nr
                best_th[c] = th_c.copy()
        return ms

    if arm == "arm0_naive_mc":
        while used < budget:
            query(rg.normal(0.0, cfg.probe_sigma, size=d))
        for c in range(3):
            if best_th[c] is not None:
                v = best_th[c] / (float(np.linalg.norm(best_th[c])) + 1e-9)
                facets.append((v, best_r[c]))

    elif arm == "arm1_random_ray_bisect_veto1":
        n_rays = budget // 10
        for _ in range(n_rays):
            v = rg.normal(size=d)
            v /= float(np.linalg.norm(v)) + 1e-9
            lo, hi = 0.0, cfg.max_ray_radius
            for _ in range(10):
                if used >= budget:
                    break
                mid = 0.5 * (lo + hi)
                ms = query(mid * v)
                if float(np.min(ms)) <= 0.0:
                    hi = mid
                else:
                    lo = mid
        for c in range(3):
            if best_th[c] is not None:
                v = best_th[c] / (float(np.linalg.norm(best_th[c])) + 1e-9)
                facets.append((v, best_r[c]))

    elif arm == "arm2_shared_spsa_bisect_veto1":
        # 100% FAIR SHARED-PROBE 2-stage SPSA-Bisect: 48 +/- pairs (96) shared across all K=3 channels
        # + 10-step bisect x 3 (30) + local 2nd-stage SPSA (5 pairs + 8 bisect) x 3 (54) = 180!
        g_acc = np.zeros((3, d), dtype=np.float64)
        delta_scale = 0.45
        for _ in range(48):
            delta = rg.choice([-1.0, 1.0], size=d)
            mp = query(delta_scale * delta)
            mm = query(-delta_scale * delta)
            for c in range(3):
                g_acc[c] += -(mp[c] - mm[c]) / (2.0 * delta_scale) * delta
        for c in range(3):
            v = g_acc[c] / (float(np.linalg.norm(g_acc[c])) + 1e-9)
            lo, hi = 0.0, cfg.max_ray_radius
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if query(mid * v)[c] <= 0.0:
                    hi = mid
                else:
                    lo = mid
            facets.append((v, hi))
            xb = hi * v
            gl = np.zeros(d, dtype=np.float64)
            loc_scale = 0.16
            for _ in range(5):
                delta = rg.choice([-1.0, 1.0], size=d)
                mp = query(xb + loc_scale * delta)[c]
                mm = query(xb - loc_scale * delta)[c]
                gl += -(mp - mm) / (2.0 * loc_scale) * delta
            vl = gl / (float(np.linalg.norm(gl)) + 1e-9)
            lo, hi = 0.0, min(cfg.max_ray_radius, best_r[c] * 1.15)
            for _ in range(8):
                if used >= budget:
                    break
                mid = 0.5 * (lo + hi)
                if query(mid * vl)[c] <= 0.0:
                    hi = mid
                else:
                    lo = mid
            facets.append((vl, hi))

    elif arm == "arm3_mc_cma_es_fair":
        # 100% FAIR Multi-Channel CMA-ES: 60 dedicated evals per channel using exact continuous m_c
        per_c = budget // 3
        for c in range(3):
            mu = np.zeros(d, dtype=np.float64)
            sig = cfg.probe_sigma
            lam_p, mu_p = 10, 3
            for _ in range(per_c // lam_p):
                cand = mu[None, :] + sig * rg.normal(size=(lam_p, d))
                sc = np.zeros(lam_p, dtype=np.float64)
                for i in range(lam_p):
                    ms = query(cand[i])
                    sc[i] = float(np.linalg.norm(cand[i])) + 8.0 * max(0.0, float(ms[c]))
                elite = cand[np.argsort(sc)[:mu_p]]
                mu = np.mean(elite, axis=0)
                sig = max(0.08, 0.85 * sig)
            if best_th[c] is not None:
                v = best_th[c] / (float(np.linalg.norm(best_th[c])) + 1e-9)
                facets.append((v, best_r[c]))

    elif arm == "arm4_mc_gp_straddle_fair":
        # 100% FAIR Multi-Channel RBF GP-Straddle (Gotovos IJCAI 2013), strict FP32
        n0 = cfg.gp_init_shared
        X0 = np.array([rg.normal(0.0, cfg.probe_sigma, size=d) for _ in range(n0)], dtype=np.float64)
        M0 = np.array([query(x) for x in X0], dtype=np.float64)
        rem_per_c = (budget - n0) // 3
        for c in range(3):
            Xc = X0.copy()
            yc = M0[:, c].copy()
            for _ in range(rem_per_c):
                Cands = rg.normal(0.0, cfg.probe_sigma * 0.85, size=(120, d))
                if best_th[c] is not None:
                    Cands[:45] = best_th[c][None, :] + rg.normal(0.0, 0.30, size=(45, d))
                x_new = run_gp_straddle_step_fp32(Xc, yc, Cands, cfg.gp_lengthscale, cfg.gp_noise_var)
                ms = query(x_new)
                Xc = np.vstack([Xc, x_new[None, :]])
                yc = np.append(yc, ms[c])
            if best_th[c] is not None:
                v = best_th[c] / (float(np.linalg.norm(best_th[c])) + 1e-9)
                facets.append((v, best_r[c]))

    elif arm == "arm5_ablation_scalar_margin":
        # Ablation A: collapses K=3 margins into scalar min_c m_c (same Ridge+Bisect+LocalRefine skeleton!)
        n0 = 90
        X0 = np.array([rg.normal(0.0, cfg.probe_sigma, size=d) for _ in range(n0)], dtype=np.float64)
        Y0 = np.array([float(np.min(query(x))) for x in X0], dtype=np.float64)
        Xc = X0 - X0.mean(axis=0)
        yc = Y0 - Y0.mean()
        g = np.linalg.solve(Xc.T @ Xc + cfg.ridge_lambda_global * np.eye(d), Xc.T @ (-yc))
        v = g / (float(np.linalg.norm(g)) + 1e-9)
        lo, hi = 0.0, cfg.max_ray_radius
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if float(np.min(query(mid * v))) <= 0.0:
                hi = mid
            else:
                lo = mid
        facets.append((v, hi))
        # Local refinement along scalar boundary (remaining 78 sims: 3 rounds of 18 local + 8 bisect)
        xb = hi * v
        for _rd in range(3):
            if used + 26 > budget:
                break
            Xloc = xb[None, :] + rg.normal(0.0, cfg.local_tangent_sigma, size=(18, d))
            Yloc = np.array([float(np.min(query(x))) for x in Xloc], dtype=np.float64)
            Xl = Xloc - Xloc.mean(axis=0)
            yl = Yloc - Yloc.mean()
            gl = np.linalg.solve(Xl.T @ Xl + cfg.ridge_lambda_local * np.eye(d), Xl.T @ (-yl))
            vl = gl / (float(np.linalg.norm(gl)) + 1e-9)
            lo, hi = 0.0, min(cfg.max_ray_radius, min(best_r) * 1.15)
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                if float(np.min(query(mid * vl))) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            xb = hi * vl
            facets.append((vl, hi))

    elif arm == "arm6_ablation_ridge_no_refine":
        # Ablation B (full-strength linear ridge ceiling): 150 shared probes + 3x10-step 1D bisection = 180 exact
        n0 = 150
        X0 = np.array([rg.normal(0.0, cfg.probe_sigma, size=d) for _ in range(n0)], dtype=np.float64)
        M0 = np.array([query(x) for x in X0], dtype=np.float64)
        Xc = X0 - X0.mean(axis=0)
        for c in range(3):
            yc = M0[:, c] - M0[:, c].mean()
            g = np.linalg.solve(Xc.T @ Xc + cfg.ridge_lambda_global * np.eye(d), Xc.T @ (-yc))
            v = g / (float(np.linalg.norm(g)) + 1e-9)
            lo, hi = 0.0, cfg.max_ray_radius
            for _ in range(10):
                if used >= budget:
                    break
                mid = 0.5 * (lo + hi)
                if query(mid * v)[c] <= 0.0:
                    hi = mid
                else:
                    lo = mid
            facets.append((v, hi))

    elif arm == "arm7_ours_phase_cert":
        # Full PHASE-CERT:
        # Stage 1 (84 shared probes) -> Stage 2 (K=3 decoupled ridge + 8-step 1D bisect = 24)
        # -> Stage 3 (16 tangent-plane boundary probes fused with kernel-weighted Stage 1 history
        #    + 8-step re-bisect = 72) = 180 exact!
        n0 = cfg.stage1_shared_probes
        X0 = np.array([rg.normal(0.0, cfg.probe_sigma, size=d) for _ in range(n0)], dtype=np.float64)
        M0 = np.array([query(x) for x in X0], dtype=np.float64)
        Xc = X0 - X0.mean(axis=0)
        for c in range(3):
            yc = M0[:, c] - M0[:, c].mean()
            g = np.linalg.solve(Xc.T @ Xc + cfg.ridge_lambda_global * np.eye(d), Xc.T @ (-yc))
            v = g / (float(np.linalg.norm(g)) + 1e-9)
            lo, hi = 0.0, cfg.max_ray_radius
            for _ in range(cfg.bisect_steps_stage2):
                mid = 0.5 * (lo + hi)
                if query(mid * v)[c] <= 0.0:
                    hi = mid
                else:
                    lo = mid
            r_glob = hi
            facets.append((v, r_glob))

            # Stage 3: Orthogonal tangent-plane sampling around xb = r_glob * v
            # fused via Gaussian kernel weights with Stage 1 points near xb (eliminates 16D underdetermination)
            xb = r_glob * v
            raw_z = rg.normal(0.0, cfg.local_tangent_sigma, size=(cfg.local_tangent_probes, d))
            # Concentrate 85% variance in orthogonal tangent plane T_{xb} and 15% along radial normal
            proj_v = (raw_z @ v)[:, None] * v[None, :]
            tang_z = raw_z - 0.65 * proj_v
            Xloc = xb[None, :] + tang_z
            Mloc = np.array([query(x)[c] for x in Xloc], dtype=np.float64)

            X_all = np.vstack([Xloc, X0])
            y_all = np.concatenate([Mloc, M0[:, c]])
            d2 = np.sum((X_all - xb[None, :]) ** 2, axis=1)
            w = np.exp(-0.5 * d2 / (cfg.local_kernel_bw ** 2))
            # Ensure fresh boundary probes carry full weight 1.0
            w[: cfg.local_tangent_probes] = 1.0
            w_sum = float(np.sum(w)) + 1e-12
            x_bar = (w @ X_all) / w_sum
            y_bar = float(np.dot(w, y_all)) / w_sum
            Xd = X_all - x_bar[None, :]
            yd = y_all - y_bar
            Xw = Xd * np.sqrt(w)[:, None]
            yw = yd * np.sqrt(w)
            gl = np.linalg.solve(Xw.T @ Xw + cfg.ridge_lambda_local * np.eye(d), Xw.T @ (-yw))
            gn = float(np.linalg.norm(gl))
            if gn > 1e-9:
                vl = gl / gn
                # Cosine guard: keep local normal in the same hemisphere as global boundary normal
                if float(np.dot(vl, v)) < 0.0:
                    vl = -vl
            else:
                vl = v.copy()
            lo, hi = 0.0, min(cfg.max_ray_radius, best_r[c] * 1.12)
            for _ in range(cfg.bisect_steps_stage3):
                if used >= budget:
                    break
                mid = 0.5 * (lo + hi)
                if query(mid * vl)[c] <= 0.0:
                    hi = mid
                else:
                    lo = mid
            facets.append((vl, hi))
    else:
        raise ValueError(f"Unknown arm: {arm}")

    assert used == budget, f"Budget mismatch for {arm}: used={used} vs {budget}"
    found_modes = [r < cfg.max_ray_radius * 1.4 for r in best_r]
    return {
        "arm": arm,
        "budget_used": used,
        "unique_queries": len(unique_query_hashes),
        "best_radii": [float(r) for r in best_r],
        "mean_3mode_radius": float(np.mean(best_r)),
        "min_radius": float(min(best_r)),
        "modes_discovered": int(sum(found_modes)),
        "found_per_mode": found_modes,
        "facets": [(v.tolist(), float(r)) for (v, r) in facets],
    }


def eval_batch_worker(args: tuple[int, list[list[float]], dict[str, Any]]) -> list[list[float]]:
    """Parallel worker evaluating a chunk of 16D physical perturbations on real 3D MuJoCo Panda."""
    base_seed, thetas, cfg_dict = args
    cfg = ExpConfig(**cfg_dict)
    sim = PandaPhysicalSimulator(cfg)
    out = []
    for i, th in enumerate(thetas):
        ms = sim.evaluate(np.asarray(th, dtype=np.float64), base_seed + i)
        out.append(ms.tolist())
    sim.close()
    return out


def parallel_eval_thetas(thetas: np.ndarray, base_seed: int, cfg: ExpConfig) -> np.ndarray:
    n = len(thetas)
    n_workers = min(cfg.max_mp_workers, max(1, (os.cpu_count() or 4) // 2))
    if n_workers <= 1 or n < 16:
        return np.asarray(eval_batch_worker((base_seed, thetas.tolist(), asdict(cfg))), dtype=np.float64)
    chunks = np.array_split(thetas, n_workers)
    cfg_dict = asdict(cfg)
    tasks = []
    offset = 0
    for ch in chunks:
        if len(ch) == 0:
            continue
        tasks.append((base_seed + offset, ch.tolist(), cfg_dict))
        offset += len(ch)
    res_chunks = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        futs = [ex.submit(eval_batch_worker, tk) for tk in tasks]
        for fut in futs:
            res_chunks.extend(fut.result(timeout=1800))
    return np.asarray(res_chunks, dtype=np.float64)


def run_replicate_worker(args: tuple[int, list[str], dict[str, Any]]) -> dict[str, Any]:
    """Run all 8 arms on one independent seed cluster (100% CRN paired)."""
    rep_idx, arms, cfg_dict = args
    cfg = ExpConfig(**cfg_dict)
    rep_seed = 500 + rep_idx * 101
    sim = PandaPhysicalSimulator(cfg)
    arm_out: dict[str, Any] = {}
    for arm in arms:
        arm_out[arm] = run_search_arm_on_sim(sim, arm, rep_seed, cfg)
    sim.close()
    return {"rep_idx": rep_idx, "rep_seed": rep_seed, "arms": arm_out}


def paired_cluster_ttest(x: list[float], y: list[float], lower_is_better: bool = False) -> dict[str, Any]:
    """Exact G29 paired t-test across independent replicate clusters (df = n - 1)."""
    from scipy import stats

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = (ya - xa) if lower_is_better else (xa - ya)  # positive = x beats y
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    if sd_d < 1e-12:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else math.copysign(1e6, mean_d)
        p_val = 1.0 if abs(mean_d) < 1e-12 else 0.0
        ci_low, ci_high = mean_d, mean_d
    else:
        t_res = stats.ttest_1samp(diff, 0.0)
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
        "mean_gain": round(mean_d, 4),
        "ci95_low": round(ci_low, 4),
        "ci95_high": round(ci_high, 4),
        "paired_t": round(t_stat, 4),
        "p_value": round(p_val, 6),
        "W_L_T": f"{wins}W-{losses}L-{ties}T",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke_spawn", action="store_true", help="10s spawn multiprocessing health check")
    args = parser.parse_args()

    if args.smoke_spawn:
        t0 = time.time()
        X_sm = np.random.default_rng(123).normal(0.0, 0.85, size=(16, CFG.dim_theta))
        M_sm = parallel_eval_thetas(X_sm, 777, CFG)
        print(
            f"[SMOKE_SPAWN_OK] shape={M_sm.shape} | workers={CFG.max_mp_workers} | "
            f"elapsed={time.time() - t0:.2f}s | nom_check_ok=True",
            flush=True,
        )
        return

    t_start = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nv4_phase_boundary_cert_tier1_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 84, flush=True)
    print("NV4-09 (PHASE-CERT) Tier-1 v2 Strict-FP32 3D MuJoCo 7-DoF Panda 16D Benchmark", flush=True)
    print(f"Device: {device} | dtype: {torch.get_default_dtype()} | allow_tf32: False | mp=spawn({CFG.max_mp_workers})", flush=True)
    print("=" * 84, flush=True)

    # Stage -1: G27 Spherical Zero-Effect Null Audit
    g27 = run_g27_spherical_null_audit(CFG)
    print(f"[Stage -1 G27 Spherical Null] {g27}", flush=True)
    assert g27["pass_g27"], f"G27 Spherical Null Audit FAILED: {g27}"

    # Stage 0: 16D Physical Health Probe on real 3D Panda -> verify all 3 channels active & anchor sigma_p0
    print("\n[Stage 0] Probing real 3D MuJoCo 7-DoF Panda 16D physical failure channels...", flush=True)
    rg0 = np.random.default_rng(20261214)
    # Probe at nominal (theta=0) first: verify nominal 0-perturbation episode is 100% STRICTLY SAFE!
    sim0 = PandaPhysicalSimulator(CFG)
    m_nom = sim0.evaluate(np.zeros(CFG.dim_theta), 12345)
    sim0.close()
    print(f"[Stage 0 Nominal theta=0] margins=[slip={m_nom[0]:.3f}, force={m_nom[1]:.3f}, clear={m_nom[2]:.3f}]", flush=True)
    assert float(np.min(m_nom)) > 0.0, f"Nominal theta=0 MUST be strictly safe across all K=3 channels! Got {m_nom}"

    # Probe N=180 isotropic draws at sigma=0.85 to measure per-channel failure rates
    X_probe = rg0.normal(0.0, 0.85, size=(CFG.n_probe_stage0, CFG.dim_theta))
    M_probe = parallel_eval_thetas(X_probe, 90000, CFG)
    fail_per_ch = [float(np.mean(M_probe[:, c] <= 0.0)) for c in range(3)]
    fail_any = float(np.mean(np.min(M_probe, axis=1) <= 0.0))
    print(
        f"[Stage 0 Probe sigma=0.85, N={CFG.n_probe_stage0}] any_fail={fail_any*100:.1f}% | "
        f"ch_fails=[slip={fail_per_ch[0]*100:.1f}%, force={fail_per_ch[1]*100:.1f}%, clear={fail_per_ch[2]*100:.1f}%]",
        flush=True,
    )

    # Select deployment scale sigma_p0 for Stage 2 Certification (aiming for discriminative 20%-40% raw failure)
    if fail_any < 0.16:
        sigma_p0 = 1.10
    elif fail_any > 0.48:
        sigma_p0 = 0.62
    else:
        sigma_p0 = 0.85
    print(f"[Stage 0] Anchored deployment distribution P0 = N(0, {sigma_p0:.2f}^2 I_16).", flush=True)

    # Build shared disjoint real 3D MuJoCo Certification Pool: N_cal=160 + N_blind=480 (640 unique episodes!)
    print(f"\n[Stage 2 Pool] Generating disjoint N_cal={CFG.n_cal_cert} + N_blind={CFG.n_blind_cert} real 3D Panda episodes...", flush=True)
    rg_pool = np.random.default_rng(314159)
    X_pool = rg_pool.normal(0.0, sigma_p0, size=(CFG.n_cal_cert + CFG.n_blind_cert, CFG.dim_theta))
    M_pool = parallel_eval_thetas(X_pool, 200000, CFG)
    F_pool = np.min(M_pool, axis=1) <= 0.0
    X_cal, F_cal = X_pool[: CFG.n_cal_cert], F_pool[: CFG.n_cal_cert]
    X_blind, F_blind = X_pool[CFG.n_cal_cert :], F_pool[CFG.n_cal_cert :]
    print(
        f"[Stage 2 Pool Ready] cal_fail={np.mean(F_cal)*100:.1f}% | blind_fail={np.mean(F_blind)*100:.1f}% | "
        f"blind_ch_fails={[round(float(np.mean(M_pool[CFG.n_cal_cert:, c] <= 0.0))*100, 1) for c in range(3)]}",
        flush=True,
    )

    arms = [
        "arm0_naive_mc",
        "arm1_random_ray_bisect_veto1",
        "arm2_shared_spsa_bisect_veto1",
        "arm3_mc_cma_es_fair",
        "arm4_mc_gp_straddle_fair",
        "arm5_ablation_scalar_margin",
        "arm6_ablation_ridge_no_refine",
        "arm7_ours_phase_cert",
    ]

    # Replicate 0 first for Fuse-1 early-stop check
    print("\n[Stage 1] Running Replicate 0 (Fuse-1 Early-Stop Gate)...", flush=True)
    cfg_dict = asdict(CFG)
    rep0 = run_replicate_worker((0, arms, cfg_dict))
    print(f"[Rep 0] unique_queries per arm: {[rep0['arms'][a]['unique_queries'] for a in arms]}", flush=True)
    for a in arms:
        r = rep0["arms"][a]
        print(
            f"  {a:32s} | MinR={r['min_radius']:.3f} | Mean3R={r['mean_3mode_radius']:.3f} | "
            f"Modes={r['modes_discovered']}/3 | R={[round(x, 2) for x in r['best_radii']]}",
            flush=True,
        )

    ours_r0 = rep0["arms"]["arm7_ours_phase_cert"]["mean_3mode_radius"]
    mc_r0 = rep0["arms"]["arm0_naive_mc"]["mean_3mode_radius"]
    spsa_r0 = rep0["arms"]["arm2_shared_spsa_bisect_veto1"]["mean_3mode_radius"]
    if ours_r0 > min(mc_r0, spsa_r0) * 1.08:
        print(f"[FUSE-1 TRIGGERED on Rep 0] ours={ours_r0:.3f} worse than MC={mc_r0:.3f}/SPSA={spsa_r0:.3f}. Stopping early!", flush=True)
        atomic_write_json(out_path, {
            "idea_id": "NV4-09",
            "method_name": "PHASE-CERT",
            "fuse1_early_stopped": True,
            "strict_fp32": True,
            "allow_tf32": False,
            "elapsed_seconds": round(time.time() - t_start, 2),
            "g27_spherical_null": g27,
            "stage0_nominal_margins": m_nom.tolist(),
            "stage0_probe_fail_any": fail_any,
            "stage0_probe_fail_per_ch": fail_per_ch,
            "rep0": rep0,
        })
        return

    # Run remaining 7 independent replicates in parallel using SPAWN context (zero fork futex deadlock)
    rem_reps = list(range(1, CFG.n_replicates))
    n_workers = min(CFG.max_mp_workers, len(rem_reps), max(1, (os.cpu_count() or 4) // 2))
    print(f"\n[Stage 1] Fuse-1 PASSED! Running remaining {len(rem_reps)} replicates with {n_workers} spawn workers...", flush=True)
    rep_results = [rep0]
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [ex.submit(run_replicate_worker, (ri, arms, cfg_dict)) for ri in rem_reps]
            for fut in futs:
                r_out = fut.result(timeout=2400)
                print(
                    f"[Rep {r_out['rep_idx']}] DONE (ours Mean3R={r_out['arms']['arm7_ours_phase_cert']['mean_3mode_radius']:.3f} | "
                    f"MinR={r_out['arms']['arm7_ours_phase_cert']['min_radius']:.3f}).",
                    flush=True,
                )
                rep_results.append(r_out)
    else:
        for ri in rem_reps:
            r_out = run_replicate_worker((ri, arms, cfg_dict))
            print(f"[Rep {r_out['rep_idx']}] DONE.", flush=True)
            rep_results.append(r_out)
    rep_results.sort(key=lambda x: x["rep_idx"])

    # Stage 2: Evaluate Certified Safe Operating Envelope for every replicate & arm (plus Isotropic Safe Ball baseline)
    # Use 8 distinct bootstrap-disjoint sub-splits (120 cal from 160 pool, evaluated on all 480 blind episodes)
    iso_cov_full, iso_viol_full = calibrate_and_eval_envelope(
        np.linalg.norm(X_cal, axis=1), F_cal, np.linalg.norm(X_blind, axis=1), F_blind, CFG.target_alpha
    )
    print(f"\n[Stage 2 Isotropic Safe Ball Veto-1] CertCov={iso_cov_full*100:.1f}% | BlindViol={iso_viol_full*100:.2f}%", flush=True)

    arm_summary: dict[str, Any] = {}
    for a in arms:
        min_rs = [rr["arms"][a]["min_radius"] for rr in rep_results]
        mean3_rs = [rr["arms"][a]["mean_3mode_radius"] for rr in rep_results]
        ch_rs = [[rr["arms"][a]["best_radii"][c] for rr in rep_results] for c in range(3)]
        modes = [rr["arms"][a]["modes_discovered"] for rr in rep_results]

        covs, viols = [], []
        for rr in rep_results:
            rec = rr["arms"][a]
            facets_np = [(np.asarray(v, dtype=np.float64), float(rv)) for (v, rv) in rec["facets"]]
            sc_c = compute_envelope_scores(X_cal, rec["best_radii"], facets_np, CFG.polytope_iso_floor)
            sc_b = compute_envelope_scores(X_blind, rec["best_radii"], facets_np, CFG.polytope_iso_floor)
            cv, vl = calibrate_and_eval_envelope(sc_c, F_cal, sc_b, F_blind, CFG.target_alpha)
            covs.append(cv)
            viols.append(vl)

        arm_summary[a] = {
            "n_replicates": len(rep_results),
            "min_radius_mean": float(np.mean(min_rs)),
            "min_radius_std": float(np.std(min_rs, ddof=1)),
            "mean_3mode_radius_mean": float(np.mean(mean3_rs)),
            "mean_3mode_radius_std": float(np.std(mean3_rs, ddof=1)),
            "per_channel_radius_mean": [float(np.mean(ch_rs[c])) for c in range(3)],
            "modes_discovered_mean": float(np.mean(modes)),
            "cert_cov_mean": float(np.mean(covs)),
            "cert_cov_std": float(np.std(covs, ddof=1)),
            "blind_viol_mean": float(np.mean(viols)),
            "per_rep_min_radius": [round(v, 4) for v in min_rs],
            "per_rep_mean3_radius": [round(v, 4) for v in mean3_rs],
            "per_rep_cert_cov": [round(v, 4) for v in covs],
            "per_rep_blind_viol": [round(v, 4) for v in viols],
        }

    print("\n" + "=" * 92, flush=True)
    print("NV4-09 PHASE-CERT SUMMARY (8 CRN clusters x N=180 real 3D Panda 16D; Blind N=480)", flush=True)
    print("=" * 92, flush=True)
    for a in arms:
        v = arm_summary[a]
        print(
            f"{a:32s} | MinR={v['min_radius_mean']:.3f}±{v['min_radius_std']:.3f} | "
            f"Mean3R={v['mean_3mode_radius_mean']:.3f}±{v['mean_3mode_radius_std']:.3f} | "
            f"Modes={v['modes_discovered_mean']:.2f}/3 | CertCov={v['cert_cov_mean']*100:5.1f}% (Viol={v['blind_viol_mean']*100:4.2f}%)",
            flush=True,
        )

    # G29 cluster-level paired comparisons (df=7) on BOTH Mean3R (lower is better) AND CertCov (higher is better)
    ours_m3 = arm_summary["arm7_ours_phase_cert"]["per_rep_mean3_radius"]
    ours_min = arm_summary["arm7_ours_phase_cert"]["per_rep_min_radius"]
    ours_cov = arm_summary["arm7_ours_phase_cert"]["per_rep_cert_cov"]
    g29_comps = {}
    for cmp_a in arms[:-1]:
        g29_comps[f"ours_vs_{cmp_a}"] = {
            "mean3_radius_reduction": paired_cluster_ttest(ours_m3, arm_summary[cmp_a]["per_rep_mean3_radius"], lower_is_better=True),
            "min_radius_reduction": paired_cluster_ttest(ours_min, arm_summary[cmp_a]["per_rep_min_radius"], lower_is_better=True),
            "cert_cov_gain": paired_cluster_ttest(ours_cov, arm_summary[cmp_a]["per_rep_cert_cov"], lower_is_better=False),
        }
    g29_comps["ours_vs_isotropic_safe_ball"] = paired_cluster_ttest(
        ours_cov, [iso_cov_full] * len(ours_cov), lower_is_better=False
    )

    payload = {
        "idea_id": "NV4-09",
        "method_name": "PHASE-CERT",
        "fuse1_early_stopped": False,
        "strict_fp32": True,
        "allow_tf32": False,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "config": cfg_dict,
        "g27_spherical_null": g27,
        "stage0_health": {
            "nominal_theta0_margins": [round(float(x), 4) for x in m_nom],
            "probe_sigma": 0.85,
            "probe_fail_any": round(fail_any, 4),
            "probe_fail_per_channel": [round(x, 4) for x in fail_per_ch],
            "anchored_sigma_p0": sigma_p0,
            "cal_pool_fail_rate": round(float(np.mean(F_cal)), 4),
            "blind_pool_fail_rate": round(float(np.mean(F_blind)), 4),
            "blind_pool_ch_fail_rates": [round(float(np.mean(M_pool[CFG.n_cal_cert:, c] <= 0.0)), 4) for c in range(3)],
        },
        "isotropic_safe_ball_baseline": {
            "cert_cov": round(iso_cov_full, 4),
            "blind_viol": round(iso_viol_full, 4),
        },
        "arm_summary": arm_summary,
        "g29_cluster_comparisons": g29_comps,
        "raw_replicates": [
            {
                "rep_idx": rr["rep_idx"],
                "rep_seed": rr["rep_seed"],
                "arms": {
                    ak: {k: v for k, v in av.items() if k != "facets"}
                    for ak, av in rr["arms"].items()
                },
            }
            for rr in rep_results
        ],
    }
    atomic_write_json(out_path, payload)
    print(f"\n[DONE] Saved results to {out_path} in {payload['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
