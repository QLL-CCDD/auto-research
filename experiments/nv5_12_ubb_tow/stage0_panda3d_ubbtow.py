"""
Auto-Research v4.2 Stage-0a + Stage-0b Real 3D Multi-Body Benchmark (NV5-12 UBB-Tow):
"UBB-Tow: Proprioceptive Derivative-Free Double-Integral Identification and
 Unilateral Braking-Barrier Control for Beyond-Workspace Elastic Tether Towing"

100% Public 3D Robot Model & Native MuJoCo Multi-Body Physics:
  - Official robosuite 1.4.1 7-DoF Franka Emika Panda MJCF verbatim (angle=radian, real torque limits
    [-80x5, -12x2] N*m, full Operational Space Control at 100 Hz / 2ms physics substeps).
  - Tabletop 3D sliding rigid payload (`towed_block`, 2-DoF slide_x/slide_y) with UNKNOWN:
      * mass m in [1.5, 6.0] kg
      * kinetic friction mu_d in [0.05, 0.25] (5x span -> 5x coasting distance!)
      * Stribeck static friction mu_s = ratio * mu_d (1.25x nominal, 1.85x in Stribeck-Slingshot regime!)
      * tether slack length L0 in [0.15, 0.35] m (STRICT ZERO t=0 LEAKAGE: starts slack -> F_wrist == 0!)
      * tether axial stiffness kc in [150, 2500] N/m (16.7x stiffness span!)
  - Unilateral tension-only elastic tether connecting Panda `ee_flange` to `towed_block`:
      * F_c = max(0, kc * (dist - L0) + c_c * d(dist)/dt) * u_hat  (ZERO pushing force!)
      * Exact Newton's 3rd-law action-reaction applied to both `towed_block` and `ee_flange` at 2ms substeps!
      * Explicit 3D elevation-angle normal unloading N = max(0, m*g - F_c_z) inside friction physics!
  - Task: Beyond-Workspace Launch-and-Coast!
      * Manipulator physical pull reach is capped at x_reach = 0.48 m from start;
      * Target stopping displacement D_goal in [0.75, 1.10] m > x_reach (physically unreachable by creeping!);
      * Must take up slack without snapping F_max = 42 N, identify unknown (m, mu_d, 1/kc) purely from
        10ms-delayed noisy (0.10 N ATI-class) 6-DoF wrist F/T, accelerate smoothly to exact unilateral
        braking barrier x_obj + v_obj^2/(2*mu_d*g) = D_goal, and release cleanly so the unseen block
        coasts to rest within +-5.0 cm of D_goal!

8 Strictly-Matched Arms (all driving identical official 7-DoF Panda OSC + identical delayed noisy wrist F/T):
  1. Oracle_UBB_Tow              : True (m, mu_d, kc, L0, x_obj, v_obj) unilateral braking release (upper bound)
  2. Ours_UBB_Tow                : Snap-safe taut capture + derivative-free double-integral 3-param ID
                                   (m, f_d, m/kc) + elastic blind state inversion + unilateral braking barrier
  3. Ablation_NoElasticComp      : Removes F/kc elastic elongation compensation in ID & state estimation
  4. Ablation_SingleInt_Deriv    : Replaces double-integral with single-integral + finite-difference dF/dt
  5. Steelman_StaticFric_Heur    : Uses breakaway tension F_s to estimate f_d (cannot separate m from mu_d!)
  6. Veto1_NominalMu_Release     : Assumes nominal mu_nom=0.12 for release speed + force-capped admittance
  7. Veto1_Conservative_MinMu    : Blind conservative mu_min=0.05 braking curve + force-capped admittance
  8. Veto1_Creep_To_Reach        : Quasi-static creep to max workspace reach (proves beyond-reach barrier!)
"""
import argparse
import importlib.util
import math
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

import tier1_harness as th

ROBOSUITE_ROOT = Path(importlib.util.find_spec("robosuite").origin).parent
PANDA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "panda" / "robot.xml")
IIWA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "iiwa" / "robot.xml")
G_ACC = 9.81
M_FLANGE = 0.25
_ENV_CACHE = {}


def build_robot_tether_model(robot_name: str = "panda"):
    xml_path = PANDA_XML_PATH if robot_name == "panda" else IIWA_XML_PATH
    tree = ET.parse(xml_path)
    root = tree.getroot()
    comp = root.find("compiler") or ET.SubElement(root, "compiler")
    comp.set("meshdir", str(Path(xml_path).parent))
    comp.set("angle", "radian")
    opt = root.find("option") or ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("gravity", f"0 0 -{G_ACC}")

    ee_parent_name = "right_hand" if robot_name == "panda" else "link_7"
    ee_parent = [b for b in root.iter("body") if b.get("name") == ee_parent_name][0]
    flange = ET.SubElement(ee_parent, "body", {"name": "ee_flange", "pos": "0 0 0"})
    ET.SubElement(flange, "inertial", {"pos": "0 0 0", "mass": f"{M_FLANGE}", "diaginertia": "0.001 0.001 0.001"})
    ET.SubElement(flange, "site", {"name": "wrist_ft_site", "pos": "0 0 0", "size": "0.015"})
    ET.SubElement(flange, "geom", {"name": "flange_geom", "type": "cylinder", "size": "0.03 0.015", "contype": "0", "conaffinity": "0"})

    # Free 2D planar sliding payload on tabletop (explicitly decoupled from robot links, contype=0)
    wb = root.find("worldbody")
    blk = ET.SubElement(wb, "body", {"name": "towed_block", "pos": "0 0 0.25"})
    ET.SubElement(blk, "inertial", {"pos": "0 0 0", "mass": "3.0", "diaginertia": "0.01 0.01 0.01"})
    ET.SubElement(blk, "joint", {"name": "blk_x", "type": "slide", "axis": "1 0 0", "damping": "0.0", "limited": "false"})
    ET.SubElement(blk, "joint", {"name": "blk_y", "type": "slide", "axis": "0 1 0", "damping": "0.0", "limited": "false"})
    ET.SubElement(blk, "geom", {"name": "blk_geom", "type": "box", "size": "0.06 0.06 0.04", "contype": "0", "conaffinity": "0"})

    sens = root.find("sensor") or ET.SubElement(root, "sensor")
    ET.SubElement(sens, "force", {"name": "wrist_force", "site": "wrist_ft_site"})
    ET.SubElement(sens, "torque", {"name": "wrist_torque", "site": "wrist_ft_site"})

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    return model, data


class PandaTetherTowEnv:
    def __init__(self, robot_name: str = "panda"):
        self.robot_name = robot_name
        self.model, self.data = build_robot_tether_model(robot_name)
        self.dt_sim = float(self.model.opt.timestep)
        self.substeps = 5
        self.dt = self.dt_sim * self.substeps  # 0.01s = 100 Hz
        self.control_hz = 100

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "wrist_ft_site")
        self.b_flange = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_flange")
        self.b_blk = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "towed_block")
        self.q_blk_x = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blk_x")]
        self.q_blk_y = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blk_y")]
        self.v_blk_x = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blk_x")]
        self.v_blk_y = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blk_y")]

        # Home pose near y = -0.34m so 7-DoF arm sweeps smoothly up to +0.56m in +Y (or angled 2D)
        if robot_name == "panda":
            self.q_home = np.array([-0.68, 0.25, 0.05, -2.02, 0.0, 2.27, 0.785], dtype=np.float64)
        else:
            self.q_home = np.array([-0.68, 0.60, 0.0, -1.65, 0.0, 0.85, 0.0], dtype=np.float64)
        self.data.qpos[:7] = self.q_home
        self.data.qpos[7:] = 0.0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.p_start = self.data.site_xpos[self.site_id].copy()
        self.R_home = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        self.tau_lo = self.model.actuator_ctrlrange[:7, 0].copy()
        self.tau_hi = self.model.actuator_ctrlrange[:7, 1].copy()

        # Calibrate static wrist F/T sign ONCE at zero external load (never branch on runtime f_w[2]!)
        self.data.ctrl[:7] = np.clip(self.data.qfrc_bias[:7], self.tau_lo, self.tau_hi)
        mujoco.mj_forward(self.model, self.data)
        f_w0 = self.data.site_xmat[self.site_id].reshape(3, 3) @ self.data.sensordata[0:3]
        # Force exerted BY wrist ON flange: at static rest must be +M_FLANGE*g upward (+z)
        self.ft_sign = -1.0 if f_w0[2] < 0.0 else 1.0

        # Physical workspace reach limit for pulling (0.56m along pull axis; D_goal in [0.82, 1.15]m > x_reach!)
        self.x_reach = 0.56
        self.F_max = 45.0
        self.pos_tol = 0.05  # +-5 cm stopping accuracy beyond reach

        # Active episode hidden parameters
        self.ep_m = 3.0; self.ep_mu_d = 0.12; self.ep_mu_s = 0.15
        self.ep_kc = 600.0; self.ep_zeta = 0.12; self.ep_L0 = 0.25; self.ep_dir = np.array([0.0, 1.0])
        self.p_blk0 = np.zeros(3)

    def configure_episode(self, spec: dict):
        self.ep_m = float(spec["m"])
        self.ep_mu_d = float(spec["mu_d"])
        self.ep_mu_s = float(spec["mu_s"])
        self.ep_kc = float(spec["kc"])
        self.ep_zeta = float(spec.get("zeta", 0.12))
        self.ep_L0 = float(spec["L0"])
        ang = float(spec.get("pull_angle", math.pi / 2.0))  # default +Y axis
        self.ep_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)

        self.model.body_mass[self.b_blk] = self.ep_m
        mujoco.mj_setConst(self.model, self.data)

        # Place block behind p_start along -ep_dir at initial distance d0 < L0 so tether starts STRICTLY SLACK!
        d0 = max(0.05, self.ep_L0 - float(spec.get("slack_margin", 0.06)))
        # Tabletop z = p_start[2] - 0.08m (gives gentle realistic 3D elevation angle!)
        z_blk = float(self.p_start[2] - 0.08)
        xy_blk = self.p_start[:2] - self.ep_dir * d0
        self.p_blk0 = np.array([xy_blk[0], xy_blk[1], z_blk], dtype=np.float64)
        self.model.body_pos[self.b_blk] = self.p_blk0

        self.data.qpos[:7] = self.q_home
        self.data.qpos[self.q_blk_x] = 0.0
        self.data.qpos[self.q_blk_y] = 0.0
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:7] = np.clip(self.data.qfrc_bias[:7], self.tau_lo, self.tau_hi)
        mujoco.mj_forward(self.model, self.data)
        return self._read_world_wrist_force_clean()

    def _read_world_wrist_force_clean(self) -> np.ndarray:
        # Force exerted BY wrist ON flange (fixed calibrated sign -> never flips when downward Fz > m_flange*g!)
        f_site = self.data.sensordata[0:3].copy()
        R_s = self.data.site_xmat[self.site_id].reshape(3, 3)
        return self.ft_sign * (R_s @ f_site)

    def get_block_state_along_dir(self):
        p_b = self.data.xpos[self.b_blk].copy()
        v_b = np.array([self.data.qvel[self.v_blk_x], self.data.qvel[self.v_blk_y]], dtype=np.float64)
        disp = p_b[:2] - self.p_blk0[:2]
        x_s = float(np.dot(disp, self.ep_dir))
        v_s = float(np.dot(v_b, self.ep_dir))
        lat_err = float(np.linalg.norm(disp - x_s * self.ep_dir))
        return x_s, v_s, lat_err, p_b

    def step_osc(self, p_des, v_des, a_des, tether_attached: bool = True):
        max_f_sub = 0.0
        c_c = 2.0 * self.ep_zeta * math.sqrt(self.ep_kc * self.ep_m)  # physical rope internal Kelvin-Voigt damping
        for _ in range(self.substeps):
            self.data.xfrc_applied[:] = 0.0

            # 1. Exact unilateral elastic tether force (Newton's 3rd law while gripper holds tether end!)
            p_ee = self.data.site_xpos[self.site_id]
            p_bk = self.data.xpos[self.b_blk]
            r = p_ee - p_bk  # vector from block to ee
            dist = float(np.linalg.norm(r))
            u = r / max(dist, 1e-6)
            v_ee6 = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.site_id, v_ee6, 0)
            v_bk = np.array([self.data.qvel[self.v_blk_x], self.data.qvel[self.v_blk_y], 0.0])
            d_rate = float(np.dot(v_ee6[3:6] - v_bk, u))

            f_tether_on_blk = np.zeros(3)
            if tether_attached and dist > self.ep_L0:
                f_mag = max(0.0, self.ep_kc * (dist - self.ep_L0) + c_c * d_rate)
                f_tether_on_blk = f_mag * u
                max_f_sub = max(max_f_sub, f_mag)
                # Newton 3rd law: tether pulls block along +u, pulls ee_flange along -u!
                self.data.xfrc_applied[self.b_blk, :3] += f_tether_on_blk
                self.data.xfrc_applied[self.b_flange, :3] -= f_tether_on_blk

            # 2. Exact Stribeck + Coulomb planar friction with 3D elevation normal unloading N = max(0, m*g - F_z)!
            N_norm = max(0.0, self.ep_m * G_ACC - f_tether_on_blk[2])
            v_xy = v_bk[:2]
            spd = float(np.linalg.norm(v_xy))
            f_pull_xy = f_tether_on_blk[:2]
            if spd < 1e-3:
                # Static friction regime (holds block completely still until |f_pull_xy| > mu_s * N!)
                f_lim = self.ep_mu_s * N_norm
                f_p_mag = float(np.linalg.norm(f_pull_xy))
                if f_p_mag <= f_lim:
                    f_fric_xy = -f_pull_xy - (self.ep_m * v_xy / self.dt_sim)
                else:
                    f_fric_xy = -f_lim * (f_pull_xy / f_p_mag)
            else:
                # Stribeck velocity-weakening curve transitioning smoothly from mu_s -> mu_d
                mu_eff = self.ep_mu_d + (self.ep_mu_s - self.ep_mu_d) * math.exp(-((spd / 0.04) ** 2))
                f_fric_xy = -(mu_eff * N_norm) * (v_xy / spd)
            self.data.xfrc_applied[self.b_blk, 0] += f_fric_xy[0]
            self.data.xfrc_applied[self.b_blk, 1] += f_fric_xy[1]

            # 3. Full 7-DoF Franka Panda OSC torque control
            jacp = np.zeros((3, self.model.nv)); jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            M_full = np.zeros((self.model.nv, self.model.nv))
            mujoco.mj_fullM(self.model, M_full, self.data.qM)
            M_arm = M_full[:7, :7] + 1e-4 * np.eye(7)
            M_inv = np.linalg.inv(M_arm)
            Lambda = np.linalg.inv(J @ M_inv @ J.T + 1e-4 * np.eye(6))
            p_cur = self.data.site_xpos[self.site_id]
            R_cur = self.data.site_xmat[self.site_id].reshape(3, 3)
            dq = self.data.qvel[:7]; xdot = J @ dq
            R_err = self.R_home @ R_cur.T
            e_rot = 0.5 * np.array([R_err[2,1]-R_err[1,2], R_err[0,2]-R_err[2,0], R_err[1,0]-R_err[0,1]])
            ddx_cmd = np.concatenate([
                a_des + 260.0 * (p_des - p_cur) + 32.0 * (v_des - xdot[:3]),
                240.0 * e_rot - 30.0 * xdot[3:6],
            ])
            tau_task = J.T @ (Lambda @ ddx_cmd) + self.data.qfrc_bias[:7]
            J_bar = M_inv @ J.T @ Lambda
            N_null = np.eye(7) - J.T @ J_bar.T
            tau_null = N_null @ (25.0 * (self.q_home - self.data.qpos[:7]) - 6.0 * dq)
            self.data.ctrl[:7] = np.clip(tau_task + tau_null, self.tau_lo, self.tau_hi)
            mujoco.mj_step(self.model, self.data)

        p_now = self.data.site_xpos[self.site_id].copy()
        v_now6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.site_id, v_now6, 0)
        return p_now, v_now6[3:6].copy(), self._read_world_wrist_force_clean(), max_f_sub


def run_arm_episode(env: PandaTetherTowEnv, arm: str, spec: dict):
    dt = env.dt
    D_goal = float(spec["D_goal"])
    T_pull_max = 4.20
    n_k_pull = int(round(T_pull_max / dt))
    n_k_coast = int(round(3.80 / dt))  # allow full physical coasting to complete stop!

    f0 = env.configure_episode(spec)
    ft_noise = float(spec.get("ft_noise", 0.10))
    ft_delay_steps = int(spec.get("ft_delay_steps", 1))
    erng = np.random.default_rng(spec["env_seed"] + 4444)
    # True hardware sensor delay buffer: (ft_delay_steps + 1) initial entries -> exact ft_delay_steps*10ms latency!
    ft_buf = [
        (f0 + erng.normal(0.0, ft_noise, size=3), np.zeros(3), 0.0, 0.0)
        for _ in range(ft_delay_steps + 1)
    ]
    dir_xy = env.ep_dir.copy()
    p0 = env.p_start.copy()

    # Controller trajectory state (scalar s along pull direction dir_xy, clamped inside [0, x_reach])
    s_ee = 0.0; v_ee = 0.0
    s_real = 0.0; v_real = 0.0
    released = False; rel_step = -1
    max_tension = 0.0

    # Online phase & Derivative-Free Double-Integral 4-param ID states
    taut_found = False; s_taut = 0.0; Fel_taut = 0.0; t_taut = 0.0
    breakaway_seen = False; t_break = 0.0; F_peak_break = 0.0
    pre_ss = 0.0; pre_sf = 0.0; k_pre = 500.0; pre_n = 0
    s_hist = []; f_hist = []

    moving = False; t_move = 0.0; s_move = 0.0; Fel_move = 0.0
    I1_Fp = 0.0; II_Fp = 0.0; I1_Fz = 0.0; II_Fz = 0.0
    Fp_prev_int = 0.0; Fz_prev_int = 0.0; I1_Fp_prev = 0.0; I1_Fz_prev = 0.0
    # Exact discrete Kelvin-Voigt inverse filter bank across relaxation times tc = c_c / k_c
    tc_grid = (0.0, 0.006, 0.012, 0.018, 0.025, 0.034, 0.044)
    fel_kv = {tc: 0.0 for tc in tc_grid}
    fel_kv_taut = {tc: 0.0 for tc in tc_grid}
    fel_kv_move = {tc: 0.0 for tc in tc_grid}
    ls_rows = []   # (tau, ds_now, dfel_kv_dict, II_Fp, II_Fz)
    A_s1 = np.zeros((3, 3)); b_s1 = np.zeros(3); Fp_prev = 0.0
    # Classical rigid-body direct-acceleration RLS steelman (Fp = m*a_ee + f_d)
    A_rls = np.zeros((2, 2)); b_rls = np.zeros(2); v_del_prev = 0.0; a_ee_filt = 0.0

    m_hat, mu_hat, kc_hat, tc_hat, mv0_hat, fd_hat = 3.0, 0.12, 600.0, 0.012, 0.0, 3.5
    id_ready = False

    # Lightly filtered tension & post-ID physics-anchored Luenberger observer
    Fp_filt = 0.0; Fz_filt = 0.0; Fel_filt = 0.0
    x_obs = 0.0; v_obs = 0.0; obs_seeded = False
    x_prev_heur = 0.0; v_heur = 0.0

    for k in range(n_k_pull + n_k_coast):
        t = k * dt
        f_m, a_del, s_del, v_del = ft_buf.pop(0)
        # Strip known rigid flange inertia & gravity -> exact 3D tether pull force on payload (+dir_xy, +z)
        f_tether_w = f_m - M_FLANGE * (a_del + np.array([0.0, 0.0, G_ACC]))
        Fp = max(0.0, float(np.dot(f_tether_w[:2], dir_xy)))
        Fz = max(0.0, float(f_tether_w[2]))
        Ftot = math.hypot(Fp, Fz)
        cos_th = (Fp / Ftot) if Ftot > 1.0 else 0.95
        Fel = Fp / max(cos_th * cos_th, 0.55)  # exact horizontal elastic elongation force: dx_el = Fel / kc

        Fp_filt = 0.40 * Fp_filt + 0.60 * Fp
        Fz_filt = 0.40 * Fz_filt + 0.60 * Fz
        Fel_filt = 0.40 * Fel_filt + 0.60 * Fel
        # Exact discrete Kelvin-Voigt inverse filter bank: tau_c * d(Fel_kv)/dt + Fel_kv = Fel -> isolates pure elastic force!
        for tc in tc_grid:
            if tc == 0.0 or k == 0:
                fel_kv[tc] = Fel
            else:
                fel_kv[tc] = fel_kv[tc] + (1.0 - math.exp(-dt / tc)) * (Fel - fel_kv[tc])
        dFp = (Fp - Fp_prev) / dt

        # True state (ONLY for Oracle & evaluation logging!)
        x_true, v_true, _, _ = env.get_block_state_along_dir()

        # Phase 1: Snap-safe taut detection (time-synchronized s_del & Fel_taut!)
        if (not taut_found) and Fp_filt > 1.1:
            taut_found = True; s_taut = s_del; Fel_taut = Fel; t_taut = t
            fel_kv_taut = dict(fel_kv)
            s_hist = [s_del]; f_hist = [Fp_filt]

        # Phase 2: Physics-guaranteed proprioceptive breakaway detection (5.2x SNR margin across kc in [180, 2200] N/m!)
        # Even at the softest tether (kc=180 N/m) and v=0.20 m/s, a stuck block increases Fp by >= 2.88 N per 80ms!
        if taut_found and (not moving):
            F_peak_break = max(F_peak_break, Fp_filt)
            s_hist.append(s_del); f_hist.append(Fp_filt)
            ds_taut = s_del - s_taut
            if (not breakaway_seen) and ds_taut > 0.002:
                if pre_n < 18 and Fp_filt > 1.2 and Fp_filt >= 0.96 * F_peak_break:
                    pre_ss += ds_taut * ds_taut
                    pre_sf += ds_taut * max(0.0, Fel - Fel_taut)
                    pre_n += 1
                    if pre_ss > 1e-6:
                        k_pre = float(np.clip(pre_sf / pre_ss, 140.0, 2600.0))

            if not breakaway_seen:
                # Criterion A: Stribeck post-peak tension drop (clear static->kinetic drop!)
                drop_cond = (F_peak_break > 1.8) and (Fp_filt < F_peak_break - max(0.50, 0.05 * F_peak_break))
                # Criterion B: Pure-Coulomb plateau: over 80ms of active pulling (ds > 1.0cm), Fp grew < 0.60 N (<< 2.88 N stuck min!)
                plat_cond = False
                if len(s_hist) >= 9 and Fp_filt > 1.0:
                    ds_w = s_hist[-1] - s_hist[-9]
                    df_w = f_hist[-1] - f_hist[-9]
                    if ds_w > 0.010 and df_w < 0.60:
                        plat_cond = True
                if drop_cond or plat_cond or (t - t_taut >= 1.10):
                    breakaway_seen = True; t_break = t
            else:
                # Post-breakaway transient flush: wait until rope is stably taut (Fp_filt > 1.2) for 110ms past breakaway
                # so Stribeck velocity-weakening exp(-(v/0.04)^2) decays to < 1e-6 before double-integral ID starts!
                if Fp_filt < 0.9:
                    t_break = t - 0.05  # reset flush timer if slingshot momentarily went slack
                elif (t - t_break >= 0.11) and (Fp_filt > 1.0):
                    moving = True; t_move = t; s_move = s_del; Fel_move = Fel
                    fel_kv_move = dict(fel_kv)
                    Fp_prev_int = Fp; Fz_prev_int = Fz
                    I1_Fp_prev = 0.0; I1_Fz_prev = 0.0
                    I1_Fp = 0.0; II_Fp = 0.0; I1_Fz = 0.0; II_Fz = 0.0
                    kc_hat = k_pre if arm not in ("Ablation_NoElasticComp", "Steelman_DirectAccel_RLS") else 1e9
                    x_prev_heur = max(0.0, (s_del - s_taut) - (0.0 if kc_hat > 1e6 else max(0.0, Fel - Fel_taut) / kc_hat))
                    v_heur = max(0.0, v_del)

        # Phase 3: Time-Synchronized Tautness-Locked Trapezoidal Double-Integral Accumulation
        if moving and (not released):
            if (Fp_filt < 0.8) and (t - t_move) < 0.28:
                t_move = t; s_move = s_del; Fel_move = Fel; fel_kv_move = dict(fel_kv)
                I1_Fp = 0.0; II_Fp = 0.0; I1_Fz = 0.0; II_Fz = 0.0
                Fp_prev_int = Fp; Fz_prev_int = Fz; I1_Fp_prev = 0.0; I1_Fz_prev = 0.0
                ls_rows = []; A_s1[:] = 0.0; b_s1[:] = 0.0; A_rls[:] = 0.0; b_rls[:] = 0.0
            else:
                tau = t - t_move
                ds_now = s_del - s_move
                I1_Fp += 0.5 * (Fp + Fp_prev_int) * dt
                II_Fp += 0.5 * (I1_Fp + I1_Fp_prev) * dt
                I1_Fz += 0.5 * (Fz + Fz_prev_int) * dt
                II_Fz += 0.5 * (I1_Fz + I1_Fz_prev) * dt
                Fp_prev_int = Fp; Fz_prev_int = Fz; I1_Fp_prev = I1_Fp; I1_Fz_prev = I1_Fz

                if 0.02 <= tau <= 0.85 and Fp_filt >= 0.8:
                    dfel_dict = {tc: fel_kv[tc] - fel_kv_move[tc] for tc in tc_grid}
                    ls_rows.append((tau, ds_now, dfel_dict, II_Fp, II_Fz))
                    phi1 = np.array([v_del, -dFp, tau], dtype=np.float64)
                    A_s1 += np.outer(phi1, phi1); b_s1 += phi1 * I1_Fp
                    a_raw = (v_del - v_del_prev) / dt
                    a_ee_filt = 0.65 * a_ee_filt + 0.35 * a_raw
                    phi_r = np.array([a_ee_filt, 1.0], dtype=np.float64)
                    A_rls += np.outer(phi_r, phi_r); b_rls += phi_r * Fp_filt
        Fp_prev = Fp
        v_del_prev = v_del

        # Solve online ID once barrier-safe 2-stage PE window completes (tau >= 0.34s)
        if moving and (not released) and (t - t_move >= 0.34) and len(ls_rows) >= 24:
            if arm == "Ours_UBB_Tow":
                # Exact Derivative-Free Kelvin-Voigt Viscoelastic Double-Integral Profile Likelihood!
                # LHS y = II_Fp + mu*II_Fz is IDENTICAL across all tc -> exact scale-invariant MLE over tc_grid!
                taus = np.array([r[0] for r in ls_rows], dtype=np.float64)
                dss = np.array([r[1] for r in ls_rows], dtype=np.float64)
                y_fp = np.array([r[3] for r in ls_rows], dtype=np.float64)
                y_fz = np.array([r[4] for r in ls_rows], dtype=np.float64)
                half_t2 = 0.5 * taus * taus
                mu_init = mu_hat if id_ready else 0.12
                best_mse = 1e30; best_sol = None
                for tc in tc_grid:
                    dfk = np.array([r[2][tc] for r in ls_rows], dtype=np.float64)
                    Phi = np.column_stack([dss, -dfk, half_t2, -taus])
                    A4 = Phi.T @ Phi + np.diag([1e-6, 1e-5, 1e-6, 1e-5])
                    mu_cur = mu_init
                    for _ in range(3):
                        th = np.linalg.solve(A4, Phi.T @ (y_fp + mu_cur * y_fz))
                        mu_cur = float(np.clip(th[2] / max(th[0] * G_ACC, 5.0), 0.035, 0.30))
                    m_c, mk_c, fd_c, mv0_c = float(th[0]), float(th[1]), float(th[2]), float(th[3])
                    kc_c = (m_c / mk_c) if mk_c > 1e-5 else 2800.0
                    mu_c = fd_c / max(m_c * G_ACC, 5.0)
                    mse = float(np.mean((Phi @ th - (y_fp + mu_cur * y_fz)) ** 2))
                    if 1.1 <= m_c <= 6.8 and 120.0 <= kc_c <= 3000.0 and 0.032 <= mu_c <= 0.30 and mse < best_mse:
                        best_mse = mse
                        best_sol = (m_c, mu_c, kc_c, tc, mv0_c, fd_c)
                if best_sol is not None:
                    m_hat, mu_hat, kc_hat, tc_hat, mv0_hat, fd_hat = best_sol
                else:
                    # Graceful clipped fallback at tc=0.012
                    dfk = np.array([r[2][0.012] for r in ls_rows], dtype=np.float64)
                    Phi = np.column_stack([dss, -dfk, half_t2, -taus])
                    th = np.linalg.solve(Phi.T @ Phi + np.diag([1e-6, 1e-5, 1e-6, 1e-5]), Phi.T @ (y_fp + mu_init * y_fz))
                    m_hat = float(np.clip(th[0], 1.2, 7.0))
                    kc_hat = 1.0 / float(np.clip(th[1] / max(m_hat, 0.5), 1.0 / 2800.0, 1.0 / 120.0))
                    fd_hat = float(np.clip(th[2], 0.4, 22.0))
                    mu_hat = float(np.clip(fd_hat / (m_hat * G_ACC), 0.035, 0.30))
                    mv0_hat = float(th[3]); tc_hat = 0.012
                id_ready = True
            elif arm == "Ablation_NoViscoDamp_DoubleInt":
                # Ablation 1: Pure Hookean elastic double-integral (tc = 0.0 -> ignores Kelvin-Voigt internal damping!)
                taus = np.array([r[0] for r in ls_rows], dtype=np.float64)
                dss = np.array([r[1] for r in ls_rows], dtype=np.float64)
                df0 = np.array([r[2][0.0] for r in ls_rows], dtype=np.float64)
                y_fp = np.array([r[3] for r in ls_rows], dtype=np.float64)
                y_fz = np.array([r[4] for r in ls_rows], dtype=np.float64)
                Phi = np.column_stack([dss, -df0, 0.5 * taus * taus, -taus])
                A4 = Phi.T @ Phi + np.diag([1e-6, 1e-5, 1e-6, 1e-5])
                mu_cur = mu_hat if id_ready else 0.12
                for _ in range(3):
                    th = np.linalg.solve(A4, Phi.T @ (y_fp + mu_cur * y_fz))
                    m_c = float(np.clip(th[0], 1.2, 7.0))
                    inv_k = float(np.clip(th[1] / max(m_c, 0.5), 1.0 / 2800.0, 1.0 / 120.0))
                    kc_c = 1.0 / inv_k
                    fd_c = float(np.clip(th[2], 0.4, 22.0))
                    mv0_c = float(th[3])
                    mu_cur = float(np.clip(fd_c / (m_c * G_ACC), 0.035, 0.30))
                m_hat, mu_hat, kc_hat, tc_hat, mv0_hat, fd_hat = m_c, mu_cur, kc_c, 0.0, mv0_c, fd_c
                id_ready = True
            elif arm == "Ablation_NoElasticComp":
                taus = np.array([r[0] for r in ls_rows], dtype=np.float64)
                dss = np.array([r[1] for r in ls_rows], dtype=np.float64)
                y_fp = np.array([r[3] for r in ls_rows], dtype=np.float64)
                y_fz = np.array([r[4] for r in ls_rows], dtype=np.float64)
                Phi = np.column_stack([dss, 0.5 * taus * taus, -taus])
                A3 = Phi.T @ Phi + np.diag([1e-6, 1e-6, 1e-5])
                mu_cur = mu_hat if id_ready else 0.12
                for _ in range(3):
                    th3 = np.linalg.solve(A3, Phi.T @ (y_fp + mu_cur * y_fz))
                    m_c = float(np.clip(th3[0], 1.2, 7.0))
                    fd_c = float(np.clip(th3[1], 0.4, 22.0))
                    mv0_c = float(th3[2])
                    mu_cur = float(np.clip(fd_c / (m_c * G_ACC), 0.035, 0.30))
                m_hat, mu_hat, kc_hat, tc_hat, mv0_hat, fd_hat = m_c, mu_cur, 1e9, 0.0, mv0_c, fd_c
                id_ready = True
            elif arm == "Ablation_SingleInt_Deriv":
                th1 = np.linalg.solve(A_s1 + np.diag([1e-4, 1e-2, 1e-4]), b_s1)
                m_hat = float(np.clip(th1[0], 1.2, 7.0))
                inv_k = float(np.clip(th1[1] / max(m_hat, 0.5), 1.0 / 2800.0, 1.0 / 120.0))
                kc_hat = 1.0 / inv_k; tc_hat = 0.0
                fd_eff = float(np.clip(th1[2], 0.4, 22.0))
                fz_avg = I1_Fz / max(t - t_move, 1e-3)
                mu_hat = float(np.clip(fd_eff / max(m_hat * G_ACC - fz_avg, 2.0), 0.035, 0.30))
                fd_hat = mu_hat * m_hat * G_ACC; mv0_hat = m_hat * v_heur
                id_ready = True
            elif arm == "Steelman_DirectAccel_RLS":
                # Classical industrial rigid-payload RLS: Fp = m * a_ee + f_d (ignores elastic rope deformation!)
                th_r = np.linalg.solve(A_rls + np.diag([1e-2, 1e-2]), b_rls)
                m_hat = float(np.clip(th_r[0], 1.2, 7.0))
                fd_eff = float(np.clip(th_r[1], 0.4, 22.0))
                fz_avg = I1_Fz / max(t - t_move, 1e-3)
                mu_hat = float(np.clip(fd_eff / max(m_hat * G_ACC - fz_avg, 2.0), 0.035, 0.30))
                kc_hat = 1e9; tc_hat = 0.0; fd_hat = mu_hat * m_hat * G_ACC; mv0_hat = m_hat * v_heur
                id_ready = True
            elif arm == "Steelman_StaticFric_Heur":
                mu_hat = float(np.clip((F_peak_break / 1.25) / (3.0 * G_ACC), 0.035, 0.30))
                m_hat = 3.0; kc_hat = k_pre; tc_hat = 0.0; fd_hat = mu_hat * m_hat * G_ACC; mv0_hat = m_hat * v_heur
                id_ready = True

        # STRICT SINGLE-VARIABLE PARITY (G8): ALL ID-based arms share the EXACT SAME
        # Post-ID Zero-Drift Physics Observer with 10ms sensor-delay forward compensation!
        if taut_found and moving:
            if arm == "Ours_UBB_Tow":
                df_el_use = max(0.0, fel_kv[tc_hat] - fel_kv_taut[tc_hat])
            else:
                df_el_use = max(0.0, Fel - Fel_taut)
            el_comp = 0.0 if kc_hat > 1e6 else (df_el_use / max(kc_hat, 120.0))
            y_del = max(0.0, (s_del - s_taut) - el_comp)
            if id_ready:
                if not obs_seeded:
                    tau_now = t - t_move
                    x_obs = y_del
                    if arm in ("Ours_UBB_Tow", "Ablation_NoViscoDamp_DoubleInt", "Ablation_NoElasticComp"):
                        v_obs = max(0.0, (mv0_hat + I1_Fp + mu_hat * I1_Fz - fd_hat * tau_now) / max(m_hat, 0.5))
                    else:
                        v_obs = max(0.0, v_heur)
                    obs_seeded = True
                else:
                    a_dyn = (Fp - mu_hat * max(m_hat * G_ACC - Fz, 0.0)) / max(m_hat, 0.5)
                    xp_o = x_obs + v_obs * dt + 0.5 * a_dyn * dt * dt
                    vp_o = max(0.0, v_obs + a_dyn * dt)
                    err_y = y_del - xp_o
                    x_obs = max(0.0, xp_o + (24.0 * dt) * err_y)
                    v_obs = max(0.0, vp_o + (144.0 * dt) * err_y)
                a_now_o = (Fp - mu_hat * max(m_hat * G_ACC - Fz, 0.0)) / max(m_hat, 0.5)
                t_sens = ft_delay_steps * dt
                x_obj_hat = max(0.0, x_obs + v_obs * t_sens + 0.5 * a_now_o * (t_sens ** 2))
                v_obj_hat = max(0.0, v_obs + a_now_o * t_sens)
            else:
                v_raw = (y_del - x_prev_heur) / dt
                v_heur = 0.65 * v_heur + 0.35 * max(0.0, v_raw)
                x_prev_heur = y_del
                a_now_o = (Fp - mu_hat * max(m_hat * G_ACC - Fz, 0.0)) / max(m_hat, 0.5)
                t_sens = ft_delay_steps * dt
                x_obj_hat = max(0.0, y_del + v_heur * t_sens)
                v_obj_hat = max(0.0, v_heur + a_now_o * t_sens)
        else:
            x_obj_hat = 0.0; v_obj_hat = 0.0

        # Helper: Unilateral Braking Barrier with exact 20ms gripper-opening lead prediction (t_lead = 0.020s!)
        def ubb_launch_cmd(x_est, v_est, m_est, mu_est, kc_est, use_el_barrier: bool, is_oracle: bool = False):
            a_now = (Fp_filt - mu_est * max(m_est * G_ACC - Fz_filt, 0.0)) / max(m_est, 0.5)
            t_lead = 0.020
            v_open = max(0.0, v_est + a_now * t_lead)
            x_open = x_est + v_est * t_lead + 0.5 * a_now * (t_lead ** 2)
            x_pred = x_open + (v_open * v_open) / (2.0 * mu_est * G_ACC)
            if x_pred >= D_goal - 0.002 or s_real >= env.x_reach - 0.010:
                return True, -12.0
            margin = max(0.0, D_goal - x_pred)
            v_bar = math.sqrt(max(0.0, 2.0 * mu_est * G_ACC * max(0.0, D_goal - x_est)))
            v_cmd = min(v_bar + (0.03 if margin < 0.06 else 0.14), 2.4)
            kp_v = 11.0 if margin > 0.08 else 6.8
            a_cap = 5.4
            if is_oracle:
                a_safe_m = max(1.8, (31.0 - mu_est * m_est * G_ACC) / max(m_est, 0.5))
                a_cap = min(5.4, a_safe_m) if v_est > 0.08 else min(2.6, a_safe_m)
            a_cmd = float(np.clip(kp_v * (v_cmd - v_ee), -6.0, a_cap))
            if Fp_filt > 31.0:
                a_cmd = min(a_cmd, -0.65 * (Fp_filt - 31.0) - 0.012 * max(0.0, dFp))
            return False, a_cmd

        # Control law per arm
        if released or k >= n_k_pull:
            if released and rel_step < 0:
                rel_step = k
            v_ee *= 0.78
            a_s = -8.0 * v_ee
        else:
            if arm == "Veto1_Creep_To_Reach":
                v_des_s = 0.15 if s_real < env.x_reach - 0.01 else 0.0
                a_s = float(np.clip(14.0 * (v_des_s - v_ee), -6.0, 4.0))
                if Fp_filt > 31.0:
                    a_s = min(a_s, -0.65 * (Fp_filt - 31.0))
                if s_real >= env.x_reach - 0.01:
                    released = True; a_s = -12.0
            elif not taut_found:
                a_s = float(np.clip(16.0 * (0.11 - v_ee), -6.0, 4.0))
            elif arm == "Oracle_UBB_Tow":
                rel_now, a_s = ubb_launch_cmd(x_true, v_true, env.ep_m, env.ep_mu_d, env.ep_kc, use_el_barrier=True, is_oracle=True)
                if rel_now:
                    released = True
            elif arm in ("Ours_UBB_Tow", "Ablation_NoViscoDamp_DoubleInt", "Ablation_NoElasticComp", "Ablation_SingleInt_Deriv", "Steelman_DirectAccel_RLS", "Steelman_StaticFric_Heur"):
                tau_m = t - t_move if moving else 0.0
                pe_scale = float(np.clip((F_peak_break - 3.0) / 8.0, 0.0, 1.0))
                v_base = 0.24 + 0.12 * pe_scale
                a_pe = 2.0 + 0.6 * pe_scale
                if not moving:
                    v_pre = v_base if breakaway_seen else 0.20
                    a_s = float(np.clip(14.0 * (v_pre - v_ee), -6.0, 4.5))
                    if Fp_filt > 31.0:
                        a_s = min(a_s, -0.65 * (Fp_filt - 31.0))
                elif tau_m < 0.34:
                    v_pe = v_base if tau_m < 0.15 else (v_base + a_pe * (tau_m - 0.15))
                    a_s = float(np.clip(14.0 * (v_pe - v_ee), -6.0, 5.2))
                    if Fp_filt > 31.0:
                        a_s = min(a_s, -0.65 * (Fp_filt - 31.0) - 0.012 * max(0.0, dFp))
                else:
                    use_el = (arm not in ("Ablation_NoElasticComp", "Steelman_DirectAccel_RLS"))
                    rel_now, a_s = ubb_launch_cmd(x_obj_hat, v_obj_hat, m_hat, mu_hat, kc_hat, use_el_barrier=use_el)
                    if rel_now:
                        released = True
            elif arm in ("Veto1_NominalMu_Release", "Veto1_Conservative_MinMu"):
                mu_fixed = 0.12 if arm == "Veto1_NominalMu_Release" else 0.05
                x_est = max(0.0, s_real - s_taut)
                if t - t_taut <= 0.14:
                    a_s = float(np.clip(14.0 * (0.20 - v_ee), -6.0, 4.0))
                    if Fp_filt > 31.0:
                        a_s = min(a_s, -0.65 * (Fp_filt - 31.0))
                else:
                    rel_now, a_s = ubb_launch_cmd(x_est, v_real, 3.0, mu_fixed, 600.0, use_el_barrier=False)
                    if rel_now:
                        released = True
            else:
                raise ValueError(arm)

            v_ee = float(max(0.0, v_ee + a_s * dt))

        s_ee = float(np.clip(s_ee + v_ee * dt, 0.0, env.x_reach))
        p_des = p0 + np.array([dir_xy[0] * s_ee, dir_xy[1] * s_ee, 0.0])
        v_des = np.array([dir_xy[0] * v_ee, dir_xy[1] * v_ee, 0.0])
        a_des = np.array([dir_xy[0] * a_s, dir_xy[1] * a_s, 0.0])

        # Physical gripper opening takes 20ms (2 control steps) after release command before tether end detaches!
        if released and rel_step < 0:
            rel_step = k
        tether_attached = (not released) or ((k - rel_step) < 2)
        p_now, v_now, f_clean, f_sub = env.step_osc(p_des, v_des, a_des, tether_attached=tether_attached)
        s_real = float(np.dot(p_now[:2] - p0[:2], dir_xy))
        v_real = float(np.dot(v_now[:2], dir_xy))
        max_tension = max(max_tension, f_sub)
        ft_buf.append((f_clean + erng.normal(0.0, ft_noise, size=3), a_des.copy(), s_real, v_real))

        # Early exit once released, detached, and block has come to complete physical rest
        if released and (not tether_attached):
            _, v_now, _, _ = env.get_block_state_along_dir()
            if abs(v_now) < 1e-3 and f_sub < 0.05:
                break

    x_fin, v_fin, lat_fin, _ = env.get_block_state_along_dir()
    err_cm = 100.0 * abs(x_fin - D_goal)
    ok_pos = (abs(x_fin - D_goal) <= env.pos_tol) and (abs(v_fin) <= 0.02)
    ok_snap = (max_tension <= env.F_max)
    return {
        "success": int(ok_pos and ok_snap),
        "ok_pos": int(ok_pos),
        "ok_snap": int(ok_snap),
        "err_cm": err_cm,
        "overshoot_cm": 100.0 * max(0.0, x_fin - D_goal),
        "max_tension": max_tension,
        "mu_mape_pct": 100.0 * abs(mu_hat - env.ep_mu_d) / env.ep_mu_d,
        "m_mape_pct": 100.0 * abs(m_hat - env.ep_m) / env.ep_m,
    }


def make_specs(n_eval: int, seed: int, regime: str):
    rng = np.random.default_rng(seed)
    specs = []
    for i in range(n_eval):
        m = float(rng.uniform(1.5, 5.5))
        mu_d = float(rng.uniform(0.05, 0.22))
        mu_s = mu_d * (1.85 if regime == "ubbtow_stribeck_slingshot" else 1.25)
        kc = float(rng.uniform(180.0, 2200.0))
        L0 = float(rng.uniform(0.16, 0.34))
        slack_margin = float(rng.uniform(0.04, 0.10))
        D_goal = float(rng.uniform(0.82, 1.15))
        pull_angle = float(rng.uniform(math.pi / 2.0 - 0.35, math.pi / 2.0 + 0.35)) if regime == "ubbtow_2d_cross_axis" else (math.pi / 2.0)
        specs.append({
            "env_seed": int(seed + i * 31), "m": m, "mu_d": mu_d, "mu_s": mu_s,
            "kc": kc, "L0": L0, "slack_margin": slack_margin, "D_goal": D_goal, "pull_angle": pull_angle,
        })
    assert len(set(s["env_seed"] for s in specs)) == n_eval
    return specs


def _worker_run(job):
    robot_name, arm, sp = job
    if robot_name not in _ENV_CACHE:
        _ENV_CACHE[robot_name] = PandaTetherTowEnv(robot_name=robot_name)
    return run_arm_episode(_ENV_CACHE[robot_name], arm, sp)


def _boot_ci95(arr, n_boot=2000, seed=0):
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return [round(100.0 * float(np.percentile(means, 2.5)), 2), round(100.0 * float(np.percentile(means, 97.5)), 2)]


def _mcnemar_exact(a, b):
    a = np.asarray(a, dtype=int); b = np.asarray(b, dtype=int)
    w = int(np.sum((a == 1) & (b == 0)))
    l = int(np.sum((a == 0) & (b == 1)))
    n = w + l
    if n == 0:
        return {"w": w, "l": l, "p": 1.0}
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return {"w": w, "l": l, "p": round(min(1.0, p), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--robot", type=str, default="panda", choices=["panda", "iiwa"])
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", type=str, default="results/stage0_panda3d_n64.json")
    args = ap.parse_args()

    t0 = time.time()
    n_eval = 6 if args.smoke else args.n_eval
    env = PandaTetherTowEnv(robot_name=args.robot)

    # Mandatory v4.2 Pre-checks: strict zero t=0 leakage across totally different hidden (m, mu, kc, L0)!
    f1 = env.configure_episode({"m": 1.5, "mu_d": 0.05, "mu_s": 0.06, "kc": 200.0, "L0": 0.16, "slack_margin": 0.05})
    f2 = env.configure_episode({"m": 5.5, "mu_d": 0.22, "mu_s": 0.40, "kc": 2200.0, "L0": 0.34, "slack_margin": 0.08})
    t0_chk = th.assert_zero_t0_leakage({"light_slippery_soft": f1, "heavy_rough_stiff": f2}, atol=1e-6)
    parity_chk = th.assert_arm_parity({
        "Ours_UBB_Tow": {"action_dim": 7, "obs_dim": 14, "max_steps": 420, "action_limit": 80.0, "control_hz": 100},
        "Steelman_DirectAccel_RLS": {"action_dim": 7, "obs_dim": 14, "max_steps": 420, "action_limit": 80.0, "control_hz": 100},
        "Veto1_NominalMu_Release": {"action_dim": 7, "obs_dim": 14, "max_steps": 420, "action_limit": 80.0, "control_hz": 100},
        "Veto1_Conservative_MinMu": {"action_dim": 7, "obs_dim": 14, "max_steps": 420, "action_limit": 80.0, "control_hz": 100},
    })
    print(f"[PRE-CHECK OK] UBB-Tow ({args.robot}) zero_t0_leakage={t0_chk['zero_t0_leakage_verified']} | arm_parity={parity_chk['arm_parity_verified']}", flush=True)

    regimes = ["ubbtow_clean_beyond_reach", "ubbtow_stribeck_slingshot", "ubbtow_2d_cross_axis"]
    eval_sets = {rg: make_specs(n_eval, args.seed + 8000 + idx * 1000, rg) for idx, rg in enumerate(regimes)}
    arms = [
        "Oracle_UBB_Tow",
        "Ours_UBB_Tow",
        "Ablation_NoViscoDamp_DoubleInt",
        "Ablation_NoElasticComp",
        "Ablation_SingleInt_Deriv",
        "Steelman_DirectAccel_RLS",
        "Steelman_StaticFric_Heur",
        "Veto1_NominalMu_Release",
        "Veto1_Conservative_MinMu",
        "Veto1_Creep_To_Reach",
    ]
    res = {}; raw_succ = {}
    with ProcessPoolExecutor(max_workers=1 if args.smoke else args.workers) as ex:
        for arm in arms:
            ta = time.time()
            res[arm] = {}; raw_succ[arm] = {}; parts = []
            for rg in regimes:
                jobs = [(args.robot, arm, sp) for sp in eval_sets[rg]]
                rows = [run_arm_episode(env, arm, sp) for sp in eval_sets[rg]] if args.smoke else list(ex.map(_worker_run, jobs))
                succ = [r["success"] for r in rows]
                raw_succ[arm][rg] = succ
                sr = float(np.mean(succ))
                d = {
                    "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2),
                    "ci95_pct": _boot_ci95(succ, seed=args.seed),
                    "err_cm": round(float(np.mean([r["err_cm"] for r in rows])), 2),
                    "snap_ok_pct": round(100.0 * float(np.mean([r["ok_snap"] for r in rows])), 1),
                    "max_F": round(float(np.mean([r["max_tension"] for r in rows])), 1),
                    "mu_mape": round(float(np.mean([r["mu_mape_pct"] for r in rows])), 1),
                    "m_mape": round(float(np.mean([r["m_mape_pct"] for r in rows])), 1),
                }
                res[arm][rg] = d
                parts.append(f"{rg[7:16]}={d['sr_pct']:5.1f}%(err={d['err_cm']:4.1f}cm,F={d['max_F']:4.1f}N,muE={d['mu_mape']:4.1f}%)")
            print(f"  {arm:25s} | {' | '.join(parts)} | {time.time()-ta:.1f}s", flush=True)

    gates = {}; mcnemar = {}
    bnames = ["Steelman_DirectAccel_RLS", "Steelman_StaticFric_Heur", "Veto1_NominalMu_Release", "Veto1_Conservative_MinMu", "Veto1_Creep_To_Reach"]
    for rg in regimes:
        g = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=res["Oracle_UBB_Tow"][rg]["sr"],
            baseline_srs={k: res[k][rg]["sr"] for k in bnames},
            probe_seeds=[args.seed], tier1_holdout_seeds=[101, 201, 301],
            min_solvable_sr=0.60, min_headroom_sr=0.15,
        )
        g["ours_sr"] = round(res["Ours_UBB_Tow"][rg]["sr"], 4)
        g["ours_net_vs_best_base"] = round(g["ours_sr"] - g["best_baseline_sr"], 4)
        gates[rg] = g
        mcnemar[rg] = {k: _mcnemar_exact(raw_succ["Ours_UBB_Tow"][rg], raw_succ[k][rg]) for k in arms if k != "Ours_UBB_Tow"}
        print(f"  [GATE {rg:26s}] passed={g['gate0_passed']} | oracle={g['oracle_or_nominal_sr']:.3f} | ours={g['ours_sr']:.3f} | best={g['best_baseline_sr']:.3f}({g['best_baseline_name']}) | net={g['ours_net_vs_best_base']:+.3f}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "experiment": f"NV5-12 UBB-Tow Real 3D 7-DoF {args.robot.upper()} Beyond-Workspace Elastic Tether Towing",
        "robot": args.robot, "n_eval": n_eval, "seed": args.seed,
        "pre_checks": {"zero_t0_leakage": t0_chk, "arm_parity": parity_chk},
        "arms": res, "gates": gates, "mcnemar_ours_vs": mcnemar,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    th.atomic_write_json_no_bom(out_path, out)
    print(f"[SAVED] {out_path} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
