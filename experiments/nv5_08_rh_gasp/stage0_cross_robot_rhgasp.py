"""
Auto-Research v4.2 Stage-0b Cross-Embodiment Generalization on Official Public 3D Manipulators (NV5-08 RH-GASP)
Zero-retuning cross-robot validation across 2 additional public industrial manipulators from robosuite 1.4.1:
  - 6-DoF Universal Robots UR5e  (different DoF, link inertia, torque limits [-150x3, -28x3] N*m)
  - 7-DoF KUKA LBR iiwa 14       (different kinematics, link inertia, torque limits [-300,-300,-176,-176,-110,-40,-40] N*m)

Runs the EXACT same 10 arms x 4 regimes x N=64 episodes (strict zero t=0 leakage atol=1e-6,
0.25N wrist F/T noise, 10ms delay, 0.25kg rigid flange, 5.0x unknown length span L1 in [0.14, 0.70]m,
2.1x multimode compound slosh, relaxed T=2.40s anti-cliff control) using multiprocessing across CPU cores.
"""
import argparse
import math
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import importlib.util
import mujoco
import numpy as np

import stage0_panda3d_rhgasp as base
import tier1_harness as th

ROBOSUITE_ROOT = Path(importlib.util.find_spec("robosuite").origin).parent

G_ACC = base.G_ACC
M_FLANGE = base.M_FLANGE

ROBOT_CONFIGS = {
    "ur5e": {
        "rel_xml": "models/assets/robots/ur5e/robot.xml",
        "ee_body": "right_hand",
        "n_arm": 6,
        # Symmetric singularity-free UR5e workspace (max reach 0.85m; sweeps r~0.50->0.60m cleanly)
        "q_home": np.array([-0.80, -1.65, 2.05, -1.97, -1.57, 0.0], dtype=np.float64),
        "delta_goal": np.array([0.12, 0.64, 0.05], dtype=np.float64),
    },
    "iiwa": {
        "rel_xml": "models/assets/robots/iiwa/robot.xml",
        "ee_body": "right_hand",
        "n_arm": 7,
        "q_home": np.array([-0.55, 0.45, 0.0, -1.65, 0.0, 1.05, 0.0], dtype=np.float64),
        "delta_goal": np.array([0.16, 0.68, 0.05], dtype=np.float64),
    },
}


class GenericRobosuiteSuspendedEnv:
    def __init__(self, robot_name: str):
        cfg = ROBOT_CONFIGS[robot_name]
        self.robot_name = robot_name
        self.n_arm = cfg["n_arm"]
        xml_path = ROBOSUITE_ROOT / cfg["rel_xml"]
        self.xml_path = str(xml_path)

        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        compiler.set("meshdir", str(xml_path.parent))
        compiler.set("angle", "radian")
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("timestep", "0.002")
        opt.set("gravity", f"0 0 -{G_ACC}")

        ee_body = None
        for b in root.iter("body"):
            if b.get("name") == cfg["ee_body"]:
                ee_body = b
                break
        assert ee_body is not None, f"Could not find {cfg['ee_body']} in {xml_path}"

        flange = ET.SubElement(ee_body, "body", {"name": "ee_flange", "pos": "0 0 0"})
        ET.SubElement(flange, "inertial", {"pos": "0 0 0", "mass": f"{M_FLANGE}", "diaginertia": "0.001 0.001 0.001"})
        ET.SubElement(flange, "site", {"name": "wrist_ft_site", "pos": "0 0 0", "size": "0.015"})
        ET.SubElement(flange, "geom", {"name": "flange_geom", "type": "cylinder", "size": "0.03 0.015", "contype": "0", "conaffinity": "0"})

        gimbal_x = ET.SubElement(flange, "body", {"name": "pend_gimbal_x", "pos": "0 0 0"})
        ET.SubElement(gimbal_x, "inertial", {"pos": "0 0 0", "mass": "0.001", "diaginertia": "1e-6 1e-6 1e-6"})
        ET.SubElement(gimbal_x, "joint", {"name": "pend_rx", "type": "hinge", "axis": "1 0 0", "damping": "0.02", "limited": "false"})

        payload1 = ET.SubElement(gimbal_x, "body", {"name": "payload_1", "pos": "0 0 0"})
        ET.SubElement(payload1, "inertial", {"pos": "0 0 0.35", "mass": "1.0", "diaginertia": "0.002 0.002 0.002"})
        ET.SubElement(payload1, "joint", {"name": "pend_ry", "type": "hinge", "axis": "0 1 0", "damping": "0.02", "limited": "false"})
        ET.SubElement(payload1, "geom", {"name": "pay1_geom", "type": "sphere", "pos": "0 0 0.35", "size": "0.035", "contype": "0", "conaffinity": "0"})

        gimbal2_x = ET.SubElement(payload1, "body", {"name": "pend2_gimbal_x", "pos": "0 0 0.35"})
        ET.SubElement(gimbal2_x, "inertial", {"pos": "0 0 0", "mass": "0.0005", "diaginertia": "1e-7 1e-7 1e-7"})
        ET.SubElement(gimbal2_x, "joint", {"name": "pend2_rx", "type": "hinge", "axis": "1 0 0", "damping": "0.01", "limited": "false"})
        payload2 = ET.SubElement(gimbal2_x, "body", {"name": "payload_2", "pos": "0 0 0"})
        ET.SubElement(payload2, "inertial", {"pos": "0 0 0.08", "mass": "0.0005", "diaginertia": "1e-6 1e-6 1e-6"})
        ET.SubElement(payload2, "joint", {"name": "pend2_ry", "type": "hinge", "axis": "0 1 0", "damping": "0.01", "limited": "false"})

        sensors = root.find("sensor")
        if sensors is None:
            sensors = ET.SubElement(root, "sensor")
        ET.SubElement(sensors, "force", {"name": "wrist_force", "site": "wrist_ft_site"})
        ET.SubElement(sensors, "torque", {"name": "wrist_torque", "site": "wrist_ft_site"})

        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.dt_sim = float(self.model.opt.timestep)
        self.substeps = 5
        self.dt = self.dt_sim * self.substeps
        self.control_hz = 100

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "wrist_ft_site")
        self.b_pay1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload_1")
        self.b_g2x = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pend2_gimbal_x")
        self.b_pay2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload_2")
        self.dof_p1x = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pend_rx")]
        self.dof_p1y = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pend_ry")]
        self.dof_p2x = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pend2_rx")]
        self.dof_p2y = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pend2_ry")]

        self.q_home = cfg["q_home"].copy()
        self.data.qpos[:self.n_arm] = self.q_home
        self.data.qpos[self.n_arm:] = 0.0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.p_start = self.data.site_xpos[self.site_id].copy()
        self.R_home = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        self.down_local = self.R_home.T @ np.array([0.0, 0.0, -1.0])
        self.down_local /= np.linalg.norm(self.down_local)

        self.delta_goal = cfg["delta_goal"].copy()
        self.p_goal = self.p_start + self.delta_goal
        self.T_max = 1.95
        self.max_deg = 14.0
        self.res_deg = 2.8
        self.tau_lo = self.model.actuator_ctrlrange[:self.n_arm, 0].copy()
        self.tau_hi = self.model.actuator_ctrlrange[:self.n_arm, 1].copy()

    def configure_episode(self, spec: dict):
        L1 = float(spec["L1"]); m1 = float(spec["m1"]); zeta1 = float(spec["zeta1"])
        wn1 = math.sqrt(G_ACC / L1)
        pos1 = self.down_local * L1
        self.model.body_ipos[self.b_pay1] = pos1
        self.model.body_mass[self.b_pay1] = m1
        I1 = 0.4 * m1 * (0.04 ** 2)
        self.model.body_inertia[self.b_pay1] = np.array([I1, I1, I1])
        c1 = 2.0 * zeta1 * wn1 * m1 * (L1 ** 2)
        self.model.dof_damping[self.dof_p1x] = c1
        self.model.dof_damping[self.dof_p1y] = c1

        self.model.body_pos[self.b_g2x] = pos1
        m2 = float(spec.get("m2", 1e-4)); L2 = float(spec.get("L2", 0.08))
        pos2 = self.down_local * L2
        self.model.body_ipos[self.b_pay2] = pos2
        self.model.body_mass[self.b_pay2] = m2
        I2 = max(1e-7, 0.4 * m2 * (0.025 ** 2))
        self.model.body_inertia[self.b_pay2] = np.array([I2, I2, I2])
        c2 = 2.0 * 0.04 * math.sqrt(G_ACC / L2) * m2 * (L2 ** 2) if m2 > 1e-3 else 0.05
        self.model.dof_damping[self.dof_p2x] = c2
        self.model.dof_damping[self.dof_p2y] = c2

        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:self.n_arm] = self.q_home
        self.data.qpos[self.n_arm:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:self.n_arm] = np.clip(self.data.qfrc_bias[:self.n_arm], self.tau_lo, self.tau_hi)
        mujoco.mj_forward(self.model, self.data)
        return self._read_world_wrist_force_clean()

    def _read_world_wrist_force_clean(self) -> np.ndarray:
        f_site = self.data.sensordata[0:3].copy()
        R_s = self.data.site_xmat[self.site_id].reshape(3, 3)
        f_w = R_s @ f_site
        return -f_w if f_w[2] < 0 else f_w

    def get_true_swing_3d(self):
        p_w = self.data.site_xpos[self.site_id]
        p_c = self.data.xipos[self.b_pay1]
        r = p_c - p_w
        rn = max(float(np.linalg.norm(r)), 1e-6)
        u = r / rn
        th_x = math.atan2(u[0], -u[2])
        th_y = math.atan2(u[1], -u[2])
        th_3d = math.acos(max(-1.0, min(1.0, float(-u[2]))))
        v_w = np.zeros(6); v_c = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.site_id, v_w, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.b_pay1, v_c, 0)
        dv = v_c[3:6] - v_w[3:6]
        dth_x = float((dv[0] * (-u[2]) - dv[2] * u[0]) / rn)
        dth_y = float((dv[1] * (-u[2]) - dv[2] * u[1]) / rn)
        return th_x, th_y, dth_x, dth_y, th_3d

    def step_osc_cartesian_accel(self, p_des, v_des, a_des, ext_gust_xy=None):
        n = self.n_arm
        for _ in range(self.substeps):
            self.data.xfrc_applied[:] = 0.0
            if ext_gust_xy is not None:
                self.data.xfrc_applied[self.b_pay1, 0] = ext_gust_xy[0]
                self.data.xfrc_applied[self.b_pay1, 1] = ext_gust_xy[1]
            jacp = np.zeros((3, self.model.nv)); jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, :n], jacr[:, :n]])
            M_full = np.zeros((self.model.nv, self.model.nv))
            mujoco.mj_fullM(self.model, M_full, self.data.qM)
            M_arm = M_full[:n, :n] + 1e-4 * np.eye(n)
            M_inv = np.linalg.inv(M_arm)
            Lambda = np.linalg.inv(J @ M_inv @ J.T + 1e-4 * np.eye(6))
            p_cur = self.data.site_xpos[self.site_id]
            R_cur = self.data.site_xmat[self.site_id].reshape(3, 3)
            dq = self.data.qvel[:n]
            xdot = J @ dq
            R_err = self.R_home @ R_cur.T
            e_rot = 0.5 * np.array([R_err[2,1]-R_err[1,2], R_err[0,2]-R_err[2,0], R_err[1,0]-R_err[0,1]])
            ddx_cmd = np.concatenate([
                a_des + 280.0 * (p_des - p_cur) + 34.0 * (v_des - xdot[:3]),
                260.0 * e_rot - 32.0 * xdot[3:6],
            ])
            tau_task = J.T @ (Lambda @ ddx_cmd) + self.data.qfrc_bias[:n]
            if n > 6:
                J_bar = M_inv @ J.T @ Lambda
                N_null = np.eye(n) - J.T @ J_bar.T
                tau_null = N_null @ (25.0 * (self.q_home - self.data.qpos[:n]) - 6.0 * dq)
            else:
                tau_null = 0.0
            self.data.ctrl[:n] = np.clip(tau_task + tau_null, self.tau_lo, self.tau_hi)
            mujoco.mj_step(self.model, self.data)
        p_now = self.data.site_xpos[self.site_id].copy()
        v_now = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.site_id, v_now, 0)
        return p_now, v_now[3:6].copy(), self._read_world_wrist_force_clean()


def _eval_arm_worker(args_tuple):
    robot_name, arm, eval_sets = args_tuple
    env = GenericRobosuiteSuspendedEnv(robot_name)
    out = {}
    for rg, specs in eval_sets.items():
        rows = [base.run_arm_episode(env, arm, sp) for sp in specs]
        out[rg] = rows
    return arm, out


def run_robot_suite(robot_name: str, n_eval: int, probe_seed: int, workers: int):
    t0 = time.time()
    env = GenericRobosuiteSuspendedEnv(robot_name)
    f_s = env.configure_episode({"L1": 0.15, "m1": 1.0, "zeta1": 0.02, "m2": 1e-4, "L2": 0.08})
    f_l = env.configure_episode({"L1": 0.68, "m1": 1.0, "zeta1": 0.05, "m2": 1e-4, "L2": 0.08})
    f_m = env.configure_episode({"L1": 0.40, "m1": 0.78135, "zeta1": 0.03, "m2": 0.21875, "L2": 0.09})
    t0_chk = th.assert_zero_t0_leakage({"short_L15": f_s, "long_L68": f_l, "multimode": f_m}, atol=1e-6)
    print(f"\n[{robot_name.upper()} PRE-CHECK OK] zero_t0_leakage={t0_chk['zero_t0_leakage_verified']} | n_arm={env.n_arm} | p_start={np.round(env.p_start,3).tolist()} -> p_goal={np.round(env.p_goal,3).tolist()}", flush=True)

    regimes = ["panda3d_clean_3d", "panda3d_mid_gust", "panda3d_multimode_slosh", "panda3d_relaxed_T24"]
    eval_sets = {rg: base.make_eval_specs(n_eval, probe_seed + 6000 + idx * 1000, rg) for idx, rg in enumerate(regimes)}
    arms = [
        "Oracle_3D_RHGASP",
        "Ours_3D_RHGASP",
        "Ablation_EKF_ID",
        "Ablation_1Shot_OpenLoop",
        "Ablation_NoID_FixedWn",
        "Steelman_Taki2026_AugEKF",
        "Steelman_Fixed_ZVD",
        "Steelman_Wideband_EI",
        "Veto1_WristAdmittance",
        "Baseline_Unshaped_MinJerk",
    ]
    res = {}; raw_succ = {rg: {} for rg in regimes}
    with ProcessPoolExecutor(max_workers=min(workers, len(arms))) as ex:
        futs = [ex.submit(_eval_arm_worker, (robot_name, arm, eval_sets)) for arm in arms]
        for fut in futs:
            arm, arm_rows = fut.result()
            res[arm] = {}
            parts = []
            for rg in regimes:
                rows = arm_rows[rg]
                sr = float(np.mean([r["success"] for r in rows]))
                raw_succ[rg][arm] = [r["success"] for r in rows]
                d = {
                    "sr": sr,
                    "sr_pct": round(100.0 * sr, 2),
                    "pos_pct": round(100.0 * float(np.mean([r["ok_pos"] for r in rows])), 2),
                    "peak_deg": round(float(np.mean([r["peak_deg"] for r in rows])), 2),
                    "res_deg": round(float(np.mean([r["res_deg"] for r in rows])), 2),
                    "pos_err_cm": round(float(np.mean([r["pos_err_cm"] for r in rows])), 2),
                    "wn_mape_pct": round(float(np.mean([r["wn_mape_pct"] for r in rows])), 2),
                }
                res[arm][rg] = d
                parts.append(f"{rg[8:17]}={d['sr_pct']:5.1f}%(rs={d['res_deg']:4.1f},pe={d['pos_err_cm']:.1f}cm)")
            print(f"  [{robot_name}] {arm:25s} | {' | '.join(parts)}", flush=True)

    gates = {}; paired = {}
    for rg in regimes:
        base_names = ["Steelman_Taki2026_AugEKF", "Steelman_Fixed_ZVD", "Steelman_Wideband_EI", "Veto1_WristAdmittance", "Baseline_Unshaped_MinJerk"]
        g = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=res["Oracle_3D_RHGASP"][rg]["sr"],
            baseline_srs={k: res[k][rg]["sr"] for k in base_names},
            probe_seeds=[probe_seed], tier1_holdout_seeds=[101, 201, 301],
            min_solvable_sr=0.60, min_headroom_sr=0.15,
        )
        ours_sr = res["Ours_3D_RHGASP"][rg]["sr"]
        g["ours_sr"] = round(ours_sr, 4)
        g["ours_net_vs_best_base"] = round(ours_sr - g["best_baseline_sr"], 4)
        g["ours_vs_ekf_id"] = round(ours_sr - res["Ablation_EKF_ID"][rg]["sr"], 4)
        gates[rg] = g
        paired[rg] = {other: base.paired_stats(raw_succ[rg]["Ours_3D_RHGASP"], raw_succ[rg][other]) for other in arms if other not in ("Oracle_3D_RHGASP", "Ours_3D_RHGASP")}
    return {"robot": robot_name, "n_arm_dof": env.n_arm, "arms": res, "gates": gates, "paired_vs_ours": paired, "elapsed_sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=str, default="stage0_cross_robot_n64.json")
    args = ap.parse_args()
    out = {"experiment": "NV5-08 Cross-Embodiment Zero-Retuning Validation (UR5e 6-DoF + KUKA iiwa 7-DoF)", "robots": {}}
    for rn in ("ur5e", "iiwa"):
        out["robots"][rn] = run_robot_suite(rn, args.n_eval, 777, args.workers)
    th.atomic_write_json_no_bom(Path(args.out), out)
    print(f"\n[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
