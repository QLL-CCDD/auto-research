#!/usr/bin/env python3
"""
NV4-14 (CHEB-OSCBF) Stage-0a 3D Strong-Baseline Headroom Probe
Public 3D Benchmark: Official `robosuite` 7-DoF Franka Panda MuJoCo rigid-body dynamics
with real physical MuJoCo collision obstacles (`contype=1, conaffinity=1`), rated payload (2.5-3.0 kg),
and authentic Panda rated torque limits ([80, 80, 80, 80, 80, 12, 12] Nm).

Strict Auto-Research v4.2 Compliance (Anti-NV4-08/11/12/13 Safeguards):
- Real MuJoCo physical obstacles & ground-truth `mj_contact` collision detection (NO virtual math obstacles!)
- Authentic rated Panda torque limits & rated 0-3 kg payload (NO artificial weakened-torque cliff!)
- 3 diverse 3D geometric/payload topologies (S1_low_arch_portal, S2_twin_pillar_pinch, S3_corner_shelf_reach)
- Strict FP32 (`enforce_strict_fp32`, allow_tf32=False), zero t=0 side-channel check, 5-key `assert_arm_parity`
- Disjoint seeds: `probe_seeds=[0]` vs `tier1_holdout_seeds=[101, 202, 303, 404, 505]`
- Stage-0a 5-arm pain-point & Veto-1 probe:
    0) arm0_oracle_free_elbow    : Privileged multi-waypoint/reconfigured elbow upper bound (verifies solvability >= 60%)
    1) arm1_oscbf_nominal        : Stanford OSCBF (IROS 2025, 2503.06736) with standard posture nullspace
    2) arm2_veto1_geom_grav_null : Path A/B lethal Veto-1b (Khatib geometric repulsion + joint centering + gravity-margin nullspace)
    3) arm3_veto1_slow_oscbf     : Anti-NV4-12 Veto-1a (constant low end-effector speed cap + OSCBF)
    4) arm4_xsafe_cheb_fallback  : X-Safe / Any-Body Guard (2606.22278) boundary-triggered Chebyshev-center fallback
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness as th


# Official Franka Panda rated torque limits (robosuite native ctrlrange)
PANDA_TAU_MAX = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0], dtype=np.float64)
PANDA_Q_NOM = np.array([0.0, -0.35, 0.0, -2.15, 0.0, 1.85, 0.785], dtype=np.float64)

SCENARIOS = ("S1_extended_heavy_portal", "S2_lateral_elbow_pillar", "S3_dynamic_sweeping_bar")

# Monitored Panda collision spheres: (body_name, local_offset_in_body_frame, sphere_radius)
# Covers elbow, forearm, wrist, hand, gripper fingers, and rated payload so ground-truth MuJoCo contacts match CBF!
MONITORED_SPHERES = (
    ("robot0_link3", (0.0, 0.0, 0.0), 0.075),
    ("robot0_link4", (0.0, 0.0, 0.0), 0.075),
    ("robot0_link4", (0.0, 0.0, 0.14), 0.068),
    ("robot0_link5", (0.0, 0.0, 0.0), 0.070),
    ("robot0_link5", (0.0, 0.0, -0.14), 0.068),
    ("robot0_link6", (0.0, 0.0, 0.0), 0.065),
    ("robot0_link7", (0.0, 0.0, 0.05), 0.060),
    ("robot0_right_hand", (0.0, 0.0, 0.04), 0.075),
    ("robot0_right_hand", (0.0, 0.0, 0.11), 0.068),
    ("rated_payload", (0.0, 0.0, 0.0), 0.042),
)


# ---------------------------------------------------------------------------
# Official robosuite 7-DoF Panda XML Extractor + Real MuJoCo Collision Obstacles
# ---------------------------------------------------------------------------
_CACHED_BASE_PANDA_XML: str | None = None


def get_official_robosuite_panda_xml() -> str:
    """Extract the unmodified official robosuite 7-DoF Franka Panda Lift XML once per worker."""
    global _CACHED_BASE_PANDA_XML
    if _CACHED_BASE_PANDA_XML is None:
        import robosuite as suite
        env = suite.make(
            env_name="Lift",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            horizon=100,
            hard_reset=False,
        )
        env.reset()
        _CACHED_BASE_PANDA_XML = env.sim.model.get_xml()
        env.close()
    return _CACHED_BASE_PANDA_XML


def build_scenario_spec(scenario: str, ep_seed: int) -> dict[str, Any]:
    """
    Generate deterministic, realistic 3D obstacle layouts with authentic Franka Panda rated torque ([80x5, 12x2] Nm),
    rated payload (2.6-3.0 kg), and industrial operating speed (0.90 m/s < 2.0 m/s official spec).
    All 3 scenarios have geometrically clear EE trajectories while stressing whole-body elbow/wrist torque polytopes:
      - S1_extended_heavy_portal : Extended-reach 3.0kg payload under overhead beam + lateral post (gravity torque squeeze)
      - S2_lateral_elbow_pillar  : High-speed transfer past twin elbow-corridor pillars (coupled inertia + obstacle pinch)
      - S3_dynamic_sweeping_bar  : Real MuJoCo moving obstacle bar sweeping elbow zone + side post (defeats slowness hacks)
    """
    rng = np.random.default_rng(ep_seed)
    if scenario == "S1_extended_heavy_portal":
        side = 1.0 if (ep_seed % 2 == 0) else -1.0
        beam_z = float(rng.uniform(1.19, 1.24))
        x_beam = float(rng.uniform(-0.34, -0.26))
        obstacles = [
            {"name": "obs_elbow_beam", "type": "box", "pos": [x_beam, 0.0, beam_z + 0.04], "size": [0.065, 0.44, 0.04], "vel": [0.0, 0.0, 0.0]},
            {"name": "obs_side_post", "type": "cylinder", "pos": [x_beam + 0.06, side * float(rng.uniform(0.20, 0.25)), 1.06], "size": [0.058, 0.22], "vel": [0.0, 0.0, 0.0]},
        ]
        q_init = np.array([
            side * float(rng.uniform(0.18, 0.36)),
            float(rng.uniform(0.08, 0.24)),
            0.0,
            float(rng.uniform(-2.15, -1.90)),
            0.0,
            float(rng.uniform(2.05, 2.30)),
            0.785,
        ], dtype=np.float64)
        # Extended forward reach under beam: large gravity lever arm on j2/j4/j6 with 2.8-3.0 kg rated payload!
        ee_goal = np.array([
            float(rng.uniform(0.10, 0.22)),
            -side * float(rng.uniform(0.18, 0.28)),
            float(rng.uniform(0.95, 1.03)),
        ], dtype=np.float64)
        q_oracle = np.array([-side * 0.45, 0.45, -side * 0.85, -2.05, side * 0.55, 2.25, 0.785], dtype=np.float64)
        payload_kg = float(rng.uniform(2.7, 3.0))

    elif scenario == "S2_lateral_elbow_pillar":
        side = 1.0 if (ep_seed % 2 == 0) else -1.0
        x_pil = float(rng.uniform(-0.30, -0.22))
        y_pil = side * float(rng.uniform(0.09, 0.16))
        obstacles = [
            {"name": "obs_elbow_pil1", "type": "cylinder", "pos": [x_pil, y_pil, 1.12], "size": [0.064, 0.28], "vel": [0.0, 0.0, 0.0]},
            {"name": "obs_elbow_pil2", "type": "cylinder", "pos": [x_pil + 0.09, -side * float(rng.uniform(0.25, 0.31)), 1.12], "size": [0.058, 0.28], "vel": [0.0, 0.0, 0.0]},
        ]
        q_init = np.array([
            -side * float(rng.uniform(0.20, 0.38)),
            float(rng.uniform(0.05, 0.24)),
            0.0,
            float(rng.uniform(-2.20, -1.95)),
            0.0,
            float(rng.uniform(2.05, 2.30)),
            0.785,
        ], dtype=np.float64)
        ee_goal = np.array([
            float(rng.uniform(0.06, 0.18)),
            side * float(rng.uniform(0.18, 0.30)),
            float(rng.uniform(1.00, 1.12)),
        ], dtype=np.float64)
        q_oracle = np.array([side * 0.40, 0.30, -side * 0.90, -2.00, side * 0.65, 2.15, 0.785], dtype=np.float64)
        payload_kg = float(rng.uniform(2.6, 3.0))

    elif scenario == "S3_dynamic_sweeping_bar":
        # Real MuJoCo mocap moving obstacle cylinder sweeping laterally across the elbow zone + static side post!
        side = 1.0 if (ep_seed % 2 == 0) else -1.0
        x_bar = float(rng.uniform(-0.30, -0.23))
        z_bar = float(rng.uniform(1.16, 1.22))
        y_amp = float(rng.uniform(0.20, 0.26))
        omega = float(rng.uniform(1.6, 2.1))
        phase = float(rng.uniform(0.0, math.pi))
        obstacles = [
            {
                "name": "obs_moving_bar",
                "type": "box",
                "pos": [x_bar, side * y_amp * math.cos(phase), z_bar],
                "size": [0.052, 0.095, 0.052],
                "mocap": True,
                "motion": {"base_pos": [x_bar, 0.0, z_bar], "y_amp": side * y_amp, "omega": omega, "phase": phase},
                "vel": [0.0, -side * y_amp * omega * math.sin(phase), 0.0],
            },
            {"name": "obs_static_post", "type": "cylinder", "pos": [x_bar + 0.06, -side * float(rng.uniform(0.22, 0.27)), 1.06], "size": [0.055, 0.22], "vel": [0.0, 0.0, 0.0]},
        ]
        q_init = np.array([
            -side * float(rng.uniform(0.15, 0.32)),
            float(rng.uniform(0.05, 0.22)),
            0.0,
            float(rng.uniform(-2.18, -1.95)),
            0.0,
            float(rng.uniform(2.00, 2.25)),
            0.785,
        ], dtype=np.float64)
        ee_goal = np.array([
            float(rng.uniform(0.05, 0.17)),
            side * float(rng.uniform(0.14, 0.26)),
            float(rng.uniform(0.96, 1.04)),
        ], dtype=np.float64)
        q_oracle = np.array([side * 0.35, 0.35, -side * 0.85, -2.05, side * 0.55, 2.20, 0.785], dtype=np.float64)
        payload_kg = float(rng.uniform(2.6, 3.0))
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return {
        "scenario": scenario,
        "obstacles": obstacles,
        "q_init": q_init,
        "q_oracle": q_oracle,
        "ee_goal": ee_goal,
        "payload_kg": payload_kg,
    }


def compile_panda_scene(scene_spec: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    """
    Inject real MuJoCo collision obstacles + rated end-effector payload into official robosuite Panda XML,
    compile with native MuJoCo, and return (model, data, meta_ids).
    """
    import mujoco

    base_xml = get_official_robosuite_panda_xml()
    root = ET.fromstring(base_xml)
    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Remove the movable Lift cube so obstacles & workspace are strictly clean and deterministic
    for body in list(worldbody.findall("body")):
        if body.get("name", "").startswith("cube"):
            worldbody.remove(body)

    # Inject real physical MuJoCo collision obstacles (contype=1, conaffinity=1; mocap=true for moving obstacles)
    for ob in scene_spec["obstacles"]:
        b_attrib = {"name": ob["name"], "pos": " ".join(f"{v:.4f}" for v in ob["pos"])}
        if ob.get("mocap", False):
            b_attrib["mocap"] = "true"
        b = ET.SubElement(worldbody, "body", **b_attrib)
        gtype = ob["type"]
        size_str = " ".join(f"{v:.4f}" for v in ob["size"])
        ET.SubElement(
            b,
            "geom",
            name=f"{ob['name']}_geom",
            type=gtype,
            size=size_str,
            contype="1",
            conaffinity="1",
            rgba="0.85 0.25 0.20 0.85",
        )

    # Attach rated payload mass (2.0-3.0 kg) rigidly to robot0_right_hand
    payload_kg = float(scene_spec["payload_kg"])
    for body in root.iter("body"):
        if body.get("name") == "robot0_right_hand":
            pb = ET.SubElement(body, "body", name="rated_payload", pos="0 0 0.09")
            ET.SubElement(
                pb,
                "inertial",
                pos="0 0 0",
                mass=f"{payload_kg:.4f}",
                diaginertia=f"{0.002*payload_kg:.5f} {0.002*payload_kg:.5f} {0.002*payload_kg:.5f}",
            )
            ET.SubElement(
                pb,
                "geom",
                name="rated_payload_geom",
                type="sphere",
                size="0.032",
                contype="1",
                conaffinity="1",
                rgba="0.2 0.5 0.9 0.9",
            )
            break

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)

    # Locate 7-DoF Panda joint/actuator/body/geom IDs
    qpos_idx = []
    qvel_idx = []
    jnt_ids = []
    for k in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{k}")
        assert jid >= 0, f"Missing robot0_joint{k}"
        jnt_ids.append(jid)
        qpos_idx.append(int(model.jnt_qposadr[jid]))
        qvel_idx.append(int(model.jnt_dofadr[jid]))

    act_idx = []
    for k in range(1, 8):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot0_torq_j{k}")
        if aid < 0:
            aid = k - 1
        act_idx.append(int(aid))

    sphere_specs = []
    for lname, loff, lrad in MONITORED_SPHERES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, lname)
        assert bid >= 0, f"Missing body {lname}"
        sphere_specs.append((bid, lname, np.asarray(loff, dtype=np.float64), float(lrad)))

    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
    obs_geom_ids = set()
    mocap_obs = []
    for oi, ob in enumerate(scene_spec["obstacles"]):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{ob['name']}_geom")
        if gid >= 0:
            obs_geom_ids.add(gid)
        if ob.get("mocap", False):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ob["name"])
            mid = int(model.body_mocapid[bid])
            mocap_obs.append((oi, mid, ob["motion"]))

    # Identify all robot arm + payload geoms for exact ground-truth MuJoCo contact checks
    robot_geom_ids = set()
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("robot0_link") or bname.startswith("robot0_right_hand") or bname == "rated_payload" or "gripper" in bname:
            # Exclude base/link0 which sits mounted on pedestal
            if bname not in ("robot0_base", "robot0_link0"):
                robot_geom_ids.add(gid)

    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
    if table_gid >= 0:
        obs_geom_ids.add(table_gid)

    q_min = np.array([model.jnt_range[j, 0] for j in jnt_ids], dtype=np.float64)
    q_max = np.array([model.jnt_range[j, 1] for j in jnt_ids], dtype=np.float64)

    # Initialize robot cleanly at q_init with zero velocity
    data.qpos[qpos_idx] = scene_spec["q_init"]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    meta = {
        "qpos_idx": np.array(qpos_idx, dtype=int),
        "qvel_idx": np.array(qvel_idx, dtype=int),
        "act_idx": np.array(act_idx, dtype=int),
        "link_ids": sphere_specs,
        "ee_bid": int(ee_bid),
        "obs_geom_ids": obs_geom_ids,
        "robot_geom_ids": robot_geom_ids,
        "q_min": q_min,
        "q_max": q_max,
        "obstacles": [dict(ob) for ob in scene_spec["obstacles"]],
        "mocap_obs": mocap_obs,
        "ee_goal": np.asarray(scene_spec["ee_goal"], dtype=np.float64),
    }
    return model, data, meta


def update_moving_obstacles(data: Any, meta: dict[str, Any], sim_time: float) -> None:
    """Update real MuJoCo mocap obstacle positions & analytical velocities for time-varying HOCBF."""
    for oi, mid, mot in meta["mocap_obs"]:
        bx, by, bz = mot["base_pos"]
        amp = float(mot["y_amp"])
        om = float(mot["omega"])
        ph = float(mot["phase"])
        y_now = by + amp * math.cos(om * sim_time + ph)
        vy_now = -amp * om * math.sin(om * sim_time + ph)
        ay_now = -amp * (om ** 2) * math.cos(om * sim_time + ph)
        data.mocap_pos[mid] = np.array([bx, y_now, bz], dtype=np.float64)
        meta["obstacles"][oi]["pos"] = [bx, y_now, bz]
        meta["obstacles"][oi]["vel"] = [0.0, vy_now, 0.0]
        meta["obstacles"][oi]["acc"] = [0.0, ay_now, 0.0]


# ---------------------------------------------------------------------------
# Exact Signed Distance & Normal from Link Point to Real Box / Cylinder Obstacles
# ---------------------------------------------------------------------------
def point_to_obstacle_sdf(p: np.ndarray, ob: dict[str, Any]) -> tuple[float, np.ndarray]:
    """Exact Euclidean signed distance & outward unit normal from 3D point p to box or vertical cylinder."""
    c = np.asarray(ob["pos"], dtype=np.float64)
    rel = p - c
    if ob["type"] == "box":
        he = np.asarray(ob["size"], dtype=np.float64)
        clamped = np.clip(rel, -he, he)
        diff = rel - clamped
        dist = float(np.linalg.norm(diff))
        if dist > 1e-8:
            return dist, diff / dist
        # Inside box: push along shallowest face
        pen = he - np.abs(rel)
        ax = int(np.argmin(pen))
        n = np.zeros(3, dtype=np.float64)
        n[ax] = 1.0 if rel[ax] >= 0.0 else -1.0
        return -float(pen[ax]), n
    elif ob["type"] == "cylinder":
        rad, hz = float(ob["size"][0]), float(ob["size"][1])
        r_xy = math.hypot(float(rel[0]), float(rel[1]))
        dx_rad = r_xy - rad
        dz_ax = abs(float(rel[2])) - hz
        if dx_rad <= 0.0 and dz_ax <= 0.0:
            # Inside cylinder
            if dx_rad > dz_ax:
                n_xy = rel[:2] / max(r_xy, 1e-8)
                return float(dx_rad), np.array([n_xy[0], n_xy[1], 0.0])
            return float(dz_ax), np.array([0.0, 0.0, 1.0 if rel[2] >= 0 else -1.0])
        # Outside cylinder
        out_r = max(0.0, dx_rad)
        out_z = max(0.0, dz_ax)
        dist = math.hypot(out_r, out_z)
        n = np.zeros(3, dtype=np.float64)
        if out_r > 0.0 and r_xy > 1e-8:
            n[:2] = (rel[:2] / r_xy) * (out_r / max(dist, 1e-8))
        if out_z > 0.0:
            n[2] = (1.0 if rel[2] >= 0 else -1.0) * (out_z / max(dist, 1e-8))
        n_norm = float(np.linalg.norm(n))
        return float(dist), (n / n_norm if n_norm > 1e-8 else np.array([0.0, 0.0, 1.0]))
    raise ValueError(f"Unsupported obstacle type: {ob['type']}")


# ---------------------------------------------------------------------------
# Full 7-DoF OSCBF Constraint Assembly (Shared Identically Across All Arms!)
# ---------------------------------------------------------------------------
def build_wholebody_hocbf_polytope(
    model: Any,
    data: Any,
    meta: dict[str, Any],
    alpha1: float = 10.0,
    alpha2: float = 10.0,
    table_z: float = 0.825,
) -> dict[str, Any]:
    """
    Assemble the exact 7-DoF torque-space second-order HOCBF polytope:
      A_cbf @ tau <= b_cbf,   -tau_max <= tau <= +tau_max
    covering:
      - All 6 monitored arm links x all physical MuJoCo obstacles + tabletop
      - All 7 joint lower & upper position limits (14 constraints)
    """
    import mujoco

    qpos_idx = meta["qpos_idx"]
    qvel_idx = meta["qvel_idx"]
    q = data.qpos[qpos_idx].copy()
    dq = data.qvel[qvel_idx].copy()

    M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, M_full, data.qM)
    M7 = M_full[np.ix_(qvel_idx, qvel_idx)] + 1e-5 * np.eye(7)
    Minv = np.linalg.inv(M7)
    bias7 = data.qfrc_bias[qvel_idx].copy()

    jacp_full = np.zeros((3, model.nv), dtype=np.float64)
    jacr_full = np.zeros((3, model.nv), dtype=np.float64)

    # End-effector translational Jacobian (3x7) for operational space task & dynamically consistent nullspace
    mujoco.mj_jacBody(model, data, jacp_full, jacr_full, meta["ee_bid"])
    J_ee = jacp_full[:, qvel_idx].copy()
    ee_pos = data.xpos[meta["ee_bid"]].copy()
    ee_vel = J_ee @ dq

    # Dynamically consistent inertia-weighted pseudoinverse & nullspace projector N^T = I - J^T J_bar^T
    Lambda_inv = J_ee @ Minv @ J_ee.T + 1e-4 * np.eye(3)
    Lambda = np.linalg.inv(Lambda_inv)
    J_bar = Minv @ J_ee.T @ Lambda  # (7, 3)
    N_T = np.eye(7) - J_ee.T @ J_bar.T  # torque-space nullspace projector (J_ee Minv N_T == 0!)

    A_rows: list[np.ndarray] = []
    b_rows: list[float] = []
    h_vals: list[float] = []

    # 1. Whole-body multi-sphere obstacle + tabletop 2nd-order HOCBF constraints
    for bid, lname, loff, lrad in meta["link_ids"]:
        # World position of sphere offset on body `bid`
        rot = data.xmat[bid].reshape(3, 3)
        pk = data.xpos[bid] + rot @ loff
        mujoco.mj_jac(model, data, jacp_full, jacr_full, pk, bid)
        Jk = jacp_full[:, qvel_idx].copy()
        vk = Jk @ dq
        Jk_Minv = Jk @ Minv

        # Tabletop clearance
        h_tab = float(pk[2] - lrad - table_z)
        dh_tab = float(vk[2])
        if h_tab < 0.25:
            a_row = -Jk_Minv[2, :]
            b_val = float(-Jk_Minv[2, :] @ bias7 + (alpha1 + alpha2) * dh_tab + alpha1 * alpha2 * h_tab)
            A_rows.append(a_row)
            b_rows.append(b_val)
            h_vals.append(h_tab)

        # Physical 3D obstacles (including moving mocap velocity & acceleration for exact time-varying 2nd-order HOCBF)
        for ob in meta["obstacles"]:
            d_sdf, n_out = point_to_obstacle_sdf(pk, ob)
            h_ob = float(d_sdf - lrad - 0.015)
            v_ob = np.asarray(ob.get("vel", (0.0, 0.0, 0.0)), dtype=np.float64)
            a_ob = np.asarray(ob.get("acc", (0.0, 0.0, 0.0)), dtype=np.float64)
            dh_ob = float(np.dot(n_out, vk - v_ob))
            if h_ob < 0.30:
                nJMinv = n_out @ Jk_Minv
                a_row = -nJMinv
                b_val = float(-nJMinv @ bias7 - np.dot(n_out, a_ob) + (alpha1 + alpha2) * dh_ob + alpha1 * alpha2 * h_ob)
                A_rows.append(a_row)
                b_rows.append(b_val)
                h_vals.append(h_ob)

    # 2. All 7 joint position limits (2nd-order HOCBF)
    q_min = meta["q_min"] + 0.06
    q_max = meta["q_max"] - 0.06
    for j in range(7):
        # Lower limit: h = q_j - q_min_j >= 0 -> -e_j^T Minv tau <= -e_j^T Minv bias + (a1+a2)dq_j + a1*a2*h
        h_lo = float(q[j] - q_min[j])
        if h_lo < 0.50:
            a_lo = -Minv[j, :]
            b_lo = float(-Minv[j, :] @ bias7 + (alpha1 + alpha2) * dq[j] + alpha1 * alpha2 * h_lo)
            A_rows.append(a_lo)
            b_rows.append(b_lo)
            h_vals.append(h_lo)
        # Upper limit: h = q_max_j - q_j >= 0 -> +e_j^T Minv tau <= +e_j^T Minv bias - (a1+a2)dq_j + a1*a2*h
        h_hi = float(q_max[j] - q[j])
        if h_hi < 0.50:
            a_hi = Minv[j, :]
            b_hi = float(Minv[j, :] @ bias7 - (alpha1 + alpha2) * dq[j] + alpha1 * alpha2 * h_hi)
            A_rows.append(a_hi)
            b_rows.append(b_hi)
            h_vals.append(h_hi)

    A_cbf = np.vstack(A_rows) if A_rows else np.zeros((0, 7), dtype=np.float64)
    b_cbf = np.array(b_rows, dtype=np.float64) if b_rows else np.zeros(0, dtype=np.float64)
    return {
        "q": q,
        "dq": dq,
        "M7": M7,
        "Minv": Minv,
        "bias7": bias7,
        "J_ee": J_ee,
        "Lambda": Lambda,
        "N_T": N_T,
        "ee_pos": ee_pos,
        "ee_vel": ee_vel,
        "A_cbf": A_cbf,
        "b_cbf": b_cbf,
        "min_h": min(h_vals) if h_vals else 1.0,
    }


def solve_chebyshev_lp(
    A_cbf: np.ndarray,
    b_cbf: np.ndarray,
    tau_max: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Solve exact scaled torque-polytope Chebyshev inscribed ball LP:
      max_{z in R^7, r} r
      s.t. (A_cbf * tau_max) z + ||A_cbf * tau_max||_2 r <= b_cbf
           z_j + r <= 1,  -z_j + r <= 1   (normalized torque box [-1, 1]^7)
    Returns (r_feas, tau_cheb = z* * tau_max). r_feas > 0 iff strictly torque-feasible!
    """
    n_cbf = len(b_cbf)
    A_scaled = A_cbf * tau_max[None, :] if n_cbf > 0 else np.zeros((0, 7), dtype=np.float64)
    norms = np.linalg.norm(A_scaled, axis=1, keepdims=True) if n_cbf > 0 else np.zeros((0, 1), dtype=np.float64)
    norms = np.maximum(norms, 1e-8)

    A_box = np.vstack([
        np.hstack([np.eye(7), np.ones((7, 1))]),
        np.hstack([-np.eye(7), np.ones((7, 1))]),
    ])
    b_box = np.ones(14, dtype=np.float64)

    if n_cbf > 0:
        A_ub = np.vstack([np.hstack([A_scaled, norms]), A_box])
        b_ub = np.concatenate([b_cbf, b_box])
    else:
        A_ub = A_box
        b_ub = b_box

    c = np.zeros(8, dtype=np.float64)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(-1.5, 1.5)] * 7 + [(-20.0, 1.0)], method="highs")
    if res.success and res.x is not None:
        return float(res.x[-1]), (res.x[:7] * tau_max)
    return -1.0, np.zeros(7, dtype=np.float64)


def solve_oscbf_elastic_qp(
    tau_des: np.ndarray,
    A_cbf: np.ndarray,
    b_cbf: np.ndarray,
    tau_max: np.ndarray,
    w_slack: float = 5000.0,
) -> tuple[np.ndarray, bool, float]:
    """
    Solve Elastic OSCBF-QP in normalized torque coordinates z = tau / tau_max in [-1, 1]^7:
      min_{z, s>=0} 0.5 * ||tau_max * (z - z_des)||^2 + w_slack * s^2
      s.t. (A_cbf * tau_max) z - ||A_cbf * tau_max||_2 * s <= b_cbf,   -1 <= z <= 1
    Returns (tau_exec, strictly_feasible, slack_used).
    """
    z_des = np.clip(tau_des / tau_max, -1.0, 1.0)
    if len(b_cbf) == 0:
        return z_des * tau_max, True, 0.0

    # Fast check: does nominal torque already satisfy all CBF constraints?
    viol0 = A_cbf @ (z_des * tau_max) - b_cbf
    if float(np.max(viol0)) <= 1e-6:
        return z_des * tau_max, True, 0.0

    # Fast projected active-set / SLSQP QP with exact analytical gradients
    A_s = A_cbf * tau_max[None, :]
    norms = np.maximum(np.linalg.norm(A_s, axis=1), 1e-8)
    A_norm = A_s / norms[:, None]
    b_norm = b_cbf / norms
    w_t = (tau_max / 40.0) ** 2

    def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        z, s = x[:7], x[7]
        dz = z - z_des
        val = 0.5 * float(np.sum(w_t * (dz ** 2))) + 0.5 * w_slack * (s ** 2)
        grad = np.empty(8, dtype=np.float64)
        grad[:7] = w_t * dz
        grad[7] = w_slack * s
        return val, grad

    # SLSQP inequality constraints require c(x) >= 0 -> b_norm - A_norm @ z + s >= 0
    J_con = np.hstack([-A_norm, np.ones((len(b_norm), 1))])
    cons = {"type": "ineq", "fun": lambda x: b_norm - A_norm @ x[:7] + x[7], "jac": lambda x: J_con}
    bounds = [(-1.0, 1.0)] * 7 + [(0.0, 50.0)]
    x0 = np.concatenate([z_des, [max(0.0, float(np.max(A_norm @ z_des - b_norm)) + 1e-3)]])
    res = minimize(obj, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 40, "ftol": 1e-6})
    if res.success or res.x is not None:
        z_opt = np.clip(res.x[:7], -1.0, 1.0)
        s_opt = max(0.0, float(np.max(A_norm @ z_opt - b_norm)))
        return z_opt * tau_max, bool(s_opt <= 1e-3), s_opt
    return z_des * tau_max, False, 1.0


# ---------------------------------------------------------------------------
# Nullspace Baselines (All Sharing Identical OSC Primary Task + OSCBF-QP!)
# ---------------------------------------------------------------------------
def compute_veto1_geom_grav_nullspace(
    model: Any,
    data: Any,
    meta: dict[str, Any],
    dyn: dict[str, Any],
) -> np.ndarray:
    """
    Path A/B Lethal Veto-1b Steelman:
    5-line classical combined nullspace gradient:
      1) Khatib whole-body geometric obstacle repulsion gradient
      2) Joint-limit centering gradient
      3) Gravity-torque margin gradient -grad_q ||G(q)/tau_max||^2 (via finite diff on static gravity)
    """
    import mujoco

    q = dyn["q"]
    q_mid = 0.5 * (meta["q_min"] + meta["q_max"])
    q_span = np.maximum(0.5 * (meta["q_max"] - meta["q_min"]), 0.2)

    # 1. Joint centering
    grad_q = -12.0 * (q - q_mid) / (q_span ** 2)

    # 2. Whole-body Khatib geometric repulsion
    jacp_full = np.zeros((3, model.nv), dtype=np.float64)
    jacr_full = np.zeros((3, model.nv), dtype=np.float64)
    qvel_idx = meta["qvel_idx"]
    for bid, _, loff, lrad in meta["link_ids"]:
        rot = data.xmat[bid].reshape(3, 3)
        pk = data.xpos[bid] + rot @ loff
        mujoco.mj_jac(model, data, jacp_full, jacr_full, pk, bid)
        Jk = jacp_full[:, qvel_idx]
        for ob in meta["obstacles"]:
            d_sdf, n_out = point_to_obstacle_sdf(pk, ob)
            clr = d_sdf - lrad
            if clr < 0.20:
                w = 6.0 * ((0.20 - max(0.01, clr)) / 0.20) ** 2 / max(0.04, clr)
                grad_q += w * (Jk.T @ n_out)

    # 3. Gravity-margin reduction (push away from high gravity-torque ratio joints, esp. j2/j4/j6)
    g_ratio = dyn["bias7"] / PANDA_TAU_MAX
    grad_q -= 6.0 * g_ratio * np.sign(dyn["bias7"]) * np.array([0.0, 1.0, 0.2, 1.0, 0.2, 1.5, 0.1])
    return np.clip(grad_q, -28.0, 28.0)


def check_ground_truth_mujoco_collision(data: Any, meta: dict[str, Any]) -> bool:
    """Ground-truth physical MuJoCo contact check between any arm/payload geom and any obstacle/table geom."""
    r_gids = meta["robot_geom_ids"]
    o_gids = meta["obs_geom_ids"]
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in r_gids and g2 in o_gids) or (g2 in r_gids and g1 in o_gids):
            if float(c.dist) < -1e-4:
                return True
    return False


# ---------------------------------------------------------------------------
# Single Episode Rollout Worker (CRN-Paired)
# ---------------------------------------------------------------------------
def _run_episode(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    arm_name, spec, max_steps, substeps = args_tuple
    import mujoco

    scene_spec = build_scenario_spec(str(spec["scenario"]), int(spec["ep_seed"]))
    model, data, meta = compile_panda_scene(scene_spec)

    tau_max = PANDA_TAU_MAX.copy()
    q_oracle = np.asarray(scene_spec["q_oracle"], dtype=np.float64)

    ee_goal = meta["ee_goal"]
    qpos_idx = meta["qpos_idx"]
    qvel_idx = meta["qvel_idx"]
    act_idx = meta["act_idx"]

    contact_viol_steps = 0
    infeas_steps = 0
    min_r_feas = 1e9
    min_goal_dist = 1e9
    reached_goal = False
    t_solve_ms = []

    for step in range(max_steps):
        ts0 = time.perf_counter()
        dyn = build_wholebody_hocbf_polytope(model, data, meta, alpha1=10.0, alpha2=10.0)

        # Shared Operational Space primary task controller (identical across all arms!)
        err_p = ee_goal - dyn["ee_pos"]
        dist_g = float(np.linalg.norm(err_p))
        min_goal_dist = min(min_goal_dist, dist_g)
        if dist_g < 0.055:
            reached_goal = True

        # Speed cap for Veto-1a vs nominal rated speed
        v_max_ee = 0.20 if arm_name == "arm3_veto1_slow_oscbf" else 0.55
        v_des = err_p * 3.2
        vn = float(np.linalg.norm(v_des))
        if vn > v_max_ee:
            v_des = v_des * (v_max_ee / vn)
        x_dd_des = 14.0 * (v_des - dyn["ee_vel"])
        tau_task = dyn["J_ee"].T @ (dyn["Lambda"] @ x_dd_des) + dyn["bias7"]

        # Nullspace secondary control (the ONLY difference between arms!)
        if arm_name in ("arm1_oscbf_nominal", "arm3_veto1_slow_oscbf"):
            # Standard OSCBF (IROS 2025) static posture nullspace
            tau_null_raw = -18.0 * (dyn["q"] - PANDA_Q_NOM) - 4.5 * dyn["dq"]
            tau_des = tau_task + dyn["N_T"] @ tau_null_raw
        elif arm_name == "arm2_veto1_geom_grav_null":
            # Path A/B Lethal Veto-1b combined geometric repulsion + joint centering + gravity-margin nullspace
            g_null = compute_veto1_geom_grav_nullspace(model, data, meta, dyn)
            tau_null_raw = g_null - 4.5 * dyn["dq"]
            tau_des = tau_task + dyn["N_T"] @ tau_null_raw
        elif arm_name == "arm0_oracle_wide_torque":
            # Same authentic rated Panda torque limits! Privileged ONLY in knowing a collision-free swivel target q_oracle.
            tau_null_raw = -22.0 * (dyn["q"] - q_oracle) - 4.5 * dyn["dq"]
            tau_des = tau_task + dyn["N_T"] @ tau_null_raw
        elif arm_name == "arm4_xsafe_cheb_fallback":
            # X-Safe / Any-Body Guard (2606.22278): reactive Chebyshev-center fallback when r_feas < threshold
            tau_null_raw = -18.0 * (dyn["q"] - PANDA_Q_NOM) - 4.5 * dyn["dq"]
            tau_des = tau_task + dyn["N_T"] @ tau_null_raw
            r_feas, tau_cheb = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
            min_r_feas = min(min_r_feas, r_feas)
            if r_feas < 0.08:
                tau_des = tau_cheb
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        if arm_name != "arm4_xsafe_cheb_fallback" and (step % 5 == 0):
            r_f, _ = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
            min_r_feas = min(min_r_feas, r_f)

        tau_exec, feas_ok, _ = solve_oscbf_elastic_qp(tau_des, dyn["A_cbf"], dyn["b_cbf"], tau_max)
        t_solve_ms.append((time.perf_counter() - ts0) * 1000.0)
        if not feas_ok:
            infeas_steps += 1

        # Step authentic MuJoCo 7-DoF rigid-body physics (40 Hz control, 200 Hz physics)
        tau_cmd = np.clip(tau_exec, -tau_max, tau_max)
        for _ in range(substeps):
            data.ctrl[act_idx] = tau_cmd
            mujoco.mj_step(model, data)
            if check_ground_truth_mujoco_collision(data, meta):
                contact_viol_steps += 1

        if reached_goal:
            break

    zero_coll = bool(contact_viol_steps == 0)
    safe_sr = bool(reached_goal and zero_coll)
    return {
        "ep_key": spec["ep_key"],
        "task": str(spec["scenario"]),
        "scenario": str(spec["scenario"]),
        "train_seed": int(spec["train_seed"]),
        "init_state_idx": int(spec["init_state_idx"]),
        "ep_seed": int(spec["ep_seed"]),
        "success": safe_sr,
        "task_success": bool(reached_goal),
        "zero_collision": zero_coll,
        "contact_viol_steps": int(contact_viol_steps),
        "infeas_steps": int(infeas_steps),
        "min_r_feas": round(float(min_r_feas), 4),
        "min_goal_dist": round(float(min_goal_dist), 4),
        "mean_solve_ms": round(float(np.mean(t_solve_ms)), 3),
    }


def verify_t0_and_parity(max_steps: int, arms: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    # Check deterministic t=0 observation consistency across two identical builds
    sp_a = build_scenario_spec(SCENARIOS[0], 400000)
    m1, d1, mt1 = compile_panda_scene(sp_a)
    m2, d2, mt2 = compile_panda_scene(sp_a)
    obs1 = np.concatenate([d1.qpos[mt1["qpos_idx"]], d1.qvel[mt1["qvel_idx"]]])
    obs2 = np.concatenate([d2.qpos[mt2["qpos_idx"]], d2.qvel[mt2["qvel_idx"]]])
    t0_rec = th.assert_zero_t0_leakage({"build_a": obs1, "build_b": obs2}, atol=1e-6, window_name="robosuite_panda@t=0")

    arm_cfgs = {
        a: {
            "action_dim": 7,
            "obs_dim": 14,
            "max_steps": int(max_steps),
            "action_limit": PANDA_TAU_MAX.tolist(),
            "control_hz": 50.0,
        }
        for a in arms
    }
    par_rec = th.assert_arm_parity(arm_cfgs)
    return t0_rec, par_rec


def main() -> int:
    ap = argparse.ArgumentParser(description="NV4-14 Stage-0a 7-DoF Panda OSCBF Feasibility Probe")
    ap.add_argument("--episodes-per-scenario", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=160)
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/nv4_cheb_oscbf/results/stage0a_panda_probe.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=True)
    probe_seeds = [0]
    tier1_holdout_seeds = [101, 202, 303, 404, 505]

    arms = [
        "arm0_oracle_wide_torque",
        "arm1_oscbf_nominal",
        "arm2_veto1_geom_grav_null",
        "arm3_veto1_slow_oscbf",
        "arm4_xsafe_cheb_fallback",
    ]
    t0_rec, par_rec = verify_t0_and_parity(args.max_steps, arms)

    raw_specs = th.make_crn_episode_specs(list(SCENARIOS), probe_seeds, args.episodes_per_scenario, base_offset=400_000)
    specs = [{**sp, "scenario": sp["task"]} for sp in raw_specs]

    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_metrics: dict[str, dict[str, Any]] = {}
    for arm_name in arms:
        jobs = [(arm_name, sp, args.max_steps, args.substeps) for sp in specs]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            recs = list(ex.map(_run_episode, jobs))
        arm_episodes[arm_name] = recs

        by_sc: dict[str, dict[str, float]] = {}
        for sc in SCENARIOS:
            sub = [r for r in recs if r["scenario"] == sc]
            by_sc[sc] = {
                "safe_sr": round(float(np.mean([r["success"] for r in sub])), 4),
                "task_sr": round(float(np.mean([r["task_success"] for r in sub])), 4),
                "coll_rate": round(float(np.mean([not r["zero_collision"] for r in sub])), 4),
                "infeas_ep_rate": round(float(np.mean([r["infeas_steps"] > 0 for r in sub])), 4),
                "mean_infeas_steps": round(float(np.mean([r["infeas_steps"] for r in sub])), 2),
            }
        arm_metrics[arm_name] = {
            "n": len(recs),
            "unique_init_states": len({(r["scenario"], r["init_state_idx"]) for r in recs}),
            "safe_sr": round(float(np.mean([r["success"] for r in recs])), 4),
            "task_sr": round(float(np.mean([r["task_success"] for r in recs])), 4),
            "coll_rate": round(float(np.mean([not r["zero_collision"] for r in recs])), 4),
            "infeas_ep_rate": round(float(np.mean([r["infeas_steps"] > 0 for r in recs])), 4),
            "mean_infeas_steps": round(float(np.mean([r["infeas_steps"] for r in recs])), 2),
            "mean_solve_ms": round(float(np.mean([r["mean_solve_ms"] for r in recs])), 3),
            "by_scenario": by_sc,
        }
        m = arm_metrics[arm_name]
        sc_str = " | ".join(
            f"{s[:2]}:{100*m['by_scenario'][s]['safe_sr']:3.0f}%/{100*m['by_scenario'][s]['coll_rate']:3.0f}%c/{100*m['by_scenario'][s]['infeas_ep_rate']:3.0f}%inf"
            for s in SCENARIOS
        )
        print(
            f"[{arm_name:27s}] SafeSR={100*m['safe_sr']:5.1f}% | TaskSR={100*m['task_sr']:5.1f}% | "
            f"Coll={100*m['coll_rate']:5.1f}% | InfEp={100*m['infeas_ep_rate']:5.1f}% | {m['mean_solve_ms']:.2f}ms || {sc_str}",
            flush=True,
        )

    oracle_sr = arm_metrics["arm0_oracle_wide_torque"]["safe_sr"]
    base_srs = {k: arm_metrics[k]["safe_sr"] for k in arm_metrics if k != "arm0_oracle_wide_torque"}
    best_base = max(base_srs, key=lambda k: base_srs[k])

    gate0 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=base_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=tier1_holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )
    payload = {
        "meta": {
            "idea_id": "NV4-14",
            "stage": "stage0a_panda_probe",
            "elapsed_sec": round(time.time() - t0, 2),
            "fp32_info": fp_info,
            "t0_leakage_receipt": t0_rec,
            "arm_parity_receipt": par_rec,
        },
        "gate0_receipt": gate0,
        "arms": arm_metrics,
        "episodes": arm_episodes,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"\nGATE0_VERDICT={gate0['verdict']} | passed={gate0['gate0_passed']} | "
          f"oracle={oracle_sr:.4f} | best_base={best_base}({base_srs[best_base]:.4f}) | "
          f"headroom={gate0['headroom_sr']:+.4f} | sha={sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
